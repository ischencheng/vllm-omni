"""#10520 (2026-12-28), 1x H100, vllm/vllm-openai:v0.36.0: clients that hang up while the Talker is between blocks, minicpmo_4_5_turn_chunked.yaml.

python s14_disconnect1228.py --conc 64 --rounds 3 [--slow 0.06] --out <name>
One server. After a warm-up and a baseline (4 short + 4 long at once), rounds of --conc long streamed requests at once whose clients all close the
connection: a quarter before any audio (0.1-1.0 s after sending), the rest 0-2.4 s after their first audio chunk. After each round: wait for the
schedulers to empty, then the baseline mix again. Last, 64 long replies that nobody drops, which need every Talker slot.
--slow sleeps before each Thinker step, so the Talker finishes its block first and parks until the next one.
probe_s14/sitecustomize.py logs the status of each aborted request in its scheduler, and the requests and KV left.
-> $OUT_DIR/<name>/{server.log,disconnect.json}"""
import argparse, json, os, re, statistics, subprocess, sys, threading, time
from collections import Counter
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pc_bench import MODEL, OUT, PORT, msgs, wait_ready  # noqa: E402
import s6l_head_ab as ab  # noqa: E402
from ttfa_len import PROMPTS  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--conc", type=int, default=64); ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--slow", default="0"); ap.add_argument("--out", required=True); a = ap.parse_args()
OUT = OUT / a.out; OUT.mkdir(parents=True)
ROOT = Path("/opt/vllm-omni"); COMMIT = (ROOT / "COMMIT").read_text().strip()
template = ROOT / "vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja"
log = open(OUT / "server.log", "w")
proc = subprocess.Popen([sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1", "--port", str(PORT),
                         "--deploy-config", str(ROOT / "vllm_omni/deploy/minicpmo_4_5_turn_chunked.yaml"), "--trust-remote-code", "--chat-template", str(template),
                         "--chat-template-content-format", "openai"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work",
                        env=dict(os.environ, PYTHONPATH=f"{HERE / 'probe_s14'}:{ROOT}", S14_THINKER_SLEEP=a.slow))
res = {"commit": COMMIT, "conc": a.conc, "thinker_sleep_s": float(a.slow), "rounds": []}


def text():
    return (OUT / "server.log").read_text(errors="replace")


def hang_up(i, tag, out):
    body = {"model": MODEL, "messages": msgs(None, f"{tag} {i}. " + PROMPTS["long"][i % 4]), "modalities": ["text", "audio"], "temperature": 0.0, "max_tokens": 320,
            "seed": 42, "stream": True, "chat_template_kwargs": {"enable_thinking": False, "use_tts_template": True}}
    early, t0 = i % 4 == 0, time.perf_counter()
    r = requests.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body, stream=True, timeout=300)
    stop, audio = t0 + 0.1 + 0.9 * (i / a.conc) if early else None, False
    for raw in r.iter_lines():
        if raw.startswith(b"data: ") and b'"modality":"audio"' in raw.replace(b" ", b""):
            audio = True
            stop = stop or time.perf_counter() + 2.4 * (i % 16) / 16
        if stop is not None and time.perf_counter() >= stop:
            break
        if raw == b"data: [DONE]":
            out[i] = "finished first"; return
    r.raw.close(); r.close()
    out[i] = "after audio" if audio else "before audio"


def mix(tag):
    jobs = [(c, f"{tag} {j}. " + PROMPTS[c][j]) for j in range(4) for c in ("short", "long")]
    rows, wall = ab.batch(jobs, 8)
    bad = [(r.get("status"), (r.get("error") or "")[:200]) for r in rows if r.get("error") or not r.get("audio_s") or not r.get("done")]
    return dict(wall_s=round(wall, 2), bad=bad, **{c: round(statistics.median(r.get("ttfa_s") or 99 for r in rows if r["cls"] == c), 3) for c in ("short", "long")})


try:
    ok, startup = wait_ready(proc, 1800); print(f"ready={ok} after {startup:.0f}s commit={COMMIT}", flush=True)
    if not ok:
        print("\n".join(text().splitlines()[-60:])); sys.exit(1)
    for k in range(3):
        ab.request(f"Warm up {k}. " + PROMPTS["long"][k])
    res["baseline"] = mix("Before"); print("baseline", res["baseline"], flush=True)
    for rnd in range(a.rounds):
        mark, out, t0 = len(text()), {}, time.perf_counter()
        ts = [threading.Thread(target=hang_up, args=(i, f"Round {rnd}", out)) for i in range(a.conc)]
        [t.start() for t in ts]; [t.join() for t in ts]
        gone = time.perf_counter()
        while time.perf_counter() - gone < 30:
            last = {}
            for m in re.finditer(r"\[s14\] count stage=(\S+) left=(\d+) kv=(\S+)", text()[mark:]):
                last[m[1]] = m.groups()[1:]
            if last and all(v[0] == "0" for v in last.values()):
                break
            time.sleep(0.25)
        hits = Counter((m[1], m[2]) for m in re.finditer(r"\[s14\] stage=(\S+) req=\S+ before=(\S+) end=FINISHED_ABORTED", text()[mark:]))
        r = dict(clients=dict(Counter(out.values())), hangup_s=round(gone - t0, 2), drained_s=round(time.perf_counter() - gone, 2), last_left_kv=last,
                 aborted={f"stage {k[0]} {k[1]}": v for k, v in sorted(hits.items())}, after=mix(f"After {rnd}"))
        res["rounds"].append(r); print(json.dumps(r), flush=True)
    rows, wall = ab.batch([("long", f"Full {i}. " + PROMPTS["long"][i % 4]) for i in range(64)], 64)
    good = [r for r in rows if r.get("audio_s") and r.get("done") and not r.get("error")]
    res["full64"] = dict(ok=len(good), wall_s=round(wall, 1), ttfa_p50=round(statistics.median(r.get("ttfa_s") or 99 for r in rows), 2))
    print("full64", res["full64"], flush=True)
finally:
    t = text()
    res["log"] = {k: len(re.findall(k, t)) for k in ("Traceback", "FINISHED_ERROR", "missing_request_id", "EngineDeadError", "preempt")}
    res["errors"] = [l[-300:] for l in t.splitlines() if re.search(r"Traceback|missing_request_id|EngineDead|Exception", l)][:20]
    (OUT / "disconnect.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("log", "errors")}), flush=True)
    os.killpg(proc.pid, 15)
    try:
        proc.wait(timeout=60)
    except Exception:  # noqa: BLE001
        os.killpg(proc.pid, 9)
