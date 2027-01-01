"""#10520 (2026-12-30), 1x H100, vllm/vllm-openai:v0.36.0: speech and peak GPU memory with many long replies at once.

python s20_loadq1230.py --arms turn,chunked     both profiles of /opt/vllm-omni (COMMIT file), one server each, same prompts
c16: 32 requests, c32: 64 requests, half medium and half long replies, each at that many in flight; prompts are prefixed so no two are equal.
Every reply's WAV is kept for asr_rescore.py. peak_mib is the largest `nvidia-smi` memory.used (0.5 s sampling) per workload, ready_mib before the first request.
-> $OUT_DIR/<arm>-r1/{server.log,rows.json,wav/}, summary.json"""
import argparse, json, os, re, subprocess, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import soundfile as sf  # noqa: E402
import s6l_head_ab as ab  # noqa: E402
from pc_bench import MODEL, OUT, PORT, wait_ready  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--arms", default="turn,chunked"); a = ap.parse_args()
ROOT = Path("/opt/vllm-omni"); COMMIT = (ROOT / "COMMIT").read_text().strip(); summary = []


def used():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).split()[0])


for arm in a.arms.split(","):
    out = OUT / f"{arm}-r1"; (out / "wav").mkdir(parents=True); rows, res = [], {"arm": arm, "commit": COMMIT}
    log = open(out / "server.log", "w"); log.write(f"commit {COMMIT}\n"); log.flush()
    proc = subprocess.Popen([sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1", "--port", str(PORT),
                             "--deploy-config", str(ROOT / "vllm_omni/deploy" / ab.PROFILE[arm]), "--trust-remote-code",
                             "--chat-template", str(ROOT / "vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja"), "--chat-template-content-format", "openai"],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work", env=dict(os.environ, PYTHONPATH=str(ROOT)))
    try:
        ok, sec = wait_ready(proc, 1800); print(f"[{arm}] ready={ok} {sec:.0f}s", flush=True); assert ok
        res["ready_mib"] = used()
        for k, p in enumerate(ab.PROMPTS["medium"][:2] + ab.PROMPTS["long"][:1]):
            ab.request(f"Warm up {k}. " + p)
        for conc in (16, 32):
            jobs = [(c, f"Batch {conc}-{j}. " + ab.CLASSES[c][j % len(ab.CLASSES[c])]) for j in range(conc) for c in ("medium", "long")]
            peak, stop = [0], threading.Event()
            def sample():
                while not stop.wait(0.5):
                    peak[0] = max(peak[0], used())
            t = threading.Thread(target=sample); t.start(); got, wall = ab.batch(jobs, conc); stop.set(); t.join()
            res[f"c{conc}"] = {"peak_mib": peak[0], "wall_s": round(wall, 2)}
            for r in got:
                r.update(workload=f"c{conc}", conc=conc); pcm, rate = r.pop("_pcm", None), r.pop("_rate", None)
                if pcm is not None:
                    r["wav"] = f"c{conc}-{r['cls']}{r['idx']}.wav"; sf.write(out / "wav" / r["wav"], pcm, rate)
                rows.append(r)
            bad = [r for r in got if r.get("error") or not r.get("audio_s")]
            med = lambda k, c: sorted(r[k] for r in got if r["cls"] == c and r.get(k))[conc // 2]
            print(f"[{arm}] c{conc} n={len(got)} bad={len(bad)}", res[f"c{conc}"], {c: (round(med("ttfa_s", c), 3), round(med("latency_s", c), 2)) for c in ("medium", "long")},
                  "underrun_max", max((r.get("underrun_max_s") or 0) for r in got), flush=True)
    finally:
        (out / "rows.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        os.killpg(proc.pid, 15)
        try: proc.wait(timeout=60)
        except Exception: os.killpg(proc.pid, 9)  # noqa: BLE001, E701
        log.close(); time.sleep(5)
        res["log_hits"] = [l[-250:] for l in (out / "server.log").read_text(errors="replace").splitlines() if re.search(r"Traceback|FINISHED_ERROR|stale_or_reordered|rows stop", l)][:20]
        summary.append(res); (OUT / "summary.json").write_text(json.dumps(summary, indent=1)); print(f"[{arm}] log hits {len(res['log_hits'])}", flush=True)
