"""#10520 (2026-12-26), 1x H100, vllm/vllm-openai:v0.36.0: s7_queue1226.py with trees, more loads and Talker sizes.

python s8_queue1226.py --arms <tree>/<arm>,... [--loads 12,16,24,32] [--reps 3]
-> $OUT_DIR/<tree>-<arm>/{server.log,rows.json}, $OUT_DIR/queue.json

tree  main (/opt/vllm-omni, fixed 10-token blocks) or a /opt/trees name (g: blocks of 10, 20, then 40 tokens)
arm   turn: minicpmo_4_5_turn.yaml as shipped; chunked: minicpmo_4_5_turn_chunked.yaml as in the tree; cap<N>: the chunked profile
      with N Talker slots and N * 256 MiB of Talker KV
Load N: N long replies (~140 tokens) at once and 4 short ones 0.3 s later; 0: the short ones alone."""
import argparse, json, os, re, statistics, subprocess, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_bench import MODEL, OUT, PORT, wait_ready  # noqa: E402
import s6l_head_ab as ab  # noqa: E402
from ttfa_len import PROMPTS  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--arms", required=True); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--loads", default="12,16,24,32")
a = ap.parse_args()
LOADS = [(0, "none")] + [(int(n), "delay") for n in a.loads.split(",")]


def one(rows, tag, cls, prompt, started):
    row = ab.request(prompt); row.pop("_pcm", None); row.pop("_rate", None); row.pop("stage_metrics", None)
    rows.append(dict(row, cls=cls, tag=tag, end=time.perf_counter() - started))


def load(n, how, rep):
    tag, rows, started = f"{n}-{how}-{rep}", [], time.perf_counter()
    longs = [threading.Thread(target=one, args=(rows, tag, "long", f"Request {tag}-{i}. " + PROMPTS["long"][i % 4], started)) for i in range(n)]
    for t in longs:
        t.start()
    if how == "delay":
        time.sleep(0.3)
    elif how == "first":
        while FIRST[0] < n and time.perf_counter() - started < 60:
            time.sleep(0.005)
    in_flight = sum(t.is_alive() for t in longs)
    shorts = [threading.Thread(target=one, args=(rows, tag, "short", f"Request {tag}-s{i}. " + PROMPTS["short"][i], started)) for i in range(4)]
    for t in shorts:
        t.start()
    for t in longs + shorts:
        t.join()
    for r in rows:
        r["in_flight"] = in_flight
    return rows


FIRST = [0]
_stream_pcm = ab.stream_pcm
_seen, _lock = set(), threading.Lock()


def counting(raw, rate=None):
    if rate is None:  # first audio delta of a reply
        with _lock:
            FIRST[0] += 1
    return _stream_pcm(raw, rate)


ab.stream_pcm = counting
results = []
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"])
for spec in a.arms.split(","):
    tree, arm = spec.split("/")
    root = Path("/opt/vllm-omni" if tree == "main" else f"/opt/trees/{tree}")
    deploy = root / "vllm_omni" / "deploy"
    out = OUT / f"{tree}-{arm}"; out.mkdir(parents=True)
    cfg = deploy / {"turn": "minicpmo_4_5_turn.yaml", "chunked": "minicpmo_4_5_turn_chunked.yaml"}.get(arm, f"queue_{arm}.yaml")
    if arm.startswith("cap"):
        n = int(arm[3:])
        cfg.write_text("base_config: minicpmo_4_5_turn_chunked.yaml\nplatforms:\n  cuda:\n    stages:\n      - stage_id: 1\n"
                       f"        max_num_seqs: {n}\n        kv_cache_memory_bytes: {n * 256 * 2**20}\n")
    template = deploy.parent / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja"
    log = open(out / "server.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1", "--port", str(PORT),
                             "--deploy-config", str(cfg), "--trust-remote-code", "--chat-template", str(template),
                             "--chat-template-content-format", "openai"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work", env=dict(os.environ, PYTHONPATH=str(root)))
    arm = f"{tree}-{arm}"; rows, res = [], {"arm": arm, "loads": {}}
    try:
        ok, startup = wait_ready(proc, 1800); res["ready"] = ok
        print(f"[{arm}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            print("\n".join((out / "server.log").read_text(errors="replace").splitlines()[-60:]), flush=True); continue
        subprocess.call(["nvidia-smi", "--query-gpu=memory.used", "--format=csv"])
        for k, p in enumerate(PROMPTS["medium"][:2] + PROMPTS["long"][:1]):
            ab.request(f"Warm up {k}. " + p)
        load(8, "delay", "warm")
        for rep in range(a.reps):
            for n, how in LOADS if rep % 2 == 0 else LOADS[::-1]:
                FIRST[0] = 0
                got = load(n, how, rep); rows += got
        for n, how in LOADS:
            sel = [r for r in rows if r["tag"].startswith(f"{n}-{how}-")]
            s = sorted(r.get("ttfa_s", -1) for r in sel if r["cls"] == "short"); g = sorted(r.get("ttfa_s", -1) for r in sel if r["cls"] == "long")
            e = [r["latency_s"] for r in sel if r["cls"] == "long"]; w = [max(r["end"] for r in sel if r["tag"] == t) for t in {r["tag"] for r in sel}]
            res["loads"][f"{n}-{how}"] = line = {
                "short_n": len(s), "short_p50": round(statistics.median(s), 3), "short_max": round(s[-1], 3), "short_min": round(s[0], 3),
                "long_p50": round(statistics.median(g), 3) if g else None, "long_max": round(g[-1], 3) if g else None,
                "long_e2e_p50": round(statistics.median(e), 2) if e else None, "batch_wall_p50": round(statistics.median(w), 2), "underrun_max": max(r.get("underrun_max_s") or 0 for r in sel), "in_flight": sorted({r["in_flight"] for r in sel}),
                "bad": [(r["cls"], r.get("status"), (r.get("error") or "")[:160]) for r in sel if r.get("error") or not r.get("audio_s")]}
            print(f"[{arm}] {n}-{how} {json.dumps(line)}", flush=True)
    finally:
        (out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False))
        text = (out / "server.log").read_text(errors="replace")
        res["log"] = {k: len(re.findall(k, text)) for k in ("FINISHED_ERROR", "preempt", "Traceback", "outgrew the Talker context", "stale_or_reordered")}
        results.append(res); (OUT / "queue.json").write_text(json.dumps(results, indent=1)); print(f"[{arm}] log {res['log']}", flush=True)
        try:
            os.killpg(proc.pid, 15); proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            os.killpg(proc.pid, 9)
        log.close(); time.sleep(5)
sys.exit(0 if results and all(r.get("loads") and not any(v["bad"] for v in r["loads"].values()) for r in results) else 1)
