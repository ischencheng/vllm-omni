"""2026-12-26, 1x H100, vllm/vllm-openai:v0.36.0: --what cm = #10518 329d24389, --what ttfp = #11799 fc52c01af, both merged with main 41a7bb9b3 (tree br), default minicpmo_4_5.yaml + collect_stats.
Server code unmodified; the bench client dumps raw stats and audio (apply_debug_audio1226.py) and asks for unit receipts, as the nightly runs do.
--phases br@8:8+1:8+8:16: 8-session warm-up at c8, then c1 (8 sessions) and c8 (16 sessions), soundtrack mix.
--max-sessions 32 --phases br@32:64: more sessions than the default 16, to get appends queued before stage 0.
--no-receipts --phases rbr@8:24: 24 nightly PR_correction ids, question mix, each clip streamed twice, the first reply interrupted at its 2nd
audio delta (apply_debug_interrupt1226.py)."""
import argparse, json, os, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--what"); ap.add_argument("--phases", default="br@8:8+1:8+8:16"); ap.add_argument("--max-sessions", default="16"); ap.add_argument("--no-receipts", action="store_true"); a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit7.py"), "--phases", a.phases],
                     env=dict(os.environ, SPEC_BENCH_EXTRA="" if a.no_receipts else '{"unit_receipts":true}', SPEC_MAX_SESSIONS=a.max_sessions))
levels = json.loads((Path(os.environ["OUT_DIR"]) / "summary.json").read_text())["phases"][0]["levels"]
bad = {k: v for k, v in levels.items() if v["rc"] or v["stats_files"] != v["sessions"]}
print("===== audit7 rc", rc, "stats dump", "MISSING " + json.dumps(bad) if bad else "complete", flush=True)
sys.exit(1 if bad or rc else 0)
