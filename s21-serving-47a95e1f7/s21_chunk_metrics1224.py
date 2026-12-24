"""2026-12-24, 1x H100, vLLM 0.35.0: #10518 47a95e1f7 (main 5e59ee8df merged in), default minicpmo_4_5.yaml + collect_stats.
Server code unmodified; the bench client dumps raw stats and audio (apply_debug_audio1215.py) and asks for unit receipts, as the nightly runs do.
br@8:8+1:8+8:16: 8-session warm-up at c8, then c1 (8 sessions) and c8 (16 sessions), soundtrack mix."""
import json, os, subprocess, sys
from pathlib import Path

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit6.py"), "--phases", "br@8:8+1:8+8:16"],
                     env=dict(os.environ, SPEC_BENCH_EXTRA='{"unit_receipts":true}'))
levels = json.loads((Path(os.environ["OUT_DIR"]) / "summary.json").read_text())["phases"][0]["levels"]
bad = {k: v for k, v in levels.items() if v["rc"] or v["stats_files"] != v["sessions"]}
print("===== audit6 rc", rc, "stats dump", "MISSING " + json.dumps(bad) if bad else "complete", flush=True)
sys.exit(1 if bad or rc else 0)
