"""2026-12-23, 1x H100, vLLM 0.35.0: #11799 025f6ee1e (main ad07c495a merged in).
Server code unmodified; the bench client dumps raw stats and audio (apply_debug_audio1215.py) and can interrupt (apply_debug_interrupt1217.py).
--phases br@8:24+16:48  soundtrack mix, no interruption, c8 then c16
--phases rbr@8:24       24 nightly PR_correction ids, question mix, each clip streamed twice, the first reply interrupted at its 2nd audio delta"""
import argparse, json, os, subprocess, sys
from pathlib import Path

here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--phases", required=True)
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit5.py"), "--phases", ap.parse_args().phases])
levels = json.loads((Path(os.environ["OUT_DIR"]) / "summary.json").read_text())["phases"][0]["levels"]
bad = {k: v for k, v in levels.items() if v["stats_files"] != v["sessions"]}
print("===== audit5 rc", rc, "stats dump", "MISSING " + json.dumps(bad) if bad else "complete", flush=True)
sys.exit(1 if bad or rc else 0)
