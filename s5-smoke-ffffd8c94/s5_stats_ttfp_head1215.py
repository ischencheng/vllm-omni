"""2026-12-15, 1x H100, vLLM 0.35.0: #11799 head ffffd8c94 (main cfda89ba0 merged in), the s4 smoke rerun.
minicpmo_4_5.yaml + duplex_session.collect_stats (max_sessions 16), soundtrack mix, c1 8 sessions then c8 24.
The bench tree carries the debug-only dump of raw session.stats and reply audio (apply_debug_audio1215.py), so the
result JSON's stats_ttfp_ms can be checked against the raw stats offline."""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit3.py"), "--phases", "br@1:8+8:24"])
print("===== audit3 rc", rc, flush=True)
sys.exit(0)
