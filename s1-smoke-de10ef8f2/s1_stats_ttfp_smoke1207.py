"""2026-12-07, 1x H100, vLLM 0.34.0: B1 (fix/duplex-stats-ttfp de10ef8f2 on main 62a25c33d) serving smoke.
minicpmo_4_5.yaml + duplex_session.collect_stats (max_sessions 16), soundtrack mix, c1 8 sessions then c8 24.
The bench tree carries the debug-only dump of raw session.stats and reply audio (apply_debug_audio.py), so the
result JSON's stats_ttfp_ms can be checked against the raw stats offline."""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit3.py"), "--phases", "br@1:8+8:24"])
print("===== audit3 rc", rc, flush=True)
sys.exit(0)
