"""2026-12-07, 2x A100-80GB, vLLM 0.34.0: Omni-DuplexEval accuracy as the current nightly runs it, on #10432
after the main merge (644672fd1, code = 6513a7897) and main 62a25c33d in one container.

A short throwaway branch server (qwarm, 16 sessions) starts first to absorb the first-start Stage-0 stall seen
on 12-06, then main, then the branch. Nightly case as a7/a8: minicpmo_4_5.yaml with max_sessions 8 +
collect_stats, the 120 PR_correction ids, question mix, 2 warm-ups, c8, judge Qwen/Qwen2.5-VL-7B-Instruct on GPU 1.
"""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit3.py"), "--phases", "qwarm@8:16,qmain@8:120,qbr@8:120"])
print("===== audit3 rc", rc, flush=True)
sys.exit(0)
