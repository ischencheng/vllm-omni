"""2026-12-06 (a8, repeat of a7 in reverse order), 2x A100-80GB, vLLM 0.34.0: Omni-DuplexEval accuracy as the current nightly runs it, on #10432 head
e9f9b0178 and main 499375393 in one container (branch first, the reverse of a7).

Nightly case: minicpmo_4_5.yaml with max_sessions 8 + collect_stats, the 120 PR_correction ids from
tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json, question mix, 2 warm-ups, c8, judge
Qwen/Qwen2.5-VL-7B-Instruct on the second GPU. Raw session.stats and reply audio kept per session.
"""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit2.py"), "--phases", "qbr@8:120,qmain@8:120"])
print("===== audit2 rc", rc, flush=True)
sys.exit(0)
