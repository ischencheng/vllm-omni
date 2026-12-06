"""2026-12-06, 1x H100, vLLM 0.34.0: #10432 head e9f9b0178 (turn-window fix) vs main 499375393 in one container.

1. audit.py phases main then br (main first this time; g12 ran the branch first). Each server gets a c8 pass of 16
   sessions and a c1 pass of 2 as warm-up, then c1 (8 sessions), c4 (16), c8 (16). Both trees carry
   apply_debug_audio.py: raw session.stats and reply audio per session.
2. rollbr: the branch with the Talker max_model_len cut to 384, 8 sessions at c1 and 8 at c4.
3. GPU unit tests on both trees.
"""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
print("===== audit", flush=True)
rc = subprocess.call([sys.executable, os.path.join(here, "audit.py"), "--phases",
                      "main@8:16+1:2+1:8+4:16+8:16,br@8:16+1:2+1:8+4:16+8:16"])
print("===== audit rc", rc, flush=True)
rc = subprocess.call([sys.executable, os.path.join(here, "audit.py"), "--phases", "rollbr@1:8+4:8", "--roll-len", "384"])
print("===== rollover rc", rc, flush=True)
for tree in ("br", "main"):
    args = ["tests/model_executor/models/minicpmo_4_5", "tests/worker/test_talker_cuda_graph.py", "tests/worker_v2", "-q"]
    print("===== unit", tree, flush=True)
    rc = subprocess.call([sys.executable, os.path.join(here, "pytest_run.py"), *args], env=dict(os.environ, TREE=tree))
    print("===== unit rc", tree, rc, flush=True)
sys.exit(0)
