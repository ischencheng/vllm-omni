"""2026-12-04, 1x H100, vLLM 0.34.0: #10432 head 93e31e39b vs main 5dd51173a in one container.

1. audit.py phases br and main (minicpmo_4_5.yaml + collect_stats, nightly C8 ids, soundtrack mix): a c8 warm pass,
   then c1 (8 sessions), c4 (16), c8 (16). Both trees carry apply_debug_audio.py, so every session writes its raw
   session.stats and its reply audio (PCM16 WAV) next to the bench results.
2. GPU unit tests on both trees: tests/model_executor/models/minicpmo_4_5, tests/worker/test_talker_cuda_graph.py,
   tests/worker_v2.
"""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
print("===== audit", flush=True)
rc = subprocess.call([sys.executable, os.path.join(here, "audit.py"), "--phases", "br@8:8+1:8+4:16+8:16,main@8:8+1:8+4:16+8:16"])
print("===== audit rc", rc, flush=True)
for tree in ("br", "main"):
    args = ["tests/model_executor/models/minicpmo_4_5", "tests/worker/test_talker_cuda_graph.py", "tests/worker_v2", "-q"]
    print("===== unit", tree, flush=True)
    rc = subprocess.call([sys.executable, os.path.join(here, "pytest_run.py"), *args], env=dict(os.environ, TREE=tree))
    print("===== unit rc", tree, rc, flush=True)
sys.exit(0)
