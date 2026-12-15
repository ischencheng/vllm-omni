"""2026-12-12 (CPU, vllm/vllm-openai:v0.35.0): #11799 local head dd0ede0e8 (bot P3: a response listed in two turns).
1) The new test on the previous head 22fb0fb0f's code (red) and on dd0ede0e8 (green). 2) tests/benchmarks/ on dd0ede0e8."""

import os
import shutil
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
pytest = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf"]
NEW = "tests/benchmarks/test_duplex_session_metrics.py"
RED = "/opt/trees/red"
shutil.copytree("/opt/trees/prev", RED)
shutil.copy(os.path.join("/opt/vllm-omni", NEW), os.path.join(RED, NEW))
k = "listed_in_two_turns"
for name, root in (("red-prev", RED), ("green-head", "/opt/vllm-omni")):
    print(f"===== {name}", flush=True)
    rc = subprocess.call([*pytest, "-vv", "-k", k, NEW], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
print("===== head tests/benchmarks", flush=True)
rc = subprocess.call([*pytest, "-n", "8", f"--junitxml={out}/unit-head.xml", NEW, "tests/benchmarks/"], cwd="/opt/vllm-omni",
                     env=dict(os.environ, PYTHONPATH="/opt/vllm-omni"))
print(f"===== head rc {rc}", flush=True)
sys.exit(0)
