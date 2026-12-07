"""2026-12-07 (CPU, vllm/vllm-openai:v0.34.0): #10432 after the 12-07 main merge (644672fd1), the MiniCPM-o model tests plus
tests/engine and the stage input processors on the branch (/opt/vllm-omni) and on main (/opt/trees/main)."""

import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
base = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-n", "8"]
FILES = ["tests/model_executor/models/minicpmo_4_5/", "tests/model_executor/models/realtime_venus/", "tests/engine/",
         "tests/model_executor/stage_input_processors/", "tests/benchmarks/test_duplex_mpe.py"]
for name, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    rc = subprocess.call([*base, f"--junitxml={out}/unit-{name}.xml", *[f for f in FILES if os.path.exists(os.path.join(root, f))]], cwd=root, env=env)
    print(f"===== suite {name} rc {rc}", flush=True)
sys.exit(0)
