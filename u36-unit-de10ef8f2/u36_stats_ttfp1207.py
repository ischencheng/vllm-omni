"""2026-12-07 (CPU, vllm/vllm-openai:v0.34.0): B1 (fix/duplex-stats-ttfp) on main 62a25c33d, the benchmark and
duplex client suites on the branch (/opt/vllm-omni) and on main (/opt/trees/main)."""

import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
base = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-n", "8", "-rf"]
FILES = ["tests/benchmarks/", "tests/clients/", "tests/e2e/features/fullduplex/test_client.py",
         "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"]
for name, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    rc = subprocess.call([*base, f"--junitxml={out}/unit-{name}.xml", *[f for f in FILES if os.path.exists(os.path.join(root, f))]], cwd=root, env=env)
    print(f"===== suite {name} rc {rc}", flush=True)
sys.exit(0)
