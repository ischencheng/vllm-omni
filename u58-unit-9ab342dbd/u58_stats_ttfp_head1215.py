"""2026-12-15 (CPU, vllm/vllm-openai:v0.35.0): B1 merged with main cfda89ba0 (9ab342dbd).

tests/benchmarks/, tests/clients/ and two fullduplex client tests on the branch (/opt/vllm-omni) and main (/opt/trees/main).
"""

import os
import shutil
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
py = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf"]


def run(tag, root, args):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    rc = subprocess.call([*py, f"--junitxml={out}/{tag}.xml", *args], cwd=root, env=env)
    print(f"===== {tag} rc {rc}", flush=True)


FILES = ["tests/benchmarks/", "tests/clients/", "tests/e2e/features/fullduplex/test_client.py",
         "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"]
for name, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    run(f"unit-{name}", root, ["-n", "8", *[f for f in FILES if os.path.exists(os.path.join(root, f))]])
sys.exit(0)
