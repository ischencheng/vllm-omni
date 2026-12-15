"""2026-12-15 (CPU, vllm/vllm-openai:v0.35.0): #11799 head c4896ec19 (the server records the speak-open append with each audio piece).
tests/benchmarks/, tests/clients/, tests/engine/duplex/, tests/engine/test_duplex_orchestrator.py and two fullduplex client
tests on the branch (/opt/vllm-omni) and on main cfda89ba0 (/opt/trees/main)."""
import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
FILES = ["tests/benchmarks/", "tests/clients/", "tests/engine/duplex/", "tests/engine/test_duplex_orchestrator.py",
         "tests/e2e/features/fullduplex/test_client.py", "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"]
for name, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    env = dict(os.environ, PYTHONPATH=root)
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "-n", "8",
                          f"--junitxml={out}/unit-{name}.xml", *[f for f in FILES if os.path.exists(os.path.join(root, f))]],
                         cwd=root, env=env)
    print(f"===== unit-{name} rc {rc}", flush=True)
