"""2026-12-07 (CPU, vllm/vllm-openai:v0.34.0): B1 at bcffba56a (epoch-wide speak-open rule).

1. Red/green: the new test `test_stats_ttfp_finds_a_speak_open_chunk_that_the_ledger_put_in_the_previous_turn`
   (through the public apply_session_stats_to_request_metrics) on the old head de10ef8f2 (/opt/trees/old, test file
   copied from the branch) and on the branch.
2. tests/benchmarks/, tests/clients/ and two fullduplex client tests on the branch (/opt/vllm-omni) and main (/opt/trees/main).
"""

import os
import shutil
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
py = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf"]
T = "tests/benchmarks/test_duplex_session_metrics.py"
NEW = T + "::test_stats_ttfp_finds_a_speak_open_chunk_that_the_ledger_put_in_the_previous_turn"


def run(tag, root, args):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    rc = subprocess.call([*py, f"--junitxml={out}/{tag}.xml", *args], cwd=root, env=env)
    print(f"===== {tag} rc {rc}", flush=True)


shutil.copy(os.path.join("/opt/vllm-omni", T), os.path.join("/opt/trees/old", T))
run("redgreen-old", "/opt/trees/old", [NEW])
run("redgreen-br", "/opt/vllm-omni", [NEW])
FILES = ["tests/benchmarks/", "tests/clients/", "tests/e2e/features/fullduplex/test_client.py",
         "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"]
for name, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    run(f"unit-{name}", root, ["-n", "8", *[f for f in FILES if os.path.exists(os.path.join(root, f))]])
sys.exit(0)
