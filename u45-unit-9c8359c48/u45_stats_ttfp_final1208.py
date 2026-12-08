"""2026-12-08 (CPU, vllm/vllm-openai:v0.34.0): #11799 head 9c8359c48 (late-span bound and overlap guard).

1. Red/green: the two new tests (real SessionPerfLedger with the speak-open span before/after the previous turn
   is final; a previous turn whose late span follows its audio work) on the old head a9480053d (/opt/trees/old,
   test file copied from the branch) and on the branch.
2. tests/benchmarks/, tests/clients/, tests/engine/duplex/ and two fullduplex client tests on the branch
   (/opt/vllm-omni) and its base main 43fafa6c5 (/opt/trees/main).
"""

import os
import shutil
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
py = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf"]
T = "tests/benchmarks/test_duplex_session_metrics.py"
K = "speak_open_span_reaching_a_finalized_previous_turn or late_spans_follow_its_audio_work or only_the_response_a_dropped_span or also_worked_for_the_previous_audio"


def run(tag, root, args):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    rc = subprocess.call([*py, f"--junitxml={out}/{tag}.xml", *args], cwd=root, env=env)
    print(f"===== {tag} rc {rc}", flush=True)


shutil.copy(os.path.join("/opt/vllm-omni", T), os.path.join("/opt/trees/old", T))
run("red-old", "/opt/trees/old", ["-vv", "-k", K, T])
run("green-br", "/opt/vllm-omni", ["-vv", "-k", K, T])
FILES = ["tests/benchmarks/", "tests/clients/", "tests/engine/duplex/", "tests/e2e/features/fullduplex/test_client.py",
         "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"]
for name, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    run(f"unit-{name}", root, ["-n", "8", *[f for f in FILES if os.path.exists(os.path.join(root, f))]])
sys.exit(0)
