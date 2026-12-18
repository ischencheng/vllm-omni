"""2026-12-18 (CPU, vllm/vllm-openai:v0.35.0): test_a_commit_waiting_on_a_stalled_resubmission_of_a_settled_turn_is_bounded, which failed 3 of 5 alone on the branch and 1 of 5 on main in u77 (same assertion); the two tests that failed branch-only once each
in the u73/u76 full-suite runs (no session stats in that file), twenty times each alone, alternating, on #11799 head 2ff7893d5 and on main
2a9492a57."""
import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
F = "tests/engine/duplex/test_session_runner_model_time.py::"
TESTS = [
         F + "test_a_commit_waiting_on_a_stalled_resubmission_of_a_settled_turn_is_bounded"]
for i in range(20):
    for tag, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
        rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line",
                              f"--junitxml={out}/flake-{tag}-{i}.xml", *TESTS], cwd=root, env=dict(os.environ, PYTHONPATH=root))
        print(f"===== flake-{tag}-{i} rc {rc}", flush=True)
