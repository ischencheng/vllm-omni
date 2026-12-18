"""2026-12-18 (CPU, vllm/vllm-openai:v0.35.0): the two test_session_runner_model_time tests that failed branch-only once each
in the u73/u76 full-suite runs (no session stats in that file), five times each alone on #11799 head 2ff7893d5 and on main
2a9492a57."""
import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
F = "tests/engine/duplex/test_session_runner_model_time.py::"
TESTS = [F + "test_late_audio_of_a_timed_out_speaking_unit_is_not_credited_to_the_next_unit",
         F + "test_a_commit_waiting_on_a_stalled_resubmission_of_a_settled_turn_is_bounded"]
for i in range(5):
    for tag, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
        rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line",
                              f"--junitxml={out}/flake-{tag}-{i}.xml", *TESTS], cwd=root, env=dict(os.environ, PYTHONPATH=root))
        print(f"===== flake-{tag}-{i} rc {rc}", flush=True)
