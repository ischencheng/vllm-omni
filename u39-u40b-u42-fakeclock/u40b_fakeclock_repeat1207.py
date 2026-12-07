"""2026-12-07 (CPU, vllm/vllm-openai:v0.34.0): three fake-clock duplex tests from
tests/engine/duplex/test_session_runner_model_time.py, 30 repeats each in one pytest process (pytest-repeat), on
#10520's merge head 3cf7cc1f4 (/opt/vllm-omni) and main 62a25c33d (/opt/trees/main). Two of them failed only on the
branch in u35/u39 and on 6c7dd7a40 (12-04); the third failed once on #10432's merge (u34)."""

import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
subprocess.call([sys.executable, "-m", "pip", "install", "-q", "pytest-repeat==0.9.4"])
F = "tests/engine/duplex/test_session_runner_model_time.py::"
TESTS = ["test_late_audio_of_a_timed_out_speaking_unit_is_not_credited_to_the_next_unit",
         "test_a_commit_waiting_on_a_stalled_resubmission_of_a_settled_turn_is_bounded",
         "test_a_cancel_after_a_deferred_turn_timed_out_does_not_submit_it"]
for name, root in (("chunk", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q",
                          "--count", "30", f"--junitxml={out}/{name}.xml",
                          *[F + t for t in TESTS]], cwd=root, env=env)
    print(f"===== {name} rc {rc}", flush=True)
sys.exit(0)
