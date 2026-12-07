"""2026-12-07 (CPU, vllm/vllm-openai:v0.34.0): the two fake-clock duplex tests that failed only on #10520's merge head
3cf7cc1f4 in u35, each run alone 10 times on the branch (/opt/vllm-omni) and on main 62a25c33d (/opt/trees/main)."""

import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
F = "tests/engine/duplex/test_session_runner_model_time.py::"
TESTS = ["test_late_audio_of_a_timed_out_speaking_unit_is_not_credited_to_the_next_unit",
         "test_a_commit_waiting_on_a_stalled_resubmission_of_a_settled_turn_is_bounded"]
for name, root in (("chunk", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    for t in TESTS:
        for i in range(10):
            rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q",
                                  f"--junitxml={out}/{name}-{t[:20]}-{i}.xml", F + t], cwd=root, env=env,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"===== {name} {t} run {i} rc {rc}", flush=True)
sys.exit(0)
