"""2026-12-07 (CPU, vllm/vllm-openai:v0.34.0): reruns of the branch-only failures from u34 and u35.

- #10520 merge (3cf7cc1f4, /opt/vllm-omni): u35 failed 22 MiniCPM-o terminal / streaming scheduler tests with
  "Failed to infer device type" that passed on main in the same container. Run tests/core/sched/ alone, with and
  without xdist, on the branch and on main.
- #10432 merge (644672fd1, /opt/trees/kstep): u34 failed one fake-clock test in
  tests/engine/duplex/test_session_runner_model_time.py on the branch only. Run it alone 10 times on both.
"""

import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
py = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf"]
SCHED = ["tests/core/sched/test_minicpmo_terminal_cancel.py", "tests/core/sched/test_minicpmo_terminal_preempt.py",
         "tests/core/sched/test_minicpmo_terminal_prefix_hit.py", "tests/core/sched/test_minicpmo_terminal_row.py",
         "tests/core/sched/test_minicpmo_terminal_schedule.py", "tests/core/sched/test_omni_ar_scheduler_streaming.py"]
FLAKY = ("tests/engine/duplex/test_session_runner_model_time.py::"
         "test_a_cancel_after_a_deferred_turn_timed_out_does_not_submit_it")


def run(tag, root, args):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    rc = subprocess.call([*py, f"--junitxml={out}/{tag}.xml", *args], cwd=root, env=env)
    print(f"===== {tag} rc {rc}", flush=True)


for name, root in (("chunk", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    run(f"sched-serial-{name}", root, SCHED)
    run(f"sched-x8-{name}", root, ["-n", "8", "tests/core/sched/"])
for name, root in (("kstep", "/opt/trees/kstep"), ("main", "/opt/trees/main")):
    for i in range(10):
        run(f"flaky-{name}-{i}", root, [FLAKY])
sys.exit(0)
