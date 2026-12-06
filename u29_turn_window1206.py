"""2026-12-06 (CPU, vllm/vllm-openai:v0.34.0): #10432 turn-boundary penalty window fix.

/opt/vllm-omni = branch 5e9482f42 (fix 5bf6594cb + merge of main 499375393). /opt/trees/old = 93e31e39b with the new
test files copied in (red check). /opt/trees/main = main 499375393.
1. red/green: the three new or changed turn-window tests on old (expect fail) and branch (expect pass).
2. the MiniCPM-o model suites plus tests/engine on branch and on main, same container.
"""

import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
base = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q"]
TARGETS = [
    "tests/model_executor/models/minicpmo_4_5/test_talker_cuda_state.py::test_model_binding_starts_a_later_duplex_turn_with_an_empty_penalty_window",
    "tests/model_executor/models/minicpmo_4_5/test_talker_cuda_state.py::test_fused_ledger_trim_keeps_the_current_turn_window",
    "tests/model_executor/models/minicpmo_4_5/test_talker_host_codec_sampling.py::test_native_codec_sampler_resumes_after_condition_eos",
]
for name, root in (("old", "/opt/trees/old"), ("br", "/opt/vllm-omni")):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    print(f"===== redgreen {name}", flush=True)
    rc = subprocess.call([*base, "-rA", f"--junitxml={out}/redgreen-{name}.xml", *TARGETS], cwd=root, env=env)
    print(f"===== redgreen {name} rc {rc}", flush=True)

FILES = [
    "tests/model_executor/models/minicpmo_4_5/",
    "tests/model_executor/models/realtime_venus/",
    "tests/engine/",
    "tests/model_executor/stage_input_processors/",
    "tests/core/sched/test_minicpmo_mrv2_terminal_cancel.py",
    "tests/core/sched/test_minicpmo_mrv2_terminal_preempt.py",
    "tests/core/sched/test_minicpmo_mrv2_terminal_prefix_hit.py",
    "tests/core/sched/test_minicpmo_mrv2_terminal_row.py",
    "tests/core/sched/test_minicpmo_mrv2_terminal_schedule.py",
    "tests/benchmarks/test_duplex_mpe.py",
]
for name, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    present = [p for p in FILES if os.path.exists(os.path.join(root, p))]
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    print(f"===== suite {name}: {' '.join(present)}", flush=True)
    rc = subprocess.call([*base, "-n", "8", f"--junitxml={out}/unit-{name}.xml", *present], cwd=root, env=env)
    print(f"===== suite {name} rc {rc}", flush=True)
sys.exit(0)
