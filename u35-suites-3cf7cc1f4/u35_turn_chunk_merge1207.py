"""2026-12-07 (CPU, vllm/vllm-openai:v0.34.0): #10520 after the 12-07 main merge (3cf7cc1f4; main 62a25c33d
brought #11326, which renamed the MiniCPM-o mrv2 test files), the same S6 and MiniCPM-o suites as u27, on the
branch and on main.
"""

import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
pytest = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-n", "8"]
FILES = [
    "tests/engine/test_orchestrator_dit_load_lifecycle.py",
    "tests/distributed/weight_sharing/test_shared_postload.py",
    "tests/model_executor/models/minicpmo_4_5/",
    "tests/model_executor/models/realtime_venus/",
    "tests/engine/",
    "tests/entrypoints/openai_api/test_serving_chat_minicpmo45_stream_output_kinds.py",
    "tests/model_executor/models/test_recompute_preemption_declarations.py",
    "tests/model_executor/stage_input_processors/",
    "tests/core/sched/test_minicpmo_terminal_cancel.py",
    "tests/core/sched/test_minicpmo_terminal_preempt.py",
    "tests/core/sched/test_minicpmo_terminal_prefix_hit.py",
    "tests/core/sched/test_minicpmo_terminal_row.py",
    "tests/core/sched/test_minicpmo_terminal_schedule.py",
    "tests/core/sched/test_omni_ar_scheduler_streaming.py",
    "tests/config/",
]
for name, root in (("m10520", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    present = [p for p in FILES if os.path.exists(os.path.join(root, p))]
    print(f"===== {name}: {' '.join(present)}", flush=True)
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    rc = subprocess.call([*pytest, f"--junitxml={out}/unit-{name}.xml", *present], cwd=root, env=env)
    print(f"===== {name} rc {rc}", flush=True)
sys.exit(0)
