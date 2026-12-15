"""#10520 (2026-12-15) unit files, CPU, vLLM 0.35: red/green for the parked terminal, then branch a4c4f4069 vs main cfda89ba0.

/opt/vllm-omni = branch, /opt/trees/main = upstream main. `red` is the branch with omni_scheduler_mixin.py from main.
"""

import os
import shutil
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
pytest = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf"]
BR, MAIN, RED = "/opt/vllm-omni", "/opt/trees/main", "/opt/trees/red"
shutil.copytree(BR, RED)
MIX = "vllm_omni/core/sched/omni_scheduler_mixin.py"
shutil.copy(f"{MAIN}/{MIX}", f"{RED}/{MIX}")
T = "tests/core/sched/test_omni_ar_scheduler_streaming.py"
for name, root in (("red", RED), ("green", BR)):
    print(f"===== {name}", flush=True)
    rc = subprocess.call([*pytest, "-vv", "-k", "parked_closing_block", f"--junitxml={out}/unit-{name}.xml", T], cwd=root,
                         env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
FILES = ["tests/model_executor/stage_input_processors/test_minicpmo_4_5_turn_chunked.py",
         "tests/model_executor/stage_input_processors/test_minicpmo_4_5_omni.py",
         "tests/engine/test_orchestrator_stage_input_bridge.py", "tests/engine/test_orchestrator.py",
         "tests/entrypoints/openai_api/test_serving_chat_minicpmo45_stream_output_kinds.py",
         "tests/model_executor/models/minicpmo_4_5/", "tests/model_executor/test_recompute_preemption_declarations.py",
         "tests/core/sched/", "tests/worker_v2/test_omni_data_plane.py", "tests/config/"]
for name, root in (("branch", BR), ("main", MAIN)):
    present = [p for p in FILES if os.path.exists(os.path.join(root, p))]
    print(f"===== unit {name}: {' '.join(present)}", flush=True)
    rc = subprocess.call([*pytest, "-n", "8", f"--junitxml={out}/unit-{name}.xml", *present], cwd=root,
                         env=dict(os.environ, PYTHONPATH=root))
    print(f"===== unit {name} rc {rc}", flush=True)
