"""2026-12-08 (CPU, vllm/vllm-openai:v0.34.0): linyueqian's 12-07 finding on #11687.

1) The fixed branch (/opt/vllm-omni, 9ac6adb5a) and main (/opt/trees/main, 921db6647) run the same test
   directories in one container: scheduler, config, stage input processors and the MiniCPM-o family models.
2) Red/green: the pre-fix merge (/opt/trees/prefix, 01eebda7e) gets the fixed handoff.py and test file only
   (no scheduler change) and runs the new tests; then the fixed branch runs them.
"""

import os
import shutil
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
pytest = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q"]
FILES = [
    "tests/core/sched/",
    "tests/config/",
    "tests/model_executor/stage_input_processors/",
    "tests/model_executor/models/minicpmo_4_5/",
    "tests/model_executor/models/realtime_venus/",
    "tests/model_executor/models/sage_interaction/",
]
for name, root in (("fix", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    present = [p for p in FILES if os.path.exists(os.path.join(root, p))]
    env = dict(os.environ, PYTHONPATH=root)
    print(f"===== {name}: {' '.join(present)}", flush=True)
    rc = subprocess.call([*pytest, "-n", "8", f"--junitxml={out}/unit-{name}.xml", *present], cwd=root, env=env)
    print(f"===== {name} rc {rc}", flush=True)

NEW = "tests/core/sched/test_minicpmo_terminal_prefix_hit.py"
for f in (NEW, "vllm_omni/model_executor/models/minicpmo_4_5/handoff.py"):
    shutil.copy(os.path.join("/opt/vllm-omni", f), os.path.join("/opt/trees/prefix", f))
k = "prefilled or reply_bound or turn_reply_hit_limit"
for name, root in (("red-prefix", "/opt/trees/prefix"), ("green-fix", "/opt/vllm-omni")):
    print(f"===== {name}", flush=True)
    rc = subprocess.call([*pytest, "-vv", "-k", k, f"--junitxml={out}/unit-{name}.xml", NEW], cwd=root,
                         env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
sys.exit(0)
