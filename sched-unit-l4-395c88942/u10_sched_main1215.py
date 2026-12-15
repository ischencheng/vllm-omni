"""2026-12-15 (1x L4, vllm/vllm-openai:v0.35.0): #11687 after #11863 put the turn Thinker prefix cache on main.

Trees: /opt/trees/main = upstream main cfda89ba0 (git archive), /opt/vllm-omni = branch 395c88942 (git archive).
1) Red/green: main gets the branch's handoff.py and scheduler test file only (no scheduler change) and runs the
   reply-bound tests; then the branch runs them.
2) The whole scheduler test file plus the turn/duplex config tests on the branch and on main.
"""

import os
import shutil
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
pytest = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf"]
NEW = "tests/core/sched/test_minicpmo_terminal_prefix_hit.py"
RED = "/opt/trees/red"
shutil.copytree("/opt/trees/main", RED)
for f in (NEW, "vllm_omni/model_executor/models/minicpmo_4_5/handoff.py"):
    shutil.copy(os.path.join("/opt/vllm-omni", f), os.path.join(RED, f))
k = "prefilled or reply_bound or turn_reply_hit_limit"
for name, root in (("red-main", RED), ("green-fix", "/opt/vllm-omni")):
    print(f"===== {name}", flush=True)
    rc = subprocess.call([*pytest, "-vv", "-k", k, f"--junitxml={out}/unit-{name}.xml", NEW], cwd=root,
                         env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
FILES = [NEW, "tests/core/sched/test_minicpmo_mrv2_terminal_prefix_hit.py", "tests/config/test_config_factory.py",
         "tests/config/test_realtime_venus_config.py", "tests/config/test_minicpmo_4_5_duplex_deploy.py",
         "tests/model_executor/models/minicpmo_4_5/test_thinker_mrv2.py",
         "tests/model_executor/stage_input_processors/test_minicpmo_4_5_turn_chunked.py",
         "tests/model_executor/stage_input_processors/test_minicpmo_4_5_omni.py"]
for name, root in (("fix", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    present = [p for p in FILES if os.path.exists(os.path.join(root, p))]
    print(f"===== {name}: {' '.join(present)}", flush=True)
    rc = subprocess.call([*pytest, "-n", "4", f"--junitxml={out}/unit-{name}.xml", *present], cwd=root,
                         env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
sys.exit(0)
