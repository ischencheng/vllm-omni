"""2026-12-08 (1x L4, vllm/vllm-openai:v0.34.0): the real-scheduler MiniCPM-o tests need a device for VllmConfig().

1) Red/green: the pre-fix merge (/opt/trees/prefix, 01eebda7e) gets the fixed handoff.py and scheduler test file only
   (no scheduler change) and runs the new tests; then the fixed branch (/opt/vllm-omni) runs them.
2) The whole scheduler test file plus tests/config/test_config_factory.py and test_realtime_venus_config.py on the
   branch and on main (/opt/trees/main, 921db6647).
"""

import os
import shutil
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
pytest = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf"]
NEW = "tests/core/sched/test_minicpmo_terminal_prefix_hit.py"
for f in (NEW, "vllm_omni/model_executor/models/minicpmo_4_5/handoff.py"):
    shutil.copy(os.path.join("/opt/vllm-omni", f), os.path.join("/opt/trees/prefix", f))
k = "prefilled or reply_bound or turn_reply_hit_limit"
for name, root in (("red-prefix", "/opt/trees/prefix"), ("green-fix", "/opt/vllm-omni")):
    print(f"===== {name}", flush=True)
    rc = subprocess.call([*pytest, "-vv", "-k", k, f"--junitxml={out}/unit-{name}.xml", NEW], cwd=root,
                         env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
FILES = [NEW, "tests/core/sched/test_minicpmo_mrv2_terminal_prefix_hit.py", "tests/config/test_config_factory.py",
         "tests/config/test_realtime_venus_config.py", "tests/model_executor/models/minicpmo_4_5/test_thinker_mrv2.py"]
for name, root in (("fix", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    present = [p for p in FILES if os.path.exists(os.path.join(root, p))]
    print(f"===== {name}: {' '.join(present)}", flush=True)
    rc = subprocess.call([*pytest, "-n", "4", f"--junitxml={out}/unit-{name}.xml", *present], cwd=root,
                         env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
sys.exit(0)
