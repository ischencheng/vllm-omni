"""#10520 (2026-12-15), CPU, vLLM 0.35: tests/model_executor/models/test_recompute_preemption_declarations.py on the branch
d3eac28ef and on main cfda89ba0 (u54's file list had a wrong path for it)."""
import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
T = "tests/model_executor/models/test_recompute_preemption_declarations.py"
for name, root in (("branch", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf",
                          f"--junitxml={out}/preempt-{name}.xml", T], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
