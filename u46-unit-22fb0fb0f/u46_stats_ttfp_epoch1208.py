"""2026-12-08 (CPU, vllm/vllm-openai:v0.34.0): #11799 head 22fb0fb0f (adds the two-epoch case).

1. tests/benchmarks/test_duplex_session_metrics.py on the branch (/opt/vllm-omni) and on main 43fafa6c5 (/opt/trees/main).
2. Mutation: a copy of the branch with the epoch filter in session_stats_speak_open_ttfp_ms removed runs the
   two-epoch case; it should fail there and pass on the branch.
"""

import os
import shutil
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
py = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf"]
T = "tests/benchmarks/test_duplex_session_metrics.py"


def run(tag, root, args):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    rc = subprocess.call([*py, f"--junitxml={out}/{tag}.xml", *args], cwd=root, env=env)
    print(f"===== {tag} rc {rc}", flush=True)


for name, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main")):
    run(f"unit-{name}", root, [T])
mut = "/tmp/mutant"
shutil.copytree("/opt/vllm-omni", mut, ignore=shutil.ignore_patterns(".git"))
p = os.path.join(mut, "vllm_omni/benchmarks/duplex_session_metrics.py")
s = open(p).read()
old = 'epoch_turns = [t for t in turns if isinstance(t, Mapping) and t.get("epoch") == turn.get("epoch")]'
assert s.count(old) == 1
open(p, "w").write(s.replace(old, "epoch_turns = [t for t in turns if isinstance(t, Mapping)]"))
run("mutant-no-epoch-filter", mut, ["-vv", "-k", "looks_only_at_the_response_epoch", T])
run("branch-epoch-case", "/opt/vllm-omni", ["-vv", "-k", "looks_only_at_the_response_epoch", T])
sys.exit(0)
