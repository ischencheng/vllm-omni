"""2027-01-01 (1x L4, vllm/vllm-openai:v0.36.0): #11687 with the reply hit bound in the Thinker's stage policy, against main ee5a96127.
probe = what admission does to a prefilled request with caching off, on the previous hook and on the head; nogate = the head without the caching check;
then the scheduler, window-policy, turn-row, Live, Sage-Interaction and Realtime-Venus tests on the head and on main, side by side."""
import glob, os, subprocess, sys
out, H, T = os.environ.get("OUT_DIR", "."), "/opt/vllm-omni", "/opt/trees"
F = "tests/core/sched/test_minicpmo_terminal_prefix_hit.py"
PROBE = '''
import time, sys
sys.path.insert(0, ".")
from tests.core.sched import test_minicpmo_terminal_prefix_hit as t
from vllm_omni.model_executor.models.minicpmo_4_5 import handoff
for caching in (False, True):
    s = t._scheduler(caching, async_chunk=True); r = t._request("A", t.PREFILLED, 4); s.add_request(r)
    print("PROBE caching", caching, "limit", r.prefix_cache_hit_limit, flush=True)
for n in (1000, 8000, 32000):
    ids = list(range(1, n + 1)); best = min((lambda a: (handoff.turn_reply_hit_limit(ids), time.perf_counter() - a)[1])(time.perf_counter()) for _ in range(50))
    print("PROBE scan without marker", n, "tokens", round(best * 1e6), "us", flush=True)
'''
def env(root): return dict(os.environ, PYTHONPATH=root)
def sha(root): return open(f"{root}/COMMIT").read().strip()
def pt(name, root, args):
    return subprocess.Popen([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", f"--junitxml={out}/unit-{name}.xml", *args],
                            cwd=root, env=env(root), stdout=open(f"{out}/{name}.log", "w"), stderr=subprocess.STDOUT)
def probe(name, root):
    return subprocess.Popen([sys.executable, "-c", PROBE], cwd=root, env=env(root), stdout=open(f"{out}/probe-{name}.log", "w"), stderr=subprocess.STDOUT)
GLOBS = ("tests/core/sched/test_*.py", "tests/**/test_minicpmo_turn_rows.py", "tests/model_executor/stage_input_processors/test_minicpmo_*.py", "tests/model_executor/models/minicpmo_4_5/live",
         "tests/model_executor/models/minicpmo_4_5/duplex", "tests/model_executor/models/minicpmo_4_5/test_*.py", "tests/model_executor/models/minicpmo_5_5", "tests/model_executor/models/sage_interaction",
         "tests/model_executor/models/realtime_venus", "tests/config/test_omni_config.py", "tests/config/test_config_import_cycle.py", "tests/engine/test_arg_utils.py", "tests/engine/test_duplex_orchestrator.py")
def have(root): return sorted({p for g in GLOBS for p in glob.glob(g, root_dir=root, recursive=True)})
jobs = {"probe-oldhook": probe("oldhook", f"{T}/oldhook"), "probe-head": probe("head", H),
        "nogate": pt("nogate", f"{T}/nogate", [F, "-k", "reply_scan"]), "green": pt("green", H, [F]),
        "broad-head": pt("broad-head", H, ["-n", "7", *have(H)]), "broad-main": pt("broad-main", f"{T}/main", ["-n", "7", *have(f"{T}/main")])}
for name, p in jobs.items():
    print("=====", name, "rc", p.wait(), flush=True)
    print("".join(open(f"{out}/{name}.log").readlines()[-25:]), flush=True)
print({n: sha(r) for n, r in (("head", H), ("main", f"{T}/main"), ("oldhook", f"{T}/oldhook"), ("nogate", f"{T}/nogate"))})
