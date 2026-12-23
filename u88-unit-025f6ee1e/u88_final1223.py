"""2026-12-23 (CPU, vllm/vllm-openai:v0.35.0): #11799 025f6ee1e, the u80/u83 suites split over
containers (--part). Main ad07c495a's runs of the same files are u80-main and u83 models-main."""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True); part = ap.parse_args().part
out, root = os.environ.get("OUT_DIR", "."), "/opt/vllm-omni"
M = "tests/model_executor/models/"
P = {"engine": (["tests/engine/duplex/", "tests/engine/test_duplex_orchestrator.py"], 8),
     "bench": (["tests/benchmarks/", "tests/clients/", "tests/e2e/features/fullduplex/test_client.py", "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"], 8),
     "red": ([], 0),
     "models": ([M + "minicpmo_4_5/", M + "sage_interaction/", M + "realtime_venus/"], 8)}
sel, n = P[part]
if part == "red":
    # red: /opt/trees/red4 = c8a4854b2 with only test_resident_interruption.py from the head; green: the head
    for name, r in (("red", "/opt/trees/red4"), ("green", root)):
        rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rA", "--tb=short", "-k", "session_stats",
                              f"--junitxml={out}/unit-{name}.xml", "tests/engine/duplex/test_resident_interruption.py"], cwd=r, env=dict(os.environ, PYTHONPATH=r))
        print(f"===== {name} rc {rc}", flush=True)
    sys.exit(0)
rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=short", "-n", str(n),
                      f"--junitxml={out}/unit-{part}.xml", *sel], cwd=root, env=dict(os.environ, PYTHONPATH=root))
print(f"===== {part} rc {rc}", flush=True)
