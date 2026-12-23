"""2026-12-23 (CPU): one tests/benchmarks/test_wan_vae_encode_benchmark.py case failed on the #11799 head in each of two split runs, a different one
each time. --part main: the u88 bench part on main ad07c495a, twice. --part alone: that file alone, 8 times each on the head and on main."""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True); part = ap.parse_args().part
out = os.environ.get("OUT_DIR", "."); HEAD, MAIN = "/opt/vllm-omni", "/opt/trees/main"
BENCH = ["tests/benchmarks/", "tests/clients/", "tests/e2e/features/fullduplex/test_client.py", "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"]
F = ["tests/benchmarks/test_wan_vae_encode_benchmark.py"]
runs = [(f"bench-main-{i}", MAIN, BENCH, ["-n", "8"]) for i in range(2)] if part == "main" else [(f"alone-{t}-{i}", r, F, ["-n", "8"]) for i in range(8) for t, r in (("head", HEAD), ("main", MAIN))]
for name, root, sel, extra in runs:
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", *extra, f"--junitxml={out}/unit-{name}.xml", *sel],
                         cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
