"""2026-12-26 (CPU): tests/entrypoints/openai_api/test_serving_speech.py five times on #10520 23210276c and on main 41a7bb9b3, -n 4."""
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
out, F = os.environ.get("OUT_DIR", "."), "tests/entrypoints/openai_api/test_serving_speech.py"
def go(a):
    name, root, i = a
    p = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=no", "-n", "8", f"--junitxml={out}/{name}-{i}.xml", F],
                       cwd=root, env=dict(os.environ, PYTHONPATH=root), capture_output=True, text=True)
    L = p.stdout.splitlines()
    return name, i, [l.split("::")[-1][:80] for l in L if l.startswith("FAILED") and ("real_stream_flag" in l or "missing_file_cache_key" in l)], [l for l in L if " passed" in l]
jobs = [(n, r, i) for i in range(5) for n, r in (("chunk", "/opt/vllm-omni"), ("main", "/opt/trees/main"))]
with ThreadPoolExecutor(1) as ex:
    for r in ex.map(go, jobs):
        print("=====", *r, flush=True)
