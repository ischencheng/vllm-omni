"""2026-12-24 (CPU, vllm/vllm-openai:v0.35.0): #11799 head (/opt/trees/ttfp2). --part models: the MiniCPM-o, Sage and Realtime-Venus model tests; --part duplex: tests/engine/duplex/ and test_duplex_orchestrator.py."""
import argparse, os, subprocess, sys
ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True); part = ap.parse_args().part
root, out, M = "/opt/trees/ttfp2", os.environ.get("OUT_DIR", "."), "tests/model_executor/models/"
sel = {"models": [M + "minicpmo_4_5/", M + "sage_interaction/", M + "realtime_venus/"], "duplex": ["tests/engine/duplex/", "tests/engine/test_duplex_orchestrator.py"]}[part]
rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=short", "-n", "8", f"--junitxml={out}/unit-{part}.xml", *sel], cwd=root, env=dict(os.environ, PYTHONPATH=root))
print("===== rc", rc)
