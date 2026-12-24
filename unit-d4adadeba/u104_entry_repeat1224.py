"""2026-12-24 (CPU): tests/entrypoints/openai_api/ (u100's entry part, -n 8) once more on one tree."""
import argparse, os, subprocess, sys
ap = argparse.ArgumentParser(); ap.add_argument("--tree", required=True); t = ap.parse_args().tree
root = {"chunk": "/opt/vllm-omni", "main": "/opt/trees/main"}[t]; out = os.environ.get("OUT_DIR", ".")
rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", "-n", "8", f"--junitxml={out}/unit-{t}-entry.xml", "tests/entrypoints/openai_api/"], cwd=root, env=dict(os.environ, PYTHONPATH=root))
print("===== rc", rc)
