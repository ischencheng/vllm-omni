"""2026-12-23 (CPU, vllm/vllm-openai:v0.35.0): the empty-hand-off case of #11799. red: /opt/trees/red2 = a4e2d052f with only
tests/engine/duplex/test_resident_interruption.py from a27e2751e; green: the same file on the head a27e2751e."""
import os, subprocess, sys

out = os.environ.get("OUT_DIR", ".")
for name, root in (("red", "/opt/trees/red2"), ("green", "/opt/vllm-omni")):
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rA", "--tb=short", "-k", "session_stats",
                          f"--junitxml={out}/unit-{name}.xml", "tests/engine/duplex/test_resident_interruption.py"], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
