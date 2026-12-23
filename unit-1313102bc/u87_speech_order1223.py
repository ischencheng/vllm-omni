"""2026-12-23 (CPU): two caplog tests of test_serving_speech.py failed on #10520 36e8e3cf1 when tests/entrypoints/openai_api/ ran in its own
container (u85 entry). --part main: the same directory and -n 8 on main ad07c495a. --part alone: that file alone on the head, then on main."""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True); part = ap.parse_args().part
out = os.environ.get("OUT_DIR", "."); HEAD, MAIN = "/opt/vllm-omni", "/opt/trees/main"; F = "tests/entrypoints/openai_api/test_serving_speech.py"
for name, root, sel, extra in {"main": [("entry-main", MAIN, "tests/entrypoints/openai_api/", ["-n", "8"])], "alone": [("alone-head", HEAD, F, []), ("alone-main", MAIN, F, [])]}[part]:
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", *extra, f"--junitxml={out}/unit-{name}.xml", sel],
                         cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
