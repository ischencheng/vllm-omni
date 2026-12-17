"""2026-12-17 (CPU, vllm/vllm-openai:v0.35.0): #11799 resident interruption. The new interruption cases on the source before
the fix (/opt/trees/red, expected to fail), then four engine files with the fix (/opt/vllm-omni) and on main c4f4058c0."""
import os, subprocess, sys
NEW = ["tests/engine/duplex/test_resident_interruption.py::test_session_stats_time_the_followup_from_its_own_append",
       "tests/engine/duplex/test_perf_ledger.py::test_an_interrupted_reply_does_not_open_the_next_one"]
FILES = ["tests/engine/duplex/test_resident_interruption.py", "tests/engine/duplex/test_session_runner.py",
         "tests/engine/duplex/test_perf_ledger.py", "tests/engine/test_duplex_orchestrator.py"]
for name, root, sel in (("red", "/opt/trees/red", NEW), ("green", "/opt/vllm-omni", NEW), ("br", "/opt/vllm-omni", FILES), ("main", "/opt/trees/main", FILES)):
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=short", *([] if name in ("red", "green") else ["-n", "6"]), *sel],
                         cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
