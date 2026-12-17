"""2026-12-17 (CPU, vllm/vllm-openai:v0.35.0): #11799 head 4383d37d2 (a finished reply's chunks are settled for good, the map is bounded).
red/green: the two new cases on the ledger of 4364e3f2f (/opt/trees/red) and on the head; then tests/benchmarks/, tests/clients/,
tests/engine/duplex/, tests/engine/test_duplex_orchestrator.py and two fullduplex client tests on the head and on main c4f4058c0."""
import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
NEW = ["tests/engine/duplex/test_perf_ledger.py::test_the_silent_tail_of_a_reply_does_not_open_the_next_one",
       "tests/engine/duplex/test_perf_ledger.py::test_chunks_that_never_lead_to_audio_stay_bounded"]
FILES = ["tests/benchmarks/", "tests/clients/", "tests/engine/duplex/", "tests/engine/test_duplex_orchestrator.py",
         "tests/e2e/features/fullduplex/test_client.py", "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"]
for name, root, sel in (("red", "/opt/trees/red", NEW), ("green", "/opt/vllm-omni", NEW), ("br", "/opt/vllm-omni", FILES), ("main", "/opt/trees/main", FILES)):
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=short",
                          *([] if name in ("red", "green") else ["-n", "8"]), f"--junitxml={out}/unit-{name}.xml",
                          *[f for f in sel if os.path.exists(os.path.join(root, f.split("::")[0]))]], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== unit-{name} rc {rc}", flush=True)
