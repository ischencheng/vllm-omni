"""2026-12-17 (CPU, vllm/vllm-openai:v0.35.0): #11799 head 4364e3f2f (speaking chunks ordered by submission, a back-to-back reply keeps its own).
red/green: the two new cases on the sources of 73ad420ab (/opt/trees/red) and on the head; then tests/benchmarks/, tests/clients/,
tests/engine/duplex/, tests/engine/test_duplex_orchestrator.py and two fullduplex client tests on the head and on main c4f4058c0."""
import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
NEW = ["tests/engine/duplex/test_session_runner.py::test_session_stats_keep_the_opening_append_of_a_reply_that_ends_the_previous_one",
       "tests/engine/duplex/test_perf_ledger.py::test_a_resubmitted_chunk_keeps_its_place_in_the_order"]
FILES = ["tests/benchmarks/", "tests/clients/", "tests/engine/duplex/", "tests/engine/test_duplex_orchestrator.py",
         "tests/e2e/features/fullduplex/test_client.py", "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"]
for name, root, sel in (("red", "/opt/trees/red", NEW), ("green", "/opt/vllm-omni", NEW), ("br", "/opt/vllm-omni", FILES), ("main", "/opt/trees/main", FILES)):
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=short",
                          *([] if name in ("red", "green") else ["-n", "8"]), f"--junitxml={out}/unit-{name}.xml",
                          *[f for f in sel if os.path.exists(os.path.join(root, f.split("::")[0]))]], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== unit-{name} rc {rc}", flush=True)
