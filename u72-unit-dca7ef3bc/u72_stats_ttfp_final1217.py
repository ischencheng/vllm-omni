"""2026-12-17 (CPU, vllm/vllm-openai:v0.35.0): #11799 head dca7ef3bc (the output's chunk is context-local).
red/green: the spawned-task case on the ledger of 4383d37d2 (/opt/trees/red) and on the head; then tests/benchmarks/, tests/clients/,
tests/engine/duplex/, tests/engine/test_duplex_orchestrator.py and two fullduplex client tests on the head and on main c4f4058c0."""
import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
NEW = ["tests/engine/duplex/test_perf_ledger.py::test_a_response_ended_by_a_spawned_task_is_settled_at_the_output_that_spawned_it",
       "tests/engine/duplex/test_perf_ledger.py::test_a_reply_that_ends_the_previous_one_counts_every_chunk_since_its_last_piece"]
FILES = ["tests/benchmarks/", "tests/clients/", "tests/engine/duplex/", "tests/engine/test_duplex_orchestrator.py",
         "tests/e2e/features/fullduplex/test_client.py", "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"]
for name, root, sel in (("red", "/opt/trees/red", NEW), ("green", "/opt/vllm-omni", NEW), ("br", "/opt/vllm-omni", FILES), ("main", "/opt/trees/main", FILES)):
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=short",
                          *([] if name in ("red", "green") else ["-n", "8"]), f"--junitxml={out}/unit-{name}.xml",
                          *[f for f in sel if os.path.exists(os.path.join(root, f.split("::")[0]))]], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== unit-{name} rc {rc}", flush=True)
