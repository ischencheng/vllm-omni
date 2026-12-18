"""2026-12-18 (CPU, vllm/vllm-openai:v0.35.0): #11799 head 9-char sha in meta.json src (the runner harness passes output_chunk;
main 2a9492a57 merged in). The same suites as u73 on the head and on main 2a9492a57, the files with the new cases alone on
the head, then test_late_audio_of_a_timed_out_speaking_unit_is_not_credited_to_the_next_unit (branch-only failure in u73,
no session stats in it) five times alone on the head and five times on main."""
import os
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
FILES = ["tests/benchmarks/", "tests/clients/", "tests/engine/duplex/", "tests/engine/test_duplex_orchestrator.py",
         "tests/e2e/features/fullduplex/test_client.py", "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"]
NEW = ["tests/engine/duplex/test_perf_ledger.py", "tests/engine/duplex/test_session_runner.py::test_session_stats_open_a_turn_at_its_first_forwarded_stage0_output",
       "tests/engine/duplex/test_resident_interruption.py::test_session_stats_time_the_followup_from_the_first_append_of_its_model_turn",
       "tests/benchmarks/test_duplex_session_metrics.py"]
FLAKE = ["tests/engine/duplex/test_session_runner_model_time.py::test_late_audio_of_a_timed_out_speaking_unit_is_not_credited_to_the_next_unit"]
runs = [("br", "/opt/vllm-omni", FILES, True), ("main", "/opt/trees/main", FILES, True), ("new", "/opt/vllm-omni", NEW, False)]
runs += [(f"flake-{tag}-{i}", root, FLAKE, False) for i in range(5) for tag, root in (("br", "/opt/vllm-omni"), ("main", "/opt/trees/main"))]
for name, root, sel, par in runs:
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=short",
                          *(["-n", "8"] if par else []), f"--junitxml={out}/unit-{name}.xml",
                          *[f for f in sel if os.path.exists(os.path.join(root, f.split("::")[0]))]], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== unit-{name} rc {rc}", flush=True)
