"""2026-12-23 (vllm/vllm-openai:v0.35.0): #10520 ac8443377 (/opt/vllm-omni) and #11687 395c88942 (/opt/trees/prefix), both with main
ad07c495a merged in, against main (/opt/trees/main). --set cpu: the u68 suites; --set l4: the files that need a device. One tree per container (--arm)."""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True); ap.add_argument("--set", default="cpu"); a = ap.parse_args()
out = os.environ.get("OUT_DIR", ".")
CPU = ["tests/model_executor/stage_input_processors/test_minicpmo_4_5_turn_chunked.py",
       "tests/model_executor/stage_input_processors/test_minicpmo_4_5_omni.py",
       "tests/engine/test_orchestrator_stage_input_bridge.py", "tests/engine/test_orchestrator.py",
       "tests/entrypoints/openai_api/", "tests/model_executor/models/minicpmo_4_5/",
       "tests/model_executor/test_recompute_preemption_declarations.py", "tests/core/sched/",
       "tests/worker_v2/test_omni_data_plane.py", "tests/config/"]
L4 = ["tests/core/sched/test_minicpmo_terminal_prefix_hit.py", "tests/core/sched/test_omni_recompute_preemption.py",
      "tests/core/sched/test_omni_ar_scheduler_streaming.py", "tests/core/sched/test_ar_generation_coalescing.py",
      "tests/core/sched/test_omni_ar_scheduler_prefill_admission.py", "tests/core/sched/test_pd_phase_rotation.py",
      "tests/core/sched/test_duplex_stage_work.py",
      "tests/model_executor/models/minicpmo_4_5/duplex/test_window_wiring.py",
      "tests/model_executor/stage_input_processors/test_minicpmo_4_5_turn_chunked.py"]
for arm in a.arm.split(","):
    root = {"chunk": "/opt/vllm-omni", "prefix": "/opt/trees/prefix", "main": "/opt/trees/main"}[arm]
    sel = [p for p in (CPU if a.set == "cpu" else L4) if os.path.exists(os.path.join(root, p))]
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line",
                          *(["-n", "8"] if a.set == "cpu" else []), f"--junitxml={out}/unit-{arm}.xml", *sel], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {arm} rc {rc}", flush=True)
