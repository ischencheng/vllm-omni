"""2026-12-23 (vllm/vllm-openai:v0.35.0): #10520 1313102bc. The u81 suites split over containers (--part), on the head; main ad07c495a's
run of the same files is u81-main. The preemption-declaration file runs from its real path, on the head and on main."""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True); part = ap.parse_args().part
out = os.environ.get("OUT_DIR", ".")
HEAD, MAIN = "/opt/vllm-omni", "/opt/trees/main"
DECL = "tests/model_executor/models/test_recompute_preemption_declarations.py"
P = {"entry": [("entry", HEAD, ["tests/entrypoints/openai_api/"], 8)],
     "model": [("model", HEAD, ["tests/model_executor/stage_input_processors/test_minicpmo_4_5_turn_chunked.py",
                                "tests/model_executor/stage_input_processors/test_minicpmo_4_5_omni.py",
                                "tests/model_executor/models/minicpmo_4_5/"], 8),
               ("decl", HEAD, [DECL], 0), ("decl-main", MAIN, [DECL], 0)],
     "core": [("core", HEAD, ["tests/engine/test_orchestrator_stage_input_bridge.py", "tests/engine/test_orchestrator.py", "tests/core/sched/",
                              "tests/worker_v2/test_omni_data_plane.py", "tests/config/"], 8)],
     "l4": [("l4", HEAD, ["tests/core/sched/test_minicpmo_terminal_prefix_hit.py", "tests/core/sched/test_omni_recompute_preemption.py",
                          "tests/core/sched/test_omni_ar_scheduler_streaming.py", "tests/core/sched/test_ar_generation_coalescing.py",
                          "tests/core/sched/test_omni_ar_scheduler_prefill_admission.py", "tests/core/sched/test_pd_phase_rotation.py",
                          "tests/core/sched/test_duplex_stage_work.py", "tests/model_executor/models/minicpmo_4_5/duplex/test_window_wiring.py",
                          "tests/model_executor/stage_input_processors/test_minicpmo_4_5_turn_chunked.py"], 0)]}[part]
for name, root, sel, n in P:
    missing = [p for p in sel if not os.path.exists(os.path.join(root, p))]
    if missing:
        sys.exit(f"===== {name} MISSING {missing}")
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line",
                          *(["-n", str(n)] if n else []), f"--junitxml={out}/unit-{name}.xml", *sel], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {name} rc {rc}", flush=True)
