"""2026-12-28 (vllm/vllm-openai:v0.36.0): the 12-26 unit suites on main 5e688bbaa, plus the MiniCPM-o 5.5 tests, one tree and one part per container; engine and route are every test that drives the orchestrator.
Trees: /opt/vllm-omni = #10520 a59c8760e, /opt/trees/main, ttfp = #11799 97901a09a (all three in their COMMIT files), and trial merges with that main,
not pushed: cm = #10518 d8f62c059, prefix = #11687 395c88942. Files missing on a tree are skipped and printed."""
import argparse, os, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("--tree", required=True); ap.add_argument("--part", required=True); a = ap.parse_args()
out = os.environ.get("OUT_DIR", ".")
root = {"chunk": "/opt/vllm-omni"}.get(a.tree, f"/opt/trees/{a.tree}")
M = "tests/model_executor/models/"
P = {"entry": (["tests/entrypoints/openai_api/"], 8),
     "model": (["tests/model_executor/stage_input_processors/test_minicpmo_4_5_turn_chunked.py",
                "tests/model_executor/stage_input_processors/test_minicpmo_4_5_omni.py", M + "minicpmo_4_5/",
                M + "test_recompute_preemption_declarations.py"], 8),
     "core": (["tests/engine/test_orchestrator_stage_input_bridge.py", "tests/engine/test_orchestrator.py", "tests/core/sched/",
               "tests/worker/test_omni_data_plane.py", "tests/config/"], 8),
     "duplex": (["tests/engine/duplex/", "tests/engine/test_duplex_orchestrator.py"], 8),
     "bench": (["tests/benchmarks/", "tests/clients/", "tests/e2e/features/fullduplex/test_client.py", "tests/e2e/features/fullduplex/test_omni_duplex_eval_cli.py"], 8),
     "plugins": ([M + "minicpmo_4_5/duplex/", M + "sage_interaction/", M + "realtime_venus/"], 8),
     "l4": (["tests/core/sched/test_minicpmo_terminal_prefix_hit.py", "tests/core/sched/test_omni_recompute_preemption.py",
             "tests/core/sched/test_omni_ar_scheduler_streaming.py", "tests/core/sched/test_ar_generation_coalescing.py",
             "tests/core/sched/test_omni_ar_scheduler_prefill_admission.py", "tests/core/sched/test_pd_phase_rotation.py",
             "tests/core/sched/test_duplex_stage_work.py", M + "minicpmo_4_5/duplex/test_window_wiring.py",
             "tests/model_executor/stage_input_processors/test_minicpmo_4_5_turn_chunked.py"], 0)}
P["model"][0].extend([M + "minicpmo_5_5/"]); P["plugins"][0].extend([M + "minicpmo_5_5/"])
P["engine"] = (["tests/engine/", "--ignore=tests/engine/duplex"], 8)
P["route"] = (["tests/metrics/", M + "fish_realtime/test_fish_realtime_duplex.py", "tests/diffusion/streaming_interactive_generation/test_prompt_interaction.py",
               "tests/entrypoints/openai_api/test_tts_adapter.py", "tests/engine/duplex/", "tests/core/sched/", "tests/worker/test_omni_data_plane.py"], 8)
for tree in a.tree.split(","):
    root = {"chunk": "/opt/vllm-omni"}.get(tree, f"/opt/trees/{tree}")
    sel, n = P[a.part]
    have = [p for p in sel if p.startswith("--") or os.path.exists(os.path.join(root, p))]
    print(f"===== {tree} {a.part} missing {sorted(set(sel) - set(have))}", flush=True)
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line",
                          *(["-n", str(n)] if n else []), f"--junitxml={out}/unit-{tree}-{a.part}.xml", *have], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print(f"===== {tree} {a.part} rc {rc}", flush=True)
