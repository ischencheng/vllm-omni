"""2026-12-30 (1x L4, vllm/vllm-openai:v0.36.0): #11687 final head against main 5815cb316: the prefix-hit file, every other MiniCPM-o terminal/row/prewarm/Live
test and the Sage-Interaction and Realtime-Venus tests, whose turn profiles use the same Thinker and llm2tts."""
import glob, os, subprocess, sys
out = os.environ.get("OUT_DIR", ".")
for name, root in (("final", "/opt/vllm-omni"), ("final-main", "/opt/trees/main")):
    have = sorted({p for g in ("tests/core/sched/test_minicpmo_*.py", "tests/**/test_minicpmo_turn_rows.py", "tests/model_executor/stage_input_processors/test_minicpmo_4_5_*.py",
                               "tests/model_executor/models/minicpmo_4_5/live", "tests/model_executor/models/minicpmo_4_5/test_llm2tts.py", "tests/model_executor/models/sage_interaction",
                               "tests/model_executor/models/realtime_venus", "tests/config/test_realtime_venus_config.py") for p in glob.glob(g, root_dir=root, recursive=True)})
    print("=====", name, open(f"{root}/COMMIT").read().strip(), *have, flush=True)
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", "-n", "6", f"--junitxml={out}/unit-{name}.xml", *have],
                         cwd=root, env=dict(os.environ, PYTHONPATH=root)); print("=====", name, "rc", rc, flush=True)
