"""2026-12-30 (CPU): the quoted-marker fix on #10520. red = the head with minicpmo_4_5_omni.py of 8d884e774 (/opt/trees/prev), green = the head; then the bridge, orchestrator-bridge, API output-kind and MiniCPM-o 4.5 tests on the head."""
import os, shutil, subprocess, sys
out, B, P, RED = os.environ.get("OUT_DIR", "."), "/opt/vllm-omni", "/opt/trees/prev", "/opt/trees/red"
F, T = "vllm_omni/model_executor/stage_input_processors/minicpmo_4_5_omni.py", "tests/model_executor/stage_input_processors/test_minicpmo_4_5_turn_chunked.py"
shutil.copytree(B, RED); shutil.copy(f"{P}/{F}", f"{RED}/{F}")
def run(name, root, args):
    print("=====", name, open(f"{root}/COMMIT").read().strip(), flush=True)
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", f"--junitxml={out}/unit-{name}.xml", *args], cwd=root, env=dict(os.environ, PYTHONPATH=root)); print("=====", name, "rc", rc, flush=True)
run("red", RED, [T]); run("green", B, [T])
run("bridge", B, ["-n", "8", T, "tests/model_executor/stage_input_processors/test_minicpmo_4_5_omni.py", "tests/engine/test_orchestrator_stage_input_bridge.py", "tests/entrypoints/openai_api/test_serving_chat_minicpmo45_stream_output_kinds.py", "tests/model_executor/models/minicpmo_4_5/test_pipeline.py", "tests/model_executor/models/minicpmo_4_5/test_talker_batching.py"])
