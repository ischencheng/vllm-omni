"""2026-12-07 (CPU, vllm/vllm-openai:v0.34.0): which #10520 source file makes two fake-clock duplex tests flaky.

u40b: on #10520's merge head 3cf7cc1f4 the two tests fail 9/30 and 10/30, on main 62a25c33d 0/30. Here main
(/opt/trees/main) gets one branch file (from /opt/vllm-omni) at a time, and each variant runs both tests 20 times
in one pytest process (pytest-repeat). The full branch and plain main run as controls.
"""

import os
import shutil
import subprocess
import sys

out = os.environ.get("OUT_DIR", ".")
subprocess.call([sys.executable, "-m", "pip", "install", "-q", "pytest-repeat==0.9.4"])
F = "tests/engine/duplex/test_session_runner_model_time.py::"
TESTS = [F + "test_late_audio_of_a_timed_out_speaking_unit_is_not_credited_to_the_next_unit",
         F + "test_a_commit_waiting_on_a_stalled_resubmission_of_a_settled_turn_is_bounded"]
VARIANTS = {
    "orchestrator": ["vllm_omni/engine/orchestrator.py"],
    "serving_chat": ["vllm_omni/entrypoints/openai/serving_chat.py"],
    "registry_pipeline": ["vllm_omni/config/pipeline_registry.py", "vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py"],
    "talker_model": ["vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_tts.py"],
    "stage_input": ["vllm_omni/model_executor/stage_input_processors/minicpmo_4_5_omni.py"],
}


def run(tag, root):
    env = dict(os.environ)
    if root != "/opt/vllm-omni":
        env["PYTHONPATH"] = root
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q",
                          "--count", "20", f"--junitxml={out}/{tag}.xml", *TESTS], cwd=root, env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"===== {tag} rc {rc}", flush=True)


run("ctl-main", "/opt/trees/main")
run("ctl-branch", "/opt/vllm-omni")
for name, files in VARIANTS.items():
    root = f"/tmp/v_{name}"
    shutil.copytree("/opt/trees/main", root, symlinks=True)
    for f in files:
        shutil.copy(os.path.join("/opt/vllm-omni", f), os.path.join(root, f))
    run(name, root)
sys.exit(0)
