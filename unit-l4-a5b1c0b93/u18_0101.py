"""2027-01-01 (1x L4, vllm/vllm-openai:v0.36.0): #11687 after giving the window-carry stub a KV cache manager. carry = the eight tests 466c68443 broke, with the prefix-hit file and the other
policy users; then test_talker_cuda_sample.py five times on the head and on main (one nucleus case failed once in u16's broad-head run, a CUDA error during graph capture)."""
import os, subprocess, sys
out, H, M = os.environ.get("OUT_DIR", "."), "/opt/vllm-omni", "/opt/trees/main"
D = "tests/model_executor/models/minicpmo_4_5"
def pt(name, root, args):
    print("=====", name, open(f"{root}/COMMIT").read().strip(), flush=True)
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", "-W", "ignore", f"--junitxml={out}/unit-{name}.xml", *args], cwd=root, env=dict(os.environ, PYTHONPATH=root))
    print("=====", name, "rc", rc, flush=True)
pt("carry", H, ["-n", "8", f"{D}/duplex/test_barge_in_window_carry.py", f"{D}/duplex/test_window_wiring.py", f"{D}/duplex/test_text_input.py", "tests/core/sched/test_minicpmo_terminal_prefix_hit.py",
                "tests/core/sched/test_omni_ar_scheduler_streaming.py", "tests/model_executor/models/sage_interaction", "tests/engine/test_duplex_orchestrator.py", "tests/engine/test_arg_utils.py"])
for i in range(5):
    pt(f"sample-head-{i}", H, [f"{D}/test_talker_cuda_sample.py"]); pt(f"sample-main-{i}", M, [f"{D}/test_talker_cuda_sample.py"])
