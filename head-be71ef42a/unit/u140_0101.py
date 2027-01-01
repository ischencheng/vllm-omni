"""2027-01-01 (1x L4, vllm/vllm-openai:v0.36.0): #10520 after merging main ee5a96127 (#13343 changed the 4.5 turn profile and the Talker's prefill sampling), next to that main, same tests."""
import glob, os, subprocess, sys
out, H, M = os.environ.get("OUT_DIR", "."), "/opt/vllm-omni", "/opt/trees/main"
G = ["tests/core/sched/test_*.py", "tests/engine/test_orchestrator_*.py", "tests/engine/test_output_processor.py", "tests/entrypoints/openai_api/test_serving_chat_minicpmo45*.py", "tests/entrypoints/openai_api/test_modality_validation.py",
     "tests/model_executor/models/minicpmo_4_5/test_*.py", "tests/model_executor/models/test_recompute_preemption_declarations.py", "tests/model_executor/stage_input_processors/test_minicpmo_*.py",
     "tests/config/test_omni_config.py", "tests/config/test_config_factory.py", "tests/config/test_minicpmo_4_5_duplex_deploy.py", "tests/config/test_realtime_venus_config.py", "tests/worker/test_talker_cuda_graph.py"]
def have(root): return sorted({p for g in G for p in glob.glob(g, root_dir=root, recursive=True)})
def pt(name, root):
    return subprocess.Popen([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", "-W", "ignore", "-n", "7", f"--junitxml={out}/unit-{name}.xml", *have(root)],
                            cwd=root, env=dict(os.environ, PYTHONPATH=root), stdout=open(f"{out}/{name}.log", "w"), stderr=subprocess.STDOUT)
jobs = {"head": (pt("head", H), H), "main": (pt("main", M), M)}
for name, (p, root) in jobs.items():
    print("=====", name, open(f"{root}/COMMIT").read().strip(), "rc", p.wait(), flush=True)
    print("".join(open(f"{out}/{name}.log").readlines()[-14:]), flush=True)
