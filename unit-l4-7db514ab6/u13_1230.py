"""2026-12-30, second head (1x L4, vllm/vllm-openai:v0.36.0): #11687 after merging main 5815cb316 (#13183, #13000).
Red/green: main plus the branch's handoff.py and the two changed test files (no scheduler or llm2tts change), then the branch.
Then the whole files on the branch and on main."""
import os, shutil, subprocess, sys
out = os.environ.get("OUT_DIR", "."); B, M, RED = "/opt/vllm-omni", "/opt/trees/main", "/opt/trees/red"
S, P = "tests/core/sched/test_minicpmo_terminal_prefix_hit.py", "tests/model_executor/stage_input_processors/test_minicpmo_4_5_omni.py"
shutil.copytree(M, RED)
for f in (S, P, "vllm_omni/model_executor/models/minicpmo_4_5/handoff.py"):
    shutil.copy(f"{B}/{f}", f"{RED}/{f}")
def run(name, root, args):
    print(f"===== {name}", flush=True)
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", f"--junitxml={out}/unit-{name}.xml", *args],
                         cwd=root, env=dict(os.environ, PYTHONPATH=root)); print(f"===== {name} rc {rc}", flush=True)
K = ["-k", "prefilled or reply_bound or turn_reply_hit_limit", S, P]
run("red-main", RED, K); run("green-fix", B, K)
NOLIM = "/opt/trees/nolimit"; shutil.copytree(B, NOLIM); q = f"{NOLIM}/vllm_omni/core/sched/omni_ar_scheduler.py"; t = open(q).read()
C = "        self._bound_minicpmo45_reply_hit(request)\n"; assert t.count(C) == 1; open(q, "w").write(t.replace(C, "")); run("red-nolimit", NOLIM, K)
F = [S, P, "tests/core/sched/test_minicpmo_mrv2_terminal_prefix_hit.py", "tests/core/sched/test_omni_recompute_preemption.py", "tests/core/sched/test_omni_ar_scheduler_streaming.py",
     "tests/core/sched/test_streaming_session.py", "tests/core/sched/test_ar_generation_coalescing.py", "tests/core/sched/test_omni_ar_scheduler_prefill_admission.py",
     "tests/core/sched/test_pd_phase_rotation.py", "tests/core/sched/test_duplex_stage_work.py", "tests/model_executor/models/minicpmo_4_5/duplex/test_window_wiring.py",
     "tests/model_executor/models/minicpmo_4_5/test_llm2tts.py", "tests/model_executor/models/minicpmo_5_5/", "tests/config/test_config_factory.py", "tests/config/test_minicpmo_4_5_duplex_deploy.py"]
for name, root in (("fix", B), ("main", M)):
    have = [p for p in F if os.path.exists(os.path.join(root, p))]; print("missing", sorted(set(F) - set(have)), flush=True); run(name, root, ["-n", "6", *have])
