"""2026-12-28, 1x H100, vLLM 0.36.0, #10520 83e72c259 (main 4a2e7c144 merged in): test_text_to_audio_turn_chunked with the CUDA weekly job's
selection (#13103 moved the nightly MiniCPM-o cases there), and what each CI job selects from the file on the branch and on main."""
import os, subprocess, sys
from pathlib import Path
out, root = Path(os.environ["OUT_DIR"]), "/opt/vllm-omni"
F = "tests/e2e/online_serving/test_minicpmo_4_5.py"
subprocess.check_call(["uv", "pip", "install", "-q", "--python", sys.executable, "opencc==1.4.1"])
SEL = {"cuda-weekly": "slow and H100 and omni and cards_1", "cuda-nightly": "full_model and H100 and B200 and omni and cards_1",
       "amd-nightly": "(full_model or slow) and omni and rocm and MI325 and cards_1", "npu-nightly": "(advanced_model or slow) and npu and A3 and omni"}
with open(out / "ci-selection.txt", "w") as f:
    for job, m in SEL.items():
        for name, r in (("branch", root), ("main", "/opt/trees/main")):
            p = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-m", m, "--run-level", "full_model", F],
                               cwd=r, env=dict(os.environ, PYTHONPATH=r), capture_output=True, text=True)
            ids = [l for l in p.stdout.splitlines() if "::" in l and not l.startswith(("ERROR", "FAILED"))]
            print("=====", job, name, len(ids), "rc", p.returncode, *ids, sep="\n", file=f); print("=====", job, name, len(ids), "rc", p.returncode, flush=True)
with open(out / "e2e.log", "w") as log:
    rc = subprocess.call([sys.executable, "-m", "pytest", "-s", "-v", "-p", "no:cacheprovider", "-m", SEL["cuda-weekly"], "--run-level", "full_model",
                          "-k", "test_text_to_audio_turn_chunked", f"--junitxml={out}/e2e.xml", F], cwd=root, env=dict(os.environ, PYTHONPATH=root), stdout=log, stderr=subprocess.STDOUT)
print("\n".join(l[:500] for l in (out / "e2e.log").read_text(errors="replace").splitlines() if any(k in l for k in ("PASSED", "FAILED", "E   ", " passed", " failed", "similarity", "content is"))))
print("===== e2e rc", rc, flush=True); sys.exit(rc)
