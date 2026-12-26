"""2026-12-26, 1x H100, vLLM 0.36.0, #10520, the head in the PR: test_text_to_audio_turn_chunked, with the repo's dev dependency opencc installed,
and the number of tests the AMD nightly job selects from the file, on the branch and on main 41a7bb9b3."""
import os, subprocess, sys
from pathlib import Path
out, root = Path(os.environ["OUT_DIR"]), "/opt/vllm-omni"
F = "tests/e2e/online_serving/test_minicpmo_4_5.py"
subprocess.check_call(["uv", "pip", "install", "-q", "--python", sys.executable, "opencc==1.4.1"])
with open(out / "amd-nightly-selection.txt", "w") as f:
    for name, r in (("branch", root), ("main", "/opt/trees/main")):
        p = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "-m", "full_model and omni and rocm and MI325 and cards_1",
                            "--run-level", "full_model", F], cwd=r, env=dict(os.environ, PYTHONPATH=r), capture_output=True, text=True)
        ids = [l for l in p.stdout.splitlines() if "::" in l and not l.startswith(("ERROR", "FAILED"))]
        print("=====", name, "AMD nightly selection", len(ids), *ids, sep="\n", file=f); print("=====", name, "AMD nightly selection", len(ids), "rc", p.returncode, flush=True)
with open(out / "e2e.log", "w") as log:
    rc = subprocess.call([sys.executable, "-m", "pytest", "-s", "-v", "-p", "no:cacheprovider", "-m", "full_model and cuda", "--run-level", "full_model",
                          "-k", "test_text_to_audio_turn_chunked", f"--junitxml={out}/e2e.xml", F], cwd=root, env=dict(os.environ, PYTHONPATH=root), stdout=log, stderr=subprocess.STDOUT)
print("\n".join(l[:500] for l in (out / "e2e.log").read_text(errors="replace").splitlines() if any(k in l for k in ("PASSED", "FAILED", "E   ", " passed", " failed", "similarity", "content is"))))
print("===== e2e rc", rc, flush=True); sys.exit(rc)
