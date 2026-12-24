"""2026-12-24, 1x H100, vLLM 0.35.0, #10520 d4adadeba: test_text_to_audio_001 with turn_chunked and turn_async_chunk, with the
repo's dev dependency opencc installed first (g24 stopped in the text comparison without it)."""
import os, subprocess, sys
from pathlib import Path
out, root = Path(os.environ["OUT_DIR"]), "/opt/vllm-omni"
if subprocess.call(["uv", "pip", "install", "-q", "--python", sys.executable, "opencc==1.4.1"]):
    subprocess.check_call(["uv", "pip", "install", "-q", "--python", sys.executable, "opencc"])
subprocess.check_call([sys.executable, "-c", "import opencc; print('opencc', opencc.__version__, opencc.OpenCC('t2s').convert('漢字'))"])
rcs = {}
for case in ("turn_chunked", "turn_async_chunk"):
    with open(out / f"e2e-{case}.log", "w") as log:
        rcs[case] = subprocess.call([sys.executable, "-m", "pytest", "-s", "-v", "-p", "no:cacheprovider", "-m", "full_model and cuda", "--run-level", "full_model",
                                     "-k", f"text_to_audio_001 and {case}", f"--junitxml={out}/e2e-{case}.xml", "tests/e2e/online_serving/test_minicpmo_4_5.py"],
                                    cwd=root, env=dict(os.environ, PYTHONPATH=root), stdout=log, stderr=subprocess.STDOUT)
    lines = (out / f"e2e-{case}.log").read_text(errors="replace").splitlines()
    print("\n".join(l[:400] for l in lines if any(k in l for k in ("PASSED", "FAILED", "E   ", " passed", " failed", "similarity", "audio content", "text content", "hand")))[-4000:])
    print("===== e2e", case, "rc", rcs[case], flush=True)
sys.exit(max(rcs.values()))
