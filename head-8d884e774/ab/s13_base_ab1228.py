"""#10520 (2026-12-28), 1x H100, vllm/vllm-openai:v0.36.0: s6l_head_ab.py with a base column, one container.

python s13_base_ab1228.py --order main-turn,turn,chunked
main-turn  main (/opt/trees/main), minicpmo_4_5_turn.yaml
turn       the PR head (/opt/vllm-omni), minicpmo_4_5_turn.yaml
chunked    the PR head, minicpmo_4_5_turn_chunked.yaml
Same prompts, loads and scoring as s6l_head_ab.py. The tree's commit is in summary.json and at the top of each arm's server.log. -> $OUT_DIR/<arm>-r1/"""
import argparse, json, os, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_bench import OUT  # noqa: E402
import s6l_head_ab as ab  # noqa: E402

ARMS = {"main-turn": ("/opt/trees/main", "minicpmo_4_5_turn.yaml"), "turn": ("/opt/vllm-omni", "minicpmo_4_5_turn.yaml"),
        "chunked": ("/opt/vllm-omni", "minicpmo_4_5_turn_chunked.yaml")}
ap = argparse.ArgumentParser(); ap.add_argument("--order", required=True); a = ap.parse_args()
from transformers import pipeline  # noqa: E402

subprocess.call(["nvidia-smi"])
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0, return_timestamps=True)
ab.PROFILE = {k: v[1] for k, v in ARMS.items()}
popen, summary = subprocess.Popen, []
for arm in a.order.split(","):
    root = Path(ARMS[arm][0]); commit = (root / "COMMIT").read_text().strip()
    ab.deploy_dir = lambda root=root: root / "vllm_omni" / "deploy"

    def start(cmd, stdout, **kw):
        where = subprocess.run([sys.executable, "-c", "import vllm_omni; print(vllm_omni.__file__)"], capture_output=True, text=True, cwd="/work", env=dict(os.environ, PYTHONPATH=str(root)))
        stdout.write(f"commit {commit} vllm_omni {where.stdout.strip()}\n"); stdout.flush()
        return popen(cmd, stdout=stdout, env=dict(os.environ, PYTHONPATH=str(root)), **kw)

    ab.subprocess = type("S", (), {"Popen": staticmethod(start), "STDOUT": subprocess.STDOUT})
    res = ab.run(arm, 1, asr); res["commit"] = commit
    summary.append(res); (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
