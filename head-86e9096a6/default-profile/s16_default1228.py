"""#10520 (2026-12-28), 1x H100: the default turn profile on main and on the PR head, servers alternating twice in one container.
python s16_default1228.py   per server: 3 warm-ups, then 5 passes over the 4 short prompts and 2 over the 4 medium and 4 long ones at c1. -> $OUT_DIR/default.json"""
import json, os, statistics as st, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pc_bench import MODEL, OUT, PORT, wait_ready  # noqa: E402
import s6l_head_ab as ab  # noqa: E402
from ttfa_len import PROMPTS  # noqa: E402

TREES, res = {"main": Path("/opt/trees/main"), "branch": Path("/opt/vllm-omni")}, []
for k, name in enumerate(("branch", "main", "branch", "main")):
    root = TREES[name]; commit = (root / "COMMIT").read_text().strip()[:9]; out = OUT / f"{k}-{name}"; out.mkdir(parents=True); log = open(out / "server.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1", "--port", str(PORT), "--deploy-config",
                             str(root / "vllm_omni/deploy/minicpmo_4_5_turn.yaml"), "--trust-remote-code", "--chat-template", str(root / "vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja"),
                             "--chat-template-content-format", "openai"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work", env=dict(os.environ, PYTHONPATH=str(root)))
    rows = []
    try:
        ok, startup = wait_ready(proc, 1800)
        for i, p in enumerate(PROMPTS["medium"][:2] + PROMPTS["long"][:1]):
            ab.request(f"Warm up {i}. " + p)
        for cls, reps in (("short", 5), ("medium", 2), ("long", 2)):
            for _ in range(reps):
                for i, p in enumerate(PROMPTS[cls]):
                    r = ab.request(p); rows.append(dict(cls=cls, idx=i, ttfa_s=r.get("ttfa_s"), ttft_s=r.get("ttft_s"), text=r.get("text"), audio_s=r.get("audio_s"), error=r.get("error")))
        line = {c: (round(st.median(x["ttfa_s"] for x in rows if x["cls"] == c), 3), round(max(x["ttfa_s"] for x in rows if x["cls"] == c), 3)) for c in PROMPTS}
        res.append(dict(order=k, tree=name, commit=commit, p50_max=line, rows=rows)); print(k, name, commit, line, "errors", sum(bool(x["error"]) for x in rows), flush=True)
    finally:
        (OUT / "default.json").write_text(json.dumps(res, indent=1)); os.killpg(proc.pid, 15)
        try:
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            os.killpg(proc.pid, 9)
        log.close(); time.sleep(5)
