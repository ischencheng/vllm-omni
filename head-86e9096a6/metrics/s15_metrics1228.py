"""#10520 (2026-12-28), 1x H100, vllm/vllm-openai:v0.36.0: the Talker's num_tokens_out in return_stage_metrics against the audio it made.

Servers, one at a time, same tree: turn (minicpmo_4_5_turn.yaml), chunked, and chunked with the terminal update held back 1.5 s (probe_s6k), so it
always finds a Talker parked on its closing block. Each takes the 12 PROMPTS at c1. Codes = 25 per second of audio, plus one stop code per block
(one on turn). -> $OUT_DIR/<arm>/{server.log,rows.json}, $OUT_DIR/metrics.json"""
import json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pc_bench import MODEL, OUT, PORT, wait_ready  # noqa: E402
import s6l_head_ab as ab  # noqa: E402
from ttfa_len import PROMPTS  # noqa: E402

ROOT = Path("/opt/vllm-omni"); COMMIT = (ROOT / "COMMIT").read_text().strip()
ARMS = {"turn": ("minicpmo_4_5_turn.yaml", "0"), "chunked": ("minicpmo_4_5_turn_chunked.yaml", "0"), "chunked-late-terminal": ("minicpmo_4_5_turn_chunked.yaml", "1.5")}
out_all = {"commit": COMMIT}
for arm, (cfg, delay) in ARMS.items():
    out = OUT / arm; out.mkdir(parents=True); log = open(out / "server.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1", "--port", str(PORT),
                             "--deploy-config", str(ROOT / "vllm_omni/deploy" / cfg), "--trust-remote-code", "--chat-template",
                             str(ROOT / "vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja"), "--chat-template-content-format", "openai"],
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work",
                            env=dict(os.environ, PYTHONPATH=f"{HERE / 'probe_s6k'}:{ROOT}", S6K_DELAY=delay, S6K_FIX="1"))
    rows = []
    try:
        ok, startup = wait_ready(proc, 1800); print(f"[{arm}] ready={ok} after {startup:.0f}s commit={COMMIT[:9]}", flush=True)
        ab.request("Warm up. " + PROMPTS["medium"][0])
        for cls, ps in PROMPTS.items():
            for i, p in enumerate(ps):
                r = ab.request(p); r.pop("_pcm", None); r.pop("_rate", None); r.pop("arrivals", None)
                m = ((r.get("stage_metrics") or {}).get("stage_metrics") or {}).get("1") or {}
                n = r.get("completion_tokens") or 0
                rows.append(dict(cls=cls, idx=i, reply_tokens=n, audio_s=round(r.get("audio_s") or 0, 2), codes=round((r.get("audio_s") or 0) * 25), talker_tokens_out=m.get("num_tokens_out"), error=r.get("error")))
                print(arm, rows[-1], flush=True)
    finally:
        (out / "rows.json").write_text(json.dumps(rows, indent=1)); t = (out / "server.log").read_text(errors="replace")
        out_all[arm] = dict(rows=rows, terminal=[m for m in re.findall(r"\[s6k\] terminal update \S+ (session=\S+ after=\S+)", t)][-12:], tracebacks=t.count("Traceback"))
        (OUT / "metrics.json").write_text(json.dumps(out_all, indent=1)); print(arm, out_all[arm]["terminal"], out_all[arm]["tracebacks"], flush=True)
        os.killpg(proc.pid, 15)
        try:
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            os.killpg(proc.pid, 9)
        log.close(); time.sleep(5)
