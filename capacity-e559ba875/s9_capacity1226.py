"""#10520 final head (2026-12-26), 1x H100, vllm/vllm-openai:v0.36.0: capacity of minicpmo_4_5_turn_chunked.yaml as committed.

python s9_capacity1226.py   one server: 24 concurrent streamed ~700-word replies (as s6n_capacity.py), then 64 ~140-token ones
-> $OUT_DIR/chunked/{server.log,rows.json}, $OUT_DIR/capacity.json. No transcription."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_bench import MODEL, OUT, PORT, deploy_dir, wait_ready  # noqa: E402
import s6l_head_ab as ab  # noqa: E402

TOPICS = ["the printing press", "coral reefs", "the Silk Road", "volcanoes", "the steam engine", "bees", "the Moon landing", "tea",
          "glaciers", "the violin", "lighthouses", "the bicycle", "rice farming", "comets", "the telegraph", "whales",
          "bridges", "the Olympic Games", "deserts", "paper", "chess", "railways", "honey", "clocks"]
ap = argparse.ArgumentParser(); ap.add_argument("--arms", default="chunked")
results = []
for arm in ap.parse_args().arms.split(","):
    out = OUT / arm; out.mkdir(parents=True)
    cfg = deploy_dir() / "minicpmo_4_5_turn_chunked.yaml"
    if False:
        cfg.write_text("base_config: minicpmo_4_5_turn_chunked.yaml\nplatforms:\n  cuda:\n    stages:\n      - stage_id: 1\n"
                       f"        max_num_seqs: {arm[3:]}\n")
    template = deploy_dir().parent / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja"
    log = open(out / "server.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1", "--port", str(PORT),
                             "--deploy-config", str(cfg), "--trust-remote-code", "--chat-template", str(template),
                             "--chat-template-content-format", "openai"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work")
    res = {"arm": arm}
    try:
        ok, startup = wait_ready(proc, 1800); res["ready"] = ok
        print(f"[{arm}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            print("\n".join((out / "server.log").read_text(errors="replace").splitlines()[-40:]), flush=True); continue
        ab.request("Warm up. Tell me about rivers.")
        real = ab.request
        ab.request = lambda p: real(p, 1200)
        rows, wall = ab.batch([("essay", f"Write a detailed essay of about seven hundred words about {t}.") for t in TOPICS], 24)
        ab.request = real
        from ttfa_len import PROMPTS
        many, wall64 = ab.batch([("long", f"Request {i}. " + PROMPTS["long"][i % 4]) for i in range(64)], 64)
        for r in many:
            r.pop("_pcm", None), r.pop("_rate", None)
        (out / "rows64.json").write_text(json.dumps(many))
        ok64 = [r for r in many if r.get("audio_s") and not r.get("error") and r.get("done")]
        res["c64"] = dict(wall_s=round(wall64, 1), ok=len(ok64), ttfa=sorted(round(r.get("ttfa_s") or -1, 2) for r in many),
                          e2e=sorted(round(r.get("latency_s") or -1, 1) for r in many), underrun_max=max(r.get("underrun_max_s") or 0 for r in many))
        for r in rows:
            r.pop("_pcm", None), r.pop("_rate", None)
        (out / "rows.json").write_text(json.dumps(rows))
        good = [r for r in rows if r.get("audio_s") and not r.get("error") and r.get("done")]
        res.update(wall_s=round(wall, 1), requests=len(rows), ok=len(good), errors=[(r.get("status"), (r.get("error") or "")[:200]) for r in rows if r not in good][:24],
                   audio_s=sorted(round(r.get("audio_s") or 0, 1) for r in rows), tokens=sorted(r.get("completion_tokens") or 0 for r in rows),
                   ttfa=sorted(round(r.get("ttfa_s") or -1, 2) for r in rows), underrun_max=max(r.get("underrun_max_s") or 0 for r in rows))
    finally:
        text = (out / "server.log").read_text(errors="replace")
        res["log"] = {k: len(re.findall(k, text)) for k in ("FINISHED_ERROR", "preempt", "Traceback", "outgrew the Talker context")}
        results.append(res); (OUT / "capacity.json").write_text(json.dumps(results, indent=1)); print(f"[{arm}] {json.dumps(res)}", flush=True)
        try:
            os.killpg(proc.pid, 15); proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            os.killpg(proc.pid, 9)
        log.close(); time.sleep(5)
