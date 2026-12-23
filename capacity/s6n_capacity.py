"""#10520 36e8e3cf1 (2026-12-23), 1x H100: 24 concurrent streamed ~700-word replies on the chunked profile, with the Talker at
max_num_seqs 64 (what it inherits from minicpmo_4_5.yaml) and at 16 (as committed). One server per arm, same tree.

python s6n_capacity.py --arms cap64,cap16   (--arms turn: the same requests on minicpmo_4_5_turn.yaml)
-> $OUT_DIR/<arm>/{server.log,rows.json}, $OUT_DIR/capacity.json. No transcription."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_bench import MODEL, OUT, PORT, deploy_dir, wait_ready  # noqa: E402
import s6l_head_ab as ab  # noqa: E402

TOPICS = ["the printing press", "coral reefs", "the Silk Road", "volcanoes", "the steam engine", "bees", "the Moon landing", "tea",
          "glaciers", "the violin", "lighthouses", "the bicycle", "rice farming", "comets", "the telegraph", "whales",
          "bridges", "the Olympic Games", "deserts", "paper", "chess", "railways", "honey", "clocks"]
ap = argparse.ArgumentParser(); ap.add_argument("--arms", default="cap64,cap16")
results = []
for arm in ap.parse_args().arms.split(","):
    out = OUT / arm; out.mkdir(parents=True)
    cfg = deploy_dir() / ("minicpmo_4_5_turn.yaml" if arm == "turn" else f"cap_{arm}.yaml")
    if arm != "turn":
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
