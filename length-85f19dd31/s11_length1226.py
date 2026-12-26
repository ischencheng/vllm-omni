"""#10520 (2026-12-26), 1x H100, vllm/vllm-openai:v0.36.0: from what reply length does the speech break, per turn profile?

python s11_length1226.py --arms turn,chunked
-> $OUT_DIR/<arm>-r1/{server.log,rows.json,wav/}. 6 topics at each of 100, 150, 200, 300 and 450 requested words, streamed at c4, max_tokens 1200.
Transcribed afterwards with asr_rescore.py; length_table.py reads both."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_bench import MODEL, OUT, PORT, deploy_dir, wait_ready  # noqa: E402
import s6l_head_ab as ab  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--arms", default="turn,chunked")
TOPICS = ["lighthouses", "how bread is made", "the life of bees", "a train journey through the mountains", "why people keep gardens", "the history of the violin"]
WORDS = [100, 150, 200, 300, 450]
real, bad = ab.request, 0
for arm in ap.parse_args().arms.split(","):
    import soundfile as sf
    out = OUT / f"{arm}-r1"; (out / "wav").mkdir(parents=True)
    template = deploy_dir().parent / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja"
    log = open(out / "server.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1", "--port", str(PORT),
                             "--deploy-config", str(deploy_dir() / ab.PROFILE[arm]), "--trust-remote-code", "--chat-template", str(template),
                             "--chat-template-content-format", "openai"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work")
    try:
        ok, startup = wait_ready(proc, 1800); print(f"[{arm}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            print("\n".join((out / "server.log").read_text(errors="replace").splitlines()[-40:]), flush=True); bad = 1; continue
        real("Warm up. Tell me about rivers.")
        ab.request = lambda p: real(p, 1200)
        rows, wall = ab.batch([(f"w{n}", f"Tell me about {t} in about {n} words, in plain paragraphs without lists or headings.") for n in WORDS for t in TOPICS], 4)
        ab.request = real
        for r in rows:
            pcm, rate = r.pop("_pcm", None), r.pop("_rate", None); r["workload"] = "len"
            if pcm is None:
                bad = 1; print("BAD", r.get("status"), r.get("error"), flush=True); continue
            r["wav"] = f"len-{r['cls']}-{r['idx']}.wav"; sf.write(out / "wav" / r["wav"], pcm, rate)
        (out / "rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        for n in WORDS:
            s = [r for r in rows if r["cls"] == f"w{n}"]
            print(f"[{arm}] w{n} tokens {sorted(r.get('completion_tokens') or 0 for r in s)} audio {sorted(round(r.get('audio_s') or 0) for r in s)} ttfa {sorted(round(r.get('ttfa_s') or -1, 2) for r in s)}", flush=True)
    finally:
        try:
            os.killpg(proc.pid, 15); proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            os.killpg(proc.pid, 9)
        log.close(); time.sleep(5)
sys.exit(bad)
