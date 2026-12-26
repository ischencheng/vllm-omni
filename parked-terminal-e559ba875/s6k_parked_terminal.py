"""#10520 (2026-12-15): the terminal update that lands on a parked Talker, 1x H100, vLLM 0.35, branch a4c4f4069.

Servers, one at a time, same tree and container, minicpmo_4_5_turn_chunked.yaml:
  before: terminal update held back 1.5 s, closing-block key disabled (the code before the fix)
  fix:    terminal update held back 1.5 s
  plain:  no delay; also counts how often the terminal lands on a parked session by itself (c1, c4, c8)
Each server takes the same 8 prompts at c1, seed 42, temperature 0 on the Thinker. Audio is transcribed with
Whisper small.en against the streamed text. `plain` then runs ttfa_len-style batches at c4 and c8.
-> $OUT_DIR/<arm>/{server.log,rows.json,wav/}, $OUT_DIR/summary.json
"""

import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pc_bench import MODEL, OUT, PORT, deploy_dir, msgs, one_request, run_batch, strip, wait_ready, wer  # noqa: E402
from ttfa_len import PROMPTS  # noqa: E402

ARMS = {"before": {"S6K_DELAY": "1.5", "S6K_FIX": "0"}, "fix": {"S6K_DELAY": "1.5", "S6K_FIX": "1"},
        "plain": {"S6K_DELAY": "0", "S6K_FIX": "1"}}
JOBS = [("short", p) for p in PROMPTS["short"]] + [("medium", p) for p in PROMPTS["medium"][:2]] + [
    ("long", p) for p in PROMPTS["long"][:2]]


def run_arm(arm, asr):
    import numpy as np
    import scipy.signal as sps
    import soundfile as sf

    out = OUT / arm
    (out / "wav").mkdir(parents=True, exist_ok=True)
    template = deploy_dir().parent / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja"
    cmd = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1",
           "--port", str(PORT), "--deploy-config", str(deploy_dir() / "minicpmo_4_5_turn_chunked.yaml"),
           "--trust-remote-code", "--chat-template", str(template), "--chat-template-content-format", "openai"]
    env = dict(os.environ, PYTHONPATH=f"{HERE / 'probe_s6k'}:/opt/vllm-omni", **ARMS[arm])
    log = open(out / "server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env, cwd="/work")
    res = {"arm": arm}
    rows = []
    try:
        ok, startup = wait_ready(proc, 1800)
        res.update(ready=ok, startup_s=round(startup))
        print(f"[{arm}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            log.flush()
            print("\n".join((out / "server.log").read_text(errors="replace").splitlines()[-60:]), flush=True)
            return res
        one_request(msgs(None, "Warm up. " + PROMPTS["medium"][2]), 320)
        mark = len((out / "server.log").read_text(errors="replace").splitlines())
        for i, (cls, prompt) in enumerate(JOBS):
            r = one_request(msgs(None, prompt), 320, keep_pcm=True)
            r.update(cls=cls, idx=i)
            pcm, rate = r.get("pcm"), r.get("rate")
            if pcm is not None and len(pcm):
                sf.write(out / "wav" / f"{i}-{cls}.wav", pcm, rate)
                a16 = sps.resample_poly(pcm, 16000, rate).astype(np.float32)
                r["asr"] = asr({"raw": a16, "sampling_rate": 16000})["text"]
                r["wer"] = round(wer(r.get("text", ""), r["asr"]), 4)
            rows.append(r)
            print(f"[{arm}] {cls}{i} tok={r.get('usage', {}).get('completion_tokens')} ttfa={r.get('ttfa_s', -1):.3f} "
                  f"audio_s={r.get('audio_s', 0):.2f} lat={r['latency_s']:.2f} wer={r.get('wer')} "
                  f"err={(r.get('error') or '')[:200]} | {r.get('text', '')[-60:]!r} | {(r.get('asr') or '')[-60:]!r}", flush=True)
        if arm == "plain":
            for conc in (4, 8):
                jobs = [msgs(None, f"Batch {conc}-{k}-{j}. " + p) for k in range(2)
                        for j, p in enumerate(PROMPTS["short"] + PROMPTS["medium"] + PROMPTS["long"])]
                batch, wall = run_batch(jobs, 320, conc)
                errs = [r.get("error") for r in batch if r and r.get("error")]
                noaudio = sum(1 for r in batch if not r.get("audio_s"))
                for r in batch:
                    r.update(cls="batch", conc=conc)
                rows += batch
                print(f"[{arm}] c{conc} n={len(batch)} wall={wall:.1f}s errors={len(errs)} no_audio={noaudio} "
                      f"ttfa={sorted(round(r.get('ttfa_s', -1), 3) for r in batch)}", flush=True)
        time.sleep(3)
        log.flush()
        lines = (out / "server.log").read_text(errors="replace").splitlines()[mark:]
        hits = [m.groups() for ln in lines if (m := re.search(r"\[s6k\] terminal update req=\S+ session=(\S+) after=(\S+)", ln))]
        res["terminals"] = {f"{a}->{b}": n for (a, b), n in Counter(hits).items()}
        res["watch"] = [ln[-300:] for ln in lines if re.search(r"(?i)stale_or_reordered|traceback|FINISHED_ERROR|\berror\b", ln)][:20]
        res["rows"] = [{k: r.get(k) for k in ("cls", "conc", "audio_s", "ttfa_s", "wer", "error")} | {
            "tok": (r.get("usage") or {}).get("completion_tokens")} for r in rows]
        print(f"[{arm}] terminals={res['terminals']} watch={res['watch'][:5]}", flush=True)
    finally:
        (out / "rows.json").write_text(json.dumps(strip(rows), indent=1, ensure_ascii=False))
        try:
            os.killpg(proc.pid, 15)
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            os.killpg(proc.pid, 9)
        log.close()
        time.sleep(5)
    return res


def main():
    from transformers import pipeline

    subprocess.call(["nvidia-smi", "-L"])
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0, chunk_length_s=30)
    summary = []
    for arm in (sys.argv[1].split(",") if len(sys.argv) > 1 else ARMS):
        summary.append(run_arm(arm, asr))
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


main()
