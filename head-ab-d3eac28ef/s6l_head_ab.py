"""#10520 head A/B (2026-12-15), 1x H100, one container, one tree: minicpmo_4_5_turn.yaml vs minicpmo_4_5_turn_chunked.yaml.

python s6l_head_ab.py [--order turn,chunked,chunked,turn]
-> $OUT_DIR/<arm>-r<round>/{server.log,rows.json,wav/*.wav}, $OUT_DIR/summary.json

Per server, after three warm-up requests, all with minicpmo45_native.jinja, use_tts_template, Thinker temperature 0,
seed 42, max_tokens 320, text + audio, return_stage_metrics:
  c1      the 16 PROMPTS/EXTRA prompts (4 short, 8 medium, 4 long), one at a time
  c4, c8  24 requests each (8 per class), prefixed so no two prompts are equal
  long    2 prompts asking for about 700 words, max_tokens 1200
  nostream 4 non-streaming requests (short, short, medium, long)
Every reply's audio is kept as WAV and transcribed with Whisper small.en (sequential long-form decoding, no chunking) against the reply's own text.
underrun_s is the playback gap a client would hear if it starts at the first audio chunk and plays in real time.
"""

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pc_bench import MODEL, OUT, PORT, deploy_dir, msgs, wait_ready, wer  # noqa: E402
from quality_ab import EXTRA  # noqa: E402
from ttfa_len import PROMPTS  # noqa: E402

CLASSES = {"short": PROMPTS["short"], "medium": PROMPTS["medium"] + EXTRA, "long": PROMPTS["long"]}
LONG = ["Write a detailed essay of about seven hundred words about the history of the printing press.",
        "Write a detailed essay of about seven hundred words about how coral reefs form and why they matter."]
PROFILE = {"turn": "minicpmo_4_5_turn.yaml", "chunked": "minicpmo_4_5_turn_chunked.yaml"}


def request(prompt, max_tokens=320, stream=True):
    import numpy as np
    import soundfile as sf

    body = {"model": MODEL, "messages": msgs(None, prompt), "modalities": ["text", "audio"], "temperature": 0.0,
            "max_tokens": max_tokens, "seed": 42, "stream": stream, "return_stage_metrics": True,
            "chat_template_kwargs": {"enable_thinking": False, "use_tts_template": True}}
    if stream:
        body["stream_options"] = {"include_usage": True}
    row, text, pcm, rate, arrivals = {"prompt": prompt}, [], [], None, []
    t0 = time.perf_counter()
    try:
        with requests.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body, stream=stream, timeout=600) as r:
            row["status"] = r.status_code
            if r.status_code != 200:
                row["error"] = r.text[:1500]
                return row
            if not stream:
                data = r.json()
                row["usage"], row["stage_metrics"] = data.get("usage"), data.get("metrics")
                for choice in data["choices"]:
                    m = choice["message"]
                    if m.get("content"):
                        text.append(m["content"])
                    if m.get("audio"):
                        wav, rate = sf.read(io.BytesIO(base64.b64decode(m["audio"]["data"])), dtype="float32")
                        pcm.append(wav)
            else:
                for raw in r.iter_lines():
                    if not raw or not raw.startswith(b"data: "):
                        continue
                    if raw[6:] == b"[DONE]":
                        row["done"] = True
                        break
                    chunk = json.loads(raw[6:])
                    if chunk.get("error"):
                        row["error"] = json.dumps(chunk["error"])[:1500]
                    if chunk.get("usage"):
                        row["usage"] = chunk["usage"]
                    if chunk.get("metrics"):
                        row["stage_metrics"] = chunk["metrics"]
                    for choice in chunk.get("choices", []):
                        if choice.get("finish_reason"):
                            row["finish_reason"] = choice["finish_reason"]
                        content = (choice.get("delta") or {}).get("content")
                        if not content:
                            continue
                        now = time.perf_counter() - t0
                        if chunk.get("modality") == "audio":
                            row.setdefault("ttfa_s", now)
                            wav, rate = sf.read(io.BytesIO(base64.b64decode(content)), dtype="float32")
                            pcm.append(wav)
                            arrivals.append((round(now, 4), round(len(wav) / rate, 4)))
                        else:
                            row.setdefault("ttft_s", now)
                            row["text_done_s"] = now
                            text.append(content)
    except Exception as e:  # noqa: BLE001
        row["error"] = repr(e)[:1500]
    row["latency_s"] = time.perf_counter() - t0
    row["text"] = "".join(text)
    row["completion_tokens"] = (row.get("usage") or {}).get("completion_tokens")
    if pcm:
        audio = np.concatenate(pcm)
        row["audio_s"] = len(audio) / rate
        row["_pcm"], row["_rate"] = audio, rate
    if arrivals:
        row["arrivals"] = arrivals
        clock, gap, worst = arrivals[0][0], 0.0, 0.0
        for at, dur in arrivals:
            if at > clock:
                gap += at - clock
                worst = max(worst, at - clock)
                clock = at
            clock += dur
        row["underrun_s"], row["underrun_max_s"] = round(gap, 4), round(worst, 4)
    return row


def batch(jobs, conc):
    rows, sem, threads = [None] * len(jobs), threading.Semaphore(conc), []

    def work(i, cls, p):
        with sem:
            rows[i] = dict(request(p), cls=cls, idx=i)

    t0 = time.perf_counter()
    for i, (cls, p) in enumerate(jobs):
        threads.append(threading.Thread(target=work, args=(i, cls, p)))
        threads[-1].start()
    for t in threads:
        t.join()
    return rows, time.perf_counter() - t0


def run(arm, rnd, asr):
    import numpy as np
    import scipy.signal as sps
    import soundfile as sf

    out = OUT / f"{arm}-r{rnd}"
    (out / "wav").mkdir(parents=True, exist_ok=True)
    template = deploy_dir().parent / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja"
    cmd = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1",
           "--port", str(PORT), "--deploy-config", str(deploy_dir() / PROFILE[arm]), "--trust-remote-code",
           "--chat-template", str(template), "--chat-template-content-format", "openai"]
    log = open(out / "server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work")
    rows, res = [], {"arm": arm, "round": rnd, "profile": PROFILE[arm]}

    def add(new, workload, conc):
        for r in new:
            r.update(workload=workload, conc=conc)
            rows.append(r)

    try:
        ok, startup = wait_ready(proc, 1800)
        print(f"[{arm}-r{rnd}] ready={ok} after {startup:.0f}s", flush=True)
        res["ready"] = ok
        if not ok:
            print("\n".join((out / "server.log").read_text(errors="replace").splitlines()[-60:]), flush=True)
            return res
        for k, p in enumerate(PROMPTS["medium"][:2] + PROMPTS["long"][:1]):
            request(f"Warm up {k}. " + p)
        add([dict(request(p), cls=c, idx=i) for c, ps in CLASSES.items() for i, p in enumerate(ps)], "c1", 1)
        for conc in (4, 8):
            jobs = [(c, f"Batch {conc}-{j}. " + ps[j % len(ps)]) for j in range(8) for c, ps in CLASSES.items()]
            got, wall = batch(jobs, conc)
            res[f"c{conc}_wall_s"] = round(wall, 2)
            add(got, f"c{conc}", conc)
        add([dict(request(p, 1200), cls="essay", idx=i) for i, p in enumerate(LONG)], "long", 1)
        add([dict(request(p, stream=False), cls=c, idx=i) for i, (c, p) in enumerate(
            [("short", PROMPTS["short"][0]), ("short", PROMPTS["short"][3]), ("medium", PROMPTS["medium"][0]),
             ("long", PROMPTS["long"][0])])], "nostream", 1)
        for r in rows:
            pcm, rate = r.pop("_pcm", None), r.pop("_rate", None)
            if pcm is None:
                continue
            r["wav"] = f"{r['workload']}-{r['cls']}{r['idx']}.wav"
            sf.write(out / "wav" / r["wav"], pcm, rate)
            a16 = sps.resample_poly(pcm, 16000, rate).astype(np.float32)
            r["asr"] = asr({"raw": a16, "sampling_rate": 16000})["text"]
            r["wer"] = round(wer(r.get("text", ""), r["asr"]), 4)
        for wl in ("c1", "c4", "c8", "long", "nostream"):
            sel = [r for r in rows if r["workload"] == wl]
            bad = [r for r in sel if r.get("error") or not r.get("audio_s")]
            line = {c: [round(r.get("ttfa_s", -1), 3) for r in sel if r["cls"] == c] for c in ("short", "medium", "long", "essay")}
            print(f"[{arm}-r{rnd}] {wl} n={len(sel)} bad={len(bad)} wer={sum(r.get('wer') or 0 for r in sel) / max(1, len(sel)):.4f} "
                  f"audio_s={sum(r.get('audio_s') or 0 for r in sel):.1f} underrun_max={max((r.get('underrun_max_s') or 0) for r in sel):.3f} "
                  f"ttfa={line}", flush=True)
            for r in bad:
                print(f"    BAD {r['cls']}{r['idx']} {r.get('status')} {r.get('error')} text={r.get('text', '')[:80]!r}", flush=True)
    finally:
        for r in rows:
            r.pop("_pcm", None), r.pop("_rate", None)
        (out / "rows.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
        try:
            os.killpg(proc.pid, 15)
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            os.killpg(proc.pid, 9)
        log.close()
        time.sleep(5)
        text = (out / "server.log").read_text(errors="replace")
        res["log_hits"] = [ln[-300:] for ln in text.splitlines()
                           if re.search(r"Traceback|FINISHED_ERROR|stale_or_reordered|outgrew the Talker context|rows stop", ln)][:30]
        print(f"[{arm}-r{rnd}] log hits: {res['log_hits'][:6]}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="turn,chunked,chunked,turn")
    args = ap.parse_args()
    from transformers import pipeline

    subprocess.call(["nvidia-smi"])
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0, return_timestamps=True)
    seen, summary = {}, []
    for arm in args.order.split(","):
        seen[arm] = seen.get(arm, 0) + 1
        summary.append(run(arm, seen[arm], asr))
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
