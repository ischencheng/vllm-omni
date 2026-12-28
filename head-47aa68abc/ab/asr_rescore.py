"""Score every kept reply WAV of one run with Whisper large-v3-turbo (2026-12-15).

python asr_rescore.py <run id>   (reads /cache/omni-runs/turn-stream/<run id>)
Sequential long-form decoding with temperature fallback, compression-ratio and log-prob thresholds and no conditioning
on previous text. Reference and transcript both go through Whisper's EnglishTextNormalizer. -> asr.json, asr_summary.json
"""
import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np
import scipy.signal as sps
import soundfile as sf
import torch
from transformers import pipeline
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

run, out = sys.argv[1], Path(os.environ["OUT_DIR"])
root = Path("/cache/omni-runs/turn-stream") / run
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device=0, dtype=torch.float16)
norm = EnglishTextNormalizer(asr.tokenizer.english_spelling_normalizer)
GEN = {"language": "en", "task": "transcribe", "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
       "compression_ratio_threshold": 1.35, "logprob_threshold": -1.0, "condition_on_prev_tokens": False}


def edits(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)]


rows = []
for arm in sorted(p for p in root.iterdir() if (p / "rows.json").exists()):
    for r in json.loads((arm / "rows.json").read_text()):
        if not r.get("wav"):
            continue
        torch.manual_seed(0)
        pcm, rate = sf.read(arm / "wav" / r["wav"], dtype="float32")
        a = sps.resample_poly(pcm, 16000, rate).astype(np.float32)
        text = asr({"raw": a, "sampling_rate": 16000}, return_timestamps=True, generate_kwargs=GEN)["text"]
        ref, hyp = norm(r.get("text", "")).split(), norm(text).split()
        rows.append({"arm": arm.name, "workload": r["workload"], "cls": r["cls"], "idx": r["idx"], "wav": r["wav"],
                     "audio_s": round(len(pcm) / rate, 2), "ref_words": len(ref), "edits": edits(ref, hyp),
                     "text": r.get("text", ""), "asr": text})
    (out / "asr.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
summary = {}
for arm in sorted({r["arm"] for r in rows}):
    for wl in ("c1", "c4", "c8", "long", "nostream"):
        sel = [r for r in rows if r["arm"] == arm and r["workload"] == wl]
        if sel:
            per = [r["edits"] / max(1, r["ref_words"]) for r in sel]
            summary[f"{arm} {wl}"] = {"n": len(sel), "pooled_wer": round(sum(r["edits"] for r in sel) / sum(r["ref_words"] for r in sel), 4),
                                      "median_wer": round(statistics.median(per), 4), "max_wer": round(max(per), 4)}
            print(arm, wl, summary[f"{arm} {wl}"], flush=True)
for r in rows:
    if r["edits"] / max(1, r["ref_words"]) > 0.1 and r["workload"] != "long":
        print("HIGH", r["arm"], r["workload"], r["cls"], r["idx"], r["edits"], "/", r["ref_words"], "|", r["text"][:160], "|", r["asr"][:160], flush=True)
(out / "asr_summary.json").write_text(json.dumps(summary, indent=1))
