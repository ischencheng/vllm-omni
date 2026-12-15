"""Is the missing middle text (TM1) in the audio or in Whisper's 30 s chunk merge? (2026-12-15, CPU)

Re-transcribes the kept WAVs of g5-prefill-main (2026-12-12) and g6-prefill-main1215 with two long-form modes of
whisper-small.en: `chunk30` is what pf_prefill.py used (pipeline chunk_length_s=30), `seq` is Whisper's own sequential
long-form decoding (return_timestamps=True, no chunking). Also splits each file in two halves at the quietest 100 ms
within 2 s of the middle and transcribes the halves (`halves`), where no file is over 30 s.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.signal as sps
import soundfile as sf
from transformers import pipeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pc3_ab import wer  # noqa: E402

out = Path(os.environ["OUT_DIR"])
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=-1)
rows = []
for run in ("g5-prefill-main", "g6-prefill-main1215"):
    root = Path("/cache/omni-runs/turn-prefix-ngram") / run
    for arm in sorted(p for p in root.iterdir() if (p / "results.json").exists()):
        for r in json.loads((arm / "results.json").read_text())["rows"]:
            if not r.get("wav"):
                continue
            pcm, rate = sf.read(arm / "wav" / r["wav"], dtype="float32")
            a = sps.resample_poly(pcm, 16000, rate).astype(np.float32)
            win = 1600
            mid = len(a) // 2
            lo, hi = mid - 32000, mid + 32000
            cut = lo + win * int(np.argmin([np.abs(a[i:i + win]).mean() for i in range(lo, hi, win)])) + win // 2
            t = lambda x, **k: asr({"raw": x, "sampling_rate": 16000}, **k)["text"]  # noqa: E731
            got = {"chunk30": t(a, chunk_length_s=30), "seq": t(a, return_timestamps=True),
                   "halves": t(a[:cut], return_timestamps=True) + " " + t(a[cut:], return_timestamps=True)}
            row = {"run": run, "arm": arm.name, "wav": r["wav"], "audio_s": round(len(a) / 16000, 2),
                   "wer_then": r.get("wer"), **{f"wer_{k}": round(wer(r["reference"], v), 4) for k, v in got.items()},
                   "text": got, "reference": r["reference"]}
            rows.append(row)
            print({k: v for k, v in row.items() if k not in ("text", "reference")}, flush=True)
(out / "asr.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
