"""2026-12-06 (g17), 1x H100, vLLM 0.34.0: three servers in one container, in this order: "acct" = e9f9b0178 (fused
window started at each turn), "br" = e588a30da (started at each condition), "main" = 499375393. c8 measured twice
each, to check whether the reply-audio tail cuts follow the window start.

Both trees carry apply_debug_audio.py and apply_dbg_window2.py (dump and log only). audit.py phases acct, br, main,
each a c8 pass of 16 sessions and a c1 pass of 2 as warm-up, then c1 (8 sessions) and c8 (16) on the nightly C8 ids,
soundtrack mix. Then, per measured session, Whisper small.en transcribes the session's reply audio and the WER against
the session's returned text is written to $OUT_DIR/wer.json. [dbgwin] lines go to $OUT_DIR/<arm>-dbgwin.txt.
"""

import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

here = os.path.dirname(os.path.abspath(__file__))
out = Path(os.environ.get("OUT_DIR", "."))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit.py"), "--phases",
                      "acct@8:16+1:2+8:16+8:16,br@8:16+1:2+8:16+8:16,main@8:16+1:2+8:16+8:16"])
print("===== audit rc", rc, flush=True)
for arm in ("acct", "br", "main"):
    log = out / arm / "server.log"
    lines = [ln for ln in log.read_text(errors="replace").splitlines() if "[dbgwin]" in ln] if log.exists() else []
    (out / f"{arm}-dbgwin.txt").write_text("\n".join(lines) + "\n")
    print(f"===== {arm}: {len(lines)} dbgwin lines", flush=True)


def words_of(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def wer(ref, hyp):
    r, h = words_of(ref), words_of(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r)), len(r)


import numpy as np  # noqa: E402
import scipy.signal as sps  # noqa: E402
import soundfile as sf  # noqa: E402
from transformers import pipeline  # noqa: E402

asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0, chunk_length_s=30)
result = {}
for arm in ("acct", "br", "main"):
    for level in ("c8_2", "c8_3"):
        rows = []
        for wav in sorted(glob.glob(str(out / arm / level / "audio" / "*.wav"))):
            sid = Path(wav).stem
            texts = []
            for f in glob.glob(str(out / arm / level / "responses" / "run-*" / "*" / f"{sid}.json")):
                d = json.load(open(f))
                texts.append("".join(c.get("text", "") for c in d.get("chunks", [])))
            ref = " ".join(t for t in texts if t.strip())
            audio, rate = sf.read(wav, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if not ref.strip() or audio.size == 0:
                rows.append({"sid": sid, "ref_words": len(words_of(ref)), "audio_s": round(audio.size / rate, 2), "wer": None})
                continue
            a16 = sps.resample_poly(audio, 16000, rate).astype(np.float32) if rate != 16000 else audio
            hyp = asr({"raw": a16, "sampling_rate": 16000})["text"]
            w, n = wer(ref, hyp)
            rw, hw = words_of(ref), words_of(hyp)
            cut = len(rw) >= 3 and not all(x in hw[-8:] for x in rw[-2:])
            rows.append({"sid": sid, "ref_words": n, "audio_s": round(audio.size / rate, 2), "wer": round(w, 4), "tail_cut": cut, "ref": ref, "asr": hyp})
        scored = [r for r in rows if r["wer"] is not None]
        total_words = sum(r["ref_words"] for r in scored)
        pooled = sum(r["wer"] * r["ref_words"] for r in scored) / max(1, total_words)
        result[f"{arm}/{level}"] = {"sessions": len(rows), "scored": len(scored), "pooled_wer": round(pooled, 4),
                                    "mean_wer": round(sum(r["wer"] for r in scored) / max(1, len(scored)), 4), "rows": rows}
        print(f"===== wer {arm}/{level}: sessions {len(rows)} scored {len(scored)} pooled {pooled:.4f} tail-cut {sum(bool(r.get('tail_cut')) for r in scored)}", flush=True)
(out / "wer.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
sys.exit(0)
