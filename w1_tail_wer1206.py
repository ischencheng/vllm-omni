"""2026-12-06, 1x L4: reply-audio WER and tail truncation for every English session of the #10432 head runs.

Trees /opt/trees/{g13,a7,a8,g15} are the evidence directories (no input media). For each run, arm and measured level,
Whisper small.en transcribes each session's reply audio; the reference is the session's returned text. A session is
"tail-cut" when the last 2 reference words are missing from the last 8 words of the transcript.
Output: $OUT_DIR/tail_wer.json and a summary table on stdout.
"""

import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import scipy.signal as sps
import soundfile as sf
from transformers import pipeline

out = Path(os.environ.get("OUT_DIR", "."))
RUNS = {
    "g13": ("/opt/trees/g13", {"main": ["c1_2", "c4", "c8_4"], "br": ["c1_2", "c4", "c8_4"]}),
    "g15": ("/opt/trees/g15", {"main": ["c1_2", "c8_3"], "br": ["c1_2", "c8_3"]}),
    "a7": ("/opt/trees/a7", {"qmain": ["c8"], "qbr": ["c8"]}),
    "a8": ("/opt/trees/a8", {"qmain": ["c8"], "qbr": ["c8"]}),
}


def words_of(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def wer(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)]


asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0, chunk_length_s=30)
result = {}
for run, (root, arms) in RUNS.items():
    for arm, levels in arms.items():
        for level in levels:
            base = Path(root) / arm / level
            rows = []
            for wav in sorted(glob.glob(str(base / "audio" / "*.wav"))):
                sid = Path(wav).stem
                texts = []
                for f in glob.glob(str(base / "responses" / "run-*" / "*" / f"{sid}.json")):
                    d = json.load(open(f))
                    texts.append("".join(c.get("text", "") for c in d.get("chunks", [])))
                ref = words_of(" ".join(t for t in texts if t.strip()))
                if len(ref) < 3:
                    continue
                audio, rate = sf.read(wav, dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=1)
                if audio.size == 0:
                    rows.append({"sid": sid, "ref_words": len(ref), "errors": len(ref), "tail_cut": True, "no_audio": True})
                    continue
                a16 = sps.resample_poly(audio, 16000, rate).astype(np.float32) if rate != 16000 else audio
                hyp = words_of(asr({"raw": a16, "sampling_rate": 16000})["text"])
                tail = hyp[-8:]
                cut = not all(w in tail for w in ref[-2:])
                rows.append({"sid": sid, "ref_words": len(ref), "errors": wer(ref, hyp), "tail_cut": cut,
                             "ref_tail": " ".join(ref[-6:]), "asr_tail": " ".join(hyp[-6:])})
            n = sum(r["ref_words"] for r in rows)
            e = sum(r["errors"] for r in rows)
            key = f"{run}/{arm}/{level}"
            result[key] = {"sessions": len(rows), "words": n, "errors": e, "tail_cut": sum(r["tail_cut"] for r in rows), "rows": rows}
            print(f"{key:20s} sessions {len(rows):3d} words {n:5d} errors {e:4d} ({e / max(1, n):.2%}) tail-cut {sum(r['tail_cut'] for r in rows)}", flush=True)
(out / "tail_wer.json").write_text(json.dumps(result, indent=1))
