"""WER tables from asr.json, with parentheses kept as words (EnglishTextNormalizer deletes bracketed text).
uv run --with transformers python asr_table.py <asr.json>"""
import json
import statistics
import sys
from collections import defaultdict

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

norm = EnglishTextNormalizer({})


def words(t):
    return norm(t.replace("(", " ").replace(")", " ").replace("[", " ").replace("]", " ")).split()


def edits(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)]


rows = json.load(open(sys.argv[1]))
g = defaultdict(list)
for r in rows:
    ref = words(r["text"])
    e = edits(ref, words(r["asr"]))
    size = "one-word" if len(ref) <= 1 else "rest"
    g[(r["arm"].split("-")[0], r["workload"], size)].append((e, len(ref), r))
for k in sorted(g, key=lambda k: (k[1], k[2], k[0])):
    v = g[k]
    per = [e / max(1, n) for e, n, _ in v]
    print(f"{k[1]:9s} {k[2]:9s} {k[0]:8s} n={len(v):3d} pooled {sum(e for e, _, _ in v) / sum(n for _, n, _ in v):.4f} "
          f"median {statistics.median(per):.4f} max {max(per):.4f}")
for (arm, wl, size), v in sorted(g.items()):
    for e, n, r in v:
        if size == "rest" and wl != "long" and e / n > .08:
            print("HIGH", r["arm"], wl, r["cls"], r["idx"], f"{e}/{n}", r["text"][:200].replace("\n", " "), "|", r["asr"][:200])
one = [(r["arm"], wl, r["idx"], r["text"], r["audio_s"], r["asr"][:40]) for (arm, wl, s), v in sorted(g.items()) if s == "one-word" for _, _, r in v]
for o in one:
    print("ONE", *o)
