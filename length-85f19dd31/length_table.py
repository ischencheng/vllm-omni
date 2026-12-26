"""WER by reply length: python3 length_table.py <run dir with <arm>-r1/rows.json> <asr.json>
Per requested length: reply tokens, WER of the transcript, and WER of its first 100 words (the part before a late breakdown), per profile."""
import json, re, statistics as st, sys
from collections import defaultdict

norm = lambda t: re.findall(r"[a-z0-9]+", t.lower().replace("'", "").replace("’", ""))


def edits(r, h, prefix=False):
    """Word edits; with prefix, against the best-matching prefix of h."""
    d = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(h, 1):
            cur = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a != b)); prev = cur
    return min(d) if prefix else d[len(h)]


tok = {}
for arm in ("turn", "chunked"):
    for r in json.load(open(f"{sys.argv[1]}/{arm}-r1/rows.json")):
        tok[(arm, r["wav"])] = (r["completion_tokens"], r["audio_s"], r["text"])
g = defaultdict(list)
for r in json.load(open(sys.argv[2])):
    arm = r["arm"].split("-")[0]; t, a, text = tok[(arm, r["wav"])]; ref, hyp = norm(text), norm(r["asr"])
    g[(r["cls"], arm)].append((t, edits(ref, hyp), len(ref), edits(ref[:100], hyp, True), len(ref[:100]), a))
for cls in sorted({k[0] for k in g}, key=lambda c: int(c[1:])):
    for arm in ("turn", "chunked"):
        v = g[(cls, arm)]
        print(f"{cls:5s} {arm:8s} n={len(v)} tokens {min(x[0] for x in v)}-{max(x[0] for x in v)} WER {sum(x[1] for x in v) / sum(x[2] for x in v):.3f} "
              f"per reply {sorted(round(x[1] / x[2], 2) for x in v)} first 100 words {sum(x[3] for x in v) / sum(x[4] for x in v):.3f} audio {sorted(round(x[5]) for x in v)}")
