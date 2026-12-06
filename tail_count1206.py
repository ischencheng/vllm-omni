"""Count reply-audio tail cuts per tree over every run of 2026-12-06 (#10432), without alignment tie-breaking.

python3 -I control/tail_count1206.py   (run from runs/)

For each scored English session (3+ reference words): take difflib's matching blocks between the reference words and
the transcript words; the tails are what follows the last matching block. A session is "cut" when the reference tail
has letters and the transcript tail has fewer than half as many (joined, no spaces). A misheard last word keeps a
similar tail length; "super yacht" vs "superyacht" joins to the same letters; a missing ending leaves the transcript
tail short. w1 rows keep only the last six words of each side, so they are judged on those.
"""

import difflib
import json
import re
from collections import defaultdict


def words(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def cut(ref, hyp):
    blocks = [b for b in difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False).get_matching_blocks() if b.size]
    ra, hb = (blocks[-1].a + blocks[-1].size, blocks[-1].b + blocks[-1].size) if blocks else (0, 0)
    rt, ht = "".join(ref[ra:]), "".join(hyp[hb:])
    return bool(rt) and len(ht) < 0.5 * len(rt), " ".join(ref[ra:]), " ".join(hyp[hb:])


VERSION = {"main": "main", "qmain": "main", "br": None, "qbr": "e9f9b0178", "acct": "e9f9b0178"}
RUNS = {
    "g15": ("g15-condwin1206/wer.json", {"main": "main", "br": "e588a30da"}),
    "g16": ("g16-brfirst-tail1206/wer.json", {"main": "main", "br": "e588a30da"}),
    "g17": ("g17-turn-vs-cond1206/wer.json", {"main": "main", "br": "e588a30da", "acct": "e9f9b0178"}),
    "g18": ("g18-turnframe1206/wer.json", {"main": "main", "br": "ac9391a59"}),
}
groups = defaultdict(lambda: [0, []])
for run, (path, arms) in RUNS.items():
    for key, v in json.load(open(path)).items():
        arm = key.split("/")[0]
        for r in v["rows"]:
            if r.get("wer") is None:
                continue
            ref, hyp = words(r["ref"]), words(r["asr"])
            if len(ref) < 3:
                continue
            c, rt, ht = cut(ref, hyp)
            g = groups[(arms[arm], "soundtrack")]
            g[0] += 1
            if c:
                g[1].append(f"{run}/{key}:{r['sid']} [{rt}] -> [{ht}]")
for key, v in json.load(open("w1-tail-wer1206/tail_wer.json")).items():
    run, arm, level = key.split("/")
    if run == "g15":
        continue
    version = "main" if "main" in arm else "e9f9b0178"
    mix = "question" if run in ("a7", "a8") else "soundtrack"
    for r in v["rows"]:
        if r.get("no_audio"):
            continue
        c, rt, ht = cut((r.get("ref_tail") or "").split(), (r.get("asr_tail") or "").split())
        g = groups[(version, mix)]
        g[0] += 1
        if c:
            g[1].append(f"{key}:{r['sid']} [{rt}] -> [{ht}]")
for k in sorted(groups):
    n, cuts = groups[k]
    print(f"{k[0]:10s} {k[1]:10s} cut {len(cuts)}/{n}")
    for c in cuts:
        print("    " + c)
