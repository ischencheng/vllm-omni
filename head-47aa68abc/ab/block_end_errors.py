"""Repeated or dropped phrases in long streamed replies: python3 block_end_errors.py <asr.json> [<asr.json> ...]
A phrase error is an insertion or deletion of 2+ words between the reply's text and its transcript (difflib on lower-cased words;
possessives split by the tokenizer and numbers spelled out are not counted). Prints, per arm, replies, replies with a phrase error,
inserted / dropped phrases, and each phrase with its word position."""
import collections, difflib, json, re, sys

norm = lambda t: re.findall(r"[a-z0-9]+", t.lower().replace("'", "").replace("’", ""))
for path in sys.argv[1:]:
    n, bad, ins, dele, show = (collections.Counter() for _ in range(4)), None, None, None, []
    n, bad, ins, dele = (collections.Counter() for _ in range(4))
    for r in json.load(open(path)):
        if r["cls"] not in ("medium", "long") or r["workload"] not in ("c1", "c4", "c8"):
            continue
        arm = r["arm"].split("-")[0] + "/" + r["cls"]
        a, b = norm(r["text"]), norm(r["asr"])
        n[arm] += 1
        hit = False
        for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            grow = (j2 - j1) - (i2 - i1)
            if t != "equal" and abs(grow) >= 2 and not any(c.isdigit() for c in "".join(a[i1:i2] + b[j1:j2])):
                hit = True; (ins if grow > 0 else dele)[arm] += 1
                show.append((r["arm"], r["workload"], r["idx"], f"word {i1}/{len(a)}", " ".join(a[i1:i2]), "->", " ".join(b[j1:j2])))
        bad[arm] += hit
    print(path.split("/")[-2], {k: f"{bad[k]} of {n[k]} replies, +{ins[k]} -{dele[k]}" for k in sorted(n)})
    for s in show:
        print("   ", *s)
