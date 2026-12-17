"""#11799 (2026-12-17): where the time of the slow replies went, from saved session.stats.

python3 slow_reply_queue.py <tree at the head> <stats dir>...
Replays each document through the tree's SessionPerfLedger (offline_a7a8_head.replay) and, for every reply over 1 s, splits its
TTFP at the named append's own spans: waiting before its first stage-0 step, from there to its first last-stage step, and from
there to the first audio piece. A wrongly named older append would show an early stage-0 start and a long last part.
"""
import glob
import importlib.util
import json
import os
import statistics
import sys

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "offline_a7a8_head.py")).read().split("def pct(")[0]
mod = {"__name__": "replay_only", "__file__": here}
exec(compile(src, "offline_a7a8_head.py", "exec"), mod)
rows = []
for d in sys.argv[2:]:
    for f in sorted(glob.glob(f"{d}/*.json")):
        s = json.load(open(f))
        last = max(x["stage_id"] for x in s["stages"])
        ttfp = mod["replay"](s)
        chunks = {c["submitted_ns"]: {w["stage_id"]: w["spans"] for w in c["stage_work"] if w["spans"]} for t in s["turns"] for c in t["chunks"]}
        firsts = {}
        for q in sorted((q for t in s["turns"] for q in t["audio"]), key=lambda q: q["emitted_ns"]):
            firsts.setdefault(q["response_id"], q["emitted_ns"])
        for rid, ms in ttfp.items():
            if ms <= 1000:
                continue
            sub = round(firsts[rid] - ms * 1e6)
            key = min(chunks, key=lambda k: abs(k - sub))
            w = chunks[key]
            s0, sl = min(a for a, _ in w[0]), min(a for a, _ in w[last])
            rows.append((os.path.relpath(f, sys.argv[2] + "/../../../.."), ms, (s0 - key) / 1e6, (sl - s0) / 1e6, (firsts[rid] - sl) / 1e6))
print(f"replies over 1 s: {len(rows)}; median share of the TTFP spent before the append's first stage-0 step "
      f"{statistics.median(r[2] / r[1] for r in rows):.2f}; last-stage start to first piece: median {statistics.median(r[4] for r in rows):.0f} ms, "
      f"max {max(r[4] for r in rows):.0f} ms")
for r in sorted(rows, key=lambda r: -r[1])[:12]:
    print("   (file, TTFP, wait before stage 0, stage 0 to last stage, last stage to first piece, ms)", r[0], *(round(x) for x in r[1:]))
