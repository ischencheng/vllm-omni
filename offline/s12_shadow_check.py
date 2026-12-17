"""#11799 (2026-12-17): in the s12 runs, audio pieces whose submitted_ns differs from dbg_submitted_ns, the value the same ledger
records without the interruption handling (apply_debug_shadow1217.py), and what each would give as the reply's TTFP.

python3 s12_shadow_check.py <run dir>/<phase> ...
"""
import glob
import json
import os
import sys

for phase in sys.argv[1:]:
    for level in sorted(glob.glob(f"{phase}/c*/")):
        pieces = nulls = replies = 0
        diff = []
        for f in sorted(glob.glob(level + "stats/*.json")):
            s = json.load(open(f))
            seen = set()
            for q in sorted((q for t in s["turns"] for q in t["audio"]), key=lambda q: q["emitted_ns"]):
                pieces += 1
                nulls += q["submitted_ns"] is None
                first = q["response_id"] not in seen
                seen.add(q["response_id"])
                replies += first
                if q["submitted_ns"] != q["dbg_submitted_ns"]:
                    ms = [None if v is None else round((q["emitted_ns"] - v) / 1e6) for v in (q["submitted_ns"], q["dbg_submitted_ns"])]
                    diff.append((os.path.basename(f), "first piece" if first else "later piece", *ms))
        name = "/".join(level.rstrip("/").split("/")[-2:])
        print(f"{name}: replies {replies}, audio pieces {pieces}, without submitted_ns {nulls}; differ without the interruption handling {len(diff)}")
        for d in diff:
            print("   (sample, piece, TTFP ms, TTFP ms without the handling)", d)
