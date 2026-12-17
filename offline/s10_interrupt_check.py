"""#11799 (2026-12-17): which append does session.stats name for the replies that follow a client interruption?

python3 s10_interrupt_check.py <run dir>/<phase> ...
Each <phase>/c*/ has stats/<id>.json (raw session.stats) and interrupts/<id>.json (client monotonic times of the
interruptions and of the stats fetch; client and server share the host clock). stats time = client time - offset, with
offset = fetched_ns - generated_at_ns, late by at most the fetch's return trip.
For the first audio piece of every reply: the last interruption sent before it, whether its submitted_ns is older than that
interruption, and the TTFP.
"""
import glob
import json
import os
import sys

for phase in sys.argv[1:]:
    for level in sorted(glob.glob(f"{phase}/c*/")):
        sessions = marks_n = first = after = stale = none = 0
        rows = []
        for f in sorted(glob.glob(level + "stats/*.json")):
            s = json.load(open(f))
            sid = os.path.basename(f)
            p = level + "interrupts/" + sid
            if not os.path.exists(p):
                continue
            sessions += 1
            d = json.load(open(p))
            off = d["fetched_ns"] - d["generated_at_ns"]
            marks = sorted((m["sent_ns"] - off, m["kind"], m["response_id"]) for m in d["marks"])
            marks_n += len(marks)
            epochs = {t["epoch"] for t in s["turns"]}
            pieces = sorted((q for t in s["turns"] for q in t["audio"]), key=lambda q: q["emitted_ns"])
            seen = set()
            for q in pieces:
                r = q["response_id"]
                if r in seen:
                    continue
                seen.add(r)
                first += 1
                prev = [m for m in marks if m[0] < q["emitted_ns"] and m[2] != r]
                if not prev:
                    continue
                after += 1
                if q["submitted_ns"] is None:
                    none += 1
                    rows.append((sid, r[-6:], prev[-1][1], None, None, sorted(epochs)))
                    continue
                old = q["submitted_ns"] < prev[-1][0]
                stale += old
                rows.append((sid, r[-6:], prev[-1][1], round((q["submitted_ns"] - prev[-1][0]) / 1e6),
                             round((q["emitted_ns"] - q["submitted_ns"]) / 1e6), sorted(epochs)))
        print(f"{level}: sessions {sessions}, interruptions {marks_n}, replies with audio {first}, after an interruption {after}: "
              f"named append older than the interruption {stale}, no append {none}")
        for row in rows:
            print("   (sample, reply, interruption, append - interruption ms, stats TTFP ms, epochs)", row)
