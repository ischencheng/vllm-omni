"""#11799 (2026-12-17): in the s11 runs, sessions where an interrupted reply's chunk still did last-stage work after that
reply's last audio piece, i.e. where the next reply's first piece could be given that chunk.

python3 s11_late_work.py <run dir>/<phase> ...   (stats/, interrupts/ as in s10_interrupt_check.py)
"""
import glob
import json
import os
import sys

for phase in sys.argv[1:]:
    n, late = 0, []
    for f in sorted(glob.glob(f"{phase}/c*/stats/*.json")):
        s = json.load(open(f))
        d = json.load(open(f.replace("/stats/", "/interrupts/")))
        off = d["fetched_ns"] - d["generated_at_ns"]
        last = max(x["stage_id"] for x in s["stages"])
        for m in d["marks"]:
            n += 1
            t0 = m["sent_ns"] - off
            end = max(q["emitted_ns"] for t in s["turns"] for q in t["audio"] if q["response_id"] == m["response_id"])
            work = [(c["seq"], round((a + b - end) / 1e6)) for t in s["turns"] for c in t["chunks"] if c["submitted_ns"] < t0
                    for w in c["stage_work"] if w["stage_id"] == last for a, b in w["spans"] if a + b > end]
            if work or any(t["late_spans"] for t in s["turns"] if m["response_id"] in t["response_ids"]):
                late.append((os.path.basename(f), work, [t["late_spans"] for t in s["turns"] if m["response_id"] in t["response_ids"]]))
    print(f"{os.path.basename(phase)}: interruptions {n}, with last-stage work of the interrupted reply after its last piece {len(late)}")
    for x in late:
        print("   (sample, [(chunk, ms after the last piece)], late_spans of the turn)", x)
