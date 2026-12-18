"""#11799 (2026-12-18): why replies read over one input period by speak_open_ns.

python3 over_period_cause.py <run dir>/<phase> ...
For every reply whose first audio piece comes more than 1 s after its turn's speak_open_ns: how long after its submission
the speak-open chunk's last stage span ends, and whether that is before the next unit (seq + 1) was submitted. "idle" means
the server finished the speak-open unit's work (all stages) before the next unit arrived and still emitted no audio for it,
so the first piece came with a later unit's step; otherwise the server was still on it when the next unit came (backlog).
"""
import glob
import json
import os
import sys

for phase in sys.argv[1:]:
    for f in sorted(glob.glob(f"{phase}/c*/stats/*.json")):
        s = json.load(open(f))
        chunks = {c["seq"]: c for t in s["turns"] for c in t["chunks"]}
        for t in s["turns"]:
            so = t.get("speak_open_ns")
            for rid in t["response_ids"]:
                pcs = sorted(p["emitted_ns"] for p in t["audio"] if p["response_id"] == rid)
                if so is None or not pcs or pcs[0] - so <= 1e9:
                    continue
                seq = next(k for k, c in chunks.items() if c["submitted_ns"] == so)
                ends = [sp[0] + sp[1] for w in chunks[seq]["stage_work"] for sp in w["spans"]]
                nxt = chunks.get(seq + 1)
                idle = bool(ends) and nxt is not None and max(ends) < nxt["submitted_ns"]
                level = os.path.basename(os.path.dirname(os.path.dirname(f)))
                print("/".join(phase.rstrip("/").split("/")[-2:]), level, os.path.basename(f)[:-5], f"stats TTFP {round((pcs[0] - so) / 1e6)} ms;",
                      f"speak-open unit's work ends {round((max(ends) - so) / 1e6) if ends else None} ms after its submit;",
                      "idle before the next unit" if idle else "still busy when the next unit came")
