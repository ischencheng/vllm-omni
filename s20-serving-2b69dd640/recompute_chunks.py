"""Per-chunk times from dumped session.stats, written without the PR's code: python recompute_chunks.py <level dir>...
Compares with the flat keys in the saved bench result of the same level."""
import glob, json, math, sys

def pct(v, p):
    v = sorted(v); return v[max(0, math.ceil(p / 100 * len(v)) - 1)]

for d in sys.argv[1:]:
    eng, que, untimed, total = [], [], 0, 0
    for f in sorted(glob.glob(d + "/stats/*.json")):
        st = json.load(open(f)); need = {s["stage_id"] for s in st["stages"]}
        for t in st["turns"]:
            seen = {w["stage_id"] for c in t["chunks"] for w in c["stage_work"] if w["spans"]}
            ok = t["final"] and all(c["done_ns"] is not None for c in t["chunks"]) and not (t["audio"] and need - seen)
            for c in t["chunks"]:
                total += 1
                starts = [s[0] for w in c["stage_work"] for s in w["spans"]]
                if not ok or not starts:
                    untimed += 1; continue
                eng.append((c["done_ns"] - c["submitted_ns"]) / 1e6); que.append(max(0, min(starts) - c["submitted_ns"]) / 1e6)
    r = json.load(open([p for p in glob.glob(d + "/openai-realtime-duplex-*.json")][0]))
    g = lambda k: r.get(k)
    print(d, "sessions", len(glob.glob(d + "/stats/*.json")), "chunks", total)
    print("  script: timed %d untimed %d in-engine mean %.1f p50 %.1f p99 %.1f queue mean %.1f p50 %.1f p99 %.1f" % (
        len(eng), untimed, sum(eng) / len(eng), pct(eng, 50), pct(eng, 99), sum(que) / len(que), pct(que, 50), pct(que, 99)))
    print("  result:", {k: v for k, v in r.items() if "duplex_chunk" in k})
    print("  client:", {k: r.get(k) for k in ("unit_lag_s", "unit_miss_rate", "units_expected", "units_missed", "unit_timing_errors", "sessions_failed", "p99_duplex_busy_rtf", "median_duplex_busy_rtf")}, "completed", g("completed"), "failed", g("failed"))
