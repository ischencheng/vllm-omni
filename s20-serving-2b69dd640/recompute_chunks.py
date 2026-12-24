"""Per-chunk times from the dumped session.stats, written without the PR's code: python3 recompute_chunks.py <level dir>...
The clip's units are chunks 1..units_expected of a session; the silence the client appends after its commit comes after them.
Prints both groups, and next to them the duplex_chunk_* keys in the level's saved bench result."""
import glob, json, math, sys


def pct(v, p):
    v = sorted(v)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)]


for d in sys.argv[1:]:
    r = json.load(open(glob.glob(d + "/openai-realtime-duplex-*.json")[0]))
    expected = {str(s["session_id"]): s["units_expected"] for s in r["duplex_session_metrics"]}
    group = {"clip units": [], "after the commit": []}
    untimed = {"clip units": 0, "after the commit": 0}
    gaps, reasons = [], {}
    for f in sorted(glob.glob(d + "/stats/*.json")):
        st, n = json.load(open(f)), expected[f.split("/")[-1][:-5]]
        need = {s["stage_id"] for s in st["stages"]}
        at = {c["seq"]: c["submitted_ns"] for t in st["turns"] for c in t["chunks"]}
        if n + 1 in at:
            gaps.append((at[n + 1] - at[n]) / 1e6)
        for i, t in enumerate(st["turns"]):
            seen = {w["stage_id"] for c in t["chunks"] for w in c["stage_work"] if w["spans"]}
            ok = t["final"] and all(c["done_ns"] is not None for c in t["chunks"]) and not (t["audio"] and need - seen)
            for c in t["chunks"]:
                g = "clip units" if c["seq"] <= n else "after the commit"
                starts = [s[0] for w in c["stage_work"] for s in w["spans"]]
                if not ok or not starts:
                    untimed[g] += 1
                    why = "last turn, still open" if not t["final"] and i == len(st["turns"]) - 1 else "other"
                    reasons[why] = reasons.get(why, 0) + 1
                    continue
                group[g].append(((c["done_ns"] - c["submitted_ns"]) / 1e6, max(0, min(starts) - c["submitted_ns"]) / 1e6, c["seq"]))
    print(d, "sessions", len(expected), "| completed", r["completed"], "failed", r["failed"], "| untimed because", reasons,
          "| first silence unit follows the last clip unit by %.1f-%.1f ms" % (min(gaps), max(gaps)))
    for g, v in group.items():
        e, q = [x[0] for x in v], [x[1] for x in v]
        print("  %-16s timed %d untimed %d in-engine mean %.1f p50 %.1f p99 %.1f max %.1f queue mean %.1f p50 %.1f p99 %.1f max %.1f" % (
            g, len(v), untimed[g], sum(e) / len(e), pct(e, 50), pct(e, 99), max(e), sum(q) / len(q), pct(q, 50), pct(q, 99), max(q)))
    print("  slowest clip units (in-engine, queue):", [(round(a, 1), round(b, 1)) for a, b, _ in sorted(group["clip units"], reverse=True)[:8]])
    print("  result:", {k: v for k, v in r.items() if "duplex_chunk" in k})
    print("  client:", {k: r.get(k) for k in ("unit_lag_s", "unit_miss_rate", "units_expected", "units_missed")})
