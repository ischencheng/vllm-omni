"""#11799 (2026-12-26): stats_ttfp_ms against the server and client keys on every reply of a run, on main 41a7bb9b3 (#12339 in).

python3 three_keys.py <result JSON> ...
Per level: replies with audio, how many have the key, percentiles (nearest rank) of the three keys, how many whole input periods
each append-origin key reads short of stats_ttfp_ms, and every reply over 1 s with its wait before stage 0 (from the raw stats
next to the result file: the speak-open append's submission to its first stage-0 step)."""
import collections, glob, json, os, sys


def pct(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(round(q * (len(v) - 1))))])


for path in sys.argv[1:]:
    rows = [r for r in json.load(open(path))["duplex_request_metrics"] if r.get("ttfp_ms") is not None]
    have = [r for r in rows if r.get("stats_ttfp_ms") is not None]
    waits = {}
    for f in glob.glob(os.path.join(os.path.dirname(path), "stats", "*.json")):
        s = json.load(open(f))
        first = {c["submitted_ns"]: min((a for w in c["stage_work"] if w["stage_id"] == 0 for a, _ in w["spans"]), default=None) for t in s["turns"] for c in t["chunks"]}
        for t in s["turns"]:
            so = t.get("speak_open_ns")
            for rid in t.get("response_ids") or []:
                if so is not None and first.get(so) is not None:
                    waits[rid] = (first[so] - so) / 1e6
    print("/".join(path.split("/")[-4:-1]), f"replies with audio {len(rows)}, with stats_ttfp_ms {len(have)}")
    for k in ("stats_ttfp_ms", "ttfp_ms", "client_ttfp_ms"):
        v = [r[k] for r in have if r.get(k) is not None]
        print(f"   {k}: p50 {pct(v, .5)} p90 {pct(v, .9)} p99 {pct(v, .99)} max {round(max(v))} mean {sum(v) / len(v):.0f} (n {len(v)})")
    for k in ("ttfp_ms", "client_ttfp_ms"):
        d = [r["stats_ttfp_ms"] - r[k] for r in have if r.get(k) is not None]
        print(f"   periods {k} reads short: {dict(sorted(collections.Counter(round(x / 1000) for x in d).items()))}; largest residue {max(abs(x - 1000 * round(x / 1000)) for x in d):.0f} ms")
    over = sorted((r for r in have if r["stats_ttfp_ms"] > 1000), key=lambda r: -r["stats_ttfp_ms"])
    print(f"   over 1 s: {len(over)} (stats, server, client, wait before stage 0):",
          [(round(r["stats_ttfp_ms"]), round(r["ttfp_ms"]), round(r.get("client_ttfp_ms") or -1), round(waits.get(r["response_id"], -1))) for r in over[:20]])
