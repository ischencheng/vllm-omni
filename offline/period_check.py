"""#11799 (2026-12-17): stats_ttfp_ms against the server's append-origin key on every reply of a run.

python3 period_check.py <result JSON> ...
The server key starts at the last accepted append before the first output, so a reply the server keeps up with has the same
value in both, and one that is k input periods behind reads k periods longer in the stats value.
"""
import collections
import json
import sys

for path in sys.argv[1:]:
    rows = [r for r in json.load(open(path))["duplex_request_metrics"] if r.get("stats_ttfp_ms") is not None and r.get("ttfp_ms") is not None]
    periods = collections.Counter(round((r["stats_ttfp_ms"] - r["ttfp_ms"]) / 1000) for r in rows)
    residue = max(abs(r["stats_ttfp_ms"] - r["ttfp_ms"] - 1000 * round((r["stats_ttfp_ms"] - r["ttfp_ms"]) / 1000)) for r in rows)
    over = [r for r in rows if r["stats_ttfp_ms"] > 1000]
    print("/".join(path.split("/")[-3:-1]), f"replies {len(rows)}; periods longer than the server key {dict(sorted(periods.items()))}; largest residue {residue:.1f} ms; "
          f"over 1 s {len(over)}")
    for r in over:
        print("   (sample, stats, server, client)", (r["session_id"], round(r["stats_ttfp_ms"]), round(r["ttfp_ms"]), round(r.get("client_ttfp_ms") or -1)))
