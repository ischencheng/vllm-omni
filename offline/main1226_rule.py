"""#11799 (2026-12-26): what main's server key would read since #12339, from raw session.stats recorded before it.

python3 main1226_rule.py <tree of dca7ef3bc> <level dir>...   (a level dir holds stats/*.json and openai-*.json)
#12339 freezes a model turn's request start once stage 0 has decoded the turn's first text; until then the latest accepted
append still wins (engine_session.py mark_model_turn_request_started). The stats hold no first-text time, only the speak-open
append's stage-0 spans, so the start is bracketed: the latest append submitted before that append's first stage-0 step started
(earliest possible text) and before its last stage-0 step ended or the first audio left (latest possible). Per level: how many periods short of the
speak-open value the recorded server key reads, and the bracketed key.
"""
import collections, glob, importlib.util, json, os, sys

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "offline_a7a8_head.py")).read().split("def pct(")[0]
argv, sys.argv = sys.argv, [sys.argv[0], sys.argv[1], ""]
mod = {"__name__": "replay_only", "__file__": here}
exec(compile(src, "offline_a7a8_head.py", "exec"), mod)
tot = [collections.Counter() for _ in range(3)]
for level in argv[2:]:
    rows = {r["response_id"]: r for r in json.load(open(glob.glob(f"{level}/openai-*.json")[0]))["duplex_request_metrics"] if r.get("response_id")}
    per, over, unmatched = [collections.Counter() for _ in range(3)], 0, 0
    for f in sorted(glob.glob(f"{level}/stats/*.json")):
        s = json.load(open(f))
        chunks = {c["submitted_ns"]: {w["stage_id"]: w["spans"] for w in c["stage_work"] if w["spans"]} for t in s["turns"] for c in t["chunks"]}
        firsts = {}
        for q in sorted((q for t in s["turns"] for q in t["audio"]), key=lambda q: q["emitted_ns"]):
            firsts.setdefault(q["response_id"], q["emitted_ns"])
        if any("speak_open_ns" in t for t in s["turns"]):
            subs = {r: t["speak_open_ns"] for t in s["turns"] for r in t.get("response_ids") or [] if t.get("speak_open_ns") is not None}
        else:
            subs = {r: firsts[r] - ms * 1e6 for r, ms in mod["replay"](s).items()}
        for rid, sub in subs.items():
            if rid not in firsts or rid not in rows:
                continue
            key = min(chunks, key=lambda k: abs(k - sub))
            if 0 not in chunks[key] or rows[rid].get("ttfp_ms") is None:
                unmatched += 1; continue
            spans = chunks[key][0]
            ttfp = (firsts[rid] - key) / 1e6
            early = max(k for k in chunks if k <= max(key, min(a for a, _ in spans)))
            late = max(k for k in chunks if k <= max(key, min(firsts[rid], max(a + b for a, b in spans))))
            vals = (rows[rid]["ttfp_ms"], (firsts[rid] - early) / 1e6, (firsts[rid] - late) / 1e6)
            over += ttfp > 1000
            for c, t, v in zip(per, tot, vals):
                short = round((ttfp - v) / 1000); c[short] += 1; t[short] += 1
    n = sum(per[0].values())
    print("/".join(level.rstrip("/").split("/")[-4:]), f"replies {n}, over 1 s {over}, skipped {unmatched}")
    for name, c in zip(("recorded server key", "main's rule, earliest text", "main's rule, latest text"), per):
        print(f"   periods short, {name}: {dict(sorted(c.items()))}")
print("all:", *(f"{sum(v for k, v in c.items() if k > 0)} of {sum(c.values())} short" for c in tot))
