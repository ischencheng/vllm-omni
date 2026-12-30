"""First-audio table of the #10520 body (2026-12-28) from the three-arm A/B: python3 body_1228.py"""
import json, math
from collections import defaultdict
from pathlib import Path
R = Path(__file__).resolve().parents[1]
RUNS, ARMS = ("g62-ab-1230",), ("main-turn", "turn", "chunked")
pct = lambda v, q: sorted(v)[min(len(v) - 1, max(0, math.ceil(q * len(v)) - 1))]
ab = defaultdict(list)
for run in RUNS:
    print(run, [(s["arm"], s["commit"][:9], s["c4_wall_s"], s["c8_wall_s"], len(s["log_hits"])) for s in json.load(open(R / run / "summary.json"))])
    for arm in ARMS:
        ab[arm] += json.load(open(R / run / f"{arm}-r1" / "rows.json"))
sel = lambda arm, wl, cls: [r for r in ab[arm] if r["workload"] == wl and r["cls"] == cls]
def fa(arm, wl, cls):
    v = [r["ttfa_s"] for r in sel(arm, wl, cls)]; return f"{pct(v, .5):.3f} / {max(v):.3f} s"
for w in ("c1", "c4", "c8"):
    for c in ("short", "medium", "long"):
        t = [r["completion_tokens"] for r in sel("turn", w, c)]
        print(f"| {w} {c} ({min(t)}-{max(t)}, median {pct(t, .5)}, n={len(t)}) | " + " | ".join(fa(a, w, c) for a in ARMS) + " |")
t = [r["completion_tokens"] for r in sel("turn", "long", "essay")]
print(f"| c1 essay ({min(t)}-{max(t)}, n={len(t)}) | " + " | ".join(fa(a, "long", "essay") for a in ARMS) + " |")
allr = [r for a in ab.values() for r in a]
print("requests", len(allr), "bad", sum(1 for r in allr if r.get("error") or not r.get("audio_s") or r.get("status") != 200), "underrun max", max(r.get("underrun_max_s") or 0 for r in allr))
era = lambda a, w, c: pct([r["latency_s"] / r["audio_s"] for r in sel(a, w, c)], .5)
for w in ("c1", "c4", "c8"):
    for c in ("medium", "long"):
        print(w, c, "e2e per audio second vs main-turn:", {a: f"{100 * (era(a, w, c) / era('main-turn', w, c) - 1):+.1f}%" for a in ARMS[1:]})
same = {a: sum(x["text"] == y["text"] for x, y in zip(ab["main-turn"], ab[a])) for a in ARMS[1:]}
print("same reply text as main-turn", same, "of", len(ab["turn"]))
c1 = lambda a: [(round(r["audio_s"], 3)) for r in ab[a] if r["workload"] == "c1"]
print("c1 audio lengths identical main-turn/turn:", c1("main-turn") == c1("turn"))
