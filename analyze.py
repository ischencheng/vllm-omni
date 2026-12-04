"""Summarize a pc3_ab.py run: per arm and round, hit/miss latency, WER, MCQ accuracy; text agreement between arms.

python analyze.py <run dir>   (stdlib only)
"""

import json
import statistics
import sys
from pathlib import Path


def pct(vals, q):
    vals = sorted(v for v in vals if v is not None)
    return round(vals[min(len(vals) - 1, int(q * len(vals)))] * 1000, 1) if vals else None


run = Path(sys.argv[1])
arms = {}
for d in sorted(run.iterdir()):
    if (d / "results.json").exists():
        arms[d.name] = json.loads((d / "results.json").read_text())

print("| arm | text hit TTFT p50/p90 ms | text_long miss / hit TTFT p50 ms | c8 hit TTFT p50/p90 ms, wall s | audio hit TTFT / TTFA p50 ms | audio WER mean (n) | MCQ turn 0 / later | errors |")
print("|---|---|---|---|---|---|---|---|")
for name, r in arms.items():
    rows = r.get("rows", [])

    def sel(wl, hit):
        return [x for x in rows if x["workload"] == wl and (x["turn"] > 0) == hit and x.get("status") == 200]

    t = sel("text", True)
    lm, lh = sel("text_long", False), sel("text_long", True)
    c8 = sel("text_c8", True)
    au = sel("conv_audio", True)
    wers = [x["wer"] for x in rows if x["workload"] == "conv_audio" and x.get("wer") is not None]
    mcq = [x for x in rows if x["workload"] == "mcq"]
    m0 = [x for x in mcq if x["turn"] == 0]
    ml = [x for x in mcq if x["turn"] > 0]
    errs = sum(1 for x in rows if x.get("status") != 200 or x.get("error"))
    print(f"| {name} | {pct([x.get('ttft_s') for x in t], .5)} / {pct([x.get('ttft_s') for x in t], .9)} "
          f"| {pct([x.get('ttft_s') for x in lm], .5)} / {pct([x.get('ttft_s') for x in lh], .5)} "
          f"| {pct([x.get('ttft_s') for x in c8], .5)} / {pct([x.get('ttft_s') for x in c8], .9)}, {r.get('text_c8', {}).get('wall_s')} "
          f"| {pct([x.get('ttft_s') for x in au], .5)} / {pct([x.get('ttfa_s') for x in au], .5)} "
          f"| {round(statistics.mean(wers) * 100, 2) if wers else None}% ({len(wers)}) "
          f"| {sum(x['correct'] for x in m0)}/{len(m0)} / {sum(x['correct'] for x in ml)}/{len(ml)} | {errs} |")


def texts(r):
    return {(x["workload"], x["conversation"], x["turn"]): x.get("text", "") for x in r.get("rows", [])
            if x["workload"] in ("text", "text_long", "conv_audio", "mcq") and x.get("status") == 200}


print()
names = list(arms)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = texts(arms[names[i]]), texts(arms[names[j]])
        keys = sorted(set(a) & set(b))
        hit = [k for k in keys if k[2] > 0]
        same = sum(a[k] == b[k] for k in keys)
        same_hit = sum(a[k] == b[k] for k in hit)
        print(f"{names[i]} vs {names[j]}: identical replies {same}/{len(keys)} (hit turns {same_hit}/{len(hit)})")

for name, r in arms.items():
    print(name, "metrics:", [m for m in r.get("metrics", []) if "prefix_cache" in m and ("queries" in m or "hits" in m)][:4])
