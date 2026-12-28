"""Per-stage table of the three-arm A/B: python3 stage_table.py <run dir> ...   (P50 / P100 over the runs, from rows.json's return_stage_metrics)"""
import json, math, sys
from collections import defaultdict
from pathlib import Path
ARMS = ("main-turn", "turn", "chunked")
pct = lambda v, q: sorted(v)[min(len(v) - 1, max(0, math.ceil(q * len(v)) - 1))]
ab = defaultdict(list)
for run in sys.argv[1:]:
    for arm in ARMS:
        ab[arm] += json.load(open(Path(run) / f"{arm}-r1" / "rows.json"))
sm = lambda r, k, f: (((r.get("stage_metrics") or {}).get("stage_metrics") or {}).get(k) or {}).get(f)
ROWS = [("reply tokens", lambda r: r["completion_tokens"], "{:.0f}"), ("audio (s)", lambda r: r["audio_s"], "{:.1f}"),
        ("Talker tokens (`num_tokens_out`)", lambda r: sm(r, "1", "num_tokens_out"), "{:.0f}"),
        ("first text (ms)", lambda r: 1000 * r["ttft_s"], "{:.0f}"), ("first audio (ms)", lambda r: 1000 * r["ttfa_s"], "{:.0f}"),
        ("Thinker, stage 0 (ms)", lambda r: sm(r, "0", "stage_gen_time_ms"), "{:.0f}"), ("Talker, stage 1 (ms)", lambda r: sm(r, "1", "stage_gen_time_ms"), "{:.0f}"),
        ("Code2Wav, stage 2 (ms)", lambda r: sm(r, "2", "stage_gen_time_ms"), "{:.0f}"), ("end to end (ms)", lambda r: 1000 * r["latency_s"], "{:.0f}")]
for wl, cls in (("c1", "medium"), ("c1", "long"), ("c8", "medium"), ("c8", "long")):
    print(f"\n{wl} {cls}, n={len([r for r in ab['turn'] if r['workload'] == wl and r['cls'] == cls])} per column\n| | " + " | ".join(ARMS) + " |\n| --- | --- | --- | --- |")
    for name, f, fmt in ROWS:
        cells = []
        for arm in ARMS:
            v = [f(r) for r in ab[arm] if r["workload"] == wl and r["cls"] == cls]; miss = sum(x is None for x in v); v = [x for x in v if x is not None]
            cells.append((fmt.format(pct(v, .5)) + " / " + fmt.format(max(v)) if v else "-") + (f" ({miss} missing)" if miss else ""))
        print(f"| {name} | " + " | ".join(cells) + " |")
