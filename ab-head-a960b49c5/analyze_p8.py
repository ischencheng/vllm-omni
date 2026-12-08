"""#11687 A/B on the merged head (p8, 2026-12-08): stage attribution of later turns, accuracy, output parity.

python3 analyze_p8.py <run dir>
Per workload, the later turns (turn >= 1, which can hit) of both rounds of each arm are pooled; P50 and P100 are
nearest-rank over requests. Stage fields are the server's `return_stage_metrics` names.
"""

import json
import math
import sys
from pathlib import Path

run = Path(sys.argv[1])
arms = {}
for d in sorted(run.glob("*-r*")):
    res = json.loads((d / "results.json").read_text())
    arms.setdefault(res["arm"], []).append(res)


def pct(vals, q):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    return vals[min(len(vals) - 1, max(0, math.ceil(q * len(vals)) - 1))]


def stage(row, sid, key):
    m = (row.get("stage_metrics_last") or {}).get("stage_metrics", {}).get(str(sid))
    return None if m is None else m.get(key)


FIELDS = [
    ("client TTFT ms", lambda r: r.get("ttft_s") and r["ttft_s"] * 1000),
    ("client first audio ms", lambda r: r.get("ttfa_s") and r["ttfa_s"] * 1000),
    ("client e2e ms", lambda r: r.get("latency_s") and r["latency_s"] * 1000),
    ("s0 vllm_queued_ms", lambda r: stage(r, 0, "vllm_queued_ms")),
    ("s0 vllm_prefill_ms", lambda r: stage(r, 0, "vllm_prefill_ms")),
    ("s0 vllm_ttft_ms", lambda r: stage(r, 0, "vllm_ttft_ms")),
    ("s0 vllm_decode_ms", lambda r: stage(r, 0, "vllm_decode_ms")),
    ("s0 stage_gen_time_ms", lambda r: stage(r, 0, "stage_gen_time_ms")),
    ("s1 orchestrator_dispatch_wait_ms", lambda r: stage(r, 1, "orchestrator_dispatch_wait_ms")),
    ("s1 serving_time_to_first_output_ms", lambda r: stage(r, 1, "serving_time_to_first_output_ms")),
    ("s1 stage_gen_time_ms", lambda r: stage(r, 1, "stage_gen_time_ms")),
    ("s2 serving_time_to_first_output_ms", lambda r: stage(r, 2, "serving_time_to_first_output_ms")),
    ("s2 stage_gen_time_ms", lambda r: stage(r, 2, "stage_gen_time_ms")),
    ("s0 num_tokens_in", lambda r: stage(r, 0, "num_tokens_in")),
    ("s0 num_tokens_out", lambda r: stage(r, 0, "num_tokens_out")),
    ("audio s", lambda r: r.get("audio_s")),
]

out = {}
for wl in ("text", "text_long", "conv_audio", "text_c8", "mcq"):
    print(f"\n## {wl}: later turns, P50 / P100 (off -> on)")
    out[wl] = {}
    for name, fn in FIELDS:
        cells = []
        for arm in ("off", "on"):
            vals = [fn(r) for res in arms[arm] for r in res["rows"] if r.get("workload") == wl and r["turn"] > 0]
            vals = [v for v in vals if v is not None]
            cells.append((pct(vals, 0.5), pct(vals, 1.0), len(vals)))
        if all(c[2] == 0 for c in cells):
            continue
        out[wl][name] = cells
        f = lambda c: "-" if c[0] is None else f"{c[0]:.1f} / {c[1]:.1f} (n={c[2]})"
        print(f"  {name:36s} {f(cells[0]):>28s} -> {f(cells[1]):>28s}")
    # paired TTFT per (round-order-free) conversation/turn: mean over each arm's two rounds
    key = lambda r: (r["conversation"], r["turn"])
    means = {}
    for arm in ("off", "on"):
        acc = {}
        for res in arms[arm]:
            for r in res["rows"]:
                if r.get("workload") == wl and r["turn"] > 0 and r.get("ttft_s"):
                    acc.setdefault(key(r), []).append(r["ttft_s"])
        means[arm] = {k: sum(v) / len(v) for k, v in acc.items()}
    common = set(means["off"]) & set(means["on"])
    faster = sum(means["on"][k] < means["off"][k] for k in common)
    print(f"  paired later turns faster with the cache: {faster}/{len(common)}; "
          f"mean TTFT {1000*sum(means['off'][k] for k in common)/max(1,len(common)):.1f} -> "
          f"{1000*sum(means['on'][k] for k in common)/max(1,len(common)):.1f} ms")
    out[wl]["paired"] = (faster, len(common))

print("\n## turn 0 (miss) client TTFT P50 off / on per workload")
for wl in ("text", "text_long", "conv_audio", "mcq"):
    v = [pct([r["ttft_s"] * 1000 for res in arms[a] for r in res["rows"] if r.get("workload") == wl and r["turn"] == 0 and r.get("ttft_s")], 0.5) for a in ("off", "on")]
    print(f"  {wl}: {v[0]:.1f} / {v[1]:.1f} ms")

print("\n## accuracy and parity")
for arm in ("off", "on"):
    for res in arms[arm]:
        mcq = res.get("mcq", {})
        rows = res["rows"]
        wers = [r["wer"] for r in rows if r.get("workload") == "conv_audio" and r.get("wer") is not None]
        errs = sum(1 for r in rows if r.get("status") != 200 or r.get("error"))
        hits = [ln for ln in res.get("metrics", []) if ln.startswith("vllm:prefix_cache_hits_total") and 'stage="0"' in ln]
        print(f"  {arm}-r{res['round']}: MMLU {mcq.get('correct')}/{mcq.get('n')} (turn0 {mcq.get('acc_turn0')}, later {mcq.get('acc_later')}, unparsed {mcq.get('unparsed')}), "
              f"conv_audio WER mean {sum(wers)/max(1,len(wers)):.4f} max {max(wers) if wers else None} n={len(wers)}, non-200 {errs}, s0 hits {hits}")


def texts(res):
    return {(r["workload"], r["conversation"], r["turn"]): r.get("text") for r in res["rows"] if r.get("workload") in ("text", "text_long", "conv_audio", "mcq")}


t = {f"{a}-r{res['round']}": texts(res) for a in arms for res in arms[a]}
names = sorted(t)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        common = set(t[a]) & set(t[b])
        same = sum(t[a][k] == t[b][k] for k in common)
        print(f"  replies equal {a} vs {b}: {same}/{len(common)}")
(run / "analyze_p8.json").write_text(json.dumps(out, indent=1))
