"""Tables for s6l_head_ab.py: P50 / P100 per arm (both rounds pooled), per workload and reply class.
python3 analyze_s6l.py <run dir> [asr_summary.json]"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

run = Path(sys.argv[1])
rows = defaultdict(list)
for d in sorted(run.glob("*-r*")):
    for r in json.loads((d / "rows.json").read_text()):
        r["round"] = d.name
        rows[d.name.split("-")[0]].append(r)


def pct(v, q):
    v = sorted(x for x in v if x is not None)
    return v[min(len(v) - 1, max(0, math.ceil(q * len(v)) - 1))] if v else None


def stage(r, sid, key):
    m = ((r.get("stage_metrics") or {}).get("stage_metrics") or {}).get(str(sid)) or {}
    v = m.get(key)
    return v / 1000 if isinstance(v, (int, float)) else None


F = [("first text s", lambda r: r.get("ttft_s")), ("first audio s", lambda r: r.get("ttfa_s")),
     ("e2e s", lambda r: r.get("latency_s")), ("audio s", lambda r: r.get("audio_s")),
     ("e2e / audio", lambda r: r["latency_s"] / r["audio_s"] if r.get("audio_s") else None),
     ("underrun max s", lambda r: r.get("underrun_max_s")), ("reply tokens", lambda r: r.get("completion_tokens")),
     ("s0 vllm_ttft", lambda r: stage(r, 0, "vllm_ttft_ms")), ("s0 vllm_decode", lambda r: stage(r, 0, "vllm_decode_ms")),
     ("s1 first output", lambda r: stage(r, 1, "serving_time_to_first_output_ms")),
     ("s2 first output", lambda r: stage(r, 2, "serving_time_to_first_output_ms"))]
for wl, classes in (("c1", ("short", "medium", "long")), ("c4", ("short", "medium", "long")), ("c8", ("short", "medium", "long")),
                    ("long", ("essay",)), ("nostream", ("short", "medium", "long"))):
    for cls in classes:
        print(f"\n## {wl} {cls}: P50 / P100, turn -> chunked")
        for name, fn in F:
            c = []
            for arm in ("turn", "chunked"):
                v = [fn(r) for r in rows[arm] if r["workload"] == wl and r["cls"] == cls]
                v = [x for x in v if x is not None]
                c.append((pct(v, .5), pct(v, 1), len(v)))
            if c[0][2] or c[1][2]:
                f = lambda t: "-" if t[0] is None else f"{t[0]:.3f} / {t[1]:.3f} (n={t[2]})"  # noqa: E731
                print(f"  {name:16s} {f(c[0]):>28s} -> {f(c[1]):>28s}")
for arm in rows:
    bad = [r for r in rows[arm] if r.get("error") or not r.get("audio_s") or r.get("status") != 200]
    print(arm, "requests", len(rows[arm]), "errors or no audio", len(bad))
a = {(r["workload"], r["cls"], r["idx"]): [] for r in rows["turn"]}
for arm in ("turn", "chunked"):
    by = defaultdict(dict)
    for r in rows[arm]:
        by[(r["workload"], r["cls"], r["idx"])][r["round"]] = r
    same = sum(len({x["text"] for x in v.values()}) == 1 for v in by.values())
    print(arm, "same text in both rounds", same, "/", len(by))
t = {(r["round"][-2:], r["workload"], r["cls"], r["idx"]): r["text"] for r in rows["turn"]}
c = {(r["round"][-2:], r["workload"], r["cls"], r["idx"]): r["text"] for r in rows["chunked"]}
print("same text across arms (r1, c1)", sum(t[k] == c[k] for k in t if k[0] == "r1" and k[1] == "c1"), "/", sum(k[0] == "r1" and k[1] == "c1" for k in t))
for d in sorted(run.glob("*-r*")):
    pass
print(json.dumps([{k: v for k, v in s.items() if k.endswith("wall_s") or k in ("arm", "round")} for s in json.loads((run / "summary.json").read_text())]))
