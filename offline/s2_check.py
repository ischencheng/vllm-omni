"""#11799 (2026-12-08): the final-head C8 serving run (s2, ecce45bb5). For each result JSON: rows, rows with
stats_ttfp_ms, whether each equals the head's function on the dumped raw session.stats, which rows the late-span
rule withholds, replies over 1 s and how the append-origin keys read them, and the summary keys.

python3 s2_check.py <head tree> <run dir>
"""
import glob
import importlib.util
import json
import os
import sys
import types

tree, rd = sys.argv[1], sys.argv[2]
stub = types.ModuleType("vllm_omni.metrics.definitions")
stub.compute_audio_rtf = lambda a, b: a / b
for n in ("vllm_omni", "vllm_omni.metrics"):
    sys.modules.setdefault(n, types.ModuleType(n))
sys.modules["vllm_omni.metrics.definitions"] = stub
spec = importlib.util.spec_from_file_location("dsm", os.path.join(tree, "vllm_omni/benchmarks/duplex_session_metrics.py"))
dsm = importlib.util.module_from_spec(spec)
sys.modules["dsm"] = dsm
spec.loader.exec_module(dsm)


def without_late_rule(stats, rid):
    saved = dsm._late_spans_may_hold
    dsm._late_spans_may_hold = lambda *a, **k: False
    try:
        return dsm.session_stats_speak_open_ttfp_ms(stats["turns"], rid, audio_stage_id=max(s["stage_id"] for s in stats["stages"]))
    finally:
        dsm._late_spans_may_hold = saved


for res in sorted(glob.glob(os.path.join(rd, "*", "c*", "openai-*.json"))):
    cdir = os.path.dirname(res)
    doc = json.load(open(res))
    rows = doc["duplex_request_metrics"]
    have = equal = 0
    withheld, over = [], []
    for r in rows:
        key = r["session_id"] if os.path.exists(os.path.join(cdir, "stats", f"{r['session_id']}.json")) else r["sample_id"]
        stats = json.load(open(os.path.join(cdir, "stats", f"{key}.json")))
        row = {"response_id": r["response_id"]}
        dsm.apply_session_stats_to_request_metrics([row], stats)
        got = r.get("stats_ttfp_ms")
        have += got is not None
        equal += got == row["stats_ttfp_ms"]
        if got is None:
            alt = without_late_rule(stats, r["response_id"])
            if alt is not None:
                withheld.append((key, alt, r.get("ttfp_ms")))
        elif got > 1000:
            over.append((key, got, round(r.get("ttfp_ms") or -1, 1), round(r.get("client_ttfp_ms") or -1, 1)))
    keys = {k: doc.get(k) for k in doc if "stats_ttfp" in k or k.endswith("duplex_response_ttfp_ms") or k.endswith("duplex_client_ttfp_ms")}
    print(f"{os.path.relpath(cdir, rd)}: rows {len(rows)}, with key {have}, equal to head function on raw stats {equal}/{len(rows)}")
    print("   withheld by the late-span rule (value without it, server key):", withheld)
    print("   over 1 s (stats, server, client):", over)
    print("   summary:", json.dumps(keys))
