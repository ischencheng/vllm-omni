"""#11799 (2026-12-15): the append time the server records with each audio piece against the span-based inference.

python3 server_vs_spans.py <tree at the head> <tree at 9ab342dbd, the span-based version> <run dir>
For every result row of c1 and c8: the row's stats_ttfp_ms, the head's function on the saved raw stats, the span-based
value on the same stats (None where that version withholds it), and the server / client append-origin keys.
"""
import glob
import importlib.util
import json
import os
import sys
import types

for n in ("vllm_omni", "vllm_omni.metrics", "vllm_omni.metrics.definitions"):
    sys.modules[n] = types.ModuleType(n)
sys.modules["vllm_omni.metrics.definitions"].compute_audio_rtf = lambda g, d: g / d


def load(tree, tag):
    spec = importlib.util.spec_from_file_location(tag, os.path.join(tree, "vllm_omni/benchmarks/duplex_session_metrics.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[tag] = mod
    spec.loader.exec_module(mod)
    return mod


head, spans, rd = load(sys.argv[1], "head"), load(sys.argv[2], "spans"), sys.argv[3]
for c in [x for x in ("c1", "c8", "c16") if os.path.isdir(f"{rd}/br/{x}")]:
    stats = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{rd}/br/{c}/stats/*.json")}
    (result,) = [json.load(open(f)) for f in glob.glob(f"{rd}/br/{c}/openai*.json")]
    rows = [m for m in result["duplex_request_metrics"] if isinstance(m.get("ttfp_ms"), (int, float))]
    owner = {rid: k for k, s in stats.items() for t in s["turns"] for rid in t.get("response_ids") or []}
    same_json = same_spans = withheld = 0
    diff, slow = [], []
    for m in rows:
        rid = m["response_id"]
        s = stats[owner[rid]]
        a, b = [{"response_id": rid}], [{"response_id": rid}]
        head.apply_session_stats_to_request_metrics(a, s)
        spans.apply_session_stats_to_request_metrics(b, s)
        got, old = a[0]["stats_ttfp_ms"], b[0]["stats_ttfp_ms"]
        same_json += got == m.get("stats_ttfp_ms")
        withheld += old is None
        same_spans += old is not None and got == old
        if old != got:
            diff.append((owner[rid], got, old, round(m["ttfp_ms"], 1)))
        if got is not None and got > 1000:
            slow.append((owner[rid], got, round(m["ttfp_ms"], 1), round(m.get("client_ttfp_ms") or -1, 1)))
    pieces = [p for s in stats.values() for t in s["turns"] for p in t["audio"]]
    print(f"{c}: rows {len(rows)}, with key {sum(m.get('stats_ttfp_ms') is not None for m in rows)}, JSON equal to the head's function {same_json}; "
          f"span-based value equal {same_spans}, withheld there {withheld}; audio pieces {len(pieces)}, without submitted_ns {sum(p.get('submitted_ns') is None for p in pieces)}")
    print("   differ (sample, server-recorded, span-based, server key):", diff)
    print("   over 1 s (sample, stats, server key, client key):", slow)
    print("  ", json.dumps({k: v for k, v in result.items() if k.endswith("ttfp_ms") and "duplex" in k and k.split("_")[0] in ("mean", "median", "p99")}))
