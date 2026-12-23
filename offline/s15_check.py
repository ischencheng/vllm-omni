"""#11799 (2026-12-18): the per-turn speak_open_ns against the earlier per-piece submitted_ns and the span-based inference.

python3 s15_check.py <head tree> <tree at 9ab342dbd, the span-based version> <run dir>
For every reply with audio in each phase and level: the head's stats TTFP (first piece of the response minus its turn's
speak_open_ns), the earlier server value (first piece's own submitted_ns, present only on the sh/rsh tree 2f501e97b), and the
span-based value of 9ab342dbd on the same raw stats (None where it withholds). Also the result JSON's stats_ttfp_ms against
the head's function, and for the rsh phase whether any reply after an interruption is timed from an append older than it.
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
for phase in ("sh", "rsh", "br", "rbr"):
    for level in sorted(glob.glob(f"{rd}/{phase}/c*/")):
        stats = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(level + "stats/*.json")}
        results = [json.load(open(f)) for f in glob.glob(level + "openai*.json")]
        json_rows = {m["response_id"]: m for r in results for m in r["duplex_request_metrics"] if m.get("response_id")}
        replies = no_new = eq_old = has_old = eq_span = withheld = json_eq = json_rows_n = stale = after = 0
        diff_old, diff_span, slow = [], [], []
        for sid, s in sorted(stats.items()):
            marks = []
            ip = level + "interrupts/" + sid + ".json"
            if os.path.exists(ip):
                d = json.load(open(ip))
                off = d["fetched_ns"] - d["generated_at_ns"]
                marks = sorted((m["sent_ns"] - off, m["response_id"]) for m in d["marks"])
            for t in s["turns"]:
                for rid in t.get("response_ids") or []:
                    pieces = sorted((q for q in t["audio"] if q["response_id"] == rid), key=lambda q: q["emitted_ns"])
                    if not pieces:
                        continue
                    replies += 1
                    new = head.session_stats_speak_open_ttfp_ms(t, rid)
                    no_new += new is None
                    if "submitted_ns" in pieces[0]:
                        has_old += 1
                        sub = pieces[0]["submitted_ns"]
                        old = None if sub is None else round((pieces[0]["emitted_ns"] - sub) / 1e6, 3)
                        eq_old += old == new
                        if old != new:
                            diff_old.append((sid, t["turn_id"], new, old))
                    b = [{"response_id": rid}]
                    spans.apply_session_stats_to_request_metrics(b, s)
                    sb = b[0].get("stats_ttfp_ms")
                    withheld += sb is None
                    eq_span += sb is not None and sb == new
                    if sb is not None and sb != new:
                        diff_span.append((sid, t["turn_id"], new, sb))
                    if rid in json_rows:
                        json_rows_n += 1
                        json_eq += json_rows[rid].get("stats_ttfp_ms") == new
                    if new is not None and new > 1000:
                        slow.append((sid, t["turn_id"], new, round(json_rows.get(rid, {}).get("ttfp_ms") or -1, 1)))
                    prev = [m for m in marks if m[0] < pieces[0]["emitted_ns"] and m[1] != rid]
                    if prev and t.get("speak_open_ns") is not None:
                        after += 1
                        stale += t["speak_open_ns"] < prev[-1][0]
        name = f"{phase}/{os.path.basename(level.rstrip('/'))}"
        print(f"{name}: sessions {len(stats)}, replies with audio {replies}, no speak-open value {no_new}; "
              f"result JSON rows {json_rows_n}, equal to the head's function {json_eq}; "
              + (f"earlier per-piece value present {has_old}, equal {eq_old}; " if has_old else "")
              + f"span-based equal {eq_span}, withheld there {withheld}"
              + (f"; replies after an interruption {after}, timed from an append older than it {stale}" if after else ""))
        if diff_old:
            print("   differ from the per-piece value (sample, turn, speak-open, per-piece):", diff_old)
        if diff_span:
            print("   differ from the span-based value (sample, turn, speak-open, span-based):", diff_span)
        print("   over 1 s (sample, turn, speak-open, server key):", slow)
        for r in results:
            print("  ", json.dumps({k: v for k, v in r.items() if k.endswith("ttfp_ms") and "duplex" in k and k.split("_")[0] in ("mean", "median", "p99", "num")}))
