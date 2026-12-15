"""#11799 (2026-12-15): replay saved session.stats documents through the real SessionPerfLedger in time order.

python3 ledger_replay.py <tree with the server-side ledger> <tree at 9ab342dbd, the span-based client> <stats dir>...
Events: chunk submissions, every stage span at its end, and each audio piece, handled for the chunk whose last-stage span
started last before it; a response ends right after its last piece. The first piece's
submitted_ns gives the replayed TTFP; the span-based client's value on the saved document is the reference.
"""
import glob
import importlib.util
import json
import os
import sys
import types


class Stub(types.ModuleType):
    __path__ = []

    def __getattr__(self, n):
        if n.startswith("__"):
            raise AttributeError(n)
        return f"stub_{n}"


for n in ("vllm_omni", "vllm_omni.metrics", "vllm_omni.metrics.definitions", "vllm_omni.core", "vllm_omni.core.sched",
          "vllm_omni.core.sched.duplex_stage_work"):
    sys.modules[n] = Stub(n)
sys.modules["vllm_omni.metrics.definitions"].compute_audio_rtf = lambda g, d: g / d


def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[tag] = mod
    spec.loader.exec_module(mod)
    return mod


led = load(os.path.join(sys.argv[1], "vllm_omni/engine/duplex/session/perf_ledger.py"), "led")
spans = load(os.path.join(sys.argv[2], "vllm_omni/benchmarks/duplex_session_metrics.py"), "spans")
total = equal = none_ref = 0
bad, filled = [], []
for d in sys.argv[3:]:
    for f in sorted(glob.glob(f"{d}/*.json")):
        s = json.load(open(f))
        last = max(x["stage_id"] for x in s["stages"])
        now = [0]
        ledger = led.SessionPerfLedger(stages=[(x["stage_id"], x["name"]) for x in s["stages"]], opened_at_ns=0,
                                       max_turns=10**6, clock=lambda now=now: now[0])
        ev, voc = [], []
        for t in s["turns"]:
            for c in t["chunks"]:
                key = (t["epoch"], c["seq"])
                ev.append((c["submitted_ns"], 0, "open", key, t, c))
                work = {w["stage_id"]: w["spans"] for w in c["stage_work"] if w["spans"]}
                for sid, ss in work.items():
                    for a, b in ss:
                        ev.append((a + b, 1, "work", key, sid, (a, b)))
                        if sid == last:
                            voc.append((a, key))
            for p in t["audio"]:
                ev.append((p["emitted_ns"], 2, "audio", None, t, p))
        first = {}
        for at, _, kind, key, x, y in sorted(ev, key=lambda e: e[:2]):
            now[0] = at
            if kind == "open":
                ledger.open_chunk(epoch=key[0], seq=key[1], turn_id=x["turn_id"], turn_seq=0, submitted_ns=at)
            elif kind == "work":
                ledger.record_stage_work([(x, *key, *y)])
            else:
                rid = y["response_id"]
                done = [v for v in voc if v[0] < at and v[1][0] == x["epoch"]]
                ledger.bind_response(epoch=x["epoch"], turn_id=x["turn_id"], response_id=rid)
                ledger.begin_output(max(done)[1] if done else None)
                ledger.record_audio(response_id=rid, duration_ms=y["duration_ms"])
                if y is [p for p in x["audio"] if p["response_id"] == rid][-1]:
                    ledger.end_response(rid)
                ledger.begin_output(None)
                first.setdefault(rid, at)
        got = {p["response_id"]: None if p["submitted_ns"] is None else round((p["emitted_ns"] - p["submitted_ns"]) / 1e6, 3)
               for t in reversed(ledger.snapshot()["turns"]) for p in reversed(t["audio"])}
        for rid in first:
            row = [{"response_id": rid}]
            spans.apply_session_stats_to_request_metrics(row, s)
            ref = row[0]["stats_ttfp_ms"]
            total += 1
            if ref is None:
                none_ref += 1
                filled.append((os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(d)))) + "/" + os.path.basename(f), got[rid]))
            elif got[rid] == ref:
                equal += 1
            else:
                bad.append((d, os.path.basename(f), got[rid], ref))
print(f"responses with audio {total}; equal to the span-based value {equal}; differ {len(bad)}; span-based value withheld {none_ref}")
for b in bad[:20]:
    print("  differ", b)
print("  replayed value where the span-based client withholds:", filled)
