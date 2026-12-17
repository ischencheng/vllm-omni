"""#11799 (2026-12-17): the a7/a8 table of the PR body from the head's own ledger.

python3 offline_a7a8_head.py <tree at the head> <runs dir>
Each saved session.stats document of the two 12-06 nightly-case runs is replayed through the tree's SessionPerfLedger in
time order (as ledger_replay.py: submissions, every stage span at its end, each audio piece handled for the chunk whose
last-stage span started last before it, a response ended after its last piece). The replies' server and client append-origin
keys come from the runs' result JSON. Nearest-rank percentiles over every reply with audio.
"""
import collections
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


for n in ("vllm_omni", "vllm_omni.core", "vllm_omni.core.sched", "vllm_omni.core.sched.duplex_stage_work"):
    sys.modules[n] = Stub(n)
spec = importlib.util.spec_from_file_location("led", os.path.join(sys.argv[1], "vllm_omni/engine/duplex/session/perf_ledger.py"))
led = importlib.util.module_from_spec(spec)
sys.modules["led"] = led
spec.loader.exec_module(led)


def replay(s):
    last = max(x["stage_id"] for x in s["stages"])
    now = [0]
    ledger = led.SessionPerfLedger(stages=[(x["stage_id"], x["name"]) for x in s["stages"]], opened_at_ns=0, max_turns=10**6,
                                   clock=lambda: now[0])
    ev, voc = [], []
    for t in s["turns"]:
        for c in t["chunks"]:
            key = (t["epoch"], c["seq"])
            ev.append((c["submitted_ns"], 0, "open", key, t, c))
            for w in c["stage_work"]:
                for a, b in w["spans"]:
                    ev.append((a + b, 1, "work", key, w["stage_id"], (a, b)))
                    if w["stage_id"] == last:
                        voc.append((a, key))
        for p in t["audio"]:
            ev.append((p["emitted_ns"], 2, "audio", None, t, p))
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
    out = {}
    for t in ledger.snapshot()["turns"]:
        for p in t["audio"]:
            if p["submitted_ns"] is not None:
                out.setdefault(p["response_id"], (p["emitted_ns"] - p["submitted_ns"]) / 1e6)
    return out


def pct(v, q):
    v = sorted(v)
    return f"{v[min(len(v) - 1, int(round(q * (len(v) - 1))))]:.0f}"


tot = over = short = low = low_eq = 0
ks = collections.Counter()
print("| run | arm | replies | with the key | stats p50 / p90 / p99 ms | server key p50 / p90 / p99 ms | client key p50 / p99 ms | over 1 s |")
print("|---|---|---|---|---|---|---|---|")
for rd in sorted(d for d in glob.glob(os.path.join(sys.argv[2], "a[78]-*acc*")) if os.path.isdir(d)):
    for arm in ("qmain", "qbr"):
        rows = [r for r in json.load(open(glob.glob(f"{rd}/{arm}/c8/openai-*.json")[0]))["duplex_request_metrics"]]
        got = {}
        for f in glob.glob(f"{rd}/{arm}/c8/stats/*.json"):
            got.update(replay(json.load(open(f))))
        pairs = [(got.get(r["response_id"]), r.get("ttfp_ms"), r.get("client_ttfp_ms")) for r in rows]
        have = [p for p in pairs if p[0] is not None]
        for s, b, _ in have:
            if b is None:
                continue
            tot += 1
            k = round((s - b) / 1000)
            res = abs(s - b - 1000 * k)
            if s > 1000:
                over += 1
                short += k >= 1 and res < 50
                ks[k] += 1
            else:
                low += 1
                low_eq += abs(s - b) < 50
        st, bt, ct = [p[0] for p in have], [p[1] for p in have if p[1] is not None], [p[2] for p in have if p[2] is not None]
        print(f"| {os.path.basename(rd)} | {arm} | {len(rows)} | {len(have)} | " + " / ".join(pct(st, q) for q in (.5, .9, .99)) + " | "
              + " / ".join(pct(bt, q) for q in (.5, .9, .99)) + f" | {pct(ct, .5)} / {pct(ct, .99)} | {sum(v > 1000 for v in st)} |")
print(f"replies {tot}; over 1 s {over}, the server key short by whole periods (within 50 ms) on {short}; periods {dict(sorted(ks.items()))}; "
      f"under 1 s, within 50 ms of the server key {low_eq} of {low}")
