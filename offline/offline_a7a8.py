"""B1 offline check (2026-12-07): run the branch's apply_session_stats_to_request_metrics on the 12-06 a7/a8
runs (2x A100, nightly Omni-DuplexEval case, c8) and compare the new stats_ttfp_ms with the bench's ttfp_ms /
client_ttfp_ms and with ledger.py's first-PCM definition (first chunk with Talker work -> first audio piece).

python3 offline_a7a8.py <branch worktree> <runs dir>
"""

import glob
import importlib.util
import json
import os
import statistics
import sys
import types

tree, runs = sys.argv[1], sys.argv[2]
stub = types.ModuleType("vllm_omni.metrics.definitions")
stub.compute_audio_rtf = lambda gen_s, dur_s: gen_s / dur_s
for name in ("vllm_omni", "vllm_omni.metrics"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["vllm_omni.metrics.definitions"] = stub
print("tree:", __import__("subprocess").run(["git", "-C", tree, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip())
spec = importlib.util.spec_from_file_location("dsm", os.path.join(tree, "vllm_omni/benchmarks/duplex_session_metrics.py"))
dsm = importlib.util.module_from_spec(spec)
sys.modules["dsm"] = dsm
spec.loader.exec_module(dsm)


def ledger_first_pcm(stats, response_id):
    for turn in stats["turns"]:
        if response_id not in (turn.get("response_ids") or []):
            continue
        chunks = sorted(turn.get("chunks") or [], key=lambda c: c["submitted_ns"])
        speaking = [c for c in chunks if any(w["stage_id"] == 1 and w.get("spans") for w in c.get("stage_work") or [])]
        audio = sorted(turn.get("audio") or [], key=lambda a: a["emitted_ns"])
        if speaking and audio:
            return (audio[0]["emitted_ns"] - speaking[0]["submitted_ns"]) / 1e6
    return None


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))] if values else None


print("| run | arm | rows | stats_ttfp rows | = ledger first PCM | stats p50 / p90 / p99 ms | bench ttfp p50 / p90 / p99 ms "
      "| client ttfp p50 / p99 ms | stats > 1 s | (stats - bench) within 50 ms of a whole second |")
print("|---|---|---|---|---|---|---|---|---|---|")
for run_dir in sorted(glob.glob(os.path.join(runs, "a[78]-*acc*"))):
    for arm in ("qmain", "qbr"):
        files = glob.glob(os.path.join(run_dir, arm, "c8", "openai-*.json"))
        if not files:
            continue
        rows = json.load(open(files[0]))["duplex_request_metrics"]
        by_session = {}
        for row in rows:
            by_session.setdefault(row["session_id"], []).append(dict(row))
        out = []
        for sid, srows in by_session.items():
            path = os.path.join(run_dir, arm, "c8", "stats", f"{sid}.json")
            if not os.path.exists(path):
                continue
            stats = json.load(open(path))
            for r in srows:
                r.pop("stats_ttfp_ms", None)
            dsm.apply_session_stats_to_request_metrics(srows, stats)
            for r in srows:
                r["_ledger"] = ledger_first_pcm(stats, r["response_id"])
            out.extend(srows)
        got = [r for r in out if isinstance(r.get("stats_ttfp_ms"), float)]
        same = sum(1 for r in got if r["_ledger"] is not None and abs(r["_ledger"] - r["stats_ttfp_ms"]) < 0.01)
        bench = [r for r in got if isinstance(r.get("ttfp_ms"), float)]
        wrap = sum(1 for r in bench if abs(((r["stats_ttfp_ms"] - r["ttfp_ms"]) + 500) % 1000 - 500) < 50)
        st = [r["stats_ttfp_ms"] for r in got]
        bt = [r["ttfp_ms"] for r in bench]
        ct = [r["client_ttfp_ms"] for r in got if isinstance(r.get("client_ttfp_ms"), float)]
        fmt = lambda v: "/".join(f"{pct(v, q):.0f}" for q in (0.5, 0.9, 0.99)) if v else "-"
        print(f"| {os.path.basename(run_dir)} | {arm} | {len(out)} | {len(got)} | {same} | {fmt(st)} | {fmt(bt)} | "
              f"{pct(ct, 0.5):.0f} / {pct(ct, 0.99):.0f} | {sum(1 for v in st if v > 1000)} | {wrap}/{len(bench)} |")
