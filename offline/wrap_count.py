"""Count, on the 12-06 a7/a8 runs, how the server TTFP key relates to the branch's stats_ttfp_ms per reply.

python3 wrap_count.py <branch worktree> <runs dir>
"""
import collections
import glob
import importlib.util
import json
import os
import sys
import types

tree, runs = sys.argv[1], sys.argv[2]
stub = types.ModuleType("vllm_omni.metrics.definitions")
stub.compute_audio_rtf = lambda a, b: a / b
for n in ("vllm_omni", "vllm_omni.metrics"):
    sys.modules.setdefault(n, types.ModuleType(n))
sys.modules["vllm_omni.metrics.definitions"] = stub
print("tree:", __import__("subprocess").run(["git", "-C", tree, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip())
spec = importlib.util.spec_from_file_location("dsm", os.path.join(tree, "vllm_omni/benchmarks/duplex_session_metrics.py"))
dsm = importlib.util.module_from_spec(spec)
sys.modules["dsm"] = dsm
spec.loader.exec_module(dsm)
tot = over = over_short = under_eq = 0
ks = collections.Counter()
for rd in sorted(d for d in glob.glob(os.path.join(runs, "a[78]-*acc*")) if os.path.isdir(d)):
    for arm in ("qmain", "qbr"):
        rows = json.load(open(glob.glob(f"{rd}/{arm}/c8/openai-*.json")[0]))["duplex_request_metrics"]
        by = {}
        for r in rows:
            by.setdefault(r["session_id"], []).append(dict(r))
        for sid, srows in by.items():
            dsm.apply_session_stats_to_request_metrics(srows, json.load(open(f"{rd}/{arm}/c8/stats/{sid}.json")))
            for r in srows:
                s, b = r.get("stats_ttfp_ms"), r.get("ttfp_ms")
                if s is None or b is None:
                    continue
                tot += 1
                k = round((s - b) / 1000)
                res = abs(s - b - 1000 * k)
                if s > 1000:
                    over += 1
                    over_short += k >= 1 and res < 50
                    ks[k] += 1
                else:
                    under_eq += abs(s - b) < 50
print(f"replies {tot}; over 1 s by the stats {over}, of which the server key reads short by >=1 whole period "
      f"(residue < 50 ms) {over_short}; whole periods short: {dict(sorted(ks.items()))}; "
      f"under 1 s and within 50 ms of the server key {under_eq} of {tot - over}")
