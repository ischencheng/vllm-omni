"""#11799 (2026-12-08): how often the withholding rules change stats_ttfp_ms, on saved raw session.stats.

python3 late_withhold_count.py <new tree> <old tree> <stats dir>...
Per stats dir: final single-response turns, rows with the key on the old head (a9480053d) and on the new
head, and every row whose value changed.
"""

import glob
import importlib.util
import json
import os
import sys
import types

stub = types.ModuleType("vllm_omni.metrics.definitions")
stub.compute_audio_rtf = lambda gen_s, dur_s: gen_s / dur_s
for name in ("vllm_omni", "vllm_omni.metrics"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["vllm_omni.metrics.definitions"] = stub


def load(tree, tag):
    spec = importlib.util.spec_from_file_location(tag, os.path.join(tree, "vllm_omni/benchmarks/duplex_session_metrics.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[tag] = mod
    spec.loader.exec_module(mod)
    return mod


new, old = load(sys.argv[1], "dsm_new"), load(sys.argv[2], "dsm_old")
for label, tree in (("new", sys.argv[1]), ("old", sys.argv[2])):
    sha = os.environ.get(f"TREE_{label.upper()}_SHA") or __import__("subprocess").run(
        ["git", "-C", tree, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"{label} tree: {sha or tree}")
for d in sys.argv[3:]:
    n = have_old = have_new = 0
    changed = []
    for f in sorted(glob.glob(f"{d}/*.json")):
        stats = json.load(open(f))
        rids = [t["response_ids"][0] for t in stats["turns"] if t.get("final") and len(t.get("response_ids") or []) == 1]
        rows_old, rows_new = [{"response_id": r} for r in rids], [{"response_id": r} for r in rids]
        old.apply_session_stats_to_request_metrics(rows_old, stats)
        new.apply_session_stats_to_request_metrics(rows_new, stats)
        for a, b in zip(rows_old, rows_new):
            n += 1
            have_old += a["stats_ttfp_ms"] is not None
            have_new += b["stats_ttfp_ms"] is not None
            if a["stats_ttfp_ms"] != b["stats_ttfp_ms"]:
                changed.append((os.path.basename(f), a["stats_ttfp_ms"], b["stats_ttfp_ms"]))
    print(f"{d}: final single-response turns {n}, key on old head {have_old}, on new head {have_new}, changed {changed}")
