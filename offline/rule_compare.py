"""Compare the branch's stats_ttfp_ms (epoch-wide speak-open rule) with the bound-turn rule (first chunk of the
response's own turn with Talker work -> first audio piece) on stored runs.

python3 rule_compare.py <branch worktree> <run dir>...   (each run dir holds <arm>/c*/openai-*.json and stats/)
"""
import glob
import importlib.util
import json
import os
import sys
import types

tree, run_dirs = sys.argv[1], sys.argv[2:]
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


def bound_turn_rule(stats, rid):
    for t in stats["turns"]:
        if rid in (t.get("response_ids") or []):
            if not t.get("final") or len(t["response_ids"]) != 1:
                return None
            ch = sorted(t["chunks"], key=lambda c: c["submitted_ns"])
            sp = [c for c in ch if any(w["stage_id"] == 1 and w.get("spans") for w in c.get("stage_work") or [])]
            au = sorted(a["emitted_ns"] for a in t.get("audio") or [] if a["response_id"] == rid)
            if sp and au and au[0] >= sp[0]["submitted_ns"]:
                return round((au[0] - sp[0]["submitted_ns"]) / 1e6, 3)
            return None
    return None


for rd in run_dirs:
    for res in sorted(glob.glob(os.path.join(rd, "*", "c*", "openai-*.json"))):
        cdir = os.path.dirname(res)
        rows = json.load(open(res))["duplex_request_metrics"]
        same = changed = gained = lost = both_none = 0
        notes = []
        for r in rows:
            key = r["session_id"] if os.path.exists(os.path.join(cdir, "stats", f"{r['session_id']}.json")) else r["sample_id"]
            stats = json.load(open(os.path.join(cdir, "stats", f"{key}.json")))
            row = {"response_id": r["response_id"]}
            dsm.apply_session_stats_to_request_metrics([row], stats)
            new, old = row["stats_ttfp_ms"], bound_turn_rule(stats, r["response_id"])
            if new is None and old is None:
                both_none += 1
            elif new is None:
                lost += 1
                notes.append(f"lost {key} old {old}")
            elif old is None:
                gained += 1
                notes.append(f"gained {key} new {new} server {round(r.get('ttfp_ms') or -1, 1)}")
            elif abs(new - old) < 0.01:
                same += 1
            else:
                changed += 1
                notes.append(f"changed {key} old {old} new {new} server {round(r.get('ttfp_ms') or -1, 1)}")
        print(f"{os.path.relpath(cdir, rd)} in {os.path.basename(rd)}: rows {len(rows)} same {same} changed {changed} "
              f"gained {gained} lost {lost} none {both_none}")
        for n in notes:
            print("   ", n)
