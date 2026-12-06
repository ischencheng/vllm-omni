"""a7 (2026-12-06): per-sample PR_correction success, main vs branch, nightly question mix.

Usage: python3 -I control/a7_compare.py  (run from runs/)
"""
import glob
import json
import os

ARMS = {"main": "a7-head-acc1206/qmain", "br": "a7-head-acc1206/qbr"}
res, empty, bench = {}, {}, {}
for arm, path in ARMS.items():
    files = glob.glob(path + "/c8/openai-*.json") or glob.glob(path + "/c8/*.json")
    bench[arm] = json.load(open(files[0])) if files else {}
    ev = glob.glob(path + "/c8/responses/run-*/evaluation")[0]
    for task in glob.glob(ev + "/PR_*"):
        for f in glob.glob(task + "/*.json"):
            d = json.load(open(f))
            events = d.get("pr", {}).get("events", [])
            ok = int(bool(events) and all(e.get("success_score") == 1 for e in events))
            key = (os.path.basename(task), str(d["id"]))
            res.setdefault(key, {})[arm] = ok
            blank = [e for e in events if not str(e.get("response") or e.get("model_response") or "").strip()]
            empty.setdefault(arm, 0)
            empty[arm] += int(bool(blank))
keys = sorted(res)
print("samples", len(keys), "both arms", sum(1 for k in keys if len(res[k]) == 2))
for arm in ARMS:
    print(arm, "success", sum(res[k].get(arm, 0) for k in keys), "samples with an empty-reply event", empty.get(arm))
up = [k for k in keys if res[k].get("main") == 0 and res[k].get("br") == 1]
down = [k for k in keys if res[k].get("main") == 1 and res[k].get("br") == 0]
print(f"main->br: gained {len(up)}, lost {len(down)}, flips {len(up) + len(down)}")
print("lost:", down)
print("gained:", up)
for arm in ARMS:
    acc = (bench[arm].get("omni_duplex_eval") or {}).get("accuracy") or {}
    keys_b = [k for k in bench[arm] if "ttfp" in k.lower() or "busy_rtf" in k.lower() or "stall" in k.lower()]
    print(arm, json.dumps({k: bench[arm][k] for k in sorted(keys_b)}, default=str)[:1500])
    print(arm, "pr", json.dumps(acc.get("pr"), default=str)[:400])
