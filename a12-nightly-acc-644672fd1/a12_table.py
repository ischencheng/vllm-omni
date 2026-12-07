"""a12 (2026-12-07): nightly-case accuracy on #10432 after the main merge (644672fd1) and main 62a25c33d, with the
same columns as the 12-06 a7/a8 table. Run from runs/: python3 -I control/a12_table.py"""
import glob
import json

ARMS = [("a7 main (first)", "a7-head-acc1206/qmain"), ("a7 branch", "a7-head-acc1206/qbr"),
        ("a8 branch (first)", "a8-head-acc-rev1206/qbr"), ("a8 main", "a8-head-acc-rev1206/qmain"),
        ("a12 main (after warm-up)", "a12-merged-acc1207/qmain"), ("a12 branch", "a12-merged-acc1207/qbr")]
per = {}
for label, path in ARMS:
    res = json.load(open(glob.glob(path + "/c8/openai-*.json")[0]))
    pr = res["omni_duplex_eval"]["accuracy"]["pr"]
    ev = glob.glob(path + "/c8/responses/run-*/evaluation")[0]
    ok = empty_sessions = ok_with_reply = 0
    for f in glob.glob(ev + "/PR_correction/*.json"):
        d = json.load(open(f))
        events = d["pr"]["events"]
        success = bool(events) and all(str(e.get("success_score")) == "1" for e in events)
        blank = any(not (e.get("response_segment") or "").strip() for e in events)
        ok += success
        empty_sessions += blank
        ok_with_reply += success and not blank
        per.setdefault(path.split("/")[0], {}).setdefault(path.split("/")[1], {})[str(d["id"])] = (success, blank)
    print(f"{label:26s} mean_all_success {round(pr['mean_all_success'] * pr['samples'])}/{pr['samples']}  "
          f"sessions with an empty reply {empty_sessions}  successes with a reply {ok_with_reply}  "
          f"busy RTF mean {res.get('mean_duplex_busy_rtf')}  stall ratio mean {res.get('mean_duplex_stall_ratio')}")
a = per["a12-merged-acc1207"]
both = [k for k in a["qmain"] if k in a["qbr"] and not a["qmain"][k][1] and not a["qbr"][k][1]]
print("a12 samples both arms replied:", len(both), "main", sum(a["qmain"][k][0] for k in both),
      "branch", sum(a["qbr"][k][0] for k in both))
