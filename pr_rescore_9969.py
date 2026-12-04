"""PR all-success per #10432 accuracy arm, as recorded and re-scored with the
empty-reply rule from vllm-project/vllm-omni#9969 (94c2c04b0: an empty
PR_correction reply scores 0 instead of going to the judge). Other PR events
already score 0 on an empty reminder window, so only correction changes.
Also reports the response mix each run recorded. Run from runs/:
python3 -I control/pr_rescore_9969.py"""
import glob
import json

ARMS = [("2x H100 main", "a4-accuracy-ab/accmain"), ("2x H100 branch", "a4-accuracy-ab/acc"),
        ("2x A100 main #1", "a5c-accuracy-repeat-a100/accmain2"), ("2x A100 branch #1", "a5c-accuracy-repeat-a100/acc2"),
        ("2x A100 no-fix", "a5c-accuracy-repeat-a100/accnofix"),
        ("2x A100 main #2", "a6-accuracy-repeat2-a100/accmain3"), ("2x A100 branch #2", "a6-accuracy-repeat2-a100/acc3"),
        ("2x A100 main #3", "a6-accuracy-repeat2-a100/accmain4"), ("2x A100 branch #3", "a6-accuracy-repeat2-a100/acc4")]
tot = {}
for label, path in ARMS:
    ev = glob.glob(path + "/c8/responses/run-*/evaluation")[0]
    n = rec = new = 0
    mixes = set()
    for f in glob.glob(ev + "/PR_*/*.json"):
        if f.endswith(".judge.jsonl"):
            continue
        d = json.load(open(f))
        mixes.add(str((d.get("response_meta") or {}).get("mix")))
        events = d["pr"]["events"]
        n += 1
        rec += bool(d["pr"]["all_success"])
        scores = []
        for e in events:
            s = e.get("success_score")
            if "PR_correction" in f and not (e.get("response_segment") or "").strip():
                s = 0
            scores.append(s)
        new += bool(scores) and all(str(s) == "1" for s in scores)
    arm = "main" if "main" in label else ("no-fix" if "no-fix" in label else "branch")
    t = tot.setdefault(arm, [0, 0, 0])
    t[0] += n; t[1] += rec; t[2] += new
    print(f"{label:20s} PR sessions {n}, all-success recorded {rec}/{n} ({rec/n:.3f}), "
          f"empty correction = 0: {new}/{n} ({new/n:.3f}), mix {sorted(mixes)}")
for arm, (n, rec, new) in tot.items():
    print(f"total {arm:7s} recorded {rec}/{n}, re-scored {new}/{n} ({new/n:.3f})")
