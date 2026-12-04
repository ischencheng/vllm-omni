"""RTD content/temporal and PR all-success for every #10432 accuracy arm. Run from runs/: python3 -I control/acc_table.py"""
import glob
import json

ARMS = [
    ("2x H100 main", "a4-accuracy-ab/accmain"), ("2x H100 branch", "a4-accuracy-ab/acc"),
    ("2x A100 main", "a5c-accuracy-repeat-a100/accmain2"), ("2x A100 branch", "a5c-accuracy-repeat-a100/acc2"),
    ("2x A100 branch no-fix", "a5c-accuracy-repeat-a100/accnofix"),
    ("2x A100 main #3", "a6-accuracy-repeat2-a100/accmain3"), ("2x A100 branch #3", "a6-accuracy-repeat2-a100/acc3"),
    ("2x A100 main #4", "a6-accuracy-repeat2-a100/accmain4"), ("2x A100 branch #4", "a6-accuracy-repeat2-a100/acc4"),
]
for label, path in ARMS:
    files = glob.glob(path + "/c8/openai-*.json")
    if not files:
        print(f"{label}: missing")
        continue
    acc = json.load(open(files[0]))["omni_duplex_eval"]["accuracy"]
    pr = acc["pr"]["mean_all_success"]
    print(f"{label:24s} RTD content {acc['rtd']['mean_content_score']:.2f}  temporal {acc['rtd']['mean_avg_temporal_score']:.2f}"
          f"  PR all-success {pr:.3f} ({round(pr * 36)}/36)")
