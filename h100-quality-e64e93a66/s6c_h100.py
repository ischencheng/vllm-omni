"""#10520 on 1x H100, 2026-11-18, head e64e93a66: first audio vs reply length (c1, c4), then WER,
default turn (k) vs turn-chunked (s), one server per arm in the same container."""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "-L"])
for script, args in (
    ("ttfa_len.py", ["--arms", "s,k", "--rounds", "2", "--conc", "1,4", "--base", "minicpmo_4_5_turn.yaml",
                     "--stream-base", "minicpmo_4_5_turn_chunked.yaml"]),
    ("quality_ab.py", ["--arms", "k,s", "--repeats", "1", "--stream-base", "minicpmo_4_5_turn_chunked.yaml"]),
):
    print(f"===== {script} {' '.join(args)}", flush=True)
    rc = subprocess.call([sys.executable, os.path.join(here, script), *args])
    print(f"===== {script} rc {rc}", flush=True)
sys.exit(0)
