"""#10520 after merging main 62a25c33d (head 3cf7cc1f4, after #11326 consolidated the deploy profiles; vLLM 0.34): turn-chunked first-audio smoke on 1x H100,
c1 and c4, one round. Default max_tokens 320: the replies here are 2-159 tokens, so none stops at the length limit."""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "-L"])
args = ["--arms", "s", "--rounds", "1", "--conc", "1,4", "--base", "minicpmo_4_5_turn.yaml",
        "--stream-base", "minicpmo_4_5_turn_chunked.yaml"]
print(f"===== ttfa_len.py {' '.join(args)}", flush=True)
rc = subprocess.call([sys.executable, os.path.join(here, "ttfa_len.py"), *args])
print(f"===== ttfa_len.py rc {rc}", flush=True)
sys.exit(0)
