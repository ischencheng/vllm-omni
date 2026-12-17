"""2026-12-17, 1x H100, vLLM 0.35.0: #11799 head dca7ef3bc (main c4f4058c0 merged in).
br@8:24+16:48  soundtrack mix, no interruption, c8 then c16 (16 of 16 session slots); server code unmodified, only the bench client
               dumps stats
rsh@8:24       24 nightly PR_correction ids, question mix, each clip streamed twice in one session, the first reply
               interrupted at its 2nd audio delta; each audio piece also carries dbg_submitted_ns (apply_debug_shadow1217.py)."""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit4.py"), "--phases", "br@8:24+16:48,rsh@8:24"])
print("===== audit4 rc", rc, flush=True)
sys.exit(0)
