"""2026-12-18, 1x H100, vLLM 0.35.0: #11799 with the per-turn speak-open record (main 2a9492a57 merged in).
sh@8:24+16:48  tree 2f501e97b (both the per-turn speak_open_ns and the earlier per-piece submitted_ns), soundtrack mix,
               no interruption, c8 then c16 (16 of 16 session slots)
rsh@8:24       same tree, 24 nightly PR_correction ids, question mix, each clip streamed twice in one session, the first
               reply interrupted at its 2nd audio delta
br@8:24+16:48  head 990ca4bb5 (server code unmodified, only the bench client dumps stats), soundtrack mix, c8 then c16."""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit5.py"), "--phases", "sh@8:24+16:48,rsh@8:24,br@8:24+16:48"])
print("===== audit5 rc", rc, flush=True)
sys.exit(0)
