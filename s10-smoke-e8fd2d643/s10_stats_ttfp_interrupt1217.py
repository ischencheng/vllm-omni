"""2026-12-17, 1x H100, vLLM 0.35.0: #11799 with main c4f4058c0 merged in.
br@1:8+8:24    the s9 smoke on the final head (soundtrack mix, no interruption)
ibr@1:6+8:24   nightly PR_correction ids, question mix; the bench client interrupts up to 2 replies per session at their
               2nd audio delta (response.cancel, then output_audio_buffer.clear)
ipre@1:6+8:24  the same interruptions on the merge commit before the resident-interruption fix"""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit4.py"), "--phases", "br@1:8+8:24,ibr@1:6+8:24,ipre@1:6+8:24"])
print("===== audit4 rc", rc, flush=True)
sys.exit(0)
