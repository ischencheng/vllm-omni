"""2026-12-17, 1x H100, vLLM 0.35.0: #11799, replies that follow a client interruption.
rbr@8:24   the branch (e8fd2d643), nightly PR_correction ids, question mix, each clip streamed twice in one session: the
           first reply is interrupted at its 2nd audio delta (even ids response.cancel, odd ids output_audio_buffer.clear),
           the second asking of the question gets the follow-up reply
rpre@8:24  the same on the merge commit before the resident-interruption fix (3b0c971c4)"""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit4.py"), "--phases", "rbr@8:24,rpre@8:24"])
print("===== audit4 rc", rc, flush=True)
sys.exit(0)
