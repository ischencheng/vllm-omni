"""2026-12-17, 1x H100, vLLM 0.35.0: #11799 head 4383d37d2 (main c4f4058c0 merged in).
br@1:8+8:24   the nightly-id smoke on the head (soundtrack mix, no interruption); server code unmodified, only the bench client dumps stats
rsh@8:48      48 nightly PR_correction ids, question mix, each clip streamed twice in one session; the first reply is
              interrupted at its 2nd audio delta (even ids response.cancel, odd ids output_audio_buffer.clear). Each audio
              piece also carries dbg_submitted_ns, the value without the interruption handling (apply_debug_shadow1217.py)."""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit4.py"), "--phases", "br@1:8+8:24,rsh@8:48"])
print("===== audit4 rc", rc, flush=True)
sys.exit(0)
