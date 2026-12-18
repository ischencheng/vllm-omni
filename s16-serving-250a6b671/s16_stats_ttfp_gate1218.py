"""2026-12-18, 1x H100, vLLM 0.35.0: #11799 head 250a6b671 (the speak-open record gated on supports_speak_open_stats; main
2a9492a57 merged in). br@8:24+16:48: server code unmodified, only the bench client dumps stats, soundtrack mix, c8 then c16."""

import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
subprocess.call(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"])
rc = subprocess.call([sys.executable, os.path.join(here, "audit5.py"), "--phases", "br@8:24+16:48"])
print("===== audit5 rc", rc, flush=True)
sys.exit(0)
