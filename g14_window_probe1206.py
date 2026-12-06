"""2026-12-06, 1x H100, vLLM 0.34.0: which codec penalty window the first K-step step of each native duplex condition
uses, on main 499375393 (per-frame K-step loop) and on #10432 head e9f9b0178 (fused bank), turn starts marked.

Both trees carry apply_dbg_window.py (log-only). audit.py phases main then br, 8 sessions at c1 each, nightly C8 ids,
soundtrack mix. The [dbgwin] lines are copied to $OUT_DIR/<arm>-dbgwin.txt.
"""

import os
import subprocess
import sys
from pathlib import Path

here = os.path.dirname(os.path.abspath(__file__))
out = Path(os.environ.get("OUT_DIR", "."))
rc = subprocess.call([sys.executable, os.path.join(here, "audit.py"), "--phases", "main@1:8,br@1:8"])
print("===== audit rc", rc, flush=True)
for arm in ("main", "br"):
    log = out / arm / "server.log"
    lines = [ln for ln in log.read_text(errors="replace").splitlines() if "[dbgwin]" in ln] if log.exists() else []
    (out / f"{arm}-dbgwin.txt").write_text("\n".join(lines) + "\n")
    print(f"===== {arm}: {len(lines)} dbgwin lines", flush=True)
sys.exit(0)
