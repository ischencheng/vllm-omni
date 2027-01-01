"""#11687 (2027-01-01), 1x H100, vllm/vllm-openai:v0.36.0: the prefilled requests of pf4_prefill_0101.py on the branch with the Thinker draft off.

python pf5_nodraft_0101.py
nodraft: /opt/vllm-omni with an overlay on its minicpmo_4_5_turn.yaml that sets CUDA stage 0 `speculative_config: null`, so the Thinker keeps prefix caching and also
caches its output rows (stage-output cache) instead of reusing native KV alone. Same 19 requests, scoring and output files as pf4_prefill_0101.py. First the head's prefix-hit, window-carry, scheduler-streaming and bridge tests.
"""
import os
import subprocess
import sys
from pathlib import Path

M = "tests/model_executor"
print("===== unit", Path("/opt/vllm-omni/COMMIT").read_text().strip(), flush=True)
rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", "-W", "ignore", "-n", "6", f"--junitxml={os.environ['OUT_DIR']}/unit-head.xml",
                      "tests/core/sched/test_minicpmo_terminal_prefix_hit.py", "tests/core/sched/test_omni_ar_scheduler_streaming.py", f"{M}/models/minicpmo_4_5/duplex/test_barge_in_window_carry.py",
                      f"{M}/models/minicpmo_4_5/duplex/test_window_wiring.py", f"{M}/stage_input_processors/test_minicpmo_4_5_omni.py"], cwd="/opt/vllm-omni", env=dict(os.environ, PYTHONPATH="/opt/vllm-omni"))
print("===== unit rc", rc, flush=True)

D = Path("/opt/vllm-omni/vllm_omni/deploy")
(D / "pf5_nodraft.yaml").write_text("base_config: minicpmo_4_5_turn.yaml\n\nplatforms:\n  cuda:\n    stages:\n      - stage_id: 0\n        speculative_config: null\n")
src = (Path(__file__).resolve().parent / "pf4_prefill_0101.py").read_text()
a, b = '{"duplex": "minicpmo_4_5.yaml",', '"chunked": FIX}[arm]'
assert src.count(a) == src.count(b) == 1
sys.argv = [sys.argv[0], "--arms", "nodraft"]
exec(compile(src.replace(a, '{"nodraft": "pf5_nodraft.yaml", "duplex": "minicpmo_4_5.yaml",').replace(b, '"chunked": FIX, "nodraft": FIX}[arm]'), "pf4_prefill_0101.py", "exec"))
