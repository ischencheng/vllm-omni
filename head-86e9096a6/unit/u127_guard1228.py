"""2026-12-28 (CPU, vllm/vllm-openai:v0.36.0): tests/engine/ without duplex/ and tests/core/sched/ etc. on the #10520 head in COMMIT, then the new regression tests with the
line each one guards undone in a copy: the finished-request check before the terminal update, the opt-in read from the stage metadata, the sum over segments."""
import os, shutil, subprocess, sys
from pathlib import Path

out, root = Path(os.environ["OUT_DIR"]), Path("/opt/vllm-omni")
B, O = "tests/engine/test_orchestrator_stage_input_bridge.py", "tests/engine/test_output_processor.py"


def run(tree, name, *args, n=0):
    p = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", *(["-n", str(n)] if n else []), f"--junitxml={out}/{name}.xml", *args],
                       cwd=tree, env=dict(os.environ, PYTHONPATH=str(tree)), capture_output=True, text=True)
    (out / f"{name}.txt").write_text(p.stdout[-20000:])
    print("=====", name, "rc", p.returncode, *[l[:220] for l in p.stdout.splitlines() if l.startswith("FAILED") and n == 0], p.stdout.strip().splitlines()[-1], sep="\n  ", flush=True)


run(root, "new-tests-head", B, O)
MUT = {"terminal-check": ("vllm_omni/engine/orchestrator.py", "if finished and self.request_states.get(req_id) is req_state:", "if finished:"),
       "metadata": ("vllm_omni/engine/orchestrator.py", "processor = self.stage_metadata[next_logical].custom_process_input_func", 'processor = getattr(self.stage_pools[next_logical].stage_client, "custom_process_input_func", None)'),
       "segment-sum": ("vllm_omni/outputs/output_processor.py", "total = record.get(_FINISHED_SEGMENT_TOKENS, 0) + count", "total = count")}
for name, (f, a, b) in MUT.items():
    t = Path("/work") / name; shutil.copytree(root, t, symlinks=True, ignore=shutil.ignore_patterns("node_modules", ".git"))
    s = (t / f).read_text(); assert s.count(a) == 1, name; (t / f).write_text(s.replace(a, b)); run(t, f"undo-{name}", B, O)
run(root, "engine", "tests/engine/", "--ignore=tests/engine/duplex", n=8)
