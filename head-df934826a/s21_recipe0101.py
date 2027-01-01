"""#10520 (2027-01-01), 1x H100, vllm/vllm-openai:v0.36.0: the new later-block test on the head and with the penalty window broken two ways, then the recipe's own launch command and curl request."""
import json, os, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
out, H = Path(os.environ["OUT_DIR"]), Path("/opt/vllm-omni")
T, F = "tests/model_executor/models/minicpmo_4_5/test_talker_kstep_feedback.py", "vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_tts.py"
OLD = 'tuple(getattr(model, "_request_codec_history", {}).get(request_id, ())[-HISTORY_WINDOW:])'
print("===== head", (H / "COMMIT").read_text().strip(), flush=True)
def pt(name, root, *args):
    rc = subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q", "-rf", "--tb=line", "-W", "ignore", f"--junitxml={out}/unit-{name}.xml", T, *args], cwd=root, env=dict(os.environ, PYTHONPATH=str(root)))
    print("=====", name, "rc", rc, flush=True)
pt("head", H)
for name, new in (("nowindow", "()"), ("unbounded", OLD.replace("[-HISTORY_WINDOW:]", ""))):
    root = Path("/opt/trees") / name; shutil.copytree(H, root); s = (root / F).read_text(); assert s.count(OLD) == 1; (root / F).write_text(s.replace(OLD, new)); pt(name, root, "-k", "next_turn_chunk_block")
block = re.search(r"```bash\n(vllm serve [^`]*minicpmo_4_5_turn_chunked\.yaml[^`]*)```", (H / "recipes/OpenBMB/MiniCPM-o-4_5.md").read_text()).group(1)
serve, curl = block.split("\n\n"); (out / "recipe.sh").write_text(block)
log = open(out / "server.log", "w"); p = subprocess.Popen(["bash", "-c", "exec " + serve], cwd=H, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=str(H)), start_new_session=True); t0 = time.time()
while time.time() - t0 < 1200 and p.poll() is None:
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=2); break
    except Exception: time.sleep(3)
print("===== ready", round(time.time() - t0), "s rc", p.poll(), flush=True)
t0 = time.time(); c = subprocess.Popen(["bash", "-c", curl.replace("curl -N", "curl -sN")], stdout=subprocess.PIPE, text=True); text, n, first_audio, last_text = "", 0, None, None
for line in c.stdout:
    if not line.startswith("data: {"): continue
    d = json.loads(line[6:]); now = time.time() - t0
    for ch in d.get("choices", []):
        v = (ch.get("delta") or {}).get("content")
        if not v: continue
        if d.get("modality") == "audio": n += 1; first_audio = first_audio or now
        else: text += v; last_text = now
print("===== curl rc", c.wait(), "audio chunks", n, "first audio", first_audio and round(first_audio, 3), "last text", last_text and round(last_text, 3), "|", text[:200], flush=True)
os.killpg(p.pid, 15)
