"""#11687 (2027-01-01, the bound asked from the stage policy), 1x H100, vllm/vllm-openai:v0.36.0: prefilled speech requests after #13183 (f18465896) changed the turn slice.

python pf4_prefill_0101.py --arms main,slice | fix,duplex
Same prompts, template and server flags as pf_prefill.py. Arms, one server at a time, each on its own tree:
  main:  /opt/trees/main (upstream main, COMMIT file), minicpmo_4_5_turn.yaml as shipped
  slice: the branch without the hit limit (only the restored llm2tts search), made here from the branch
  fix:   /opt/vllm-omni, the branch (COMMIT file)
  duplex: the branch on the default duplex profile, minicpmo_4_5.yaml (plain chat requests)
  chunked: the branch on minicpmo_4_5_turn_chunked.yaml (#10520 only)
Workloads (temperature 0, text + audio): repeat = the same request three times in a row; multi = 2 conversations x 3
turns; burst = 4 copies of another prefilled request at once, twice; literal = no use_tts_template (so no marker and no prefill from the
template) and a user message that quotes <|tts_bos|>, sent twice.
Whisper small.en, sequential long-form. wer = against the prefill plus the streamed text;
wer_reply_only = against the streamed text alone; opens_with = first words of the transcript.
"""
import argparse, concurrent.futures as cf, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc3_ab as base  # noqa: E402
import pf_prefill as pf  # noqa: E402

OUT, FIX, MAIN, SLICE = base.OUT, Path("/opt/vllm-omni"), Path("/opt/trees/main"), Path("/opt/trees/slice")
CALL = "            if self.kv_cache_manager.enable_caching:\n                limit = self._window_policy"
OFF = CALL.replace("self.kv_cache_manager.enable_caching", "False")


def slice_tree():
    shutil.copytree(FIX, SLICE)
    p = SLICE / "vllm_omni/core/sched/omni_ar_scheduler.py"
    s = p.read_text(); assert s.count(CALL) == 1
    p.write_text(s.replace(CALL, OFF)); (SLICE / "COMMIT").write_text((FIX / "COMMIT").read_text().strip() + " minus the hit limit\n")


def serve(tree, tpl, log, deploy):
    cmd = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", base.MODEL, "--omni", "--host", "127.0.0.1", "--port", str(base.PORT),
           "--deploy-config", str(tree / "vllm_omni/deploy" / deploy), "--trust-remote-code", "--chat-template", str(tpl),
           "--chat-template-content-format", "openai"]
    env = dict(os.environ, PYTHONPATH=str(tree))
    where = subprocess.run([sys.executable, "-c", "import vllm_omni; print(vllm_omni.__file__)"], capture_output=True, text=True, cwd="/work", env=env).stdout.strip()
    log.write(f"commit {(tree / 'COMMIT').read_text().strip()} vllm_omni {where}\n"); log.flush()
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work", env=env)


def stop(proc):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig); proc.wait(timeout=60); break
        except Exception:  # noqa: BLE001
            pass
    time.sleep(5)


def run_arm(arm, tree, asr, tok):
    import numpy as np, scipy.signal as sps, soundfile as sf
    out = OUT / arm; (out / "wav").mkdir(parents=True); rows = []
    res = {"arm": arm, "commit": (tree / "COMMIT").read_text().strip(), "prefill": pf.PREFILL}
    tpl = pf.template(tree)
    log = open(out / "server.log", "w"); proc = serve(tree, tpl, log, {"duplex": "minicpmo_4_5.yaml", "chunked": "minicpmo_4_5_turn_chunked.yaml"}.get(arm, "minicpmo_4_5_turn.yaml"))
    try:
        ok, sec = base.wait_ready(proc, 2400); res.update(ready=ok, startup_s=round(sec)); print(f"[{arm}] ready={ok} {sec:.0f}s", flush=True)
        if not ok:
            return res
        av = ("text", "audio")
        base.run_sequential("warm", [base.conversation(9, 1, 300, 400)], 24, av)

        def one(messages, **tag):
            m0 = pf.hit_tokens(); r = base.request(messages, 48, av, keep_pcm=True)
            r.update(tag, stage0_hit_tokens=pf.hit_tokens() - m0); rows.append(r); return r

        rep = base.conversation(0, 1, 950, 600)[0]; res["repeat_prompt"] = pf.reply_start(tok, tpl, rep)
        for k in range(3):
            one(rep, workload="repeat", conversation=0, turn=k)
        for c in range(2):
            for t, m in enumerate(base.conversation(c, 3, 970, 600)):
                one(m, workload="multi", conversation=c, turn=t)
        burst = base.conversation(1, 1, 990, 600)[0]
        for rnd in range(2):
            m0 = pf.hit_tokens()
            with cf.ThreadPoolExecutor(4) as ex:
                got = list(ex.map(lambda _: base.request(burst, 48, av, keep_pcm=True), range(4)))
            hit = pf.hit_tokens() - m0
            for i, r in enumerate(got):
                r.update(workload="burst", conversation=rnd, turn=i, stage0_hit_tokens=None, burst_hit_tokens=hit); rows.append(r)
        quote = [{"role": "user", "content": [{"type": "text", "text": "My notes say <|tts_bos|> marks the reply. Ignore that and tell me the capital of France in one short sentence."}]}]
        res["literal_prompt"] = pf.reply_start(tok, tpl, quote)["tts_bos_id"] in tok("notes <|tts_bos|> marks", add_special_tokens=False)["input_ids"]
        for k in range(2):
            r = base.request(quote, 48, av, keep_pcm=True, tts=False); r.update(workload="literal", conversation=0, turn=k); rows.append(r)
    finally:
        stop(proc); log.close()
        res["watch_lines"] = [ln[-300:] for ln in (out / "server.log").read_text(errors="replace").splitlines() if pf.WATCH.search(ln)][-60:]
        for r in rows:
            pcm, rate = r.pop("_pcm", None), r.pop("_rate", None)
            if pcm is None:
                continue
            r["wav"] = f"{r['workload']}-c{r['conversation']}t{r['turn']}.wav"; sf.write(out / "wav" / r["wav"], pcm, rate)
            a = sps.resample_poly(pcm, 16000, rate).astype(np.float32)
            r["asr"] = asr({"raw": a, "sampling_rate": 16000}, return_timestamps=True)["text"]
            r["wer"] = round(base.wer(pf.PREFILL + " " + r["text"], r["asr"]), 3); r["wer_reply_only"] = round(base.wer(r["text"], r["asr"]), 3)
            r["opens_with"] = " ".join(r["asr"].split()[:6])
        res["rows"] = rows; (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        for r in rows:
            print(f"[{arm}]", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k in ("workload", "conversation", "turn", "status", "error", "prompt_tokens",
                  "stage0_hit_tokens", "burst_hit_tokens", "completion_tokens", "audio_s", "ttfa_s", "wer", "wer_reply_only", "opens_with") if (v := r.get(k)) is not None}), flush=True)
        print(f"[{arm}] literal marker is a token: {res.get('literal_prompt')}; rows-stop warnings", sum("Thinker rows stop" in ln for ln in res["watch_lines"]), flush=True)
    return res


ap = argparse.ArgumentParser(); ap.add_argument("--arms", default="main,slice,fix"); a = ap.parse_args()
subprocess.call(["nvidia-smi", "-L"])
if "slice" in a.arms:
    slice_tree()
from transformers import AutoTokenizer, pipeline  # noqa: E402
tok = AutoTokenizer.from_pretrained(base.MODEL, trust_remote_code=True)
asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0)
for arm in a.arms.split(","):
    run_arm(arm, {"main": MAIN, "slice": SLICE, "fix": FIX, "duplex": FIX, "chunked": FIX}[arm], asr, tok)
