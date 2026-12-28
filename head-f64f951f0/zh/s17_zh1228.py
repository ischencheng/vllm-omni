"""#10520 (2026-12-28), 1x H100: Chinese replies on both turn profiles, same tree. python s17_zh1228.py
8 Chinese prompts at c1 and the same 8, prefixed, at c4 per server; audio kept, transcribed with Whisper large-v3-turbo (zh), character error rate over CJK characters,
digits and latin letters after traditional-to-simplified conversion. -> $OUT_DIR/<arm>/{rows.json,wav/}, $OUT_DIR/zh.json"""
import json, os, re, statistics as st, subprocess, sys, time
from pathlib import Path

subprocess.check_call(["uv", "pip", "install", "-q", "--python", sys.executable, "opencc==1.4.1"])
import opencc  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pc_bench import MODEL, OUT, PORT, wait_ready  # noqa: E402
import s6l_head_ab as ab  # noqa: E402

P = {"medium": ["用大约六十个字解释一下为什么天空是蓝色的。", "用大约六十个字介绍一下水循环。", "给我三条改善睡眠的建议，一共大约六十个字。", "用大约六十个字介绍一下长城。"],
     "long": ["用大约一百五十个字讲一个机器人学画画的故事。", "用大约一百五十个字描述一次逛菜市场的经历。", "用大约一百五十个字解释疫苗是怎么训练免疫系统的。", "用大约一百五十个字介绍一下自行车的历史。"]}
ROOT = Path("/opt/vllm-omni"); COMMIT = (ROOT / "COMMIT").read_text().strip(); t2s = opencc.OpenCC("t2s")
chars = lambda t: re.findall(r"[\u4e00-\u9fff]|[a-z0-9]", t2s.convert(t).lower())


def cer(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
    return d[-1]


res = {"commit": COMMIT}
for arm, cfg in (("turn", "minicpmo_4_5_turn.yaml"), ("chunked", "minicpmo_4_5_turn_chunked.yaml")):
    out = OUT / arm; (out / "wav").mkdir(parents=True); log = open(out / "server.log", "w"); log.write(f"commit {COMMIT}\n"); log.flush()
    proc = subprocess.Popen([sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1", "--port", str(PORT), "--deploy-config",
                             str(ROOT / "vllm_omni/deploy" / cfg), "--trust-remote-code", "--chat-template", str(ROOT / "vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja"),
                             "--chat-template-content-format", "openai"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work", env=dict(os.environ, PYTHONPATH=str(ROOT)))
    rows = []
    try:
        ok, startup = wait_ready(proc, 1800); print(arm, ok, round(startup), flush=True)
        ab.request("热身。" + P["medium"][0])
        for conc, tag in ((1, ""), (4, "第二批。")):
            got, _ = ab.batch([(c, tag + p) for c in P for p in P[c]], conc)
            for r in got:
                pcm, rate = r.pop("_pcm", None), r.pop("_rate", None); r["conc"] = conc; r["wav"] = f"c{conc}-{r['cls']}{r['idx']}.wav"
                if pcm is not None:
                    sf.write(out / "wav" / r["wav"], pcm, rate)
                rows.append(r)
    finally:
        (out / "rows.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False)); os.killpg(proc.pid, 15)
        try:
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            os.killpg(proc.pid, 9)
        log.close(); time.sleep(5)
    res[arm] = rows
from transformers import pipeline  # noqa: E402

asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device=0, dtype=torch.float16)
for arm in ("turn", "chunked"):
    for r in res[arm]:
        r.pop("arrivals", None); r.pop("stage_metrics", None)
        r["asr"] = asr(str(OUT / arm / "wav" / r["wav"]), return_timestamps=True, generate_kwargs={"language": "zh", "task": "transcribe", "condition_on_prev_tokens": False, "temperature": (0.0, 0.2, 0.4, 0.6),
                   "compression_ratio_threshold": 1.35, "logprob_threshold": -1.0})["text"]
        ref, hyp = chars(r.get("text") or ""), chars(r["asr"]); r.update(ref_chars=len(ref), edits=cer(ref, hyp))
    for conc in (1, 4):
        s = [r for r in res[arm] if r["conc"] == conc]
        print(arm, f"c{conc}", "n", len(s), "errors", sum(bool(r.get("error")) for r in s), "CER", round(sum(r["edits"] for r in s) / sum(r["ref_chars"] for r in s), 4), "underrun", max(r.get("underrun_max_s") or 0 for r in s),
              {c: (round(st.median(r["ttfa_s"] for r in s if r["cls"] == c), 3), [r["completion_tokens"] for r in s if r["cls"] == c]) for c in P}, flush=True)
(OUT / "zh.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
for arm in ("turn", "chunked"):
    for r in res[arm]:
        if r["edits"] / max(1, r["ref_chars"]) > .08:
            print("HIGH", arm, r["wav"], r["edits"], r["ref_chars"], r["text"][:160].replace("\n", " "), "|", r["asr"][:160])
