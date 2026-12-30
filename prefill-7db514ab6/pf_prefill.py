"""#11687 follow-up (2026-12-08): repeated speech requests whose template puts assistant text after <|tts_bos|>.

python pf_prefill.py [--arms prefix,fix]
-> $OUT_DIR/<arm>/{server.log,results.json,wav/*.wav}; $OUT_DIR/summary.json

Arms, one server at a time in one container, each on its own tree (PYTHONPATH) with that tree's
minicpmo_4_5_turn.yaml as shipped (stage-0 prefix cache on, ngram drafts):
  prefix: /opt/trees/prefix, the #11687 branch merged with main before the fix (01eebda7e).
  fix:    /opt/vllm-omni, the fix (9ac6adb5a).
Chat template: minicpmo45_native.jinja with a fixed assistant prefill after <|tts_bos|> (linyueqian's case).
Workloads (temperature 0, text + audio):
  repeat: the same one-turn request three times in a row (the 2nd and 3rd can hit past <|tts_bos|>).
  multi:  2 conversations x 3 turns, sequential (later turns hit on the history).
Each reply's audio is transcribed with Whisper small.en; the reference is the prefill plus the streamed text.
The prompt is rendered with the same template to find the reply start, and the server log is scanned for
"Thinker rows stop" warnings.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc3_ab as base  # noqa: E402

OUT = base.OUT
TREES = {"prefix": Path("/opt/trees/prefix"), "fix": Path("/opt/vllm-omni")}
PREFILL = os.environ.get("PF_PREFILL") or (
    "Sure, I can help with that. I will keep the answer short and use plain words, so that it stays easy to "
    "follow when it is read out loud. I will start with the main point, then give one or two details that "
    "matter, and I will leave out anything that is not needed to answer the question you asked. Here it is."
)
WATCH = re.compile(r"(?i)Thinker rows stop at token|FINISHED_ERROR|row ledger|traceback|exception")


def template(tree):
    src = (tree / "vllm_omni" / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja").read_text()
    marker = "{{- '<|tts_bos|>' }}"
    assert src.count(marker) == 1
    path = Path("/work") / f"prefill_{tree.name}.jinja"
    path.write_text(src.replace(marker, marker + "{{- '" + PREFILL + "' }}"))
    return path


def reply_start(tok, tpl, messages):
    flat = [{"role": m["role"], "content": m["content"] if isinstance(m["content"], str)
             else "".join(p["text"] for p in m["content"])} for m in messages]
    text = tpl_text = tok.apply_chat_template(flat, chat_template=tpl.read_text(), add_generation_prompt=True,
                                              tokenize=False, enable_thinking=False, use_tts_template=True)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    bos = tok.convert_tokens_to_ids("<|tts_bos|>")
    hits = [i for i, t in enumerate(ids) if t == bos]
    return {"prompt_tokens_rendered": len(ids), "reply_start": hits[-1] + 1 if hits else None, "tts_bos_id": bos,
            "prompt_tail": tpl_text[-160:]}


def metric_lines():
    try:
        text = requests.get(f"http://127.0.0.1:{base.PORT}/metrics", timeout=10).text
    except requests.RequestException as e:
        return [f"error {e!r}"]
    return [ln for ln in text.splitlines() if not ln.startswith("#") and re.search(r"prefix_cache|spec_decode", ln)]


def hit_tokens():
    """Stage-0 prefix_cache_hits_total (tokens) from /metrics; -1 when absent."""
    total = -1.0
    for ln in metric_lines():
        if ln.startswith("vllm:prefix_cache_hits_total") and ('stage="0"' in ln or "stage_id=\"0\"" in ln):
            total = max(total, 0.0) + float(ln.rsplit(" ", 1)[1])
    return total


def finish(rows, out, asr, name_of):
    import numpy as np
    import scipy.signal as sps
    import soundfile as sf

    for r in rows:
        pcm, rate = r.pop("_pcm", None), r.pop("_rate", None)
        r["reference"] = PREFILL + " " + r.get("text", "")
        if pcm is None:
            continue
        name = name_of(r)
        sf.write(out / "wav" / name, pcm, rate)
        r["wav"] = name
        audio16 = sps.resample_poly(pcm, 16000, rate).astype(np.float32) if rate != 16000 else pcm
        r["asr"] = asr({"raw": audio16, "sampling_rate": 16000})["text"]
        r["wer"] = round(base.wer(r["reference"], r["asr"]), 4)


def run_arm(arm, args, asr, tok):
    tree = TREES[arm]
    out = OUT / arm
    (out / "wav").mkdir(parents=True, exist_ok=True)
    tpl = template(tree)
    deploy = tree / "vllm_omni" / "deploy" / "minicpmo_4_5_turn.yaml"
    cmd = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", base.MODEL, "--omni", "--host",
           "127.0.0.1", "--port", str(base.PORT), "--deploy-config", str(deploy), "--trust-remote-code",
           "--chat-template", str(tpl), "--chat-template-content-format", "openai"]
    env = dict(os.environ, PYTHONPATH=str(tree))
    log_path = out / "server.log"
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work", env=env)
    result = {"arm": arm, "tree": str(tree), "prefill": PREFILL}
    try:
        ok, startup = base.wait_ready(proc, args.startup_timeout)
        result.update(ready=ok, startup_s=round(startup))
        print(f"[{arm}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            return result
        base.run_sequential("warm", [base.conversation(9, 1, 300, 400)], 24, ("text", "audio"))
        rows = []
        repeat = base.conversation(0, 1, 950, args.words)[0]
        result["repeat_prompt"] = reply_start(tok, tpl, repeat)
        before = metric_lines()
        for k in range(3):
            m0 = hit_tokens()
            r = base.request(repeat, args.max_tokens, ("text", "audio"), keep_pcm=True)
            r.update(workload="repeat", conversation=0, turn=k, stage0_hit_tokens=hit_tokens() - m0)
            rows.append(r)
        result["repeat_metrics"] = {"before": before, "after": metric_lines()}
        convs = [base.conversation(c, 3, 970, args.words) for c in range(2)]
        result["multi_prompts"] = [[reply_start(tok, tpl, m) for m in conv] for conv in convs]
        for c, conv in enumerate(convs):
            for t, messages in enumerate(conv):
                m0 = hit_tokens()
                r = base.request(messages, args.max_tokens, ("text", "audio"), keep_pcm=True)
                r.update(workload="multi", conversation=c, turn=t, stage0_hit_tokens=hit_tokens() - m0)
                rows.append(r)
        finish(rows, out, asr, lambda r: f"{r['workload']}-c{r['conversation']}t{r['turn']}.wav")
        for wl in ("repeat", "multi"):
            sel = [r for r in rows if r["workload"] == wl]
            result[wl] = [{k: r.get(k) for k in ("conversation", "turn", "status", "error", "prompt_tokens",
                                                 "stage0_hit_tokens", "completion_tokens", "audio_s", "ttfa_s", "wer")}
                          for r in sel]
            print(f"[{arm}] {wl}: " + json.dumps(result[wl]), flush=True)
        result["rows"] = rows
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        log.close()
        time.sleep(5)
        text = log_path.read_text(errors="replace")
        result["watch_lines"] = [ln[-400:] for ln in text.splitlines() if WATCH.search(ln)][-60:]
        result["config_lines"] = [ln[-300:] for ln in text.splitlines()
                                  if re.search(r"(?i)enable_prefix_caching|ngram|num_gpu_blocks", ln)][:12]
        (out / "results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="prefix,fix")
    ap.add_argument("--words", type=int, default=600)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--startup-timeout", type=int, default=2400)
    args = ap.parse_args()
    subprocess.call(["nvidia-smi", "-L"])
    from transformers import AutoTokenizer, pipeline

    tok = AutoTokenizer.from_pretrained(base.MODEL, trust_remote_code=True)
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0, chunk_length_s=30)
    summary = []
    for arm in args.arms.split(","):
        res = run_arm(arm, args, asr, tok)
        summary.append({k: v for k, v in res.items() if k != "rows"})
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
