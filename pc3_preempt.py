"""PC3 follow-up (2026-12-06): Thinker preemption with the stage-0 prefix cache on, on the #11687 head.

python pc3_preempt.py [--arms head,off]
-> $OUT_DIR/<arm>/{server.log,overlay.yaml,results.json,wav/*.wav}; $OUT_DIR/summary.json

Tree /opt/vllm-omni is the #11687 head. Arms, one server at a time:
  head: minicpmo_4_5_turn.yaml as shipped (stage-0 prefix cache on, ngram 7 drafts).
  off:  the same plus platforms.cuda.stages[0].enable_prefix_caching: false (main's behaviour).
Workloads (temperature 0, text + audio, fixed assistant turns, each conversation opens with its own long
system text so later turns can hit):
  c16_long  16 conversations x 4 turns at once, ~4.2k-token prompts: 16 x 4.2k is above the ~58k tokens the
            8 GiB stage-0 KV holds, so the Thinker preempts and resumes requests.
  c4_long   the first 4 of those conversations at once: no preemption, the reference for text and WER.
Reply audio is transcribed with Whisper small.en and scored against the streamed reply text. /metrics lines for
preemption, prefix cache and spec decode are saved, and the server log is scanned for row-delivery warnings.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc3_ab as base  # noqa: E402

OUT = base.OUT
TREE = base.TREE
WATCH = re.compile(r"(?i)Thinker rows stop at token|FINISHED_ERROR|preempt|row ledger|traceback|exception")


def overlay(arm, kv_gib=0.0):
    lines = ["base_config: minicpmo_4_5_turn.yaml"]
    stage0 = []
    if arm == "off":
        stage0.append("        enable_prefix_caching: false")
    if kv_gib:
        stage0.append(f"        kv_cache_memory_bytes: {int(kv_gib * (1 << 30))}")
        stage0.append("        max_model_len: 8192")
    if stage0:
        lines += ["platforms:", "  cuda:", "    stages:", "      - stage_id: 0", *stage0]
    target = TREE / "vllm_omni" / "deploy" / f"_pc3p_{arm}.yaml"
    target.write_text("\n".join(lines) + "\n")
    return target


def run_concurrent(name, convs, max_tokens, modalities):
    rows, lock = [], threading.Lock()

    def work(c):
        for t, messages in enumerate(convs[c]):
            r = base.request(messages, max_tokens, modalities, keep_pcm=True)
            r.update(workload=name, conversation=c, turn=t)
            with lock:
                rows.append(r)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=work, args=(c,)) for c in range(len(convs))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return rows, time.perf_counter() - t0


def metric_lines():
    try:
        text = requests.get(f"http://127.0.0.1:{base.PORT}/metrics", timeout=10).text
    except requests.RequestException as e:
        return [f"error {e!r}"]
    return [ln for ln in text.splitlines()
            if not ln.startswith("#") and re.search(r"preempt|prefix_cache|spec_decode|request_success", ln)]


def run_arm(arm, args, asr):
    out = OUT / arm
    (out / "wav").mkdir(parents=True, exist_ok=True)
    ov = overlay(arm, args.kv_gib)
    (out / "overlay.yaml").write_text(ov.read_text())
    template = TREE / "vllm_omni" / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja"
    cmd = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", base.MODEL, "--omni", "--host",
           "127.0.0.1", "--port", str(base.PORT), "--deploy-config", str(ov), "--trust-remote-code",
           "--chat-template", str(template), "--chat-template-content-format", "openai"]
    log_path = out / "server.log"
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work")
    result = {"arm": arm, "args": vars(args)}
    try:
        ok, startup = base.wait_ready(proc, args.startup_timeout)
        result.update(ready=ok, startup_s=round(startup))
        print(f"[{arm}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            return result
        base.run_sequential("warm", [base.conversation(c, 2, 950, args.words) for c in range(2)], 32, ("text", "audio"))
        convs = [base.conversation(c, args.turns, 700, args.words) for c in range(args.convs)]
        suffix = "Please answer in detail, in at least 200 words." if args.long else ""
        if suffix:
            for prompts in convs:
                for messages in prompts:
                    last = messages[-1]
                    messages[-1] = {"role": last["role"], "content": [{"type": "text", "text": last["content"][0]["text"] + " " + suffix}]}
        rows = []
        for wl, subset in (("c4_long", convs[:4]), ("c16_long", convs)):
            before = metric_lines()
            wl_rows, wall = run_concurrent(wl, subset, args.max_tokens, ("text", "audio"))
            after = metric_lines()
            for r in wl_rows:
                pcm, rate = r.pop("_pcm", None), r.pop("_rate", None)
                if pcm is None:
                    continue
                import soundfile as sf

                name = f"{wl}-c{r['conversation']}t{r['turn']}.wav"
                sf.write(out / "wav" / name, pcm, rate)
                r["wav"] = name
                if asr is not None:
                    import numpy as np
                    import scipy.signal as sps

                    audio16 = sps.resample_poly(pcm, 16000, rate).astype(np.float32) if rate != 16000 else pcm
                    r["asr"] = asr({"raw": audio16, "sampling_rate": 16000})["text"]
                    r["wer"] = round(base.wer(r["text"], r["asr"]), 4)
            ok_rows = [r for r in wl_rows if r.get("status") == 200 and not r.get("error")]
            wers = [r["wer"] for r in ok_rows if r.get("wer") is not None]
            result[wl] = base.describe(wl_rows) | {
                "wall_s": round(wall, 3), "requests": len(wl_rows), "ok": len(ok_rows),
                "no_audio": sum(1 for r in ok_rows if not r.get("audio_s")),
                "wer_mean": round(sum(wers) / len(wers), 4) if wers else None,
                "wer_max": max(wers) if wers else None,
                "metrics_before": before, "metrics_after": after,
            }
            print(f"[{arm}] {wl}: " + json.dumps({k: v for k, v in result[wl].items() if not k.startswith("metrics")}),
                  flush=True)
            rows += wl_rows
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
                                  if re.search(r"(?i)enable_prefix_caching|ngram|num_gpu_blocks|KV cache", ln)][:20]
        (out / "results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="head,off")
    ap.add_argument("--convs", type=int, default=16)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--words", type=int, default=3600)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--long", action="store_true", help="ask every turn for a detailed answer")
    ap.add_argument("--kv-gib", type=float, default=0.0, help="stage-0 kv_cache_memory_bytes in GiB (0 keeps the profile)")
    ap.add_argument("--startup-timeout", type=int, default=2400)
    args = ap.parse_args()
    subprocess.call(["nvidia-smi", "-L"])
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0, chunk_length_s=30)
    summary = []
    for arm in args.arms.split(","):
        res = run_arm(arm, args, asr)
        summary.append({k: v for k, v in res.items() if k != "rows"})
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
