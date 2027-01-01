"""PC3: MiniCPM-o 4.5 turn profile, Thinker prefix cache on vs off with the default CUDA ngram speculation.

python pc3_ab.py [--rounds 2] [--arms off,on]
-> $OUT_DIR/<arm>-r<round>/{server.log,overlay.yaml,results.json,wav/*.wav}; $OUT_DIR/summary.json

One tree (/opt/vllm-omni, main), one server at a time, rounds alternate the arm order.
  off: minicpmo_4_5_turn.yaml as is (stage-0 prefix cache off, ngram 7 drafts on).
  on:  the same plus platforms.cuda.stages[0].enable_prefix_caching: true (the platform entry is the one
       that wins over the stage entry).
Workloads, all multi-turn with fixed assistant turns so both arms send the same prompts; each conversation
opens with its own long system text, so turn 0 misses and later turns can hit on the previous prompt:
  text       c1, ~1.1k-token history, text only (TTFT = queueing + prefill)
  text_long  c1, ~4.5k-token history, text only
  conv_audio c1, ~1.1k-token history, text + audio; the reply audio is kept and transcribed (Whisper small.en)
             to score WER against the streamed reply text
  text_c8    8 conversations at once, ~1.1k-token history, text only
  mcq        multi-turn MMLU: each turn asks a new question from the same subject, history holds the
             earlier questions with the gold answer; accuracy per turn (turn 0 misses, later turns hit)
  edge       one-token speech replies on a miss and on a hit, then a normal request
/metrics prefix-cache and spec-decode counters are saved per arm.
"""

import argparse
import base64
import io
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

OUT = Path(os.environ.get("OUT_DIR", "/work/out"))
MODEL = "openbmb/MiniCPM-o-4_5"
PORT = 8091
TREE = Path("/opt/vllm-omni")

QUESTIONS = [
    "What is the capital of China? Answer in one sentence and then name three famous places there.",
    "Explain how a hash map handles collisions. Keep it under 60 words.",
    "List the planets of the solar system in order from the sun.",
    "Write a short story of about 50 words about a robot that learns to paint.",
    "What are the main differences between TCP and UDP? Answer in two sentences.",
    "Give me a recipe for scrambled eggs in three short steps.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "Explain the difference between supervised and unsupervised learning in two sentences.",
    "Describe the water cycle in simple terms, in two sentences.",
    "Why is the sky blue? Answer in two sentences.",
    "Tell me a fun fact about octopuses.",
    "How do vaccines work? Keep it short.",
    "What should I pack for a weekend hiking trip?",
    "Recommend a good habit for better sleep and explain why in one sentence.",
    "What is the tallest mountain in Africa and where is it?",
    "Name two uses of copper and say why it is good for them.",
]
REPLIES = [
    "Sure. The short answer is that it depends on the details, but the usual case is simple and I can walk you through it.",
    "Good question. In plain words, the main idea is to keep things organized so the next step is easy to follow.",
    "Here is a quick version. First comes the basic fact, then one example, and then a short tip you can use today.",
    "Okay. I would put it this way: start with what you already know, then add one new piece at a time.",
    "In short, yes. There are a few exceptions, but for everyday use you can rely on the common rule.",
    "Let me keep it brief. The key point is the first one, and the rest mostly follows from it.",
]
SENTENCES = [
    "The assistant answers in plain spoken English and keeps replies short enough to read aloud.",
    "Numbers are spoken in words whenever that makes them easier to follow.",
    "When a question is ambiguous the assistant picks the most common reading and says so in a few words.",
    "Safety guidance is given calmly and without alarm, with a pointer to a professional when it is needed.",
    "The store opens at nine on weekdays and at ten on weekends, and it closes one hour earlier on public holidays.",
    "Returns are accepted within thirty days with a receipt, and refunds go back to the original payment method.",
    "Loyalty members collect one point for each dollar spent and can redeem one hundred points for a five dollar voucher.",
    "Deliveries inside the city arrive within two working days, and rural addresses may take up to five working days.",
    "Fragile goods are packed in double walled boxes, and customers can ask for a photo of the packed item.",
    "The support line is open from eight in the morning until six in the evening, and chat is available all day.",
    "Bicycles sold in the store come with one free tune up, which should be booked within the first three months.",
    "Gift cards never expire and can be used online or in any branch, but they cannot be exchanged for cash.",
    "Employees may offer a price match when a local competitor shows the same item in stock at a lower price.",
    "Seasonal sales begin on the first Saturday of the month and last until the stock on the sale table runs out.",
]
MCQ_SYSTEM = ("You are taking a multiple-choice exam. For each question, reply with the letter of the correct "
              "option only (A, B, C or D). ")


def document(words, seed):
    rng = random.Random(seed)
    out, n = [], 0
    while n < words:
        s = rng.choice(SENTENCES)
        out.append(s)
        n += len(s.split())
    return " ".join(out)


def conversation(c, turns, seed_base, words):
    system = f"Conversation {seed_base + c}. " + document(words, seed=seed_base + c)
    history = [{"role": "system", "content": system}]
    prompts = []
    for t in range(turns):
        history.append({"role": "user", "content": [{"type": "text", "text": QUESTIONS[(3 * c + t) % len(QUESTIONS)]}]})
        prompts.append([dict(m) for m in history])
        history.append({"role": "assistant", "content": REPLIES[(c + t) % len(REPLIES)]})
    return prompts


def mcq_conversations(n_convs, turns, words):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")
    by_subject = {}
    for row in pq.read_table(path).to_pylist():
        by_subject.setdefault(row["subject"], []).append(row)
    subjects = sorted(s for s, rows in by_subject.items() if len(rows) >= turns)
    rng = random.Random(1234)
    convs = []
    for c in range(n_convs):
        subject = subjects[(c * 7) % len(subjects)]
        rows = rng.sample(by_subject[subject], turns)
        system = MCQ_SYSTEM + f"Exam {c}, subject: {subject.replace('_', ' ')}. Reading notes: " + document(words, seed=5000 + c)
        history = [{"role": "system", "content": system}]
        conv = []
        for row in rows:
            q = row["question"] + "\n" + "\n".join(f"{'ABCD'[i]}. {choice}" for i, choice in enumerate(row["choices"]))
            history.append({"role": "user", "content": [{"type": "text", "text": q + "\nAnswer:"}]})
            gold = "ABCD"[row["answer"]]
            conv.append(([dict(m) for m in history], gold))
            history.append({"role": "assistant", "content": gold})
        convs.append(conv)
    return convs


def words_of(text):
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def wer(ref, hyp):
    r, h = words_of(ref), words_of(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


def stream_pcm(raw, rate=None):
    """Mono float32 samples and rate of one streamed audio delta. Since #5451 only the first delta of a reply carries a WAV
    header (sizes 0xFFFFFFFF) and the later ones are bare PCM16; before it every delta was a complete WAV."""
    import struct

    import numpy as np

    channels = 1
    if raw[:4] == b"RIFF":
        channels, rate = struct.unpack("<HI", raw[22:28])
        raw = raw[44:]
    if rate is None:
        raise ValueError("audio delta before any WAV header")
    return np.frombuffer(raw, "<i2").reshape(-1, channels)[:, 0].astype(np.float32) / 32768, rate


def request(messages, max_tokens, modalities, keep_pcm=False, tts=True):
    import numpy as np
    import soundfile as sf

    body = {
        "model": MODEL, "messages": messages, "modalities": list(modalities), "temperature": 0.0,
        "max_tokens": max_tokens, "seed": 42, "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False, "use_tts_template": tts},
    }
    t0 = time.perf_counter()
    row, text, pcm, rate = {}, [], [], None
    try:
        with requests.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body, stream=True, timeout=900) as r:
            row["status"] = r.status_code
            if r.status_code != 200:
                row["error"] = r.text[:1000]
                return row
            for raw in r.iter_lines():
                if not raw or not raw.startswith(b"data: "):
                    continue
                if raw[6:] == b"[DONE]":
                    break
                chunk = json.loads(raw[6:])
                if chunk.get("usage"):
                    row["usage"] = chunk["usage"]
                for choice in chunk.get("choices", []):
                    content = (choice.get("delta") or {}).get("content")
                    if not content:
                        continue
                    now = time.perf_counter() - t0
                    if chunk.get("modality") == "audio":
                        row.setdefault("ttfa_s", now)
                        wav, rate = stream_pcm(base64.b64decode(content), rate)
                        pcm.append(wav)
                    else:
                        row.setdefault("ttft_s", now)
                        text.append(content)
    except Exception as e:  # noqa: BLE001
        row["error"] = repr(e)[:1000]
    row["latency_s"] = time.perf_counter() - t0
    row["text"] = "".join(text)
    usage = row.get("usage") or {}
    row["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    row["prompt_tokens"] = usage.get("prompt_tokens")
    row["completion_tokens"] = usage.get("completion_tokens")
    if pcm and rate:
        audio = np.concatenate(pcm)
        row["audio_s"] = len(audio) / rate
        if keep_pcm:
            row["_pcm"], row["_rate"] = audio, rate
    return row


def wait_ready(proc, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, time.time() - t0
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return True, time.time() - t0
        except requests.RequestException:
            pass
        time.sleep(3)
    return False, time.time() - t0


def overlay(arm):
    lines = ["base_config: minicpmo_4_5_turn.yaml"]
    if arm == "on":
        lines += ["platforms:", "  cuda:", "    stages:", "      - stage_id: 0", "        enable_prefix_caching: true"]
    target = TREE / "vllm_omni" / "deploy" / f"_pc3_{arm}.yaml"
    target.write_text("\n".join(lines) + "\n")
    return target


def run_sequential(name, convs, max_tokens, modalities, keep_pcm=False):
    rows = []
    for c, prompts in enumerate(convs):
        for t, messages in enumerate(prompts):
            r = request(messages, max_tokens, modalities, keep_pcm=keep_pcm)
            r.update(workload=name, conversation=c, turn=t)
            rows.append(r)
    return rows


def run_concurrent(name, convs, max_tokens, modalities):
    rows, lock = [], threading.Lock()

    def work(c):
        for t, messages in enumerate(convs[c]):
            r = request(messages, max_tokens, modalities)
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


def describe(rows):
    out = {}
    for label, sel in (("miss", [r for r in rows if r["turn"] == 0]), ("hit", [r for r in rows if r["turn"] > 0])):
        ok = [r for r in sel if r.get("status") == 200 and not r.get("error")]

        def stat(key, q=0.5):
            vals = sorted(r[key] for r in ok if r.get(key) is not None)
            return round(vals[min(len(vals) - 1, int(q * len(vals)))], 4) if vals else None

        def mean(key):
            vals = [r[key] for r in ok if r.get(key) is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        out[label] = {"n": len(sel), "ok": len(ok), "ttft_p50": stat("ttft_s"), "ttft_p90": stat("ttft_s", 0.9),
                      "ttfa_p50": stat("ttfa_s"), "latency_mean": mean("latency_s"), "audio_s_mean": mean("audio_s"),
                      "cached_mean": mean("cached_tokens"), "prompt_mean": mean("prompt_tokens"),
                      "completion_mean": mean("completion_tokens")}
    return out


def run_arm(arm, rnd, args, asr):
    out = OUT / f"{arm}-r{rnd}"
    (out / "wav").mkdir(parents=True, exist_ok=True)
    ov = overlay(arm)
    (out / "overlay.yaml").write_text(ov.read_text())
    template = TREE / "vllm_omni" / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja"
    cmd = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1",
           "--port", str(PORT), "--deploy-config", str(ov), "--trust-remote-code", "--chat-template", str(template),
           "--chat-template-content-format", "openai"]
    log_path = out / "server.log"
    log = open(log_path, "w")
    print(f"[{arm}-r{rnd}] start", flush=True)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work")
    result = {"arm": arm, "round": rnd}
    try:
        ok, startup = wait_ready(proc, args.startup_timeout)
        result.update(ready=ok, startup_s=round(startup))
        print(f"[{arm}-r{rnd}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            log.flush()
            lines = log_path.read_text(errors="replace").splitlines()
            result["startup_errors"] = [ln[-500:] for ln in lines if re.search(r"Error|refused|not supported", ln)][:12]
            return result
        run_sequential("warm_text", [conversation(c, 3, 900, args.words) for c in range(2)], 32, ("text",))
        run_sequential("warm_audio", [conversation(c, 2, 950, args.words) for c in range(1)], 32, ("text", "audio"))
        rows = []
        edge, shared = [], conversation(0, 3, 300, args.words)
        for label, messages, max_tokens in (("miss_1tok", conversation(1, 1, 310, args.words)[0], 1),
                                             ("seed", shared[0], 64), ("hit_1tok", shared[1], 1), ("after", shared[2], 64)):
            r = request(messages, max_tokens, ("text", "audio"))
            r.update(workload="edge", label=label, conversation=0, turn=0)
            edge.append(r)
            print(f"[{arm}-r{rnd}] edge {label}: status={r.get('status')} audio_s={r.get('audio_s')} "
                  f"cached={r.get('cached_tokens')} err={(r.get('error') or '')[:120]}", flush=True)
        result["edge"] = [{k: v for k, v in r.items() if not k.startswith("_")} for r in edge]
        for wl, seed, convs, turns, words, max_tokens, modalities in (
            ("text", 100, 4, 6, args.words, 128, ("text",)),
            ("text_long", 400, 2, 4, args.long_words, 128, ("text",)),
            ("conv_audio", 200, 3, 5, args.words, 64, ("text", "audio")),
        ):
            wl_rows = run_sequential(wl, [conversation(c, turns, seed, words) for c in range(convs)], max_tokens,
                                     modalities, keep_pcm=wl == "conv_audio")
            if wl == "conv_audio":
                for r in wl_rows:
                    pcm = r.pop("_pcm", None)
                    rate = r.pop("_rate", None)
                    if pcm is None:
                        continue
                    import soundfile as sf

                    name = f"c{r['conversation']}t{r['turn']}.wav"
                    sf.write(out / "wav" / name, pcm, rate)
                    r["wav"] = name
                    if asr is not None:
                        import numpy as np
                        import scipy.signal as sps

                        audio16 = sps.resample_poly(pcm, 16000, rate).astype(np.float32) if rate != 16000 else pcm
                        r["asr"] = asr({"raw": audio16, "sampling_rate": 16000})["text"]
                        r["wer"] = round(wer(r["text"], r["asr"]), 4)
            rows += wl_rows
            result[wl] = describe(wl_rows)
            print(f"[{arm}-r{rnd}] {wl}: {json.dumps(result[wl])}", flush=True)
        c8_rows, wall = run_concurrent("text_c8", [conversation(c, 5, 600, args.words) for c in range(8)], 128, ("text",))
        rows += c8_rows
        result["text_c8"] = describe(c8_rows) | {"wall_s": round(wall, 3)}
        print(f"[{arm}-r{rnd}] text_c8: {json.dumps(result['text_c8'])}", flush=True)
        mcq_rows = []
        for c, conv in enumerate(mcq_conversations(args.mcq_convs, args.mcq_turns, args.mcq_words)):
            for t, (messages, gold) in enumerate(conv):
                r = request(messages, 8, ("text",))
                m = re.search(r"\b([ABCD])\b", r.get("text", ""))
                r.update(workload="mcq", conversation=c, turn=t, gold=gold, pred=m.group(1) if m else None)
                r["correct"] = r["pred"] == gold
                mcq_rows.append(r)
        rows += mcq_rows
        result["mcq"] = describe(mcq_rows) | {
            "acc_turn0": round(sum(r["correct"] for r in mcq_rows if r["turn"] == 0) / max(1, sum(r["turn"] == 0 for r in mcq_rows)), 4),
            "acc_later": round(sum(r["correct"] for r in mcq_rows if r["turn"] > 0) / max(1, sum(r["turn"] > 0 for r in mcq_rows)), 4),
            "correct": sum(r["correct"] for r in mcq_rows), "n": len(mcq_rows),
            "unparsed": sum(r["pred"] is None for r in mcq_rows),
        }
        print(f"[{arm}-r{rnd}] mcq: {json.dumps(result['mcq'])}", flush=True)
        result["rows"] = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
        try:
            metrics = requests.get(f"http://127.0.0.1:{PORT}/metrics", timeout=10).text
            result["metrics"] = [ln for ln in metrics.splitlines()
                                 if ("prefix_cache" in ln or "spec_decode" in ln) and not ln.startswith("#")]
        except requests.RequestException as e:
            result["metrics"] = [f"error {e!r}"]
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
        result["error_tail"] = [ln[-400:] for ln in text.splitlines() if re.search(r"(?i)traceback|exception| error ", ln)][-30:]
        result["spec_lines"] = [ln[-300:] for ln in text.splitlines() if re.search(r"(?i)speculative|ngram|prefix.cach", ln)][:20]
        (out / "results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="off,on")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--words", type=int, default=900)
    ap.add_argument("--long-words", type=int, default=3600)
    ap.add_argument("--mcq-convs", type=int, default=40)
    ap.add_argument("--mcq-turns", type=int, default=4)
    ap.add_argument("--mcq-words", type=int, default=600)
    ap.add_argument("--startup-timeout", type=int, default=2400)
    ap.add_argument("--no-asr", action="store_true")
    args = ap.parse_args()
    subprocess.call(["nvidia-smi", "-L"])
    mcq_conversations(1, args.mcq_turns, 10)
    asr = None
    if not args.no_asr:
        from transformers import pipeline

        asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0, chunk_length_s=30)
    arms = args.arms.split(",")
    summary = []
    for rnd in range(args.rounds):
        for arm in (arms if rnd % 2 == 0 else arms[::-1]):
            res = run_arm(arm, rnd, args, asr)
            summary.append({k: v for k, v in res.items() if k != "rows"})
            (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
