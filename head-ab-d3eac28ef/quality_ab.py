"""S6 quality A/B: same prompts on the default turn profile and the turn-stream profile, one server per arm.

python quality_ab.py --arms k,s [--repeats 2]
-> $OUT_DIR/<arm>/{server.log,quality.json,wav/<cls><idx>_<rep>.wav}

Each prompt is sent as one streamed text+audio request (Thinker temperature 0). The full audio is kept,
saved as WAV for listening, and transcribed with Whisper in 30 s chunks so long replies are scored whole.
WER compares the transcript with the reply text the same request streamed.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_bench import MODEL, OUT, PORT, deploy_dir, msgs, one_request, strip, wait_ready, wer  # noqa: E402
from ttfa_len import PROMPTS  # noqa: E402

EXTRA = [
    "Tell me a short story about a lighthouse keeper and a storm in about eighty words.",
    "Explain how a refrigerator keeps food cold in about seventy words.",
    "Describe your favorite kind of weather and why in about sixty words.",
    "Give me directions for making a cup of tea in about sixty words.",
]


STREAM_BASE = ["minicpmo_4_5_turn_stream.yaml"]


def overlay(arm):
    base = STREAM_BASE[0] if arm.startswith("s") else "minicpmo_4_5_turn.yaml"
    path = deploy_dir() / f"_s6q_{arm}.yaml"
    path.write_text(f"base_config: {base}\n")
    return path


def run_arm(arm, args, asr):
    import soundfile as sf

    out = OUT / arm
    (out / "wav").mkdir(parents=True, exist_ok=True)
    path = overlay(arm)
    template = deploy_dir().parent / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja"
    cmd = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni",
           "--host", "127.0.0.1", "--port", str(PORT), "--deploy-config", str(path),
           "--trust-remote-code", "--chat-template", str(template), "--chat-template-content-format", "openai"]
    log = open(out / "server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rows = []
    try:
        ok, startup = wait_ready(proc, 1500)
        print(f"[{arm}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            return rows
        one_request(msgs(None, "Warm up. " + PROMPTS["medium"][1]), args.max_tokens)
        prompts = [(cls, i, p) for cls in ("medium", "long") for i, p in enumerate(PROMPTS[cls])]
        prompts += [("extra", i, p) for i, p in enumerate(EXTRA)]
        for rep in range(args.repeats):
            for cls, i, p in prompts:
                r = one_request(msgs(None, p), args.max_tokens, keep_pcm=True)
                r.update(arm=arm, cls=cls, idx=i, rep=rep)
                if r.get("pcm") is not None:
                    name = f"{cls}{i}_{rep}.wav"
                    sf.write(out / "wav" / name, r["pcm"], r["rate"])
                    r["wav"] = name
                    import numpy as np
                    import torch

                    audio = r["pcm"]
                    if r["rate"] != 16000:
                        audio = torch.nn.functional.interpolate(
                            torch.as_tensor(audio)[None, None], size=int(len(audio) * 16000 / r["rate"]), mode="linear"
                        )[0, 0].numpy()
                    got = asr({"array": np.asarray(audio, dtype=np.float32), "sampling_rate": 16000})["text"]
                    r["asr"], r["wer"] = got, wer(r.get("text", ""), got)
                rows.append(r)
                print(f"  {arm} {cls}{i} rep{rep} ttfa={r.get('ttfa_s', -1):.3f} audio_s={r.get('audio_s', 0):.1f} "
                      f"wer={r.get('wer', -1):.3f} tok={r.get('usage', {}).get('completion_tokens')} "
                      f"err={(r.get('error') or '')[:120]}", flush=True)
    finally:
        (out / "quality.json").write_text(json.dumps({"rows": strip(rows)}, indent=1))
        try:
            os.killpg(proc.pid, 15)
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(proc.pid, 9)
            except Exception:  # noqa: BLE001
                pass
        log.close()
        time.sleep(5)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="k,s")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--stream-base", default="minicpmo_4_5_turn_stream.yaml", help="profile of the s* arms")
    args = ap.parse_args()
    STREAM_BASE[0] = args.stream_base
    os.environ.setdefault("REQ_TIMEOUT", "240")
    from transformers import pipeline

    asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0, chunk_length_s=30)
    summary = {}
    for arm in args.arms.split(","):
        rows = run_arm(arm, args, asr)
        scored = [r for r in rows if "wer" in r]
        if scored:
            summary[arm] = {
                "n": len(scored),
                "mean_wer": sum(r["wer"] for r in scored) / len(scored),
                "mean_audio_s": sum(r.get("audio_s", 0) for r in scored) / len(scored),
            }
        print(f"[{arm}] summary {summary.get(arm)}", flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
