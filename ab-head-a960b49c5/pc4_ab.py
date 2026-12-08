"""#11687 A/B on the merged head (2026-12-08), with per-request stage metrics.

python pc4_ab.py [--arms off,on] [--rounds 2] ...   (same options as pc3_ab.py)

Tree /opt/vllm-omni is the branch head. Arms, one server at a time, alternating per round (off, on, on, off):
  off: minicpmo_4_5_turn.yaml + platforms.cuda.stages[0].enable_prefix_caching: false (main's behaviour)
  on:  minicpmo_4_5_turn.yaml as shipped by the branch (stage-0 prefix cache on, ngram 7 drafts)
Workloads and outputs are pc3_ab.py's. Every request also sends `return_stage_metrics: true`; each row keeps
the first and the last `metrics` object the stream carried (`stage_metrics_first`, `stage_metrics_last`).
"""

import base64
import io
import json
import os
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pc3_ab as base  # noqa: E402


def overlay(arm):
    lines = ["base_config: minicpmo_4_5_turn.yaml"]
    if arm == "off":
        lines += ["platforms:", "  cuda:", "    stages:", "      - stage_id: 0", "        enable_prefix_caching: false"]
    target = base.TREE / "vllm_omni" / "deploy" / f"_pc4_{arm}.yaml"
    target.write_text("\n".join(lines) + "\n")
    return target


def request(messages, max_tokens, modalities, keep_pcm=False):
    import numpy as np
    import soundfile as sf

    body = {
        "model": base.MODEL, "messages": messages, "modalities": list(modalities), "temperature": 0.0,
        "max_tokens": max_tokens, "seed": 42, "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False, "use_tts_template": True},
        "return_stage_metrics": True,
    }
    t0 = time.perf_counter()
    row, text, pcm, rate = {}, [], [], None
    try:
        with requests.post(f"http://127.0.0.1:{base.PORT}/v1/chat/completions", json=body, stream=True, timeout=900) as r:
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
                if chunk.get("metrics"):
                    row.setdefault("stage_metrics_first", chunk["metrics"])
                    row["stage_metrics_last"] = chunk["metrics"]
                for choice in chunk.get("choices", []):
                    content = (choice.get("delta") or {}).get("content")
                    if not content:
                        continue
                    now = time.perf_counter() - t0
                    if chunk.get("modality") == "audio":
                        row.setdefault("ttfa_s", now)
                        wav, rate = sf.read(io.BytesIO(base64.b64decode(content)), dtype="float32")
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


base.overlay = overlay
base.request = request

if __name__ == "__main__":
    base.main()
