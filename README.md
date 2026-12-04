# Evidence for vllm-project/vllm-omni#10520

Raw outputs behind the H100 numbers in the PR description.

| Directory | What | Tree | Hardware, image |
| --- | --- | --- | --- |
| `h100-quality-e64e93a66/` | Serving and quality A/B, one container. `k/` is `minicpmo_4_5_turn.yaml`, `s/` is `minicpmo_4_5_turn_chunked.yaml`. Each arm has `len.json` (every request: prompt group, returned text, token count, TTFT, first audio, end-to-end time, audio length, at c1 and c4), `quality.json` (the 12 medium and long replies: streamed reply text, Whisper small.en transcript, WER), `wav/` (the generated audio of those 12 replies), `overlay.yaml` and `server.log`. `summary.txt` and `summary.json` are the medians in the description. | branch `e64e93a66` | 1x H100, `vllm/vllm-openai:v0.33.0` |
| `h100-smoke-3be26385e/` | Smoke of the chunked profile on the head with main `5dd51173a` merged in: c1 short, medium and long replies and one c4 batch, one round. `s/len.json` has every request's returned text and timings, `s/server.log` the server log. | branch `3be26385e` | 1x H100, `vllm/vllm-openai:v0.34.0` |

`s6c_h100.py`, `ttfa_len.py` and `quality_ab.py` are the drivers: start a server per profile, warm it, send the streamed chat requests with `chat_template_kwargs.use_tts_template`, save the audio and score it.
