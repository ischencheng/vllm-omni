# Evidence for vllm-project/vllm-omni#10520

Raw outputs behind the H100 numbers in the PR description.

| Directory | What | Tree | Hardware, image |
| --- | --- | --- | --- |
| `h100-quality-e64e93a66/` | Serving and quality A/B, one container. `k/` is `minicpmo_4_5_turn.yaml`, `s/` is `minicpmo_4_5_turn_chunked.yaml`. Each arm has `len.json` (every request: prompt group, returned text, token count, TTFT, first audio, end-to-end time, audio length, at c1 and c4), `quality.json` (the 12 medium and long replies: streamed reply text, Whisper small.en transcript, WER), `wav/` (the generated audio of those 12 replies), `overlay.yaml` and `server.log`. `summary.txt` and `summary.json` are the medians in the description. | branch `e64e93a66` | 1x H100, `vllm/vllm-openai:v0.33.0` |
| `h100-smoke-3be26385e/` | Smoke of the chunked profile on the head with main `5dd51173a` merged in: c1 short, medium and long replies and one c4 batch, one round. `s/len.json` has every request's returned text and timings, `s/server.log` the server log. | branch `3be26385e` | 1x H100, `vllm/vllm-openai:v0.34.0` |

`s6c_h100.py`, `ttfa_len.py` and `quality_ab.py` are the drivers: start a server per profile, warm it, send the streamed chat requests with `chat_template_kwargs.use_tts_template`, save the audio and score it.

## 2026-12-15: head `d3eac28ef` (main `cfda89ba0` merged in), vLLM 0.35.0

- `head-ab-d3eac28ef/` (1x H100, one container, `s6l_head_ab.py`): `minicpmo_4_5_turn.yaml` and
  `minicpmo_4_5_turn_chunked.yaml` on the same tree, server order turn, chunked, chunked, turn. 70 requests per server
  (c1, c4, c8, two ~700-word replies, four non-streaming). Each arm has `rows.json` (prompt, returned text, client
  timings, every audio chunk's arrival time and length, `return_stage_metrics` fields, token counts), `audio/` (the
  full reply audio, Opus 32 kbit/s from the WAVs) and `server.log`. `analysis.txt` (`analyze_s6l.py`) has P50 / P100 per
  workload and reply class. `asr.json` (`asr_rescore.py`, Whisper large-v3-turbo, sequential decoding with
  temperature fallback) and `asr_table.txt` (`asr_table.py`) score the original WAVs. The `asr` / `wer` fields in
  `rows.json` are from an earlier pass with whisper-small.en, which loops on some replies.
- `parked-terminal-a4c4f4069/` (1x H100, `s6k_parked_terminal.py`): the terminal update that reaches a Talker already
  stopped on its closing block. `probe_s6k/sitecustomize.py` holds that update back 1.5 s and logs the session status
  it finds. `before/`: the scheduler branch disabled (the behaviour before `a4c4f4069`), `fix/`: as committed,
  `plain/`: no delay, plus 24 requests at c4 and 24 at c8. `a4c4f4069` to `d3eac28ef` moves comments into docstrings
  and the design doc and adjusts types for mypy.
- `unit-d3eac28ef/` (CPU, `s6k_unit.py`): `unit-red.xml` runs the new scheduler test with main's
  `omni_scheduler_mixin.py`, `unit-green.xml` on the branch, `unit-branch.xml` / `unit-main.xml` the suites in the PR. `preempt-*.xml`
  (`u57_preempt_decl.py`) are the preemption-declaration tests, whose path `s6k_unit.py` has wrong.
