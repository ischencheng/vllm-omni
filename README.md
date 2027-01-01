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

## 2026-12-23: head `1313102bc` (main `ad07c495a` merged in), vLLM 0.35.0

- `head-ab-1313102bc/` (1x H100, `s6l_head_ab.py`): two containers, `turn-r1` / `chunked-r1` in the first (`driver-a.log`),
  `chunked-r2` / `turn-r2` in the second (`driver-b.log`), started in that order. Same layout as `head-ab-d3eac28ef/`:
  `analysis.txt` has P50 / P100 per workload and reply class, `asr_table.txt` the large-v3-turbo WER. The client decodes
  the deltas after the first as bare PCM16 (#5451).
- `c8-repeats-ac8443377/` (1x H100 each, `s6m_chunk_tune.py`, on `ac8443377`): one c4 and three c8 batches per server, no transcription.
  `a/`: `turn`, `asis` (the chunked profile), `nomps` (without Code2Wav's MPS thread limit). `b/`: `noadm` (without the
  Talker's prefill admission batching), `asis`, `both` (without either). `tune.json` has the per-batch wall time, audio
  seconds and first-audio medians.
- `capacity/` (1x H100, `s6n_capacity.py`): 24 concurrent ~700-word replies. `cap64/` and `cap16/` are the chunked profile with the Talker
  at `max_num_seqs` 64 and 16, on `36e8e3cf1`; `turn-run/` is `minicpmo_4_5_turn.yaml` on `1313102bc`. `capacity.json` has the summaries.
- `unit-1313102bc/`: the suites in the PR on the head, split over containers (`entry/`, `model/`, `core/`, `l4/`), and main `ad07c495a`
  (`main/`, `l4/unit-l4-main.xml`, `model/unit-decl-main.xml`). `speech-main/`: `tests/entrypoints/openai_api/` split the same way on main
  (`unit-entry-main.xml`), and `test_serving_speech.py` alone on `36e8e3cf1` and on main.

## 2026-12-24: head `b017c3eb8` (main `5e59ee8df` merged in, which has #12823), vLLM 0.35.0

- `head-ab-b017c3eb8/` (1x H100, `s6l_head_ab.py`): two containers, `turn-r1` / `chunked-r1` in the first (`driver-a.log`),
  `chunked-r2` / `turn-r2` in the second (`driver-b.log`), started in that order. Same layout as `head-ab-1313102bc/`.
- `parked-terminal-b017c3eb8/` (1x H100, `s6k_parked_terminal.py`): the runs of `parked-terminal-a4c4f4069/` again, on this head:
  `before/` with the closing-block check disabled, `fix/` as committed, `plain/` without the delay.
- `unit-d4adadeba/`: the suites in the PR on the head (`unit-chunk-*.xml`; core and entry on `3dd9337df`, whose only difference is one
  stale assertion in `test_minicpmo_4_5_turn_chunked.py`) and on main `5e59ee8df` (`unit-main-*.xml`), split over containers.
  `speech-repeats/`: `test_serving_speech.py` five times on both, and main's first run of `tests/entrypoints/openai_api/`.
- `e2e-26a92553e/` (1x H100, `s6r_e2e_1224.py`): `test_text_to_audio_turn_chunked` on the head, full log and junit XML;
  `amd-nightly-selection.txt`: the tests the AMD nightly job selects from that file, on the branch and on main.
  `no-delay-3dd9337df/`: the `plain/` run of `parked-terminal-b017c3eb8/` repeated on `3dd9337df`.
- `metrics-id-reuse/` (CPU, `id_reuse.py`): synthetic: N metric-bearing stage-0 messages of one request fed through main's
  `OmniBase._handle_output_message`. When each message is freed after handling, 1 of 200 is recorded; when all stay alive, 200 of 200.

## 2026-12-26: head `e559ba875` (main `41a7bb9b3` merged in), vLLM 0.36.0. The commits after it change docs, two YAML comments and a docstring.

- `head-ab-e559ba875/` (1x H100, `s6l_head_ab.py`): two containers, `turn-r1` / `chunked-r1` in the first (`driver-a.log`), `chunked-r2` / `turn-r2` in the
  second (`driver-b.log`), started in that order. Same layout as `head-ab-b017c3eb8/`, plus `block_end_errors.txt`.
- `queue-e559ba875/` (1x H100, `s8_queue1226.py --arms main/turn,main/chunked --loads 12,16,24,32,64`): 4 short replies 0.3 s after N long ones, three times
  per load, both profiles in one container. `queue.json` has the summaries. `main` in the names is the driver's label for the tree under test.
- `queue-16-slots-f520019ca/`: the same with loads 12 to 32 on `f520019ca`, whose profile had 16 Talker slots and 4 GiB.
- `block-size/`: the A/B's chunked side with later blocks of up to 20 (`max20/`) and 40 tokens (`max40/`, `max40.patch` on `f520019ca`; `max20` has the
  constant at 20). `block_end_errors.py` / `.txt`: phrases of two or more words that a transcript repeats or drops. `speed/`: the queueing summaries
  with 20 against 10 tokens and the turn profile (64 slots, one container) and with 40 against 10 (32 slots, one container; `g` is 40).
- `capacity-e559ba875/` (1x H100, `s9_capacity1226.py`): 24 replies of about 700 words at once (`rows.json`), then 64 long ones (`rows64.json`).
- `parked-terminal-e559ba875/` (1x H100, `s6k_parked_terminal.py`): as `parked-terminal-b017c3eb8/`.
- `e2e-23210276c/` (1x H100, `s10_e2e_1226.py`): as `e2e-26a92553e/`, on a trial head with larger later blocks.
- `unit-e559ba875/` (`u112_1226.py`): `unit-chunk-model.xml` and `-core.xml` on `e559ba875`, `-entry.xml` and `-l4.xml` on `f520019ca`, `unit-main-*.xml` on main.
  `entry-main-repeats/`: four more runs of `tests/entrypoints/openai_api/` on main.
- `length-85f19dd31/` (1x H100, `s11_length1226.py`): 6 replies at each of 100, 150, 200, 300 and 450 requested words per profile, at c4, with audio and
  transcripts. `length_table.py` / `.txt`: WER by length (`python3 length_table.py . asr.json`).
- `e2e-85f19dd31/`, `unit-85f19dd31/`: the e2e case and the model, core and API-server units on `85f19dd31`, which has `e559ba875`'s code with two YAML
  comments dropped, one docstring line and docs. Main's side is in `unit-e559ba875/`.

## 2026-12-28: head `83e72c259` (main `4a2e7c144` merged in), vLLM 0.36.0. Main doesn't touch the AR engine, the schedulers or MiniCPM-o since `41a7bb9b3`.

- `head-83e72c259/unit/` (`u120_1228.py`): the suites in the PR and `tests/buildkite/` on the head (`unit-chunk-*.xml`) and on main (`unit-main-*.xml`);
  `l4` is 1x L4, the rest CPU. The `ci` ones ran with 8 workers, whose tests share fixed /tmp paths, so a few different cases fail on each side;
  `ci-serial-*.txt` runs `test_amd_pipeline.py` and `test_upload_pipeline.py` serially on macOS, where the same 12 fail on both.
  `entry-repeats/`: three more runs of `tests/entrypoints/openai_api/` on each side; the four log-capture cases that differ between single runs all fail on main at least once.
- `head-83e72c259/e2e/` (1x H100, `s12_e2e_1228.py`): `test_text_to_audio_turn_chunked` with the CUDA weekly job's selection, full log and junit XML.
  `ci-selection.txt`: what the CUDA weekly, CUDA nightly, AMD nightly and NPU nightly jobs select from the file, on the branch and on main.
- `head-83e72c259/bridge-cost/` (CPU, `u121_bridge_cost1228.py`): time of one `llm2tts_chunked` call by prompt length, one call per Thinker output of a 160-token reply.

## 2026-12-28: head `47aa68abc` (one commit on `83e72c259`: the orchestrator reads the opt-in from the stage metadata, plus tests)

- `head-47aa68abc/ab/` (1x H100, `s13_base_ab1228.py`): two containers, `a/` with the arms in the order `main-turn`, `turn`, `chunked` and `b/` in the opposite one.
  `main-turn` is main `4a2e7c144` with `minicpmo_4_5_turn.yaml`; the other two are this head. Same prompts and layout as `head-ab-e559ba875/`; each `server.log` starts
  with the commit, `wav-sha256.txt` hashes the WAVs the Opus files were made from. `body_1228.py` prints the first-audio table (`table.txt`), `asr.json` / `asr_table.txt`
  have the Whisper large-v3-turbo transcripts and WER, `block_end_errors.txt` the repeated or dropped phrases.
- `head-47aa68abc/disconnect/` (1x H100, `s14_disconnect1228.py`): `busy/` 3 rounds of 64 long replies whose clients hang up, `parked/` 4 rounds of 16 with 60 ms added to
  every Thinker step so the Talker waits between blocks. `probe_s14/` logs the status each aborted request had in its scheduler (`WAITING_FOR_STREAMING_REQ` is a parked
  Talker) and each scheduler's requests and KV use; `disconnect.json` has the summary.
- `head-47aa68abc/unit/` (`u123_1228.py`): `engine` is `tests/engine/` without `duplex/`, `route` every other test that drives the orchestrator; `-model`, `-core` and `-entry`
  as in `head-83e72c259/unit/`, which has main's side of them.

## 2026-12-28: head `a59c8760e` (main `5e688bbaa` merged in, which has MiniCPM-o 5.5, #12930)

- `head-a59c8760e/ab/` (1x H100, `s13_base_ab1228.py --order main-turn,turn,chunked`): one container of `head-47aa68abc/ab/` on this head and this main. `table.txt` has the table.
- `head-a59c8760e/unit/` (`u125_1228.py`): `model` (with the MiniCPM-o 5.5 tests), `core`, `entry` and `engine` on the head and on main, `l4` on 1x L4.

## 2026-12-28: head `86e9096a6` (two commits on `a59c8760e`: the Talker's token count over all blocks, and token lists copied only when a block goes out)

`f7ae3347f` is the same code; the head only adds a method to a test double.

- `head-86e9096a6/ab/` (1x H100, on `f7ae3347f`): as `head-a59c8760e/ab/`, arms in the opposite order.
- `head-86e9096a6/metrics/` (1x H100, `s15_metrics1228.py`, on `f7ae3347f`): `num_tokens_out` of the Talker against its audio on 12 replies, on the default profile, the
  chunked one, and the chunked one with the terminal update held back 1.5 s so it finds a parked Talker (`probe_s6k/`). `metrics.json` has the rows.
- `head-86e9096a6/default-profile/` (1x H100, `s16_default1228.py`): `minicpmo_4_5_turn.yaml` on main `5e688bbaa` and on the head, servers alternating twice.
- `head-86e9096a6/bridge-cost/` (CPU, on `f7ae3347f`): as `head-83e72c259/bridge-cost/`.
- `head-86e9096a6/unit/`: `new-tests-head` runs the two changed engine test files, `undo-*` the same with one fix undone (`u127_guard1228.py`), `engine` and `unit-chunk-core`
  are on the head, `unit-*-model`, `-entry`, `-route`, `-l4` on `f7ae3347f`. Main `5e688bbaa`'s side of the others is in `head-a59c8760e/unit/`.

## 2026-12-28: head `f64f951f0` (one commit on `86e9096a6`: the Talker timed from its first block, blocks without the token lists, the e2e order check)

- `head-f64f951f0/ab/` (1x H100, `s13_base_ab1228.py`): two containers in opposite orders, main `5e688bbaa` with `minicpmo_4_5_turn.yaml` (`main-turn`) and this head with
  both profiles. `table.txt` (`body_1228.py`) has first audio, `stage_table.txt` (`stage_table.py`) the per-stage times, `asr.json` / `asr_table.txt` the Whisper
  large-v3-turbo transcripts and WER, `block_end_errors.txt` the repeated or dropped phrases.
- `head-f64f951f0/load/` (1x H100, `s8_queue1226.py --arms main/turn,main/chunked --loads 12,16,24,32,64`): as `queue-e559ba875/`. `main` in the names is the driver's label
  for the tree under test, this head.
- `head-f64f951f0/zh/` (1x H100, `s17_zh1228.py`): 8 Chinese prompts at c1 and 8 at c4 on both profiles, with audio and transcripts.
- `head-f64f951f0/e2e/` (1x H100, `s18_e2e_1228.py`), `unit/` (`u125_1228.py`, main's side in `head-a59c8760e/unit/` and `head-86e9096a6/unit/unit-main-route.xml`),
  `bridge-cost/`: as in the directories above.

## 2026-12-30: main `5815cb316` merged in (`8d884e774`), then `315451343`

- `head-8d884e774/ab/` (1x H100, `s13_base_ab1228.py --order chunked,turn,main-turn`): one container, main `5815cb316` with `minicpmo_4_5_turn.yaml` and this head with both profiles.
  `table.txt` is the first-audio table, `asr_table.txt` the Whisper large-v3-turbo WER, `audio/` Opus 32 kbit/s, `wav-sha256.txt` the hashes of the original WAVs.
- `head-8d884e774/e2e/` (1x H100, `s18_e2e_1228.py`) and `unit/` (`u125_1228.py`, the branch and that main; `entry-repeats/` is `test_serving_speech.py` alone five times on each).
- `head-8d884e774/unit/quoted-marker/` (CPU, `u133_1230.py`): `315451343` skips a `<|tts_bos|>` inside a closed message. `unit-red.xml` runs the bridge tests on it with the bridge of
  `8d884e774`, `unit-green.xml` and `unit-bridge.xml` as committed.
- `head-229835fd1/` replaces `315451343` (never pushed to the PR): the bridge looks for `<|tts_bos|>` from the last prompt token on, as `llm2tts` does. `unit/` has the suites of `u125_1228.py`
  on the branch (main's side in `head-8d884e774/unit/`) and the red/green of the start test (`u134_1230.py`). `load/` (1x H100, `s20_loadq1230.py`): 32 replies at c16 and 64 at c32 on both profiles,
  with audio, large-v3-turbo transcripts (`asr.json`, `asr_table.txt`), phrase errors (`block_end_errors.txt`) and peak memory (`summary.json`). `marker/` (1x H100, `pf3_prefill_1230.py --arms chunked`):
  requests with a prefilled reply and with a quoted marker; main's side is `prefill-7db514ab6/main/` on the `evidence/minicpmo-turn-thinker-prefix-cache` branch. `e2e/` (1x H100, `s18_e2e_1228.py`).

## 2027-01-01: main `ee5a96127` merged in (`89a490fd5`), head `be71ef42a`

#13343 in that main moves the default turn profile's Thinker to FlashAttention and 32 requests and samples the first Talker frame of a mixed prefill batch in one go. `be71ef42a` only updates a test.

- `head-be71ef42a/ab/` (1x H100, `s13_base_ab1228.py --order main-turn,turn,chunked`): one container, main with `minicpmo_4_5_turn.yaml` and this head with both profiles. `table.txt` is the first-audio
  table, `stage_table.txt` the per-stage times, `asr_table.txt` the Whisper large-v3-turbo WER and the one-word replies, `audio/` Opus 32 kbit/s, `wav-sha256.txt` the hashes of the original WAVs.
- `head-be71ef42a/load/` (1x H100, `s20_loadq1230.py`): as `head-229835fd1/load/`. `head-be71ef42a/e2e/` (1x H100, `s18_e2e_1228.py`), `unit/` (1x L4, `u140_0101.py`, the branch and that main side by side).
- `head-df934826a/` (1x H100, `s21_recipe0101.py`): the PR head, which adds a test and a recipe command to `be71ef42a`. `unit-head.xml` is `test_talker_kstep_feedback.py`, `unit-nowindow.xml` and
  `unit-unbounded.xml` the new test with the penalty window emptied and with its bound removed. `recipe.sh` is the command block run as written, `driver.log` what the request got back.
- `one_word_replies.py` counts the one-word replies in every committed `rows.json` here per profile, `one_word_replies.txt` is its output.
