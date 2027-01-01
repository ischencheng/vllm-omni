# Evidence for the MiniCPM-o turn Thinker prefix cache PR

| Directory | What | Tree | Hardware, image |
| --- | --- | --- | --- |
| `ab-main-5dd51173a/` | Same-container A/B on main `5dd51173a` (clean tree): `off-r*` is `minicpmo_4_5_turn.yaml` as is, `on-r*` adds `platforms.cuda.stages[0].enable_prefix_caching: true`; order off, on, on, off. Each arm has `results.json` (every request: workload, conversation, turn, returned text, TTFT, first audio, latency, usage, Whisper transcript and WER for the audio replies, MMLU gold and prediction; plus `/metrics` prefix-cache and spec-decode lines), `wav/` (the reply audio of the `conv_audio` turns), `overlay.yaml` and `server.log`. `analyze.txt` is the summary table and the reply agreement between runs. | main `5dd51173a` | 1x H100, `vllm/vllm-openai:v0.34.0` |
| `head-6c4ac231f/` | The same workloads once on the branch head with the profile as shipped. | branch `6c4ac231f` | 1x H100, `vllm/vllm-openai:v0.34.0` |
| `p7b-preempt-kv2g-2f2f8e192/` | Preemption smoke on the head: `head/` (profile as shipped) then `off/` (stage-0 prefix caching off), both with stage 0 cut to `kv_cache_memory_bytes` 2 GiB and `max_model_len` 8192 so the Thinker runs out of KV. 16 conversations x 4 turns at once (`c16_long`) after the first 4 of them at once (`c4_long`), ~3.4k-token prompts, each turn asking for a detailed answer, text + audio. `results.json` has every request (text, timings, Whisper transcript, WER), `/metrics` lines before and after each workload (preemptions, prefix cache, request outcomes) and the server-log lines matching preemption, row-ledger or error patterns; `wav/` holds the reply audio as Opus 32 kbit/s. Driver `pc3_preempt.py --words 3000 --max-tokens 512 --long --kv-gib 2`. | branch `2f2f8e192` | 1x H100, `vllm/vllm-openai:v0.34.0` |
| `p5-preempt-c16-2f2f8e192/`, `p6-preempt-long-2f2f8e192/` | The same smoke at the profile's 8 GiB stage-0 KV, with short (`p5`) and detailed (`p6`) answers: no preemption happened, so they only show the load ran clean. Audio left out. | branch `2f2f8e192` | 1x H100, `vllm/vllm-openai:v0.34.0` |
| `chat-template-check.log` | The checkpoint's chat template and `minicpmo45_native.jinja` rendered on the same two-turn prompt (CPU). | main `5dd51173a` | CPU |

`pc3_ab.py` is the driver (start one server per arm, warm it, run the workloads), `analyze.py` builds the table, `probe_template.py` renders the templates.

## 2026-12-08: assistant text after `<|tts_bos|>`

Branch head `7c9b2f664` = main `921db6647` merged in (`01eebda7e`), the scheduler bound (`9ac6adb5a`) and one test
assertion from #11326 updated (`7c9b2f664`). vLLM 0.34.0.

- `prefill-repeat-9ac6adb5a/` (1x H100, `pf_prefill.py` with `pc3_ab.py` from the A/B as its helper): two servers one
  after the other in one container, each with that tree's `minicpmo_4_5_turn.yaml` as shipped and a chat template
  that is `minicpmo45_native.jinja` plus a fixed ~70-token assistant prefill after `<|tts_bos|>`. `prefix/` is the
  branch merged with main before the bound (`01eebda7e`), `fix/` is `9ac6adb5a`. `repeat`: the same request three
  times; `multi`: 2 conversations x 3 turns. Each arm's `results.json` holds per request the prompt tokens, the
  stage-0 `prefix_cache_hits_total` delta, the reply text, audio length, Whisper transcript and WER (reference =
  prefill + reply text), the rendered prompt's reply start, and the server log lines with "Thinker rows stop".
  The hit delta is read from `/metrics` right after each request and can land on the next request.
- `prefill-short-9ac6adb5a/`: the same with a ~25-token prefill: the 64-token block hit stops before the reply
  start in both arms, so it shows no difference.
- `sched-unit-l4-7c9b2f664/` (1x L4, `u8_sched_gpu.py`): the real-scheduler tests need a device for `VllmConfig()`.
  `unit-red-prefix.xml` runs the new tests on `01eebda7e` with only `handoff.py` and the test file copied in,
  `unit-green-fix.xml` on the branch; `unit-fix.xml` / `unit-main.xml` run the scheduler test file,
  `test_config_factory.py`, `test_realtime_venus_config.py` and `test_thinker_mrv2.py` on the branch and main.
- `cpu-unit-9ac6adb5a/` (CPU container, `u7_fix.py`): `tests/core/sched/`, `tests/config/`,
  `tests/model_executor/stage_input_processors/` and the MiniCPM-o, Realtime-Venus and Sage-Interaction model tests
  on `9ac6adb5a` and main `921db6647`. The real-scheduler tests can't build `VllmConfig()` without a device there and
  fail on both trees (see `sched-unit-l4-7c9b2f664/` for them); the one other branch-only failure,
  `test_minicpmo_cuda_defaults_need_no_tuning_overlay[turn]`, is the assertion `7c9b2f664` updates.
- `ab-head-a960b49c5/` (1x H100, `pc4_ab.py` on `pc3_ab.py`): the A/B again on the branch head `a960b49c5` (main
  `921db6647` merged in, the reply-start bound), one container, off, on, on, off. `off` is `minicpmo_4_5_turn.yaml`
  plus `platforms.cuda.stages[0].enable_prefix_caching: false`, `on` the profile as shipped. Same workloads as
  `ab-main-5dd51173a/`; every request also sends `return_stage_metrics: true` and each row keeps the stream's first
  and last `metrics` object. `analyze_p8.py` / `analyze_p8.txt`: per workload, later turns of both rounds pooled,
  P50 / P100 of the client times and the stage fields, paired TTFT, turn-0 TTFT, MMLU, WER, reply parity.

## 2026-12-15: the reply-start bound alone, on vLLM 0.35.0

Main turned the CUDA turn Thinker prefix cache on in #11863, so the branch head `395c88942` (main `cfda89ba0` merged
in) only adds the bound for a request with assistant text after `<|tts_bos|>`.

- `prefill-repeat-395c88942/` (1x H100, `pf_prefill.py` with `pc3_ab_base.py` as its helper): `prefix/` is main
  `cfda89ba0`, `fix/` is `395c88942`, each with its own `minicpmo_4_5_turn.yaml` as shipped. Workloads and
  `results.json` as in `prefill-repeat-9ac6adb5a/`. The `asr` / `wer` fields there come from a Whisper pipeline with
  30 s chunks, whose merge can drop text from audio just over 30 s; `asr_longform.json` (`asr_longform.py`, CPU) scores
  the same WAVs with Whisper's sequential long-form decoding (`wer_seq`, the numbers in the PR), and next to it the
  30 s chunking (`wer_chunk30`) and each file cut in two at a quiet spot (`wer_halves`).
- `sched-unit-l4-395c88942/` (1x L4, `u10_sched_main1215.py`): `unit-red-main.xml` runs the reply-bound tests on main
  with only `handoff.py` and the test file copied in, `unit-green-fix.xml` on the branch; `unit-fix.xml` /
  `unit-main.xml` run the scheduler test file and the turn, duplex and bridge tests on the branch and main.
- `sched-unit-l4-trial-merge-4a2e7c144/` (1x L4, vLLM 0.36.0, `u120_1228.py`): seven scheduler test files and the duplex window-wiring one on `395c88942` merged with main `4a2e7c144`
  (`unit-prefix-l4.xml`) and on that main (`unit-main-l4.xml`).
- `sched-unit-l4-trial-merge-5e688bbaa/` (1x L4, `u125_1228.py`): the same on main `5e688bbaa`, which has MiniCPM-o 5.5 (#12930).

## 2026-12-30: the prefilled words are spoken again, on vLLM 0.36.0

#13183 made `llm2tts` look for `<|tts_bos|>` from the last prompt token on, so on main a 4.5 turn reply is spoken without its prefilled start.
The branch head `221f94294` (main `5815cb316` merged in) searches the whole prompt for 4.5 turn requests and keeps the reply-start bound.

- `prefill-221f94294/` (1x H100, `pf2_prefill_1230.py` with `pf_prefill.py` and `pc3_ab.py` as its helpers): `main/` is main `5815cb316`, `fix/` is
  `221f94294`, `slice/` is `221f94294` with the scheduler's reply-start bound removed. Per tree 17 streamed text + audio requests: `repeat` (the same request
  three times), `multi` (2 conversations x 3 turns), `burst` (4 copies of another request at once, twice). In `results.json`, `wer` scores the transcript against
  prefill + generated text and `wer_reply_only` against the generated text alone (Whisper small.en, sequential long-form). `audio/` is Opus 32 kbit/s.
- `unit-l4-221f94294/` (1x L4, `u12_1230.py`): `unit-red-main.xml` runs the new tests on main with only `handoff.py` and the test files copied in,
  `unit-green-fix.xml` on the branch; `unit-fix.xml` / `unit-main.xml` run the whole files on the branch and main.

### Final head `7db514ab6`

It starts a 4.5 turn reply after the prompt's last open `<|tts_bos|>` and keeps the reply-start bound there. The `*-221f94294/` directories above belong to an earlier head.

- `prefill-7db514ab6/` (1x H100, `pf3_prefill_1230.py` with `pf_prefill.py` and `pc3_ab.py` as its helpers), two containers: `main/` (main `5815cb316`) and `slice/` in one,
  `fix/` (`7db514ab6`) and `duplex/` (`7db514ab6` on `minicpmo_4_5.yaml`) in the other. `slice/` is the branch without the scheduler's reply-start bound, made from its previous
  commit `f4476f702`, which differs from `7db514ab6` only in the check that switches that bound on and in its tests. Per server 19 streamed text + audio requests: `repeat`, `multi` and
  `burst` as above, and `literal` (no prefill, the user message quotes `<|tts_bos|>`, twice).
- `unit-l4-7db514ab6/` (1x L4, `u13_1230.py`): `unit-red-main.xml` runs the new tests on main with only `handoff.py` and the test files copied in, `unit-red-nolimit.xml` on the
  branch without the bound, `unit-green-fix.xml` on the branch; `unit-fix.xml` / `unit-main.xml` run the whole files on the branch and main.
- `unit-l4-3c3f2819b/` (1x L4, `u15_1230.py`): the PR head `3c3f2819b` (`7db514ab6` plus a docstring and one test) and that main on the prefix-hit file, the other MiniCPM-o terminal-row,
  prewarm, Live and async-chunk tests, and the Sage-Interaction and Realtime-Venus tests.

## 2027-01-01: the reply-start bound comes from the Thinker's scheduler policy

`466c68443` merges main `ee5a96127` and moves the bound into `MiniCPMO45SchedulerWindowPolicy.prefix_cache_hit_limit`, asked only with prefix caching on.
`a5b1c0b93` adds one line to a test stub, and the PR head `0506630f1` changes docs, docstrings and one test on top.

- `prefill-466c68443/` (1x H100, `pf4_prefill_0101.py` with `pf_prefill.py` and `pc3_ab.py` as its helpers), one container, one server after the other: `main/` is main
  `ee5a96127`, `slice/` is `466c68443` with the scheduler's call to the policy switched off, `fix/` is `466c68443`. The 19 requests per server are the ones in `prefill-7db514ab6/`.
- `unit-l4-466c68443/` (1x L4, `u16_0101.py`): `unit-green.xml` is the prefix-hit file, `unit-nogate.xml` the new scan test without the scheduler's caching check,
  `unit-broad-head.xml` / `unit-broad-main.xml` the scheduler, MiniCPM-o, Sage-Interaction, Realtime-Venus and config tests side by side. `probe-oldhook.log` / `probe-head.log`: the limit a
  prefilled request gets with caching off and on, before and after the move, and the time to scan a prompt without the marker.
- `unit-l4-a5b1c0b93/` (1x L4, `u18_0101.py`): `unit-carry.xml` is the window-carry file whose stub the head fixes, with the other users of the policy;
  `unit-sample-{head,main}-{0..4}.xml` repeat `test_talker_cuda_sample.py` on its own.
- `prefill-nodraft-0506630f1/` (1x H100, `pf5_nodraft_0101.py` on `pf4_prefill_0101.py`): the same 19 requests on the PR head with CUDA stage 0 `speculative_config: null`, so the Thinker uses the
  stage-output cache. `unit-head.xml` is the prefix-hit, window, scheduler-streaming and bridge tests in the same container.
