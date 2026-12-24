# Evidence for vllm-project/vllm-omni#10518

vLLM 0.35.0 (`vllm/vllm-openai:v0.35.0`), branch `2b69dd640` (main `5e59ee8df` merged in).

- `s20-serving-2b69dd640/` (1x H100, `s20_chunk_metrics1224.py`): MiniCPM-o 4.5 duplex with `overlay.yaml`, Omni-DuplexEval, `soundtrack` mix,
  `unit_receipts`. `c8-warmup/` (8 sessions), then `c1/` (8) and `c8/` (16). Each has the bench result JSON with the `duplex_chunk_*`
  keys, `bench.log`, `stats/` (the raw `session.stats` per sample), `responses/` (returned text and events; the dataset's videos are left
  out) and `audio/` (the reply audio, Opus 32 kbit/s). `server.log` is the server's log.
  `apply_debug_audio1215.py` is the bench-client edit that dumps the raw stats and audio; the server code is unmodified.
- `s20-serving-2b69dd640/recompute_chunks.py` / `.txt`: the same numbers computed from the raw stats without the branch's code
  (`python3 recompute_chunks.py c1 c8`). `untimed_reasons.py` / `.txt`: why chunks have no times (`python3 untimed_reasons.py .`).
- `u101-unit-2b69dd640/` (CPU, `u101_bench1224.py`): `tests/benchmarks/`, `tests/clients/` and two duplex client tests on the branch
  (`unit-cm-bench.xml`) and on main (`unit-main-bench.xml`).
