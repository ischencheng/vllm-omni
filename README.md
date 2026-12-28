# Evidence for vllm-project/vllm-omni#10518

- `s22-serving-329d24389/` (1x H100, vLLM 0.36.0, main `41a7bb9b3` merged in, `s22_merged1226.py`): run 3 in the PR. The PR head only adds a dataset name to the doc. Same
  layout and arguments as `s21-serving-47a95e1f7/` below; `apply_debug_audio1226.py` is the bench-client edit for this main.
- `u112-unit-329d24389/` (CPU, vLLM 0.36.0, `u112_1226.py --part bench`): the same test selection as `u111-unit-250499822/` on `329d24389`
  (`unit-cm-bench.xml`) and on main `41a7bb9b3` (`unit-main-bench.xml`).

The runs below are on vLLM 0.35.0 (`vllm/vllm-openai:v0.35.0`) with main `5e59ee8df` merged in.

- `s21-serving-47a95e1f7/` (1x H100, `s21_chunk_metrics1224.py`): MiniCPM-o 4.5 duplex with `overlay.yaml`, Omni-DuplexEval, `soundtrack` mix,
  `unit_receipts`, on `47a95e1f7` (run 2 in the PR). `c8-warmup/` (8 sessions), then `c1/` (8) and `c8/` (16). Each has the bench result JSON with the
  `duplex_chunk_*` keys, `bench.log`, `stats/` (the raw `session.stats` per sample), `responses/` (returned text and events; the
  dataset's videos are left out) and `audio/` (the reply audio, Opus 32 kbit/s). `server.log` is the server's log.
  `apply_debug_audio1215.py` is the bench-client edit that dumps the raw stats and audio; the server code is unmodified.
- `recompute_chunks.py` / `.txt` in each serving directory: the chunk times from the raw stats, computed without the branch's code, for the
  clip's units and for the silence after them (`python3 recompute_chunks.py c1 c8`).
- `s20-serving-2b69dd640/` (run 1 in the PR): the same run on `2b69dd640`, whose keys still pool the silence after the input. The server code
  is the same in both.
- `head_keys.py` / `.txt`: the keys the head `250499822` computes from both runs' saved session rows.
- `u111-unit-250499822/` (CPU, `u101_bench1224.py`): `tests/benchmarks/`, `tests/clients/` and two duplex client tests on the branch
  (`unit-cm-bench.xml`) and on main (`unit-main-bench.xml`).
- `u120-trial-merge-4a2e7c144/` (CPU, `u120_1228.py`): the same suites on `d8f62c059` merged with main `4a2e7c144` (`unit-cm-bench.xml`) and on that main.
- `u125-trial-merge-5e688bbaa/` (CPU, `u125_1228.py`): the same on main `5e688bbaa`, which has MiniCPM-o 5.5 (#12930).
