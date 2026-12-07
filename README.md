# Evidence: duplex TTFP from the speak-open chunk in session.stats

Branch under test: `fix/duplex-stats-ttfp` (`de10ef8f2`) on vllm-project/vllm-omni main `62a25c33d`, vLLM 0.34.0.

- `offline/`: `offline_a7a8.py` loads the branch's `vllm_omni/benchmarks/duplex_session_metrics.py` and runs
  `apply_session_stats_to_request_metrics` on the raw `session.stats` and bench result JSON of two earlier
  nightly-case runs (2x A100-80GB, c8, `question` mix), which are in `a7-nightly-acc-e9f9b0178/` and
  `a8-nightly-acc-rev-e9f9b0178/` of the `evidence/minicpmo-duplex-kstep-graph` branch.
  `offline_a7a8.txt` is its output. `wrap_count.py` (same arguments) counts how the server TTFP key relates to
  `stats_ttfp_ms` per reply; `wrap_count.txt` is its output.
  Run: `python3 offline/offline_a7a8.py <vllm-omni checkout at the branch> <dir holding the a7*/a8* run dirs>`
  The script globs `a[78]-*acc*`, so it can point at a checkout of that evidence branch.
- `s1-smoke-de10ef8f2/`: 1x H100 serving run of the branch (see `revisions.txt`). Each `br/c*/openai-*.json` holds
  the per-request rows with `stats_ttfp_ms` and the flat `*_duplex_stats_ttfp_ms` keys; `br/c*/stats/` the raw
  `session.stats` per sample; `br/c*/bench.log` the printed summary; `br/c*/responses/` the returned text;
  `br/c*/audio/` the reply audio; `br/server.log` the server log.
- `u36-unit-de10ef8f2/`: CPU unit run (`u36_stats_ttfp1207.py`): `tests/benchmarks/`, `tests/clients/` and two
  `tests/e2e/features/fullduplex/` client tests on the branch (`unit-br.xml`) and on main `62a25c33d` (`unit-main.xml`)
  in one `vllm/vllm-openai:v0.34.0` CPU container; `driver.log` is the pytest output.
