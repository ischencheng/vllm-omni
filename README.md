# Evidence: duplex TTFP from the speak-open chunk in session.stats

Branch under test: `fix/duplex-stats-ttfp` on vllm-project/vllm-omni main `62a25c33d`, vLLM 0.34.0. The serving run and `u36` are on
`de10ef8f2`; `bcffba56a` finds the speak-open chunk across the epoch's turns, and `u38` plus `offline/rule_compare.*` are on it.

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
- `offline/rule_compare.py` / `rule_compare.txt`: the branch's function at `bcffba56a` against the first-Talker-chunk-of-the-
  response's-own-turn rule, on the a7/a8 runs and on `s1-smoke-de10ef8f2/` (`python3 offline/rule_compare.py <checkout> <run dir>...`).
- `u38-unit-bcffba56a/`: `redgreen-old.xml` runs the new previous-turn test on `de10ef8f2` (fails 6030 != 7030),
  `redgreen-br.xml` on `bcffba56a` (passes); `unit-br.xml` / `unit-main.xml` the same suites as `u36` on `bcffba56a` and main.
- `u41-unit-a9480053d/`: the same suites on `a9480053d` (the branch rebased onto main `43fafa6c5`) and on `43fafa6c5`,
  plus the previous-turn test on the branch (`redgreen-br.xml`).
- `s2-smoke-ecce45bb5/`: the same 1x H100 serving run as `s1-smoke-de10ef8f2/` on `ecce45bb5` (the late-span rule),
  see its `revisions.txt`. `offline/s2_check.py` / `s2_check.txt` check every row's `stats_ttfp_ms` in its result
  JSON against the head's function on the dumped raw stats, list the rows the late-span rule withholds (with the value
  the function gives without that rule) and the replies over 1 s (`python3 offline/s2_check.py <checkout> s2-smoke-ecce45bb5`).
- `u43-unit-ecce45bb5/`: `red-old.xml` runs the two new `SessionPerfLedger` tests on `a9480053d` (the `after_final` case
  reads 400 ms instead of being withheld), `green-br.xml` on `ecce45bb5`; `unit-br.xml` / `unit-main.xml` run
  `tests/benchmarks/`, `tests/clients/`, `tests/engine/duplex/` and the two client tests on `ecce45bb5` and main `43fafa6c5`.
- `offline/late_withhold_count.py` / `.txt`: the function on `a9480053d` and on `ecce45bb5` over the saved raw stats of
  `s1-smoke-de10ef8f2/` and the a7/a8 runs, with every row whose value changes
  (`python3 offline/late_withhold_count.py <new checkout> <old checkout> <stats dir>...`).
- `s3-smoke-470c648ac/`: the same serving run on the final head `470c648ac` (late-span rule with its lower bound).
  `offline/s3_check.txt` is `s2_check.py` on it (`python3 offline/s2_check.py <checkout at 470c648ac> s3-smoke-470c648ac`).
- `u44-unit-470c648ac/`: as `u43`, on `470c648ac`, with the three-response test added to the red/green run.
- `offline/late_withhold_count.txt` now compares `a9480053d` with `470c648ac` over the saved stats of `s1`, `s2`, `s3` and the a7/a8 runs.
- `s4-smoke-9c8359c48/`: the same serving run on the final head `9c8359c48` (late-span bound and overlap guard);
  `offline/s4_check.txt` is `s2_check.py` on it. `u45-unit-9c8359c48/`: as `u44`, on `9c8359c48`, with the overlap
  test added to the red/green run. `offline/late_withhold_count.txt` now names both trees in its first lines
  (`a9480053d` and `9c8359c48`) and covers `s1`-`s4` and the a7/a8 runs.
- `u46-unit-22fb0fb0f/`: `tests/benchmarks/test_duplex_session_metrics.py` on `22fb0fb0f` (adds the two-epoch case) and
  main `43fafa6c5`, plus that case on a copy of the branch with the epoch filter removed (`mutant-no-epoch-filter.xml`).
- `offline/guard_only_count.txt`: `late_withhold_count.py` with `470c648ac` as the old tree and `22fb0fb0f` as the new
  one, so only the overlap guard differs; no row changes.
- `u48-dd0ede0e8/` (vLLM 0.35.0): the test for a response listed in two turns on `22fb0fb0f` (fails, reads 2300 ms) and
  on `dd0ede0e8` (passes), in `driver.log`.
- `u52-unit-dcd85db29/` (vLLM 0.35.0): `tests/benchmarks/`, `tests/clients/` and the two client tests on `dcd85db29`
  (main `cfda89ba0` merged in) and on main `cfda89ba0`.
- `s5-smoke-ffffd8c94/` (1x H100, vLLM 0.35.0): the `s4` serving run on `ffffd8c94`, the last span-based version with a
  serving run.

From here on the server records the speak-open append with each audio piece (`submitted_ns`), and the client subtracts.

- `s6-smoke-931529625/` (1x H100): the first server-side version, which took the chunk of the step that emitted the
  piece. `offline/s6_check.txt` (`server_vs_spans.py`) compares every row with the span-based value on the same raw
  stats: 53 of 55 equal, samples 134 and 141 one period short, because the first speaking step had too few codec frames
  for audio. Reply audio left out.
- `offline/ledger_replay.py` / `.txt`: the saved stats of `s1`-`s6` and the a7/a8 runs replayed in time order through
  the head's `SessionPerfLedger`, compared with the span-based value (tree `9ab342dbd`): 780 of 780 equal, and a value
  for the 12 replies the span-based version withholds.
- `u63-unit-c4896ec19/` (CPU, vLLM 0.35.0): the unit suites on the head `c4896ec19` and on main `cfda89ba0`.
- `s9-smoke-c4896ec19/` (1x H100): the serving run on the head; `offline/s9_check.txt` is `server_vs_spans.py` on it.

With main `c4f4058c0` merged in, where MiniCPM-o interruptions keep the epoch (`e8fd2d643`):

- `u66-redgreen-e8fd2d643/` (CPU, vLLM 0.35.0): the interruption cases on the sources of `3b0c971c4` (red: the follow-up
  reply gets the cancelled reply's append) and on `e8fd2d643` (green), then four engine test files on the branch and main.
- `u67-unit-e8fd2d643/` (CPU): the unit suites on the branch and on main `c4f4058c0`.
- `s10-smoke-e8fd2d643/` (1x H100): the serving run without interruptions; `offline/s10_check.txt` is `server_vs_spans.py` on it.
- `s11-interrupt-e8fd2d643/` (1x H100): replies after a client interruption, branch (`rbr`) and `3b0c971c4` (`rpre`).
  `offline/s11_interrupt_check.txt` (`s10_interrupt_check.py`) gives, per follow-up reply, its append's time against the
  interruption and the resulting TTFP; `offline/s11_late_work.txt` the sessions where work of the interrupted reply still
  landed after its last piece.
- `offline/offline_a7a8_head.py` / `.txt`: the a7/a8 table of the PR body, from a replay through the ledger of the head at that time. It calls
  `ledger.begin_output`, which heads after `dca7ef3bc` don't have, so give it a checkout of `dca7ef3bc`.
- `offline/ledger_replay.txt` now covers `s1`-`s6`, `s9` and the a7/a8 runs on the ledger of `e8fd2d643`: 836 of 836 equal.

Head `4364e3f2f`: speaking chunks ordered by submission time, and a reply whose first audio ends the previous response keeps
its own chunks.

- `u70-unit-4364e3f2f/` (CPU): those two cases on the sources of `73ad420ab` (red, both read null) and on the head (green),
  then the unit suites on the head and on main `c4f4058c0`.
- `s12-serving-4364e3f2f/` (1x H100): the serving run without interruptions (`br`) and 48 sessions with a client interruption
  (`rbr`). `offline/s12_check.txt` is `server_vs_spans.py` on `br`, `offline/s12_interrupt_check.txt` the follow-up replies'
  appends against the interruption, `offline/s12_shadow_check.txt` the pieces whose value differs without the handling.
- `offline/ledger_replay.txt` and `offline/offline_a7a8_head.txt` give the same output on this head's ledger.

Head `4383d37d2`: a finished reply's chunks are settled for good, also when their last-stage work arrives
later, and the set of speaking chunks is bounded.

- `u71-unit-4383d37d2/` (CPU): those two cases with the ledger of `4364e3f2f` (red) and on the head (green), then the unit suites
  on the head and on main `c4f4058c0`. `test_late_audio_of_a_timed_out_speaking_unit_is_not_credited_to_the_next_unit` failed on both
  here and passed on both in `u70`.
- `s13-serving-4383d37d2/` (1x H100): `br` on the unmodified server code, `rsh` with the interruptions and `dbg_submitted_ns`.
  `offline/s13_check.txt`, `offline/s13_interrupt_check.txt`, `offline/s13_shadow_check.txt` as for `s12`;
  `offline/s13_period_check.txt` (`period_check.py`) compares every reply with the server's append-origin key.
- `offline/slow_reply_queue.py` / `.txt`: where the a7/a8 replies over 1 s spent their TTFP, from the named append's own spans.
- `offline/ledger_replay.txt` and `offline/offline_a7a8_head.txt` give the same output on this head's ledger.

Head `dca7ef3bc` (the PR's final code): the output's chunk is context-local, so a task spawned while handling an output keeps it.

- `u72-unit-dca7ef3bc/` (CPU): the spawned-task case with the ledger of `4383d37d2` (red) and on the head (green), then the unit
  suites on the head and on main `c4f4058c0`.
- `s14-serving-dca7ef3bc/` (1x H100): `br` at c8 and c16 on the unmodified server code, `rsh` with the interruptions and
  `dbg_submitted_ns`. `offline/s14_*.txt` as for `s13`.
- `offline/ledger_replay.txt` and `offline/offline_a7a8_head.txt` give the same output on this head's ledger.

## 2026-12-18: per-turn speak-open record (head `d1fc08397`, main `2a9492a57` merged in, vLLM 0.35.0)

The ledger now records, per `(epoch, model_turn_id)`, the chunk whose stage-0 output first went to the next stage, for plugins
that declare `supports_speak_open_stats` (MiniCPM-o 4.5), and reports its `submitted_ns` as the turn's `speak_open_ns`.

- `s16-serving-250a6b671/`: 1x H100 serving of the head's server code (`d1fc08397` changes only tests), soundtrack mix, c8 and
  c16, no interruption (`s16_stats_ttfp_gate1218.py`, `audit5.py`, phase `br`). Bench client debug edits only; see `revisions.txt`.
  The input videos the runner copies into `responses/**/.media/` are left out.
- `s15-serving-2f501e97b-990ca4bb5/`: `sh/` and `rsh/` on `2f501e97b`, which records both the per-turn `speak_open_ns` and the
  previous version's per-piece `submitted_ns`; `sh/` is c8 and c16 without interruptions, `rsh/` the 24 PR_correction ids at
  c8 with each clip streamed twice and the first reply interrupted (`interrupts/` has the client times). `br/` is a repeat of
  c8 and c16 on `990ca4bb5`. `.media/` left out as above.
- `offline/s15_check.py`: per reply, the head's value against the per-piece value (where present), the span-based value of
  `9ab342dbd` and the result JSON, plus the interruption check
  (`python3 offline/s15_check.py <checkout at the head> <checkout at 9ab342dbd> <run dir>`). Outputs: `s15_check.txt`,
  `s16_check.txt`. `s15_period_check.txt`, `s16_period_check.txt`: `offline/period_check.py` on the result JSONs.
- `u75-unit-d1fc08397/`: CPU unit run (`u75_stats_ttfp_tests1218.py`): the same suites as `u72` on the head (`unit-br.xml`) and
  on main `2a9492a57` (`unit-main.xml`), the files with the new cases alone (`unit-new.xml`), and the `model_time` test that
  failed once on the branch in an earlier run, five times alone on each (`unit-flake-*.xml`).
- `u76-unit-2ff7893d5/`: the same suites on head `2ff7893d5` (the stats TTFP summarized outside the final-turn block) and on
  main `2a9492a57`, and the files with the new cases alone (`unit-new.xml`).
- `offline/over_period_cause.py` / `over_period_cause.txt`: for every reply over 1 s by `speak_open_ns` in `s15-*` and
  `s16-*`, how long after its submission the speak-open unit's last stage span ends, and whether the server was idle before the
  next unit came (`python3 offline/over_period_cause.py <run dir>/<phase> ...`).
- `u77-flakes-2ff7893d5/`, `u78-flake20-2ff7893d5/`: `test_session_runner_model_time.py` tests that failed branch-only once in a
  full-suite run (that file runs without session stats), alone on the head and on main, alternating: u77 five times each for two
  tests, u78 twenty times each for `test_a_commit_waiting_on_a_stalled_resubmission_of_a_settled_turn_is_bounded`
  (`flake-<br|main>-<i>.xml`).
- `u79-unit-ae500d9b1/`: the same suites on `ae500d9b1` (`2ff7893d5` with main `c254b625e` merged in, which brings #12560) and on main
  `c254b625e`, and the files with the new cases alone.
- `s19-serving-025f6ee1e/`: the head `025f6ee1e` (main `ad07c495a` merged in), 1x H100. `no-interruption/`: c8 (24 sessions) and c16 (48),
  soundtrack mix. `interruptions/`: 24 nightly PR_correction ids at c8, question mix, each clip streamed twice, the first reply
  interrupted at its 2nd audio delta. Checks: `offline/s19a_*.txt`, `offline/s19b_*.txt`, `offline/s19_over_period.txt`.
- `u88-unit-025f6ee1e/`: units on the head (`engine/`, `bench/`, `models/`) and on main `ad07c495a` (`main/`). `red/`: the interruption
  tests on `c8a4854b2` with only `test_resident_interruption.py` from the head (`unit-red.xml`), and on the head (`unit-green.xml`).
  `red-empty-handoff/` (`u84_red1223.py`): the two empty hand-off cases on `a4e2d052f` and on `a27e2751e`.
  `wan-main/` (`u89_wan_flake1223.py`): the `bench/` part twice on main `ad07c495a`.
- `u100-unit-bca33e176/`: units on the head `bca33e176` (a turn's speak-open time goes with the turn, never a retained turn's): `unit-duplex.xml`
  (`tests/engine/duplex/`, `tests/engine/test_duplex_orchestrator.py`), `unit-bench.xml` (`tests/benchmarks/`, `tests/clients/` and the two
  client tests). `redgreen.txt`: `test_perf_ledger.py` with `025f6ee1e`'s `perf_ledger.py` and with the head's.
- `u105-unit-fc52c01af/`: the head `fc52c01af` (adds the Sage assertion): `unit-duplex.xml` and `unit-models.xml` (the MiniCPM-o, Sage and
  Realtime-Venus model tests).

## 2026-12-26: `cc28f4f2a` (main `41a7bb9b3` merged in, which has #12339), vLLM 0.36.0. The commits after it only change `docs/cli/bench/serve.md`.

- `s23-serving-cc28f4f2a/` (1x H100, `s22_merged1226.py --what ttfp --phases br@8:24+16:48`): the `s19` no-interruption run with `unit_receipts`, c8 and c16.
- `s24-serving-c32-cc28f4f2a/` (`--max-sessions 32 --phases br@32:64`): the same at c32 on a server with `max_sessions: 32`.
- `s25-interrupt-cc28f4f2a/` (`--no-receipts --phases rbr@8:24`): the interrupted run, with `apply_debug_interrupt1226.py`.
- `u112-unit-cc28f4f2a/` (CPU, `u112_1226.py`): `unit-ttfp-*.xml` on the branch and `unit-main-*.xml` on main `41a7bb9b3`; `bench` is `tests/benchmarks/`, `tests/clients/`
  and the two client tests, `duplex` `tests/engine/duplex/` and `test_duplex_orchestrator.py`, `plugins` the MiniCPM-o duplex, Sage and Realtime-Venus model tests.
- `offline/three_keys.py` / `.txt`: the three TTFP keys on every reply of those runs, and how many periods the append-origin keys read short.
  `offline/s23_s24_check.txt` and `offline/s25_check.txt`: `s15_check.py` on them (head, span-based tree `9ab342dbd`).
- `offline/main1226_rule.py` / `.txt`: what the server key would read under main's rule since #12339, on the two nightly-case runs recorded before it.
  Run: `python3 offline/main1226_rule.py <checkout at dca7ef3bc> <level dir>...` (needs `offline_a7a8_head.py` next to it).
- `u120-trial-merge-4a2e7c144/` (CPU, `u120_1228.py`): the suites of `u112-unit-cc28f4f2a/` on `12605fd4e` merged with main `4a2e7c144` (`unit-ttfp-*.xml`) and on that main.
- `s26-serving-97901a09a/` (1x H100, vLLM 0.36.0, `s22_merged1226.py --what ttfp --phases br@8:24`): the c8 run of `s23-serving-cc28f4f2a/` on the PR head, main
  `5e688bbaa` merged in (MiniCPM-o 5.5, #12930). `offline/s26_three_keys.txt`: the three TTFP keys on its replies.
- `u125-unit-97901a09a/` (CPU, `u125_1228.py`): the suites of `u112-unit-cc28f4f2a/` plus the MiniCPM-o 5.5 tests on the head and on main `5e688bbaa`.
