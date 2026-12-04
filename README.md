# Evidence for vllm-project/vllm-omni#10432

Raw records behind the tables in the PR description. Input media from the
Omni-DuplexEval dataset (`.media/`) and torch traces are left out; everything
else is as the runs wrote it.

| Directory | What | Trees | Hardware, image |
| --- | --- | --- | --- |
| `g5b-kstep16-ab/` | Serving A/B, three servers one after another: `main/` (main `0781f0f9a`), `br/` (branch `53ba0a311`), `nok/` (main with the #10288 no-K control). Each arm has `c1/`, `c4/`, `c8/`, `c8_3/` with the `vllm bench serve` result JSON, `bench.log`, per-session `stats/*.json` (`session.stats`, the per-chunk rows the latency table uses), Prometheus metrics before and after, plus the arm's `overlay.yaml` and `server.log`. `summary.json` is the table. | main `0781f0f9a`, branch `53ba0a311` | 1x H100, `vllm/vllm-openai:v0.33.0` |
| `a4-accuracy-ab/` | Omni-DuplexEval nightly C8 case, `acc/` (branch) and `accmain/` (main), same container. `c8/responses/run-*/` holds every sample's returned sentences with start and end times, per-task folders and `evaluation/*.judge.jsonl` with the judge's verdicts; `judge.log`, `server.log`, `overlay.yaml` per arm. | main `0781f0f9a`, branch `53ba0a311` | 2x H100, `vllm/vllm-openai:v0.33.0` |
| `a5c-accuracy-repeat-a100/` | The same case, A100 #1: `acc2` (branch), `accmain2` (main) and `accnofix` (the branch without `3633a4595`). | main `0781f0f9a`, branch `53ba0a311` | 2x A100-80GB, `vllm/vllm-openai:v0.33.0` |
| `a6-accuracy-repeat2-a100/` | A100 #2 and #3: `acc3`/`acc4` (branch), `accmain3`/`accmain4` (main). | same | 2x A100-80GB, `vllm/vllm-openai:v0.33.0` |
| `g10-rollover384-8d4e09020/` | Rollover smoke on the current head (main `5dd51173a` merged in): the same deploy config with the Talker `max_model_len` cut to 384, 8 sessions at c1 and 8 at c4 on the nightly C8 ids. `rollbr/c1`, `rollbr/c4` have the bench result JSON (completed sessions, reply audio seconds), each session's returned sentences under `responses/`, and `bench.log`; `rollbr/server.log` has the `[kstep-cuda-graph]` replay counters. | branch `8d4e09020` | 1x H100, `vllm/vllm-openai:v0.34.0` |
| `g12-head-ab-93e31e39b/` | Same-container A/B on the current head: `br/` (branch `93e31e39b`) then `main/` (main `5dd51173a`), each a c8 warm pass, then c1 (8 sessions), c4 (16), c8 (`c8_3`, 16) on the nightly C8 ids, soundtrack mix. Each level has `audio/<sample>.wav` (the session's reply audio, PCM16), `responses/` (returned sentences with timings), `stats/<sample>.json` (raw `session.stats`), the bench result JSON and `ledger.json` (per-chunk table from `ledger.py`). Both trees carry `apply_debug_audio.py`, a bench-side dump only. `unit-br.xml` and `unit-main.xml` are the GPU unit runs (`tests/model_executor/models/minicpmo_4_5`, `tests/worker/test_talker_cuda_graph.py`, `tests/worker_v2`). | branch `93e31e39b`, main `5dd51173a` | 1x H100, `vllm/vllm-openai:v0.34.0` |
| `audit.py`, `acc_table.py` | The driver that started the servers and benches, and the script that builds the accuracy table from `responses/`. | | |
| `pr_rescore_9969.py`, `pr_rescore_9969_1128.txt` | The four rounds rescored with the #9969 rule (an empty correction reply scores 0): main 32/144, branch 33/144. | | |

The runs on `53ba0a311` did not save generated audio (their responses hold the text with timings); `g12-head-ab-93e31e39b/` does.
