# Evidence for the MiniCPM-o turn Thinker prefix cache PR

| Directory | What | Tree | Hardware, image |
| --- | --- | --- | --- |
| `ab-main-5dd51173a/` | Same-container A/B on main `5dd51173a` (clean tree): `off-r*` is `minicpmo_4_5_turn.yaml` as is, `on-r*` adds `platforms.cuda.stages[0].enable_prefix_caching: true`; order off, on, on, off. Each arm has `results.json` (every request: workload, conversation, turn, returned text, TTFT, first audio, latency, usage, Whisper transcript and WER for the audio replies, MMLU gold and prediction; plus `/metrics` prefix-cache and spec-decode lines), `wav/` (the reply audio of the `conv_audio` turns), `overlay.yaml` and `server.log`. `analyze.txt` is the summary table and the reply agreement between runs. | main `5dd51173a` | 1x H100, `vllm/vllm-openai:v0.34.0` |
| `head-6c4ac231f/` | The same workloads once on the branch head with the profile as shipped. | branch `6c4ac231f` | 1x H100, `vllm/vllm-openai:v0.34.0` |
| `chat-template-check.log` | The checkpoint's chat template and `minicpmo45_native.jinja` rendered on the same two-turn prompt (CPU). | main `5dd51173a` | CPU |

`pc3_ab.py` is the driver (start one server per arm, warm it, run the workloads), `analyze.py` builds the table, `probe_template.py` renders the templates.
