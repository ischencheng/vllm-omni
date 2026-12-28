"""2026-12-28 (CPU): time of one llm2tts_chunked call on the event loop, by prompt length. #10520 83e72c259.
One 160-token reply, one Thinker output per token, DELTA payloads with 4096-wide rows; 7 replies per prompt length, the first is warm-up."""
import json, os, statistics as st, sys, time
sys.path.insert(0, "/opt/vllm-omni"); os.chdir("/opt/vllm-omni")
import torch
from tests.model_executor.stage_input_processors import test_minicpmo_4_5_turn_chunked as T
from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import llm2tts_chunked
W = 4096
T._row = lambda position, token_id: torch.full((1, W), float(token_id))
res = {}
for P in (128, 1024, 8192, 32768):
    idle, emit, copy, totals = [], [], [], []
    for rep in range(7):
        th = T._Thinker([5] * (P - 1) + [T.TTS_BOS], request_id=f"r{P}-{rep}")
        ctx = T._context(); tot = 0.0
        for tok in list(range(1000, 1160)) + [T.TTS_EOS]:
            out = th.step([tok], finished=tok == T.TTS_EOS)
            t = time.perf_counter(); r = llm2tts_chunked([out], None, False, ctx); d = (time.perf_counter() - t) * 1e6
            t = time.perf_counter(); _ = list(out.prompt_token_ids) + list(out.outputs[0].cumulative_token_ids); c = (time.perf_counter() - t) * 1e6
            if rep:
                (emit if r else idle).append(d); copy.append(c); tot += d
        if rep: totals.append(tot / 1000)
    q = lambda v, p: round(sorted(v)[min(len(v) - 1, int(p * len(v)))], 1)
    res[P] = {"no_block_us_p50_p99": [q(idle, .5), q(idle, .99)], "block_us_p50_p99": [q(emit, .5), q(emit, .99)], "list_copy_us_p50": q(copy, .5),
              "reply_total_ms": round(st.median(totals), 2), "calls": [len(idle), len(emit)]}
    print(P, json.dumps(res[P]), flush=True)
json.dump(res, open(os.path.join(os.environ["OUT_DIR"], "bridge_cost.json"), "w"), indent=1)
