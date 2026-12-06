"""Debug-only edit for a scratch tree (never committed): log the codec penalty window of the first frames of every
native duplex condition, on the per-frame K-step loop (up to 4 frames) and on the fused bank refresh (up to 2).

python apply_dbg_window2.py <tree>

Lines: "[dbgwin] path=<eager|fused> rid=<id> seq=<condition seq> turn_start=<0|1> step=<n> window=<codes>".
"""

import sys
from pathlib import Path

tree = Path(sys.argv[1])
p = tree / "vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_tts.py"
s = p.read_text()

old = "            if native_duplex:\n                state[\"host_condition_seq\"] = condition_seq\n"
assert s.count(old) == 1, "state seq anchor"
s = s.replace(old, old + "                state[\"_dbg_turn_start\"] = bool(isinstance(meta, Mapping) and meta.get(\"turn_start\"))\n", 1)

old = ("            if not isinstance(codes, torch.Tensor):\n"
       "                codes = torch.empty(0, dtype=torch.long, device=history_device)\n"
       "            else:\n"
       "                codes = codes.to(device=history_device, dtype=torch.long).reshape(-1)\n")
assert s.count(old) == 1, "eager window anchor"
s = s.replace(old, old + (
    "            if \"host_condition_seq\" in state and state.get(\"_dbg_eager\", 0) < 4:\n"
    "                state[\"_dbg_eager\"] = state.get(\"_dbg_eager\", 0) + 1\n"
    "                logger.warning(\"[dbgwin] path=eager rid=%s seq=%s turn_start=%d step=%s window=%s\", request_id,\n"
    "                               state.get(\"host_condition_seq\"), int(bool(state.get(\"_dbg_turn_start\"))),\n"
    "                               state.get(\"step\"), codes.reshape(-1).tolist()[-16:])\n"), 1)

old = "                refresh.append((entry.slot, signature, [int(token) for token in history]))\n"
assert s.count(old) == 1, "fused refresh anchor"
s = s.replace(old, old + (
    "                if \"host_condition_seq\" in state and state.get(\"_dbg_fused\", 0) < 2:\n"
    "                    state[\"_dbg_fused\"] = state.get(\"_dbg_fused\", 0) + 1\n"
    "                    logger.warning(\"[dbgwin] path=fused rid=%s seq=%s turn_start=%d step=%s window=%s\", request_id,\n"
    "                                   state.get(\"host_condition_seq\"), int(bool(state.get(\"_dbg_turn_start\"))),\n"
    "                                   state.get(\"step\"), [int(t) for t in history][-16:])\n"), 1)
p.write_text(s)
print("debug window edit (v2) applied to", tree)
