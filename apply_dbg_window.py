"""Debug-only edit for a scratch tree (never committed): log the codec penalty window that the first K-step step of
every native duplex condition uses, and whether that condition started a turn.

python apply_dbg_window.py <tree>

Lines: "[dbgwin] path=<eager|fused> rid=<id> seq=<condition seq> turn_start=<0|1> step=<n> window=<codes>".
eager = the per-frame K-step loop (make_omni_output_multiframe), fused = the CUDA K-step bank refresh (branch only).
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
    "            if \"host_condition_seq\" in state and not state.get(\"_dbg_logged\"):\n"
    "                state[\"_dbg_logged\"] = True\n"
    "                logger.warning(\"[dbgwin] path=eager rid=%s seq=%s turn_start=%d step=%s window=%s\", request_id,\n"
    "                               state.get(\"host_condition_seq\"), int(bool(state.get(\"_dbg_turn_start\"))),\n"
    "                               state.get(\"step\"), codes.reshape(-1).tolist()[-16:])\n"), 1)

old = "                refresh.append((entry.slot, signature, [int(token) for token in history]))\n"
if s.count(old) == 1:
    s = s.replace(old, old + (
        "                if \"host_condition_seq\" in state and not state.get(\"_dbg_logged\"):\n"
        "                    state[\"_dbg_logged\"] = True\n"
        "                    logger.warning(\"[dbgwin] path=fused rid=%s seq=%s turn_start=%d step=%s window=%s\", request_id,\n"
        "                                   state.get(\"host_condition_seq\"), int(bool(state.get(\"_dbg_turn_start\"))),\n"
        "                                   state.get(\"step\"), [int(t) for t in history][-16:])\n"), 1)
    print("fused hook added")
p.write_text(s)
print("debug window edit applied to", tree)
