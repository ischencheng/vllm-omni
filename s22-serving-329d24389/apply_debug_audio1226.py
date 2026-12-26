"""Debug-only edit for a scratch tree (never committed): Omni-DuplexEval writes each session's raw
session.stats to $SPEC_DUMP_STATS/<sample id>.json (as apply_debug.py) and the session's reply audio
(all response.output_audio.delta bytes, PCM16 mono) to $SPEC_DUMP_AUDIO/<sample id>.wav.

python apply_debug_audio1226.py <tree>   (copy of apply_debug_audio1215.py with the anchors of main 41a7bb9b3)
"""

import sys
from pathlib import Path

tree = Path(sys.argv[1])
p = tree / "vllm_omni/benchmarks/duplex/omni_duplex_eval_runner.py"
s = p.read_text()
old = "                request_deadline=request_deadline,\n            )\n        try:\n            await _close_duplex_session("
assert s.count(old) == 1
s = s.replace(old, "                request_deadline=request_deadline,\n            )\n" + (
    "            if __import__('os').environ.get('SPEC_DUMP_STATS') and session_stats:\n"
    "                (__import__('pathlib').Path(__import__('os').environ['SPEC_DUMP_STATS']) / f'{sample.id}.json').write_text(\n"
    "                    __import__('json').dumps(session_stats))\n") + "        try:\n            await _close_duplex_session(", 1)
old = "    result = GenerateSampleResult(\n        output=output,\n"
assert s.count(old) == 2  # main cfda89ba0: the stats path comes first, a second path returns without stats
s = s.replace(old, (
    "    if __import__('os').environ.get('SPEC_DUMP_AUDIO'):\n"
    "        import wave as _dbg_wave\n"
    "        with _dbg_wave.open(str(__import__('pathlib').Path(__import__('os').environ['SPEC_DUMP_AUDIO']) / f'{sample.id}.wav'), 'wb') as _dbg_f:\n"
    "            _dbg_f.setnchannels(1)\n"
    "            _dbg_f.setsampwidth(2)\n"
    "            _dbg_f.setframerate(int(client.events.output_sample_rate_hz or 24000))\n"
    "            _dbg_f.writeframes(bytes(client.events.audio_bytes()))\n") + old, 1)
p.write_text(s)
print("debug edit applied to", tree)
