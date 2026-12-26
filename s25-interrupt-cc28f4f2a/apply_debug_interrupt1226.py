"""Debug-only edit for a scratch tree (never committed), on top of apply_debug_audio1215.py: with SPEC_INTERRUPT=<n>, each
Omni-DuplexEval session interrupts a reply at its n-th audio delta, up to SPEC_INTERRUPT_MAX replies, alternating
response.cancel and output_audio_buffer.clear. $SPEC_DUMP_STATS/../interrupts/<sample id>.json gets each interruption's
monotonic time plus the monotonic time around the session.stats fetch, so the stats clock can be aligned on the same host.
With SPEC_REPEAT=1 the clip (audio and frames) is streamed twice in one session, so its question is asked again after the
interrupted reply, and even sample ids interrupt with response.cancel, odd ones with output_audio_buffer.clear (s11).

python apply_debug_interrupt1226.py <tree>   (copy of apply_debug_interrupt1217.py for main 41a7bb9b3, after apply_debug_audio1226.py)
"""

import sys
from pathlib import Path

tree = Path(sys.argv[1])
p = tree / "vllm_omni/benchmarks/duplex/omni_duplex_eval_runner.py"
s = p.read_text()
old = "        ack_task = asyncio.create_task(_ack_playback(client))\n        if not realtime:\n"
assert s.count(old) == 1
s = s.replace(old, "        _dbg_marks: list = []\n        _dbg_task = asyncio.create_task(_dbg_interrupt(client, _dbg_marks, sample.id))\n" + old)
old = "    # Short instruction audio must not cut off the clip's remaining frames.\n"
assert s.count(old) == 1
s = s.replace(old, (
    "    if __import__('os').environ.get('SPEC_REPEAT'):\n"
    "        _dbg_len = math.ceil(prepared.duration) * PCM16_SAMPLE_RATE * PCM16_BYTES_PER_SAMPLE\n"
    "        _dbg_pcm = prepared.pcm[:_dbg_len].ljust(_dbg_len, b'\\0')\n"
    "        prepared = __import__('dataclasses').replace(prepared, pcm=_dbg_pcm * 2, duration=2.0 * math.ceil(prepared.duration),\n"
    "            frames=[*prepared.frames, *((t + math.ceil(prepared.duration), f) for t, f in prepared.frames)])\n") + old)
old = "                request_deadline=request_deadline,\n            )\n            if __import__('os').environ.get('SPEC_DUMP_STATS')"
assert s.count(old) == 1
_tail = "            if __import__('os').environ.get('SPEC_DUMP_STATS')"
s = s.replace(old, old[:-len(_tail)] + (
    "            if __import__('os').environ.get('SPEC_DUMP_STATS') and session_stats:\n"
    "                _dbg_dir = __import__('pathlib').Path(__import__('os').environ['SPEC_DUMP_STATS']).parent / 'interrupts'\n"
    "                _dbg_dir.mkdir(exist_ok=True)\n"
    "                (_dbg_dir / f'{sample.id}.json').write_text(__import__('json').dumps(\n"
    "                    {'marks': _dbg_marks, 'fetched_ns': time.monotonic_ns(), 'generated_at_ns': session_stats.get('generated_at_ns')}))\n") + _tail)
s += '''

async def _dbg_interrupt(client, marks, sample_id) -> None:
    import os

    nth, most = int(os.environ.get("SPEC_INTERRUPT", "0")), int(os.environ.get("SPEC_INTERRUPT_MAX", "2"))
    if not nth:
        return
    seen: dict[str, int] = {}
    at = 0
    while len(marks) < most:
        await asyncio.sleep(0.02)
        events = client.events.events
        while at < len(events) and len(marks) < most:
            event = events[at]
            at += 1
            response_id = event.get("response_id")
            if event.get("type") not in ("response.output_audio.delta", "response.audio.delta") or not response_id:
                continue
            seen[response_id] = seen.get(response_id, 0) + 1
            if seen[response_id] != nth:
                continue
            turn = int(sample_id) if os.environ.get("SPEC_REPEAT") else len(marks)
            kind = "response.cancel" if turn % 2 == 0 else "output_audio_buffer.clear"
            marks.append({"response_id": response_id, "kind": kind, "sent_ns": time.monotonic_ns()})
            await client.send({"type": kind})
'''
p.write_text(s)
print("interrupt edit applied to", tree)
