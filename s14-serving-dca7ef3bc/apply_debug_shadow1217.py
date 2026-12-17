"""Debug-only edit for a scratch tree (never committed): next to each audio piece's submitted_ns, session.stats also carries
dbg_submitted_ns, what the same ledger would record without the interruption handling (same take rules, no interrupt()).

python apply_debug_shadow1217.py <tree>
"""

import sys
from pathlib import Path

p = Path(sys.argv[1]) / "vllm_omni/engine/duplex/session/perf_ledger.py"
s = p.read_text()


def sub(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)


sub("        self._settled_through_ns = 0\n", "        self._settled_through_ns = 0\n        self._dbg_chunks: dict = {}\n        self._dbg_settled = 0\n")
cond = "            if self.stages and int(stage_id) == self.stages[-1][0] and chunk.submitted_ns > self._settled_through_ns:\n"
sub(cond, cond.replace("_settled_through_ns", "_dbg_settled")
    + "                self._dbg_chunks.setdefault((int(epoch), int(seq)), chunk.submitted_ns)\n" + cond)
sub("    def record_audio(self", "    def _dbg_take(self, through_ns):\n        if through_ns is None:\n            return None\n"
    "        taken = [c for c, ns in self._dbg_chunks.items() if ns <= through_ns]\n"
    "        return min((self._dbg_chunks.pop(c) for c in taken), default=None)\n\n    def record_audio(self")
sub("        turn.audio.append(\n", "        dbg = self._dbg_take(self._output_ns())\n        turn.audio.append(\n")
sub("                submitted_ns=self._take_speaking_chunks(self._output_ns()),\n            )\n        )\n",
    "                submitted_ns=self._take_speaking_chunks(self._output_ns()),\n            )\n        )\n        turn.audio[-1].dbg = dbg\n")
sub("            self._take_speaking_chunks(self._clock())\n        elif not next_started:\n",
    "            self._dbg_take(self._clock())\n            self._take_speaking_chunks(self._clock())\n        elif not next_started:\n"
    "            dbg_ns = self._output_ns()\n            self._dbg_settled = dbg_ns or self._dbg_settled\n            self._dbg_take(dbg_ns)\n")
sub('''                "submitted_ns": None if piece.submitted_ns is None else piece.submitted_ns - origin,
''', '''                "submitted_ns": None if piece.submitted_ns is None else piece.submitted_ns - origin,
                "dbg_submitted_ns": None if getattr(piece, "dbg", None) is None else piece.dbg - origin,
''')
p.write_text(s)
print("shadow edit applied to", sys.argv[1])
