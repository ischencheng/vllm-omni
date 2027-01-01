"""One-word replies ("Four.", "Blue") in every committed rows.json on this branch: python3 one_word_replies.py
Counts replies, replies over 8 s and replies at the 2048-code cap (82 s) per profile, and lists the long ones. A rows.json committed twice is counted once.
TURN lists the arms that ran minicpmo_4_5_turn.yaml; every other arm ran the chunked profile, `before/` with the scheduler fix disabled and so left out."""
import collections, hashlib, json, subprocess
from pathlib import Path

TURN = {"0-turn", "turn", "turn-r1", "turn-r2", "main-turn", "main-turn-r1"}
root = Path(__file__).resolve().parent
seen, n, over, cap, lines = set(), *(collections.Counter() for _ in range(3)), []
for rel in map(Path, subprocess.check_output(["git", "ls-files", "*rows.json"], cwd=root, text=True).split()):
    data = (root / rel).read_bytes()
    if rel.parent.name == "before" or hashlib.md5(data).hexdigest() in seen:
        print("skipped:", rel); continue
    seen.add(hashlib.md5(data).hexdigest())
    arm = "turn" if rel.parent.name in TURN else "chunked"
    for r in json.loads(data):
        text, audio = (r.get("text") or "").strip(), r.get("audio_s") or 0
        if text in ("Four.", "Four", "Blue.", "Blue") and audio:
            n[arm] += 1; over[arm] += audio > 8; cap[arm] += audio > 81
            if audio > 8:
                lines.append(f"{arm:8s}{rel.parent}  {text}  {audio:.1f} s")
for arm in ("turn", "chunked"):
    print(f"{arm}: {n[arm]} one-word replies, {over[arm]} over 8 s, {cap[arm]} at the cap")
print(*sorted(lines), sep="\n")
