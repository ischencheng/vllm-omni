"""Per-chunk ledger from raw session.stats dumps (offline; stdlib only).

python ledger.py <level dir with stats/*.json> [--period-ms 1000]

Chunks: every chunk of a done turn; of an open (never closed) turn, all but the last, whose
spans may still be missing. Cancelled turns are skipped: the ledger never finalizes them.
Listen/speak = whether the Talker (stage 1) worked on the chunk. Halves split a session's
kept chunks by order. A stall is a chunk with over 2 s of Stage-0 work (first use of an
encoder or batch shape); chunks of that session queued behind it are stalled too. "steady"
excludes them and "raw" keeps them.
Code2Wav reports no spans, so block time ends at the Thinker/Talker work; PCM rows use the
emitted audio.
"""

import argparse
import glob
import json
import os


def pct(values, q):
    if not values:
        return None
    s = sorted(values)
    return round(s[min(len(s) - 1, int(round(q / 100 * (len(s) - 1))))], 1)


def dist(values):
    return {"n": len(values), "p50": pct(values, 50), "p90": pct(values, 90), "p99": pct(values, 99),
            "max": round(max(values), 1) if values else None}


def union_ms(spans):
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted((int(s), int(s) + int(d)) for s, d in spans):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total / 1e6


def session_rows(doc, sid):
    chunks, pcm = [], []
    for turn in doc.get("turns") or []:
        if turn.get("status") == "cancelled":
            continue
        tchunks = sorted(turn.get("chunks") or [], key=lambda c: c["submitted_ns"])
        keep = tchunks if turn.get("status") != "open" else tchunks[:-1]
        speaking = []
        for ch in keep:
            work = {int(w["stage_id"]): w.get("spans") or [] for w in ch.get("stage_work") or []}
            every = [s for spans in work.values() for s in spans]
            if not every:
                continue
            sub = int(ch["submitted_ns"])
            end = max(int(s) + int(d) for s, d in every)
            first = min(int(s) for s, _ in every)
            row = {"sid": sid, "seq": ch["seq"], "sub": sub, "first": first, "end": end,
                   "block_ms": (max(end, sub) - sub) / 1e6, "queue_ms": (first - sub) / 1e6, "busy_ms": union_ms(every),
                   "s0_ms": union_ms(work.get(0, [])), "s1_ms": union_ms(work.get(1, [])),
                   "speaking": bool(work.get(1))}
            chunks.append(row)
            if row["speaking"]:
                speaking.append(row)
        audio = sorted(turn.get("audio") or [], key=lambda a: a["emitted_ns"])
        if speaking and audio:
            first_pcm = (int(audio[0]["emitted_ns"]) - speaking[0]["sub"]) / 1e6
            pcm.append({"sid": sid, "kind": "first", "ms": first_pcm})
            if abs(len(audio) - len(speaking)) <= 1:
                for ch, piece in zip(speaking, audio):
                    pcm.append({"sid": sid, "kind": "piece", "ms": (int(piece["emitted_ns"]) - ch["sub"]) / 1e6})
            played = int(audio[0]["emitted_ns"])
            for prev, piece in zip(audio, audio[1:]):
                played = max(played + int(prev["duration_ms"] * 1e6), int(piece["emitted_ns"]))
                pcm.append({"sid": sid, "kind": "underrun", "ms": (int(piece["emitted_ns"]) - (played)) / 1e6})
    return chunks, pcm


def analyze(level_dir, period_ms):
    raw, steady, all_pcm, incidents = [], [], [], []
    files = sorted(glob.glob(os.path.join(level_dir, "stats", "*.json")))
    for f in files:
        sid = os.path.basename(f)[:-5]
        chunks, pcm = session_rows(json.load(open(f)), sid)
        chunks.sort(key=lambda r: r["sub"])
        all_pcm += pcm
        stalls = [(r["first"], r["end"]) for r in chunks if r["s0_ms"] > 2000]
        incidents += [{"sid": sid, "seq": r["seq"], "s0_ms": round(r["s0_ms"])} for r in chunks if r["s0_ms"] > 2000]
        for r in chunks:
            r["stalled"] = any(r["sub"] < end and r["end"] > start for start, end in stalls)
        kept = [r for r in chunks if not r["stalled"]]
        for i, r in enumerate(kept):
            r["half"] = "first" if i < len(kept) / 2 else "second"
        raw += chunks
        steady += kept

    def block(rows):
        b = [r["block_ms"] for r in rows]
        return {"block": dist(b), "queue": dist([r["queue_ms"] for r in rows]), "busy": dist([r["busy_ms"] for r in rows]),
                "s0": dist([r["s0_ms"] for r in rows]),
                "miss_gt_period": round(sum(x > period_ms for x in b) / len(b), 4) if b else None,
                "miss_gt_half": round(sum(x > period_ms / 2 for x in b) / len(b), 4) if b else None}

    out = {"sessions": len(files), "chunks_raw": len(raw), "chunks_steady": len(steady), "stall_chunks": len(raw) - len(steady),
           "stall_incidents": incidents, "raw": block(raw), "steady": block(steady)}
    for label, want in (("listen", False), ("speak", True)):
        rows = [r for r in steady if r["speaking"] == want]
        out[label] = block(rows)
        for half in ("first", "second"):
            out[f"{label}_{half}"] = block([r for r in rows if r["half"] == half])
    out["pcm_first"] = dist([p["ms"] for p in all_pcm if p["kind"] == "first"])
    out["pcm_piece"] = dist([p["ms"] for p in all_pcm if p["kind"] == "piece"])
    under = [p["ms"] for p in all_pcm if p["kind"] == "underrun"]
    out["pcm_late_after_playhead"] = dist(under)
    out["pcm_late_fraction"] = round(sum(x > 0 for x in under) / len(under), 4) if under else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("level_dir")
    ap.add_argument("--period-ms", type=float, default=1000.0)
    args = ap.parse_args()
    print(json.dumps(analyze(args.level_dir, args.period_ms), indent=1))


if __name__ == "__main__":
    main()
