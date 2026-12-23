"""#10520 ac8443377 (2026-12-23), 1x H100: do the two CUDA knobs the chunked profile inherits from #12305 cost it throughput at c8?

python s6m_chunk_tune.py --arms turn,asis,nomps     one server per arm, same tree
  turn   minicpmo_4_5_turn.yaml
  asis   minicpmo_4_5_turn_chunked.yaml
  nomps  asis without CUDA_MPS_ACTIVE_THREAD_PERCENTAGE on Code2Wav
  noadm  asis without the Talker's prefill admission batching
  both   asis without either
Per server, after three warm-ups: one c4 batch and three c8 batches of the s6l_head_ab.py mix (24 requests, new prefixes per batch).
-> $OUT_DIR/<n>-<arm>/{server.log,rows.json}, $OUT_DIR/tune.json. No transcription."""
import argparse
import json
import os
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_bench import MODEL, OUT, PORT, deploy_dir, wait_ready  # noqa: E402
from s6l_head_ab import CLASSES, PROMPTS, batch, request  # noqa: E402

MPS = "      - stage_id: 2\n        env: {}\n"
ADM = "      - stage_id: 1\n        additional_config: {}\n"
OVER = {"nomps": MPS, "noadm": ADM, "both": ADM + MPS}
ap = argparse.ArgumentParser()
ap.add_argument("--arms", required=True)
results = []
for n, arm in enumerate(ap.parse_args().arms.split(",")):
    out = OUT / f"{n}-{arm}"
    out.mkdir(parents=True)
    if arm in OVER:
        cfg = deploy_dir() / f"tune_{arm}.yaml"
        cfg.write_text("base_config: minicpmo_4_5_turn_chunked.yaml\nplatforms:\n  cuda:\n    stages:\n" + OVER[arm])
        (out / "overlay.yaml").write_text(cfg.read_text())
    else:
        cfg = deploy_dir() / {"turn": "minicpmo_4_5_turn.yaml", "asis": "minicpmo_4_5_turn_chunked.yaml"}[arm]
    template = deploy_dir().parent / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja"
    log = open(out / "server.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1",
                             "--port", str(PORT), "--deploy-config", str(cfg), "--trust-remote-code", "--chat-template", str(template),
                             "--chat-template-content-format", "openai"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd="/work")
    res, rows = {"n": n, "arm": arm, "batches": []}, []
    try:
        ok, startup = wait_ready(proc, 1800)
        res["ready"] = ok
        print(f"[{n}-{arm}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            print("\n".join((out / "server.log").read_text(errors="replace").splitlines()[-40:]), flush=True)
            continue
        for k, p in enumerate(PROMPTS["medium"][:2] + PROMPTS["long"][:1]):
            request(f"Warm up {k}. " + p)
        for conc, rep in ((4, 0), (8, 0), (8, 1), (8, 2)):
            jobs = [(c, f"Batch {conc}-{rep}-{j}. " + ps[j % len(ps)]) for j in range(8) for c, ps in CLASSES.items()]
            got, wall = batch(jobs, conc)
            for r in got:
                r.pop("_pcm", None), r.pop("_rate", None)
                rows.append(dict(r, conc=conc, rep=rep))
            aud = sum(r.get("audio_s") or 0 for r in got)
            b = {"conc": conc, "rep": rep, "wall_s": round(wall, 2), "audio_s": round(aud, 1), "bad": sum(1 for r in got if r.get("error") or not r.get("audio_s")),
                 "underrun_max": max(r.get("underrun_max_s") or 0 for r in got),
                 "ttfa_p50": {c: round(st.median(r["ttfa_s"] for r in got if r["cls"] == c and "ttfa_s" in r), 3) for c in CLASSES}}
            res["batches"].append(b)
            print(f"[{n}-{arm}] {json.dumps(b)}", flush=True)
    finally:
        (out / "rows.json").write_text(json.dumps(rows))
        res["runtime_env"] = [ln[-200:] for ln in (out / "server.log").read_text(errors="replace").splitlines()
                              if "Prefill admission" in ln or "MPS_ACTIVE" in ln][:6]
        results.append(res)
        (OUT / "tune.json").write_text(json.dumps(results, indent=1))
        try:
            os.killpg(proc.pid, 15)
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            os.killpg(proc.pid, 9)
        log.close()
        time.sleep(5)
