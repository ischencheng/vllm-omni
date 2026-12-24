"""S6 baseline: MiniCPM-o 4.5 turn MRv2, first audio vs reply length, one server per arm.

python ttfa_len.py --arms v2,v2-ds [--rounds 2] [--conc 1,4]
-> $OUT_DIR/<arm>/{server.log,overlay.yaml,len.json}

Per prompt, c1: one text-only streamed request (first text = prefill, end = decode) and one
text+audio streamed request (stage 0 is FINAL_ONLY when audio is requested, so first text
~= Thinker done; first audio = Thinker done + Talker prefill + first codec chunk + Code2Wav).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_bench import DRAFT, DRAFT_REV, MODEL, OUT, PORT, deploy_dir, host_gpu_state, msgs, one_request, run_batch, strip, wait_ready  # noqa: E402

PROMPTS = {
    "short": [
        "Say hello to me in one short sentence.",
        "What is two plus two? Answer in a few words.",
        "Name one color of the sky. Answer in a few words.",
        "Say good morning in one short sentence.",
    ],
    "medium": [
        "Explain how a hash map handles collisions in about fifty words.",
        "Describe the water cycle in about fifty words.",
        "Explain why the sky is blue in about fifty words.",
        "Give me three tips for better sleep in about fifty words.",
    ],
    "long": [
        "Write a story of about one hundred and twenty words about a robot that learns to paint.",
        "Describe a walk through a busy city market in about one hundred and twenty words.",
        "Explain how vaccines train the immune system in about one hundred and twenty words.",
        "Tell me about the history of the bicycle in about one hundred and twenty words.",
    ],
}


BASE = ["minicpmo_4_5_turn_mrv2.yaml"]
STREAM_BASE = ["minicpmo_4_5_turn_stream.yaml"]


def write_overlay(arm):
    # Arms named s* run the opt-in turn-stream profile (S6 prototype).
    base = STREAM_BASE[0] if arm.startswith("s") else BASE[0]
    text = f"base_config: {base}\n"
    if arm.endswith("-ds"):
        text += ("stages:\n  - stage_id: 0\n    speculative_config:\n      method: dspark\n"
                 f"      model: {DRAFT}\n      revision: {DRAFT_REV}\n      num_speculative_tokens: 7\n")
    path = deploy_dir() / f"_s6_{arm}.yaml"
    path.write_text(text)
    return path


def run_arm(arm, args):
    out = OUT / arm
    out.mkdir(parents=True, exist_ok=True)
    overlay = write_overlay(arm)
    (out / "overlay.yaml").write_text(overlay.read_text())
    template = deploy_dir().parent / "transformers_utils" / "chat_templates" / "minicpmo45_native.jinja"
    cmd = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni",
           "--host", "127.0.0.1", "--port", str(PORT), "--deploy-config", str(overlay),
           "--trust-remote-code", "--chat-template", str(template), "--chat-template-content-format", "openai"]
    print(f"[{arm}] {' '.join(cmd[2:])}", flush=True)
    log = open(out / "server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rows = []
    try:
        ok, startup = wait_ready(proc, args.startup_timeout)
        print(f"[{arm}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            log.flush()
            for ln in (out / "server.log").read_text(errors="replace").splitlines()[-60:]:
                print("  | " + ln[:300], flush=True)
            return
        if arm.startswith("s"):
            # Prototype arm: one probe first, so a broken handoff costs minutes, not the whole matrix.
            probe = one_request(msgs(None, PROMPTS["medium"][0]), args.max_tokens)
            print(f"[{arm}] probe ttft={probe.get('ttft_s', -1):.3f} ttfa={probe.get('ttfa_s', -1):.3f} "
                  f"audio_s={probe.get('audio_s', 0):.1f} err={(probe.get('error') or '')[:300]}", flush=True)
            rows.append(dict(probe, arm=arm, round=-1, cls="probe", idx=0, kind="audio", conc=1))
            if probe.get("error") or not probe.get("audio_s"):
                log.flush()
                for ln in (out / "server.log").read_text(errors="replace").splitlines()[-80:]:
                    print("  | " + ln[:400], flush=True)
                return
        warm = [msgs(None, f"Warm up {i}. " + p) for i, p in enumerate(PROMPTS["medium"][:2] + PROMPTS["long"][:1])]
        run_batch(warm, args.max_tokens, 1)
        run_batch(warm, args.max_tokens, 1, modalities=("text",))
        print(f"  warm done {host_gpu_state()}", flush=True)
        for rnd in range(args.rounds):
            for cls, prompts in PROMPTS.items():
                for i, p in enumerate(prompts):
                    m = msgs(None, p)
                    t = one_request(m, args.max_tokens, modalities=("text",))
                    a = one_request(m, args.max_tokens)
                    for kind, r in (("text", t), ("audio", a)):
                        r.update(arm=arm, round=rnd, cls=cls, idx=i, kind=kind, conc=1)
                        rows.append(r)
                    print(f"  r{rnd} {cls}{i} text ttft={t.get('ttft_s', -1):.3f} lat={t.get('latency_s', -1):.3f} "
                          f"tok={t.get('usage', {}).get('completion_tokens')} | audio ttft={a.get('ttft_s', -1):.3f} "
                          f"ttfa={a.get('ttfa_s', -1):.3f} lat={a.get('latency_s', -1):.3f} "
                          f"tok={a.get('usage', {}).get('completion_tokens')} audio_s={a.get('audio_s', 0):.1f} "
                          f"err={(a.get('error') or t.get('error') or '')[:120]}", flush=True)
            for conc in args.conc:
                if conc <= 1:
                    continue
                jobs = [msgs(None, f"Batch {rnd}-{j}. " + p) for j, p in enumerate(PROMPTS["medium"] + PROMPTS["long"])]
                batch, wall = run_batch(jobs, args.max_tokens, conc)
                for j, r in enumerate(batch):
                    r.update(arm=arm, round=rnd, cls="medium" if j < 4 else "long", idx=j % 4, kind="audio", conc=conc)
                    rows.append(r)
                print(f"  r{rnd} c{conc} wall={wall:.1f}s ttfa={[round(r.get('ttfa_s', -1), 3) for r in batch]}", flush=True)
    finally:
        (out / "len.json").write_text(json.dumps({"state": host_gpu_state(), "rows": strip(rows)}, indent=1))
        try:
            os.killpg(proc.pid, 15)
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(proc.pid, 9)
            except Exception:  # noqa: BLE001
                pass
        log.close()
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="v2,v2-ds")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--conc", default="1,4")
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--startup-timeout", type=int, default=1500)
    ap.add_argument("--base", default="minicpmo_4_5_turn_mrv2.yaml")
    ap.add_argument("--stream-base", default="minicpmo_4_5_turn_stream.yaml", help="profile of the s* arms")
    args = ap.parse_args()
    BASE[0] = args.base
    STREAM_BASE[0] = args.stream_base
    os.environ.setdefault("REQ_TIMEOUT", "240")
    args.conc = [int(c) for c in args.conc.split(",")]
    for arm in args.arms.split(","):
        run_arm(arm, args)


if __name__ == "__main__":
    main()
