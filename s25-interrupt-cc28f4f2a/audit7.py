"""(2026-12-26 copy of audit6.py: SPEC_MAX_SESSIONS sets max_sessions of the br phase.)

(2026-12-18 copy of audit4.py: adds the sh phase, the shadow tree without interruptions.)

(2026-12-17 copy of audit3.py: adds the i* phases, the q ids with SPEC_INTERRUPT client interruptions, no judge.)

(2026-12-07 copy of audit2.py: adds the qwarm phase, a short throwaway branch server that absorbs the first-start stall.)

MiniCPM-o 4.5 duplex self-audit on the default CUDA profile (minicpmo_4_5.yaml), 1 GPU.

python audit.py --phases "main@1:8+4:16+8:16,acct@1:8+8:16"
python audit.py --phases "prof@1:4+8:16"

Phases (each starts its own server: minicpmo_4_5.yaml + duplex_session.collect_stats, max_sessions
kept; replays the nightly C8 Omni-DuplexEval ids with the soundtrack mix, no judge):
  main  tree `main`, no probes: per-chunk ledger (self-audit 2 refresh of L1).
  acct  tree `acct` (scheduler accounting probe, SA_ACCT_DIR): self-audit 1 recompute causes.
  prof  tree `main` + profiler_config on stages 0 and 1 (torch, CPU+CUDA, shapes, no stack,
        warmup 1 / active 400 steps): /start_profile at --prof-start s into each level,
        /stop_profile --prof-len s later. Traces -> $OUT_DIR/prof/traces/s<stage>/.
Every level also saves /metrics before and after, and the server log keeps the post-READY
compile/capture lines. Analysis is offline (ledger.py, acct_analyze.py, kernel_table.py).
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

OUT = Path(os.environ.get("OUT_DIR", "/work/out"))
MODEL = "openbmb/MiniCPM-o-4_5"
JUDGE = "Qwen/Qwen2.5-VL-7B-Instruct"
PORT = 8091
IDS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "133", "134", "135", "136", "137", "138",
       "139", "140", "141", "142", "143", "144", "145", "261", "262", "263", "264", "265", "266", "267", "268", "269",
       "270", "360", "361", "362", "363", "364", "410", "411", "412", "413", "414", "460", "461", "462", "463", "464",
       "510", "511", "512", "513", "514", "560", "561", "562", "563", "564", "610", "611", "612", "613", "614"]

STAGE0_ANCHOR = "  - stage_id: 0\n    max_num_seqs: 16\n"
STAGE1_ANCHOR = "  - stage_id: 1\n    max_num_seqs: 16\n"
DS_OLD = "duplex_session:\n  # Matches Stage 0/1 max_num_seqs below.\n  max_sessions: 16\n"


def nightly_ids(tree_dir):
    case = json.loads((tree_dir / "tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json").read_text())[0]
    ids = [b["duplex_eval_ids"] for b in case["benchmark_params"] if b.get("duplex_eval_evaluate")]
    assert len(ids) == 1 and len(ids[0]) == 120, [len(i) for i in ids]
    return [str(i) for i in ids[0]]


def profiler_block(stage, out):
    return (
        "    profiler_config:\n"
        "      profiler: torch\n"
        f"      torch_profiler_dir: {out}/traces/s{stage}\n"
        "      torch_profiler_with_stack: false\n"
        "      torch_profiler_record_shapes: true\n"
        "      torch_profiler_use_gzip: true\n"
        "      torch_profiler_dump_cuda_time_total: true\n"
        "      ignore_frontend: true\n"
        "      warmup_iterations: 1\n"
        "      active_iterations: 400\n"
    )


def wait_ready(proc, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, time.time() - t0
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return True, time.time() - t0
        except requests.RequestException:
            pass
        time.sleep(3)
    return False, time.time() - t0


def save_metrics(path):
    try:
        r = requests.get(f"http://127.0.0.1:{PORT}/metrics", timeout=10)
        path.write_text(f"# status {r.status_code}\n" + r.text)
    except Exception as exc:  # noqa: BLE001
        path.write_text(f"# error {exc!r}\n")


def post(path, body, log):
    try:
        r = requests.post(f"http://127.0.0.1:{PORT}{path}", json=body, timeout=600)
        msg = f"{time.time():.3f} POST {path} {json.dumps(body)} -> {r.status_code} {r.text[:300]}"
    except Exception as exc:  # noqa: BLE001
        msg = f"{time.time():.3f} POST {path} {json.dumps(body)} -> error {exc!r}"
    print(msg, flush=True)
    log.append(msg)


def run_phase(name, levels, args):
    tree = {"main": "main", "br": "br", "nok": "main", "sync0": "main", "acc": "br", "accmain": "main",
            "prof": "main", "acct": "acct", "acctsync": "acct",
            "rollmain": "rollmain", "rollbr": "rollbr", "rollold": "rollold",
            "l1cv": "l1cv", "acc2": "br", "accmain2": "main", "accnofix": "brnofix",
            # 11-18 repeats for a larger PR-sample A/B.
            "acc3": "br", "accmain3": "main", "acc4": "br", "accmain4": "main",
            "qbr": "br", "qmain": "main", "qwarm": "br", "ibr": "br", "ipre": "pre", "rbr": "br", "rpre": "pre", "rsh": "shadow", "sh": "shadow"}[name]
    judge = None
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    tree_dir = Path("/opt/trees") / tree
    base_path = tree_dir / "vllm_omni" / "deploy" / "minicpmo_4_5.yaml"
    overlay = tree_dir / "vllm_omni" / "deploy" / f"_sa_{name}.yaml"
    if name == "prof":
        text = base_path.read_text()
        for anchor, stage in ((STAGE0_ANCHOR, 0), (STAGE1_ANCHOR, 1)):
            assert text.count(anchor) == 1, anchor
            text = text.replace(anchor, anchor + profiler_block(stage, out))
        assert text.count(DS_OLD) == 1
        overlay.write_text(text.replace(DS_OLD, DS_OLD + "  collect_stats: true\n"))
    elif name in ("acctsync", "sync0"):
        # Stage 0 with synchronous scheduling: does the per-unit 1-token decode disappear?
        text = base_path.read_text()
        a = ("        # Keep this scoped to stage 0; Talker retains its own backend selection.\n"
             "        attention_backend: TRITON_ATTN\n")
        assert text.count(a) == 1, "cuda stage-0 anchor changed"
        text = text.replace(a, a + "        async_scheduling: false\n")
        assert text.count(DS_OLD) == 1
        overlay.write_text(text.replace(DS_OLD, DS_OLD + "  collect_stats: true\n"))
    elif name == "nok":
        # Matched control of #10288: CUDA Stage 1 without the K-step vehicle.
        text = base_path.read_text()
        kstep = ("        # Fifteen continuation drafts reserve sixteen codec positions per step.\n"
                 "        # K-step requires synchronous scheduling and the control stop ID.\n"
                 "        speculative_config:\n"
                 "          method: ngram\n"
                 "          num_speculative_tokens: 15\n"
                 "          prompt_lookup_min: 1\n"
                 "          prompt_lookup_max: 1\n"
                 "        async_scheduling: false\n"
                 "        default_sampling_params:\n"
                 "          stop_token_ids: [1]\n")
        assert text.count(kstep) == 1, "cuda stage-1 k-step block changed"
        text = text.replace(kstep, "        speculative_config: null\n        async_scheduling: false\n"
                                   "        default_sampling_params:\n          stop_token_ids: []\n")
        assert text.count(DS_OLD) == 1
        overlay.write_text(text.replace(DS_OLD, DS_OLD + "  collect_stats: true\n"))
    elif name.startswith("roll"):
        # Force native duplex prompt rollover early: Talker context 768 instead of 4096.
        text = base_path.read_text()
        a = "    # Talker context is 4096 (tts_config.max_position_embeddings).\n    max_model_len: 4096\n"
        assert text.count(a) == 1, "stage-1 max_model_len anchor changed"
        text = text.replace(a, f"    max_model_len: {args.roll_len}\n")
        assert text.count(DS_OLD) == 1
        overlay.write_text(text.replace(DS_OLD, DS_OLD + "  collect_stats: true\n"))
    elif name.startswith("q") or (name.startswith("acc") and not name.startswith("acct")):
        # The nightly DFX case: max_sessions 8, collect_stats, judge on the second GPU.
        overlay.write_text("base_config: minicpmo_4_5.yaml\nduplex_session:\n  max_sessions: 8\n  collect_stats: true\n")
    else:
        # duplex_session replaces the base block, so keep its max_sessions.
        overlay.write_text(f"base_config: minicpmo_4_5.yaml\nduplex_session:\n  max_sessions: {os.environ.get('SPEC_MAX_SESSIONS', '16')}\n  collect_stats: true\n")
    (out / "overlay.yaml").write_text(overlay.read_text())
    env = dict(os.environ, PYTHONPATH=str(tree_dir))
    env.pop("OMP_NUM_THREADS", None)
    if name in ("acct", "acctsync"):
        (out / "acct").mkdir(exist_ok=True)
        env["SA_ACCT_DIR"] = str(out / "acct")
    if name.startswith("q") or (name.startswith("acc") and not name.startswith("acct")):
        env["CUDA_VISIBLE_DEVICES"] = "0"
        jenv = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
        jenv.pop("OMP_NUM_THREADS", None)
        jlog = open(out / "judge.log", "w")
        judge = subprocess.Popen(
            [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", JUDGE, "--host", "127.0.0.1", "--port", "8092",
             "--dtype", "bfloat16", "--gpu-memory-utilization", "0.85", "--max-model-len", "128000",
             "--allowed-local-media-path", str(out)],
            stdout=jlog, stderr=subprocess.STDOUT, start_new_session=True, env=jenv, cwd="/work")
    cmd = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", MODEL, "--omni", "--host", "127.0.0.1",
           "--port", str(PORT), "--deploy-config", str(overlay), "--trust-remote-code"]
    log = open(out / "server.log", "w")
    t_launch = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env, cwd="/work")
    summary = {"phase": name, "tree": tree, "levels": {}, "t_launch": t_launch}
    try:
        ok, startup = wait_ready(proc, args.startup_timeout)
        summary.update(ready=ok, startup_s=round(startup), t_ready=time.time())
        print(f"[{name}] ready={ok} after {startup:.0f}s", flush=True)
        if not ok:
            lines = (out / "server.log").read_text(errors="replace").splitlines()
            for ln in [ln for ln in lines if re.search(r"Error", ln)][:8]:
                print("  | " + ln[-400:], flush=True)
            return summary
        windows = (args.prof_windows.split("|") if args.prof_windows else [])
        for li, (conc, count) in enumerate(levels):
            cdir = out / f"c{conc}"
            if cdir.exists():
                cdir = out / f"c{conc}_{li}"
            (cdir / "stats").mkdir(parents=True, exist_ok=True)
            (cdir / "audio").mkdir(parents=True, exist_ok=True)
            save_metrics(cdir / "metrics_before.txt")
            bench = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "bench", "serve", "--omni",
                     "--backend", "openai-realtime-duplex", "--dataset-name", "omni-duplex-eval",
                     "--dataset-path", "Hothan/Omni-DuplexEval", "--model", MODEL,
                     "--base-url", f"http://127.0.0.1:{PORT}", "--endpoint", "/v1/realtime",
                     *(["--duplex-eval-split", "PR_correction", "--duplex-eval-mix", "question",
                        "--duplex-eval-ids", *nightly_ids(tree_dir)[:count]] if name.startswith(("q", "i", "r")) else
                       ["--duplex-eval-split", "all", "--duplex-eval-mix", "soundtrack", "--duplex-eval-ids", *IDS[:count]]),
                     "--duplex-eval-response-root", str(cdir / "responses"),
                     "--num-prompts", str(count), "--disable-shuffle", "--max-concurrency", str(conc),
                     "--num-warmups", "2" if name.startswith("q") else "0", *(["--extra-body", os.environ["SPEC_BENCH_EXTRA"]] if os.environ.get("SPEC_BENCH_EXTRA") else []), "--ready-check-timeout-sec", "0", "--trust-remote-code",
                     "--save-result", "--save-detailed", "--result-dir", str(cdir)]
            if judge is not None:
                t_j = time.time()
                while time.time() - t_j < 1800:
                    try:
                        if requests.get("http://127.0.0.1:8092/health", timeout=2).status_code == 200:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(5)
                print(f"[{name}] judge ready after {time.time() - t_j:.0f}s more", flush=True)
                bench += ["--duplex-eval-evaluate", "--duplex-eval-judge-base-url", "http://127.0.0.1:8092/v1",
                          "--duplex-eval-judge-model", JUDGE, "--duplex-eval-judge-video-mode", "video_url",
                          "--duplex-eval-judge-fps", "2", "--duplex-eval-eval-workers", "4",
                          "--duplex-metric-aggregation", "response"]
            t0 = time.time()
            prof_log = []
            with open(cdir / "bench.log", "w") as blog:
                bproc = subprocess.Popen(bench, stdout=blog, stderr=subprocess.STDOUT,
                                         env=dict(env, SPEC_DUMP_STATS=str(cdir / "stats"), SPEC_DUMP_AUDIO=str(cdir / "audio"), **({"SPEC_INTERRUPT": "2", "SPEC_INTERRUPT_MAX": "1", "SPEC_REPEAT": "1"} if name.startswith("r") else {"SPEC_INTERRUPT": "2"} if name.startswith("i") else {})), cwd="/work")
                if name == "prof":
                    if windows:
                        spec = windows[li] if li < len(windows) else "none"
                        plan = [] if spec == "none" else [tuple(int(x) for x in w.split("+")) for w in spec.split(":")]
                    else:
                        plan = [(args.prof_start.get(conc, 30), args.prof_len)]
                    tag = cdir.name

                    def prof_ctl(plan=plan, tag=tag):
                        t_start = time.time()
                        for wi, (at, length) in enumerate(plan):
                            time.sleep(max(0, at - (time.time() - t_start)))
                            if bproc.poll() is not None:
                                prof_log.append(f"bench finished before window {wi}")
                                return
                            post("/start_profile", {"stages": [0, 1], "profile_prefix": f"{tag}_w{wi}"}, prof_log)
                            time.sleep(length)
                            post("/stop_profile", {"stages": [0, 1]}, prof_log)

                    th = threading.Thread(target=prof_ctl, daemon=True)
                    th.start()
                try:
                    bproc.wait(timeout=7200)
                except subprocess.TimeoutExpired:
                    bproc.kill()
                if name == "prof":
                    th.join(timeout=900)
            save_metrics(cdir / "metrics_after.txt")
            stats = len(list((cdir / "stats").glob("*.json")))
            summary["levels"][cdir.name] = {"rc": bproc.returncode, "t0": t0, "wall_s": round(time.time() - t0),
                                             "sessions": count, "stats_files": stats, "prof": prof_log}
            print(f"[{name}] {cdir.name}: {json.dumps(summary['levels'][cdir.name])}", flush=True)
            tail = (cdir / "bench.log").read_text(errors="replace").splitlines()
            for ln in [ln for ln in tail if re.search(r"(?i)busy|stall|ttfp|error|success", ln)][-10:]:
                print("  > " + ln[-300:], flush=True)
        return summary
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=120)
        except Exception:  # noqa: BLE001
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
        log.close()
        if judge is not None:
            try:
                os.killpg(judge.pid, signal.SIGTERM)
                judge.wait(timeout=120)
            except Exception:  # noqa: BLE001
                pass
        time.sleep(8)  # let the GPU memory drain before the next server


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="main@1:8+4:16+8:16,acct@1:8+8:16")
    ap.add_argument("--startup-timeout", type=int, default=2400)
    ap.add_argument("--roll-len", type=int, default=768, help="Talker max_model_len for the roll* phases")
    ap.add_argument("--prof-start", default="1:25,8:70", help="conc:seconds after the bench starts")
    ap.add_argument("--prof-len", type=int, default=15)
    ap.add_argument("--prof-windows", default="", help="per level, '|'-separated: 'start+len:start+len' or 'none'")
    args = ap.parse_args()
    args.prof_start = {int(k): int(v) for k, v in (kv.split(":") for kv in args.prof_start.split(","))}
    subprocess.run(["nvidia-smi"], check=False)
    summary = {"phases": []}
    for spec in args.phases.split(","):
        name, levels = spec.split("@")
        parsed = [tuple(int(x) for x in level.split(":")) for level in levels.split("+")]
        summary["phases"].append(run_phase(name, parsed, args))
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
