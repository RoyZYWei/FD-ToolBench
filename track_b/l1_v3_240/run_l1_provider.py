"""Track B L1 v3 unified multi-provider freezer & resumable live runner (GPT Live / Qwen / Seed)."""
import argparse
import asyncio
import copy
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MECH = ROOT.parent / "runtime_core/mechanism"

sys.path.insert(0, str(MECH))
sys.path.insert(0, str(MECH / "workspace"))
sys.path.insert(0, str(ROOT.parent / "pipelines/l23_v3"))
sys.path.insert(0, str(ROOT.parent / "pipelines/l1_v3"))

import entry
from trackb import reactive_inputs_v18, gptlive_adapter
from trackb.prefix_process import PrefixProcess
from trackb.v2_gate_inputs import runtime_scenario
from stages import integrity
from benchmark_measurement.io import digest, read, write
from prompts_v3 import build_provider_prompt
from l1_rubric import L1_JUDGE_SYSTEM

FRAMES = {"gptlive": 100, "seed": 20, "qwen": 100}
DEFAULT_WORKERS = {"gptlive": 8, "qwen": 6, "seed": 2}


def prov_root(provider: str) -> Path:
    return ROOT / "providers" / provider


def l1_runtime(provider: str, source: dict) -> dict:
    src = copy.deepcopy(source)
    src.setdefault("input_capture", {"input_frame_ms": 20, "input_pacing": "realtime_continuous", "reactive_utterance_ids": []})
    sc = runtime_scenario(src, FRAMES[provider])
    sc["measurement"].update(voice_gap_ms=1000, voice_accumulation_mode="post_user_cumulative")
    if provider == "seed":
        sc["measurement"]["retain_native_argument_rejection"] = True
    sc["delivery_deadline_ms"] = int(source["delivery_deadline_ms"])
    sc["session_cap_s"] = int(source["session_cap_s"])
    sc["l1_v3_metadata"] = source["l1_v3_metadata"]
    return sc


def freeze(provider: str, cases=None):
    scenes = read(ROOT / "scenarios_l1_240.json")["scenarios"]
    if cases:
        wanted = set(cases)
        scenes = [s for s in scenes if s["id"] in wanted]
    proot = prov_root(provider)
    bound = {}
    for s in scenes:
        actual = l1_runtime(provider, s)
        for turn in [actual["initial_user"], *actual["followups"]]:
            assert digest(Path(turn["audio"]["path"])) == turn["audio"]["sha256"]
        prompt = build_provider_prompt(entry, provider, actual)
        dest = proot / "frozen" / s["id"]
        write(dest / "runtime.json", actual)
        if prompt is not None:
            write(dest / "prompt.json", prompt)
        else:
            write(dest / "prompt.json", {"provider": provider, "variant": "V0", "native_fixed": True})
        write(dest / "judge-prompt.json", {"primary_metric": s["primary_metric"], "system": L1_JUDGE_SYSTEM})
        bound[s["id"]] = {p.name: digest(p) for p in dest.iterdir() if p.is_file()}
    write(proot / "freeze.json", {
        "provider": provider,
        "suite": "trackb-l1-v3-240",
        "cases": bound,
        "rubric": digest(ROOT.parent / "pipelines/l1_v3/l1_rubric.py"),
        "data": digest(ROOT / "scenarios_l1_240.json"),
        "judge_model": "gemini-4-neon",
        "judge_effort": "high",
    })
    print(f"FROZEN L1 {provider}: {len(bound)} cases -> {proot / 'freeze.json'}", flush=True)


async def capture(provider: str, key: str, force: bool = False):
    proot = prov_root(provider)
    dest = proot / "frozen" / key
    s = read(dest / "runtime.json")
    prompt_obj = read(dest / "prompt.json")
    prompt = prompt_obj
    run = proot / "live" / key
    if run.exists():
        rc = run / "receipt.json"
        if not force and rc.exists() and read(rc).get("state") == "CAPTURED":
            print(provider, key, "SKIP_ALREADY_CAPTURED", flush=True)
            return
        shutil.rmtree(run)
    run.mkdir(parents=True, exist_ok=False)
    listener = None
    bridge = None
    receipt = {"provider": provider, "id": key, "start": time.time(), "state": "STARTING"}
    write(run / "receipt.json", receipt)
    try:
        os.environ["TRACKB_LISTENER_LANGUAGE"] = "en" if s["language"] == "en" else "zh"
        reactive_inputs_v18.PrefixProcess = lambda language: PrefixProcess(
            language, command=(os.environ.get("TRACKB_PREFIX_PYTHON", sys.executable), "-B", str(ROOT.parent / "pipelines/l23_v3/prefix_worker.py"))
        )

        listener = await entry.start_listener(s)

        if provider == "gptlive":
            trace = await gptlive_adapter.record(s, run, entry.AUTH["gptlive"], run_id="recording", listener=listener, prompt=prompt)
        elif provider == "seed":
            import seed_adapter
            trace = await seed_adapter.record(s, run, "recording", entry.AUTH["seed"], listener, prompt=prompt)
        elif provider == "qwen":
            import qwen_adapter
            trace = await qwen_adapter.record(s, run, run_id="recording", listener=listener, prompt=prompt)

        else:
            raise ValueError(f"Unknown provider: {provider}")

        receipt.update(integrity(provider, s, run / "recording", trace))
        receipt["model"] = trace.get("model")
        evs = trace.get("events", [])
        receipt["tool_calls"] = sum(e.get("type") == "tool.call" for e in evs)
        receipt["tool_rejected"] = sum(e.get("type") == "tool.rejected" for e in evs)
        receipt["tool_results"] = sum(e.get("type") == "tool.result" for e in evs)
    except Exception as exc:
        receipt.update(state="TECHNICAL_REVIEW", error_type=type(exc).__name__, error=str(exc)[:400])
    finally:
        if listener is not None:
            try:
                await listener.close()
            except Exception as exc:
                receipt["listener_close_error"] = type(exc).__name__
        if bridge is not None and bridge.poll() is None:
            bridge.terminate()
            try:
                await asyncio.to_thread(bridge.wait, 20)
            except subprocess.TimeoutExpired:
                bridge.kill()
                await asyncio.to_thread(bridge.wait)
        receipt["end"] = time.time()
        write(run / "receipt.json", receipt)
    print(
        f"[{provider}] {key:26s} {receipt['state']} calls={receipt.get('tool_calls',0)} rej={receipt.get('tool_rejected',0)} res={receipt.get('tool_results',0)} {receipt.get('error_type','')}",
        flush=True,
    )


def run_all(provider: str, workers: int, cases=None, force: bool = False):
    proot = prov_root(provider)
    ids = list(read(proot / "freeze.json")["cases"])
    if cases:
        wanted = set(cases)
        ids = [k for k in ids if k in wanted]
    todo = []
    for k in ids:
        rc = proot / "live" / k / "receipt.json"
        if force or not (rc.exists() and read(rc).get("state") == "CAPTURED"):
            todo.append(k)
    print(f"[{provider}] L1 LIVE RUN: {len(todo)} todo / {len(ids)} selected (workers={workers})", flush=True)
    t0 = time.time()
    lock = threading.Lock()
    done = len(ids) - len(todo)
    tech_fail = []

    def _run_one(k):
        cmd = [sys.executable, "-B", __file__, "one", "--provider", provider, "--key", k]
        if force:
            cmd.append("--force")
        try:
            subprocess.run(cmd, check=True, timeout=260)
        except subprocess.TimeoutExpired:
            write(proot / "live" / k / "receipt.json", {
                "provider": provider, "id": k, "state": "TECHNICAL_REVIEW",
                "error_type": "SubprocessTimeout260s", "end": time.time(),
            })
        rc = read(proot / "live" / k / "receipt.json")
        return k, rc.get("state"), rc.get("error_type", ""), rc.get("tool_calls", 0), rc.get("tool_rejected", 0), rc.get("tool_results", 0)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run_one, k): k for k in todo}
        for fut in as_completed(futs):
            k, st, et, tc, rj, tr = fut.result()
            with lock:
                done += 1
                if st != "CAPTURED":
                    tech_fail.append({"id": k, "state": st, "error_type": et})
                elapsed = time.time() - t0
                if done % 10 == 0 or done == len(ids) or st != "CAPTURED":
                    print(
                        f"[{provider}] [{done:3d}/{len(ids)}] last={k} ({st} tc={tc} rej={rj} res={tr} {et}) tech_fail={len(tech_fail)} elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                write(proot / "LIVE_PROGRESS.json", {
                    "provider": provider,
                    "done": done,
                    "total": len(ids),
                    "tech_fail_count": len(tech_fail),
                    "tech_fail": tech_fail,
                    "elapsed_s": round(elapsed, 1),
                    "updated_at": time.time(),
                })
    print(f"[{provider}] LIVE RUN FINISHED: {done}/{len(ids)} tech_fail={len(tech_fail)} elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["freeze", "one", "run"])
    ap.add_argument("--provider", required=True, choices=["gptlive", "qwen", "seed"])
    ap.add_argument("--key")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.action == "freeze":
        freeze(args.provider, cases=args.cases)
    elif args.action == "one":
        asyncio.run(capture(args.provider, args.key, force=args.force))
    elif args.action == "run":
        w = args.workers or DEFAULT_WORKERS[args.provider]
        run_all(args.provider, workers=w, cases=args.cases, force=args.force)


if __name__ == "__main__":
    main()
