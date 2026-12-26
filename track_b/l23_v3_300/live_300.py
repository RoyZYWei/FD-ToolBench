"""Track B v3 300-case freezer & resumable Azure GPT Live runner (neutral async prompt, 80s AST / 65s USR)."""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MECH = ROOT.parent / "runtime_core/mechanism"
sys.path.insert(0, str(MECH))
sys.path.insert(0, str(ROOT.parent / "pipelines/l23_v3"))

import entry
from trackb import reactive_inputs_v18
from trackb.prefix_process import PrefixProcess
from stages import integrity
from trackb import gptlive_adapter
from benchmark_measurement.io import digest, read, write
from prompts_v3 import build_gptlive_prompt, observation_window_ms
from joint_rubric import judge_prompt


def freeze():
    scenes = read(ROOT / "scenarios_300.json")["scenarios"]
    assert len(scenes) == 300, f"Expected 300 scenarios, got {len(scenes)}"
    bound = {}
    for s in scenes:
        mode = s["v3_metadata"]["case_mode"]
        actual = entry.runtime("gptlive", s)
        actual["delivery_deadline_ms"] = observation_window_ms(mode)
        actual["v3_metadata"] = s["v3_metadata"]
        for turn in [actual["initial_user"], *actual["followups"]]:
            assert digest(Path(turn["audio"]["path"])) == turn["audio"]["sha256"]
        prompt = build_gptlive_prompt(entry, actual)
        dest = ROOT / "frozen" / s["id"]
        write(dest / "runtime.json", actual)
        write(dest / "gpt-prompt.json", prompt)
        write(dest / "judge-prompt.json", {"case_mode": mode, "system": judge_prompt(mode)})
        bound[s["id"]] = {p.name: digest(p) for p in dest.iterdir() if p.is_file()}
    write(ROOT / "freeze.json", {
        "cases": bound,
        "rubric": digest(ROOT.parent / "pipelines/l23_v3/joint_rubric.py"),
        "data": digest(ROOT / "scenarios_300.json"),
        "windows_s": {"USR": 65, "AST": 80},
        "backend": "GPT Live",
        "judge_model": "gemini-4-neon",
        "judge_effort": "high",
    })
    print(f"FROZEN {len(bound)} v3 cases cleanly.")


async def capture(key):
    dest = ROOT / "frozen" / key
    s = read(dest / "runtime.json")
    prompt = read(dest / "gpt-prompt.json")
    run = ROOT / "live" / key
    if run.exists():
        rc = run / "receipt.json"
        if rc.exists() and read(rc).get("state") == "CAPTURED":
            print(key, "SKIP_ALREADY_CAPTURED", flush=True)
            return
        # Clean incomplete/failed attempt directory before retry
        import shutil
        shutil.rmtree(run)
    run.mkdir(parents=True, exist_ok=False)
    listener = None
    receipt = {"id": key, "start": time.time(), "state": "STARTING"}
    write(run / "receipt.json", receipt)
    try:
        os.environ["TRACKB_LISTENER_LANGUAGE"] = "en" if s["language"] == "en" else "zh"
        reactive_inputs_v18.PrefixProcess = lambda language: PrefixProcess(
            language, command=(os.environ.get("TRACKB_PREFIX_PYTHON", sys.executable), "-B", str(ROOT.parent / "pipelines/l23_v3/prefix_worker.py"))
        )
        listener = await entry.start_listener(s)
        trace = await gptlive_adapter.record(
            s, run, entry.AUTH["gptlive"], run_id="recording", listener=listener, prompt=prompt
        )
        receipt.update(integrity("gptlive", s, run / "recording", trace))
    except Exception as exc:
        receipt.update(state="TECHNICAL_REVIEW", error_type=type(exc).__name__, error=str(exc)[:400])
    finally:
        if listener is not None:
            await listener.close()
        receipt["end"] = time.time()
        write(run / "receipt.json", receipt)
    print(key, receipt["state"], receipt.get("error_type", ""), flush=True)


def run_all(workers=4, cases=None):
    ids = list(read(ROOT / "freeze.json")["cases"])
    if cases:
        wanted = set(cases)
        ids = [key for key in ids if key in wanted]
    todo = []
    for k in ids:
        rc = ROOT / "live" / k / "receipt.json"
        if not (rc.exists() and read(rc).get("state") == "CAPTURED"):
            todo.append(k)
    print(f"LIVE RUN: {len(todo)} todo / {len(ids)} total (workers={workers})", flush=True)
    t0 = time.time()
    lock = threading.Lock()
    done = len(ids) - len(todo)
    tech_fail = []

    def _run_one(k):
        subprocess.run([sys.executable, "-B", __file__, "one", k], check=True)
        rc = read(ROOT / "live" / k / "receipt.json")
        return k, rc.get("state"), rc.get("error_type", "")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run_one, k): k for k in todo}
        for fut in as_completed(futs):
            k, st, et = fut.result()
            with lock:
                done += 1
                if st != "CAPTURED":
                    tech_fail.append({"id": k, "state": st, "error_type": et})
                if done % 10 == 0 or done == len(ids):
                    elapsed = round(time.time() - t0, 1)
                    print(f"PROGRESS [{done:3d}/{len(ids)}] tech_fail={len(tech_fail)} elapsed={elapsed}s", flush=True)
                    write(ROOT / "LIVE_PROGRESS.json", {
                        "done": done, "total": len(ids), "tech_fail_count": len(tech_fail),
                        "tech_fail": tech_fail, "elapsed_s": elapsed,
                    })
    print(f"LIVE COMPLETE: {done}/{len(ids)} finished, tech_fail={len(tech_fail)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("freeze", "run", "one"))
    ap.add_argument("key", nargs="?")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cases", nargs="+")
    args = ap.parse_args()
    if args.action == "freeze":
        freeze()
    elif args.action == "one":
        asyncio.run(capture(args.key))
    else:
        run_all(args.workers, args.cases)
