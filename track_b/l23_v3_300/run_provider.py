"""Track B v3 isolated multi-provider freezer & resumable live runner (Seed / Qwen)."""
import argparse
import asyncio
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

import entry
from trackb import reactive_inputs_v18
from trackb.prefix_process import PrefixProcess
from stages import integrity
from benchmark_measurement.io import digest, read, write
from prompts_v3 import build_provider_prompt, observation_window_ms
from joint_rubric import judge_prompt

NATIVE_SCOPE = {
    "seed": {"USR_INTERRUPT", "USR_WAIT"},
    "qwen": {"USR_INTERRUPT", "USR_WAIT", "AST_WAIT"},
}

DEFAULT_WORKERS = {
    "seed": 2,
    "qwen": 2,
}


def prov_root(provider: str) -> Path:
    return ROOT / "providers" / provider


def entity_bound_tool_desc(case_row: dict) -> str:
    ents = case_row.get("required_query_entities") or []
    if case_row.get("language") == "zh-CN":
        entity = "、".join(ents)
        return f"只读查询{entity}的当前记录状态；无需任何参数，直接传空对象 {{}} 调用。"
    entity = ", ".join(ents)
    return f"Read-only lookup of the current record for {entity}; takes no arguments (call with {{}})."


def freeze(provider: str, modes=None):
    import copy
    scenes = read(ROOT / "scenarios_300.json")["scenarios"]
    cases_map = {c["id"]: c for c in read(ROOT / "cases_300.json")}
    allowed = set(modes) if modes else NATIVE_SCOPE[provider]
    proot = prov_root(provider)
    bound = {}
    use_entity_desc = (provider == "seed")
    for s in scenes:
        mode = s["v3_metadata"]["case_mode"]
        if mode not in allowed:
            continue
        s_in = copy.deepcopy(s)
        if use_entity_desc:
            desc = entity_bound_tool_desc(cases_map[s["id"]])
            for td in s_in.get("tool_definitions", []):
                td["description"] = desc
        actual = entry.runtime(provider, s_in)
        actual["delivery_deadline_ms"] = observation_window_ms(mode)
        actual["session_cap_s"] = int(actual["delivery_deadline_ms"] // 1000)
        actual["v3_metadata"] = s["v3_metadata"]
        for turn in [actual["initial_user"], *actual["followups"]]:
            assert digest(Path(turn["audio"]["path"])) == turn["audio"]["sha256"]
        prompt = build_provider_prompt(entry, provider, actual)
        dest = proot / "frozen" / s["id"]
        write(dest / "runtime.json", actual)
        if prompt is not None:
            write(dest / "prompt.json", prompt)
        else:
            write(dest / "prompt.json", {"provider": provider, "variant": "V0", "native_fixed": True})
        write(dest / "judge-prompt.json", {"case_mode": mode, "system": judge_prompt(mode)})
        bound[s["id"]] = {p.name: digest(p) for p in dest.iterdir() if p.is_file()}
    write(proot / "freeze.json", {
        "provider": provider,
        "modes": sorted(allowed),
        "cases": bound,
        "rubric": digest(ROOT.parent / "pipelines/l23_v3/joint_rubric.py"),
        "data": digest(ROOT / "scenarios_300.json"),
        "windows_s": {"USR": 65, "AST": 80},
        "judge_model": "gemini-4-neon",
        "judge_effort": "high",
        "tool_desc_style": "l1_entity_bound_v3_2" if use_entity_desc else "generic_v3_1",
    })
    print(f"FROZEN {provider}: {len(bound)} cases (modes={sorted(allowed)}) -> {proot / 'freeze.json'}", flush=True)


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

        if provider == "seed":
            import seed_adapter
            trace = await seed_adapter.record(s, run, "recording", entry.AUTH["seed"], listener, prompt=prompt)
        elif provider == "qwen":
            import qwen_adapter
            trace = await qwen_adapter.record(s, run, run_id="recording", listener=listener, prompt=prompt)

        else:
            raise ValueError(f"Unknown provider: {provider}")

        receipt.update(integrity(provider, s, run / "recording", trace))
        receipt["model"] = trace.get("model")
        receipt["tool_calls"] = sum(e.get("type") == "tool.call" for e in trace.get("events", []))
        receipt["tool_releases"] = sum(e.get("type") == "tool.release" for e in trace.get("events", []))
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
        f"[{provider}] {key} {receipt['state']} calls={receipt.get('tool_calls',0)} rel={receipt.get('tool_releases',0)} {receipt.get('error_type','')}",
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
    print(f"[{provider}] LIVE RUN: {len(todo)} todo / {len(ids)} selected (workers={workers})", flush=True)
    t0 = time.time()
    lock = threading.Lock()
    done = len(ids) - len(todo)
    tech_fail = []

    def _run_one(k):
        cmd = [sys.executable, "-B", __file__, "one", "--provider", provider, "--key", k]
        if force:
            cmd.append("--force")
        subprocess.run(cmd, check=True)
        rc = read(proot / "live" / k / "receipt.json")
        return k, rc.get("state"), rc.get("error_type", ""), rc.get("tool_calls", 0), rc.get("tool_releases", 0)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_run_one, k): k for k in todo}
        for fut in as_completed(futs):
            k, st, et, tc, tr = fut.result()
            with lock:
                done += 1
                if st != "CAPTURED":
                    tech_fail.append({"id": k, "state": st, "error_type": et})
                elapsed = time.time() - t0
                if done % 5 == 0 or done == len(ids) or st != "CAPTURED":
                    print(
                        f"[{provider}] [{done:3d}/{len(ids)}] last={k} ({st} tc={tc} tr={tr} {et}) tech_fail={len(tech_fail)} elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                write(proot / "LIVE_PROGRESS.json", {
                    "provider": provider,
                    "done": done,
                    "total": len(ids),
                    "tech_fail": len(tech_fail),
                    "failed_cases": tech_fail,
                    "elapsed_s": round(elapsed, 1),
                })
    print(f"[{provider}] LIVE COMPLETE: {done}/{len(ids)}, tech_fail={len(tech_fail)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("freeze", "one", "all"))
    ap.add_argument("--provider", choices=("seed", "qwen"), required=True)
    ap.add_argument("--key", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--modes", nargs="*", default=None)
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.action == "freeze":
        freeze(args.provider, modes=args.modes)
    elif args.action == "one":
        assert args.key, "--key is required for action=one"
        asyncio.run(capture(args.provider, args.key, force=args.force))
    else:
        w = args.workers if args.workers is not None else DEFAULT_WORKERS[args.provider]
        run_all(args.provider, w, cases=args.cases, force=args.force)


if __name__ == "__main__":
    main()
