#!/usr/bin/env python3
"""Track B v4.0 Official Dual-Stream Capture Runner (l23_v4_300 + ListenerV20 + P4-v2 Gate).

Runs the finalized paper Track B v4.0 dual-stream suite (`track_b/l23_v4_300/scenarios_300_v4.json`,
300 scenarios across 6 modes) with:
  - Unified Turn-0 -> Turn-1 adaptive handoff & causal floor-yielding (`ListenerV20` / `ReactiveAudioInputsV20`)
  - Explanation-aware tool-result release gate (`P4V2GateController`, +5s speech renewal up to 160s cap)
  - Policy-neutral symmetric EN/ZH v4.0 prompts (`v4_pipeline/prompts_v4.py`)
  - Built-in reference providers (`gptlive`: 300, `qwen`: 156, `seed`: 96) matching Table 18 coverage.

Examples:
    python3 v4_pipeline/run_l23_v4.py list --provider gptlive
    python3 v4_pipeline/run_l23_v4.py run --provider gptlive --workers 2 --cases travel-usr-05-int
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent
TRACKB_ROOT = HERE.parent
DEFAULT_V4_ROOT = TRACKB_ROOT / "l23_v4_300"
MECH = TRACKB_ROOT / "runtime_core" / "mechanism"
MECH_WORK = MECH / "workspace"
PREFIX_WORKER = TRACKB_ROOT / "pipelines" / "l23_v3" / "prefix_worker.py"

if str(TRACKB_ROOT) not in sys.path:
    sys.path.insert(0, str(TRACKB_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from v4_pipeline.joint_rubric_v4 import RUBRIC_VERSION, judge_prompt
from v4_pipeline.prompts_v4 import (
    PROMPT_VERSION,
    build_gptlive_prompt,
    build_provider_prompt,
    observation_window_ms,
)
from v4_pipeline.r11_http import AuthCircuitOpenError
from v4_pipeline.reactive_inputs_v20 import (
    LISTENER_EPISODE_GAP_MS,
    LISTENER_TAIL_FLUSH_MS,
    MAX_HANDOFF_CAP_MS,
    MIN_GAP_MS,
    QUIET_AFTER_ACK_MS,
    SILENT_WAIT_CAP_MS,
    compute_net_deadline_ms,
)

ALL_USR_MODES = frozenset({"USR_INTERRUPT", "USR_WAIT"})
ALL_AST_MODES = frozenset({"AST_WAIT", "AST_CONTINUE", "AST_DISCARD_FULL", "AST_DISCARD_PARTIAL"})

PROVIDER_SPECS: dict[str, dict] = {
    "gptlive": {
        "modes": ALL_USR_MODES | ALL_AST_MODES,
        "native_frame_ms": 100,
        "default_workers": 2,
    },
    "qwen": {
        "modes": ALL_USR_MODES | frozenset({"AST_WAIT"}),
        "native_frame_ms": 100,
        "default_workers": 2,
        "model": os.environ.get("TRACKB_QWEN_MODEL", "qwen3.8-omni-flash-realtime"),
    },
    "seed": {
        "modes": ALL_USR_MODES,
        "native_frame_ms": 20,
        "default_workers": 2,
    },
}


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json_atomic(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_runtime_paths() -> None:
    for p in (str(TRACKB_ROOT), str(MECH), str(MECH_WORK), str(HERE)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


_V20_HOOKS_LOCK = threading.Lock()


def install_v20_hooks(*, gpu: str | None = None):
    """Install ReactiveAudioInputsV20 + ListenerV20 BEFORE importing v2_gate_inputs or adapters."""
    with _V20_HOOKS_LOCK:
        ensure_runtime_paths()
        from trackb import prefix_process as pp_mod
        from trackb import reactive_inputs_v18
        from v4_pipeline.reactive_inputs_v20 import ListenerV20, ReactiveAudioInputsV20

        orig_pp = getattr(pp_mod, "_orig_v4_PrefixProcess", pp_mod.PrefixProcess)
        pp_mod._orig_v4_PrefixProcess = orig_pp
        prefix_py = os.environ.get("TRACKB_PREFIX_PYTHON", sys.executable)
        worker_path = os.environ.get("TRACKB_V19_WORKER", str(PREFIX_WORKER))

        def v20_prefix_process(language, command=None, **kwargs):
            _ = command
            cmd = [prefix_py, "-B", worker_path]
            if gpu is not None:
                cmd = ["/usr/bin/env", f"CUDA_VISIBLE_DEVICES={gpu}", *cmd]
            return orig_pp(language, command=tuple(cmd), **kwargs)

        pp_mod.PrefixProcess = v20_prefix_process
        reactive_inputs_v18.PrefixProcess = v20_prefix_process
        reactive_inputs_v18.ListenerV18 = ListenerV20
        reactive_inputs_v18.ReactiveAudioInputsV18 = ReactiveAudioInputsV20

        if "trackb.v2_gate_inputs" in sys.modules:
            import trackb.v2_gate_inputs as v2g
            if not issubclass(v2g.GateAudioInputs, ReactiveAudioInputsV20):
                importlib.reload(v2g)
        from trackb.v2_gate_inputs import GateAudioInputs
        assert issubclass(GateAudioInputs, ReactiveAudioInputsV20), (
            f"GateAudioInputs failed to bind ReactiveAudioInputsV20 (MRO={GateAudioInputs.__mro__})"
        )
        return v20_prefix_process


def resolve_audio_path(raw_path: str, v4_root: Path) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p.resolve()
    for base in (TRACKB_ROOT, v4_root, v4_root.parent):
        cand = base / p
        if cand.is_file():
            return cand.resolve()
    return (TRACKB_ROOT / p).resolve()


def _case_mode(row: dict) -> str:
    return (
        row.get("case_mode")
        or (row.get("v4_metadata") or {}).get("case_mode")
        or (row.get("v3_metadata") or {}).get("case_mode")
        or row.get("family", "")
    )


def load_v4_scenarios(v4_root: Path = DEFAULT_V4_ROOT) -> tuple[list[dict], dict[str, dict]]:
    sc_path = v4_root / "scenarios_300_v4.json"
    if sc_path.is_file():
        rows = read_json(sc_path)["scenarios"]
        return rows, {r["id"]: r for r in rows}
    cases_path = v4_root / "cases_300_v4.json"
    if cases_path.is_file():
        rows = read_json(cases_path)
        return rows, {r["id"]: r for r in rows}
    raise FileNotFoundError(f"Missing Track B v4.0 suite under {v4_root}")


def select_cases(
    provider: str,
    rows: list[dict],
    modes_filter: str = "all",
    explicit_cases: list[str] | None = None,
) -> list[str]:
    allowed = set(PROVIDER_SPECS[provider]["modes"])
    if modes_filter == "usr":
        allowed &= ALL_USR_MODES
    elif modes_filter == "ast":
        allowed &= ALL_AST_MODES
    elif modes_filter != "all":
        raise ValueError(f"Unknown --modes value: {modes_filter!r}")

    eligible = [r["id"] for r in rows if _case_mode(r) in allowed]
    if explicit_cases:
        elig_set = set(eligible)
        invalid = [c for c in explicit_cases if c not in elig_set]
        if invalid:
            raise ValueError(f"Outside Track B v4.0 scope for provider={provider}: {', '.join(invalid)}")
        return list(explicit_cases)
    return eligible


def compute_v4_runtime_deadline(scenario: dict, native_frame_ms: int) -> tuple[int, int]:
    mode = _case_mode(scenario)
    u0_dur = float(((scenario.get("initial_user") or {}).get("audio") or {}).get("duration_ms", 6000.0))
    fups = scenario.get("followups") or []
    u1_dur = float(((fups[0].get("audio") or {}).get("duration_ms", 12000.0)) if fups else 0.0)
    expected_u1_end_ms = 1000.0 + u0_dur + float(MAX_HANDOFF_CAP_MS) + u1_dur
    base_net = scenario.get("net_budget_ms") or (scenario.get("v4_metadata") or {}).get("net_budget_ms")
    raw_ms = compute_net_deadline_ms(expected_u1_end_ms, mode, base_net_ms=base_net)
    floor_ms = float(observation_window_ms(mode))
    eff_ms = min(160000.0, max(floor_ms, raw_ms))
    step = max(1000, int(native_frame_ms))
    tiled_ms = min(160000, int(math.ceil(eff_ms / step) * step))
    return tiled_ms, int(tiled_ms // 1000)


def _entity_bound_tool_desc(sc: dict) -> str:
    meta = sc.get("v4_metadata") or sc.get("v3_metadata") or {}
    ents = meta.get("required_query_entities") or []
    if sc.get("language") == "zh-CN":
        entity = "、".join(ents)
        return f"只读查询{entity}的当前记录状态；无需任何参数，直接传空对象 {{}} 调用。"
    entity = ", ".join(ents)
    return f"Read-only lookup of the current record for {entity}; takes no arguments (call with {{}})."


def build_runtime_for_provider(provider: str, base_sc: dict, v4_root: Path = DEFAULT_V4_ROOT) -> dict:
    ensure_runtime_paths()
    import entry

    sc_in = copy.deepcopy(base_sc)
    for turn in (sc_in["initial_user"], *(sc_in.get("followups") or [])):
        turn["audio"]["path"] = str(resolve_audio_path(turn["audio"]["path"], v4_root))

    if provider == "seed":
        desc = _entity_bound_tool_desc(sc_in)
        for td in sc_in.get("tool_definitions") or []:
            td["description"] = desc

    frame_ms = PROVIDER_SPECS[provider]["native_frame_ms"]
    actual = entry.runtime(provider, sc_in)
    deadline_ms, cap_s = compute_v4_runtime_deadline(sc_in, frame_ms)
    actual["delivery_deadline_ms"] = deadline_ms
    actual["session_cap_s"] = cap_s
    actual["v4_metadata"] = copy.deepcopy(sc_in.get("v4_metadata") or {})
    actual["v3_metadata"] = copy.deepcopy(sc_in.get("v3_metadata") or actual["v4_metadata"])
    actual["judge_contract"] = copy.deepcopy(sc_in.get("judge_contract") or {})
    return actual


def build_prompt_for_provider(provider: str, scenario: dict) -> dict:
    ensure_runtime_paths()
    import entry

    if provider == "gptlive":
        return build_gptlive_prompt(entry, scenario)
    return build_provider_prompt(entry, provider, scenario)


def assert_v20_capture_policy(rec_dir: Path) -> None:
    ic_path = rec_dir / "input-capture.json"
    if not ic_path.is_file():
        raise AssertionError(f"Missing input-capture.json at {ic_path}")
    pol = read_json(ic_path).get("policy") or {}
    expected = {
        "listener_tail_flush_ms": LISTENER_TAIL_FLUSH_MS,
        "listener_episode_gap_ms": LISTENER_EPISODE_GAP_MS,
        "min_gap_ms": MIN_GAP_MS,
        "silent_wait_cap_ms": SILENT_WAIT_CAP_MS,
        "quiet_after_ack_ms": QUIET_AFTER_ACK_MS,
        "max_handoff_cap_ms": MAX_HANDOFF_CAP_MS,
    }
    mismatches = {k: (pol.get(k), v) for k, v in expected.items() if pol.get(k) != v}
    if mismatches:
        raise AssertionError(f"v20 policy mismatch in {ic_path}: {mismatches}")


def bind_provider_case(provider: str, cid: str, base_sc: dict, v4_root: Path = DEFAULT_V4_ROOT) -> tuple[dict, dict, Path]:
    prov_dir = v4_root / "providers" / provider
    actual = build_runtime_for_provider(provider, base_sc, v4_root=v4_root)
    for turn in (actual["initial_user"], *(actual.get("followups") or [])):
        p = Path(turn["audio"]["path"])
        if not p.is_file():
            raise FileNotFoundError(
                f"Missing Track B v4.0 input WAV: {p}. "
                "Download Track B audio first: "
                "python3 fd_toolbench.py download-audio --track b --source github --repo RoyZYWei/FD-ToolBench --tag v1.0.0"
            )
        if file_sha256(p) != turn["audio"]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for Track B v4.0 WAV: {p}")
    prompt_cfg = build_prompt_for_provider(provider, actual)
    mode = _case_mode(actual)
    j_prompt = {"case_mode": mode, "rubric_version": RUBRIC_VERSION, "system": judge_prompt(mode)}
    frozen_dir = prov_dir / "frozen" / cid
    save_json_atomic(frozen_dir / "runtime.json", actual)
    save_json_atomic(frozen_dir / "prompt.json", prompt_cfg)
    save_json_atomic(frozen_dir / "judge-prompt.json", j_prompt)
    return actual, prompt_cfg, prov_dir


def capture_one_case(
    provider: str,
    cid: str,
    v4_root: Path = DEFAULT_V4_ROOT,
    *,
    force: bool = False,
    gpu: str | None = None,
) -> dict:
    prov_dir = v4_root / "providers" / provider
    rc_path = prov_dir / "live" / cid / "receipt.json"
    if not force and rc_path.is_file():
        rc_old = read_json(rc_path)
        if rc_old.get("state") == "CAPTURED":
            return {"provider": provider, "cid": cid, "status": "SKIP_CAPTURED"}

    install_v20_hooks(gpu=gpu)
    _, by_id = load_v4_scenarios(v4_root)
    scenario, prompt_cfg, prov_dir = bind_provider_case(provider, cid, by_id[cid], v4_root=v4_root)

    import entry
    from stages import integrity
    from trackb import gptlive_adapter, harness as harness_mod
    from v4_pipeline.p4_v2_gate import P4V2GateController, make_patched_run_session

    run_dir = prov_dir / "live" / cid
    if run_dir.exists():
        archive = prov_dir / "attempts" / cid / str(time.time_ns())
        archive.parent.mkdir(parents=True, exist_ok=True)
        run_dir.rename(archive)
    run_dir.mkdir(parents=True, exist_ok=True)

    mode = _case_mode(scenario)
    is_ast = mode.startswith("AST_")
    rec_dir = run_dir / "recording"
    u0_text = (scenario.get("initial_user") or {}).get("text") or ""
    u1_text = ((scenario.get("followups") or [{}])[0]).get("text") or ""
    gate = (
        P4V2GateController(u0_text, u1_text, scenario["language"], rec_dir / "ast-gate-trace.json", backend="deepseek")
        if is_ast
        else None
    )
    patched_rs = make_patched_run_session(harness_mod.run_session, gate) if gate is not None else harness_mod.run_session

    async def _run():
        rc = {
            "provider": provider,
            "id": cid,
            "pipeline_version": "trackb_v4_0",
            "prompt_version": PROMPT_VERSION,
            "gate_policy": "P4-v2-deepseek" if is_ast else "usr-prefix-sent-v20",
            "start": time.time(),
            "state": "STARTING",
        }
        save_json_atomic(rc_path, rc)
        listener = None
        try:
            listener = await entry.start_listener(scenario)
            if provider == "gptlive":
                trace = await gptlive_adapter.record(
                    scenario,
                    run_dir,
                    entry.AUTH["gptlive"],
                    run_id="recording",
                    listener=listener,
                    prompt=prompt_cfg,
                    run_session_fn=patched_rs,
                )
                rc.update(integrity("gptlive", scenario, rec_dir, trace))
            elif provider == "qwen":
                import qwen_adapter
                key_val = qwen_adapter.read_key()
                model = PROVIDER_SPECS["qwen"]["model"]
                trace = await qwen_adapter.record(
                    scenario,
                    run_dir,
                    run_id="recording",
                    listener=listener,
                    prompt=prompt_cfg,
                    run_session_fn=patched_rs,
                    model=model,
                    api_key=key_val,
                )
                rc.update(integrity("qwen", scenario, rec_dir, trace))
            elif provider == "seed":
                import seed_adapter
                trace = await seed_adapter.record(
                    scenario,
                    run_dir,
                    "recording",
                    entry.AUTH["seed"],
                    listener,
                    prompt=prompt_cfg,
                    run_session_fn=patched_rs,
                )
                rc.update(integrity("seed", scenario, rec_dir, trace))
            else:
                raise ValueError(f"Unsupported provider: {provider}")

            rc["model"] = trace.get("model")
            rc["tool_calls"] = sum(e.get("type") == "tool.call" for e in trace.get("events", []))
            rc["tool_releases"] = sum(e.get("type") == "tool.release" for e in trace.get("events", []))
            if rc.get("state") == "CAPTURED":
                assert_v20_capture_policy(rec_dir)
            if gate is not None:
                rc["gate_release"] = gate.release_info
                rc["n_probes"] = len(gate.probes)
                rc["n_probe_err"] = sum(1 for pr in gate.probes if pr.get("llm_err") or pr.get("asr_err"))
        except AuthCircuitOpenError:
            rc.update(state="AUTH_CIRCUIT_OPEN", error="AuthCircuitOpenError")
            raise
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            rc.update(state="TECHNICAL_REVIEW", error_type=type(exc).__name__, error=str(exc)[:400])
        finally:
            if listener is not None:
                try:
                    await listener.close()
                except Exception:
                    pass
            rc["end"] = time.time()
            save_json_atomic(rc_path, rc)
        return rc

    rc = asyncio.run(_run())
    print(f"[{provider}] {cid:26s} {rc['state']} calls={rc.get('tool_calls', 0)} rel={rc.get('tool_releases', 0)} {rc.get('error_type', '')}", flush=True)
    return {"provider": provider, "cid": cid, "status": rc["state"], "error": rc.get("error")}


def main() -> None:
    ap = argparse.ArgumentParser(description="Track B v4.0 Official Dual-Stream Capture Runner (l23_v4_300).")
    ap.add_argument("action", choices=("list", "freeze", "one", "run"))
    ap.add_argument("--provider", required=True, choices=tuple(PROVIDER_SPECS))
    ap.add_argument("--root", type=Path, default=DEFAULT_V4_ROOT)
    ap.add_argument("--modes", choices=("all", "usr", "ast"), default="all")
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--gpu", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    rows, by_id = load_v4_scenarios(args.root)
    selected = select_cases(args.provider, rows, modes_filter=args.modes, explicit_cases=args.cases)

    if args.action == "list":
        print("\n".join(selected))
        return

    if args.action == "freeze":
        install_v20_hooks(gpu=args.gpu)
        for cid in selected:
            bind_provider_case(args.provider, cid, by_id[cid], v4_root=args.root)
        print(f"FROZEN Track B v4.0 {args.provider}: {len(selected)} cases -> {args.root / 'providers' / args.provider}")
        return

    if args.action == "one":
        cid = args.key or (selected[0] if len(selected) == 1 else None)
        if not cid:
            ap.error("Specify --key CASE_ID (or single --cases CASE_ID) for action=one.")
        capture_one_case(args.provider, cid, v4_root=args.root, force=args.force, gpu=args.gpu)
        return

    workers = args.workers or PROVIDER_SPECS[args.provider]["default_workers"]
    install_v20_hooks(gpu=args.gpu)
    print(f"[{args.provider}] Track B v4.0 dual-stream run: {len(selected)} cases (workers={workers})", flush=True)
    t0 = time.time()
    done = 0
    tech_fail = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(capture_one_case, args.provider, cid, args.root, force=args.force, gpu=args.gpu): cid
            for cid in selected
        }
        for fut in concurrent.futures.as_completed(futs):
            cid = futs[fut]
            res = fut.result()
            done += 1
            if res["status"] not in ("CAPTURED", "SKIP_CAPTURED"):
                tech_fail.append(res)
            if done % 10 == 0 or done == len(selected):
                print(f"[{args.provider}] [{done:3d}/{len(selected)}] tech_fail={len(tech_fail)} elapsed={time.time()-t0:.1f}s", flush=True)
    print(f"[{args.provider}] Track B v4.0 capture complete: {done}/{len(selected)}, tech_fail={len(tech_fail)}", flush=True)


if __name__ == "__main__":
    main()
