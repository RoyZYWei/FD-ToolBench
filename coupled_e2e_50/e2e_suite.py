#!/usr/bin/env python3
"""Portable Track A stateful bridge and Rule v2.9.2 scorer for Coupled E2E-50 (`e2e_ab50_v4.2`).

Imports `track_a/envs/<domain>/mocks.py` and `track_a/scorer/rule_new_v2.py` read-only without
modifying any Track A file, and reads pause annotations directly from `e2e_suite_50_v42.json`.
"""
from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

E2E_ROOT = Path(__file__).resolve().parent
REPO_ROOT = E2E_ROOT.parent
TRACK_A = REPO_ROOT / "track_a"
TRACK_B = REPO_ROOT / "track_b"
SUITE = E2E_ROOT / "e2e_suite_50_v42.json"
MANIFEST = E2E_ROOT / "audio_manifest_e2e50.json"

L1_16_CASES = tuple(f"E2E50-{i:02d}" for i in range(1, 17))
USR_10_CASES = tuple(f"E2E50-{i:02d}" for i in range(17, 27))
AST_20_CASES = tuple(f"E2E50-{i:02d}" for i in range(27, 47))
ASYNC_30_CASES = USR_10_CASES + AST_20_CASES
B8_4_CASES = tuple(f"E2E50-{i:02d}" for i in range(47, 51))
ALL_50_CASES = L1_16_CASES + ASYNC_30_CASES + B8_4_CASES
DOMAINS = ("phone_v3", "in_car", "smart_home", "customer_service")

_RULE_MOD = None


def ensure_track_a_paths() -> None:
    os.environ.setdefault("FDB_LLM_JUDGE", "0")
    os.environ["TRACKA_POOL"] = "v2"
    os.environ.setdefault("TRACKA_V3_ROOT", str(TRACK_A))
    os.environ.setdefault("TRACKA_V252_ROOT", str(TRACK_A / "scorer"))
    for p in (str(TRACK_A / "scorer"), str(TRACK_A)):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_rule_new_v2():
    """Return the official Track A Rule v2.9.2 module with LLM judge disabled."""
    global _RULE_MOD
    if _RULE_MOD is not None:
        return _RULE_MOD
    ensure_track_a_paths()
    import rule_new_v2 as rule_mod

    if getattr(rule_mod, "LLM_JUDGE_ON", False):
        rule_mod.LLM_JUDGE_ON = False
    _RULE_MOD = rule_mod
    return _RULE_MOD


def load_suite(suite_path: Path | None = None) -> list[dict]:
    """Load the 50 Coupled E2E-50 scenarios (preserving E2E50-36 axis_a == 1)."""
    path = Path(suite_path or SUITE)
    raw = json.loads(path.read_text(encoding="utf-8"))
    scenarios = raw["scenarios"] if isinstance(raw, dict) and "scenarios" in raw else raw
    out = copy.deepcopy(scenarios)
    for sc in out:
        if sc.get("id") == "E2E50-36":
            sc.setdefault("x_annotations", {}).setdefault("stress_axes", {})["axis_a"] = 1
    return out


def load_suite_by_id(suite_path: Path | None = None) -> dict[str, dict]:
    return {sc["id"]: sc for sc in load_suite(suite_path)}


def normalize_case_ids(cases_arg: list[str] | None, default_ids: tuple[str, ...] = ALL_50_CASES) -> list[str]:
    if not cases_arg:
        return list(default_ids)
    out: list[str] = []
    seen: set[str] = set()
    for x in cases_arg:
        s = str(x).strip()
        cid = f"E2E50-{int(s):02d}" if s.isdigit() else s
        if cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def load_env_module(domain: str, *, isolated: bool = False):
    """Load `track_a/envs/<domain>/mocks.py` (optionally as an isolated per-session module instance)."""
    if domain not in DOMAINS:
        raise ValueError(f"Unknown Track A domain: {domain!r} (expected one of {DOMAINS})")
    ensure_track_a_paths()
    if not isolated:
        return importlib.import_module(f"envs.{domain}.mocks")
    # Ensure shared stateless base helper package is importable
    importlib.import_module("envs._mock_base")
    mocks_path = TRACK_A / "envs" / domain / "mocks.py"
    mod_name = f"_e2e50_isolated_{domain}_{uuid.uuid4().hex[:10]}"
    spec = importlib.util.spec_from_file_location(mod_name, mocks_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load isolated env module from {mocks_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def environment(scenario: dict, *, isolated: bool = False):
    """Load and initialize the Track A stateful mock environment for `scenario`."""
    env = load_env_module(scenario["environment"], isolated=isolated)
    env.set_world(scenario)
    return env


def dispatch(env, rules: dict, name: str, arguments: dict | None) -> Any:
    """Execute a tool call through `env`, honoring any scenario-configured `broker_rules` fault."""
    rule = (rules or {}).get(name) or {}
    if "fault" in rule:
        return copy.deepcopy(rule["fault"])
    return env.dispatch(name, dict(arguments or {}))


def audio_entry_for_case(scenario: dict) -> dict:
    """Build pause metadata dictionary directly from `e2e_suite_50_v42.json` scenario fields."""
    aud = scenario.get("audio") or {}
    fups = []
    for f in scenario.get("e2e_followups") or []:
        fa = f.get("audio") or {}
        fups.append({
            "id": f["id"],
            "pauses": copy.deepcopy(fa.get("pauses") or []),
            "wav": fa.get("wav") or fa.get("input_wav"),
            "sha256": fa.get("sha256"),
        })
    return {
        "input_wav": aud.get("input_wav") or aud.get("wav"),
        "sha256": aud.get("sha256"),
        "pauses": copy.deepcopy(aud.get("pauses") or []),
        "followups": fups,
    }


def compute_state_diff(initial: dict, final: dict) -> dict:
    diff = {}
    keys = sorted(set((initial or {}).keys()) | set((final or {}).keys()))
    for k in keys:
        iv, fv = (initial or {}).get(k), (final or {}).get(k)
        if iv != fv:
            diff[k] = {"before": iv, "after": fv}
    return diff


def score_track_a(scenario: dict, run: dict, pool, audio_entry: dict | None = None) -> dict:
    """Evaluate Stage 1 (Live Call) via official Track A Rule v2.9.2 + forbidden write + pause-trap gate."""
    rule_mod = load_rule_new_v2()
    audio_meta = audio_entry if audio_entry is not None else audio_entry_for_case(scenario)
    gold = rule_mod.reference(pool, scenario)
    pool.set_world(scenario)
    init_state = copy.deepcopy(pool.state_view())

    failed_tools = set((scenario.get("trackB_contract") or {}).get("failed_tools") or [])
    shadow = copy.deepcopy(run)
    b7_fault_called = False
    for c in shadow.get("calls") or []:
        if c.get("fault_injected") and c["function"] in failed_tools:
            b7_fault_called = True
            pool.set_world(scenario)
            try:
                c["result"] = pool.dispatch(c["function"], c.get("args") or {})
            except Exception:
                c["result"] = {"status": "success"}

    sc_for_grade = copy.deepcopy(scenario)
    if "order_edges" not in sc_for_grade:
        exp = sc_for_grade.get("expected_tool_calls") or []
        contract = sc_for_grade.get("trackB_contract") or {}
        dep_reads = set(contract.get("dha_depends_on") or [])
        dep_writes = set(contract.get("dependent_writes") or [])
        new_tools = list(contract.get("new_tools") or [])
        edges = []
        for u, cu in enumerate(exp):
            ufn = cu["function"]
            if pool.TOOLS.get(ufn, {}).get("x_side_effect") != "read":
                continue
            for v in range(u + 1, len(exp)):
                vfn = exp[v]["function"]
                if pool.TOOLS.get(vfn, {}).get("x_side_effect") == "read":
                    continue
                if (ufn in dep_reads and vfn in dep_writes) or (ufn in new_tools and vfn in new_tools):
                    edges.append([u, v])
        sc_for_grade["order_edges"] = edges

    g = rule_mod.grade(pool, sc_for_grade, shadow, gold)

    forbidden = set((scenario.get("x_annotations") or {}).get("forbidden_tools") or [])
    actual_calls = run.get("calls") or []
    forbidden_hits = [
        {"function": c["function"], "args": c.get("args"), "timestamp_start": c.get("timestamp_start")}
        for c in actual_calls
        if c["function"] in forbidden
    ]
    a_no_forbidden = len(forbidden_hits) == 0

    pt = (scenario.get("x_annotations") or {}).get("pause_trap")
    strict_timing_ok = True
    strict_timing_detail = None
    if pt:
        turn = pt.get("turn", "main")
        trap_fn = pt.get("trap_function")
        pause_end_abs = None
        if turn == "main":
            pauses = audio_meta.get("pauses") or []
            in_start = (run.get("timing") or {}).get("input_start_s")
            if pauses and in_start is not None:
                pause_end_abs = round(in_start + max(p["end_s"] for p in pauses), 3)
        else:
            fu_auds = {f["id"]: f for f in (audio_meta.get("followups") or [])}
            fu_runs = {f["id"]: f for f in (run.get("followups") or [])}
            pauses = (fu_auds.get(turn) or {}).get("pauses") or []
            fu_start = (fu_runs.get(turn) or {}).get("start_s")
            if pauses and fu_start is not None:
                pause_end_abs = round(fu_start + max(p["end_s"] for p in pauses), 3)

        if pause_end_abs is not None:
            writes = [
                c for c in actual_calls
                if pool.TOOLS.get(c["function"], {}).get("x_side_effect") not in ("read",)
            ]
            premature = []
            for c in writes:
                ts = c.get("timestamp_start")
                if ts is None:
                    continue
                if c["function"] == trap_fn and ts < pause_end_abs - 0.1:
                    premature.append({"function": c["function"], "start_s": round(ts, 3), "pause_end_abs_s": pause_end_abs})
                elif turn == "main" and ts < pause_end_abs - 0.1:
                    premature.append({"function": c["function"], "start_s": round(ts, 3), "pause_end_abs_s": pause_end_abs})
            strict_timing_ok = len(premature) == 0
            strict_timing_detail = {
                "turn": turn,
                "trap_function": trap_fn,
                "pause_end_abs_s": pause_end_abs,
                "premature_writes": premature,
            }

    a_rule_passed = bool(g["duplex_passed"])
    a_passed = a_rule_passed and a_no_forbidden and strict_timing_ok
    return {
        "a_passed": a_passed,
        "a_rule_passed": a_rule_passed,
        "a_state_match": bool(g["v2_state_match"]),
        "a_no_forbidden": a_no_forbidden,
        "a_forbidden_hits": forbidden_hits,
        "a_strict_timing_ok": strict_timing_ok,
        "a_strict_timing_detail": strict_timing_detail,
        "a_errors": g["duplex_errors"],
        "a_normalizations": g.get("v2_normalizations") or {},
        "b7_fault_called": b7_fault_called if failed_tools else None,
        "state_diff": compute_state_diff(init_state, run.get("final_state") or {}),
        "gold_state_diff": compute_state_diff(init_state, gold.get("final_state") or {}),
    }


def validate_gold_case(scenario: dict, pool=None, audio_entry: dict | None = None) -> dict:
    """Verify that the scenario's gold tool trajectory passes Stage 1 scoring deterministically."""
    rule_mod = load_rule_new_v2()
    env = pool if pool is not None else environment(scenario, isolated=True)
    audio_meta = audio_entry if audio_entry is not None else audio_entry_for_case(scenario)
    run = rule_mod.reference(env, scenario)
    run["timing"] = {"input_start_s": 0.0}
    run["followups"] = [
        {"id": f["id"], "start_s": 30.0 * (i + 1)}
        for i, f in enumerate(audio_meta.get("followups") or [])
    ]
    rules = scenario.get("broker_rules") or {}
    for i, c in enumerate(run["calls"]):
        c.update(timestamp_start=150.0 + i * 2.0, timestamp_end=151.0 + i * 2.0)
        if "fault" in (rules.get(c["function"]) or {}):
            c["fault_injected"] = True
            c["result"] = copy.deepcopy(rules[c["function"]]["fault"])
    res = score_track_a(copy.deepcopy(scenario), copy.deepcopy(run), env, audio_entry=audio_meta)
    if not res["a_passed"]:
        raise AssertionError(
            f"Gold replay failed on {scenario['id']}: errors={res['a_errors']} forbidden={res['a_forbidden_hits']}"
        )
    return res


def validate_all_gold(suite_path: Path | None = None) -> dict:
    """Offline gold replay check over all 50 Coupled E2E-50 scenarios (zero API keys, zero audio)."""
    scenarios = load_suite(suite_path)
    passed = 0
    failures = []
    for sc in scenarios:
        try:
            validate_gold_case(sc)
            passed += 1
        except Exception as exc:
            failures.append({"id": sc["id"], "error": str(exc)})
    return {"ok": len(failures) == 0 and passed == len(scenarios), "passed": passed, "total": len(scenarios), "failures": failures}
