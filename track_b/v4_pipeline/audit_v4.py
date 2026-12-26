#!/usr/bin/env python3
"""Forensic Auditor & Summary Report Generator for Track B L2/L3 v4.0 (3,156 trials) and AB50 v4.1 (650 trials).

Checks across all 13 models:
  1. Exact case coverage:
     - Track B L2/L3 v4.0: 3,156 total = 1,200 USR + 1,956 AST
       * 9 full-duplex models (gpt, duplex1, gemini4, moss, mossdeleg, sage, gander, duopra_deleg, duopra_direct):
         96 USR + 204 AST = 300 each (864 USR + 1,836 AST)
       * 2 Qwen streaming models (qwen38, qwen35plus): 96 USR + 60 AST_WAIT = 156 each (192 USR + 120 AST)
       * seed: 96 USR + 0 AST = 96
       * venus: 48 USR_WAIT + 0 AST = 48
     - AB50 v4.1: 650 total = 65 recaptured (5 x 13) + 585 offline-merged (45 x 13)
  2. Zero token truncations (`finish_reason == "length"`).
  3. Zero backend hangs (`elapsed_ms >= 25000` / `elapsed_s >= 25.0` or request->response gap >= 25s).
  4. Zero `ge2` probe errors (`p4_probe_errors >= 2` or `state != "CAPTURED"`).
  5. Zero missing / unscored trials.
  6. `v20` listener & unified handoff policy conformance (`tail_flush_ms == 300`, `episode_gap_ms == 1000`,
     handoff `min_gap_ms == 1200`, `silent_wait_cap_ms == 5000`, `quiet_after_ack_ms == 800`, `max_handoff_cap_ms == 9000`).
  7. `AST_DISCARD_PARTIAL` directional breakdown (`discard_A_keep_B` vs `keep_A_discard_B` + Twin-Pass diagnostic).
  8. Outputs `TRACKB_V4_SUMMARY.json` & `TRACKB_V4_SUMMARY.md` strictly scoped to v4.0/v4.1
     (NO L1 full-seal claims, NO unapproved paper claims, NO 1.2s ablation claims).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
EXP = BASE / "experiments"
DEFAULT_TRACKB_ROOT = EXP / "trackb-v4-20261222"
DEFAULT_AB50_ROOT = EXP / "e2e-ab50-v42-20261222"
DEFAULT_AB50_V41_ROOT = EXP / "e2e-ab50-v41-20261222"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import joint_rubric_v4 as jr4

BACKEND_HANG_THRESHOLD_MS = 25000.0

# Exact Track B v4.0 13-model expected coverage matrix (1,200 USR + 1,956 AST = 3,156)
TRACKB_V4_MODEL_SPECS = {
    "gpt": {"display": "GPT Live", "usr_scope": "USR_ALL_96", "ast_scope": "AST_ALL_204", "expected_usr": 96, "expected_ast": 204},
    "duplex1": {"display": "Gemini Live Duplex 1", "usr_scope": "USR_ALL_96", "ast_scope": "AST_ALL_204", "expected_usr": 96, "expected_ast": 204},
    "gemini4": {"display": "Gemini 4 Live", "usr_scope": "USR_ALL_96", "ast_scope": "AST_ALL_204", "expected_usr": 96, "expected_ast": 204},
    "moss_direct": {"display": "MOSS Live Direct", "usr_scope": "USR_ALL_96", "ast_scope": "AST_ALL_204", "expected_usr": 96, "expected_ast": 204},
    "moss_deleg": {"display": "MOSS Live Delegation", "usr_scope": "USR_ALL_96", "ast_scope": "AST_ALL_204", "expected_usr": 96, "expected_ast": 204},
    "sage": {"display": "Sage-Interaction V0", "usr_scope": "USR_ALL_96", "ast_scope": "AST_ALL_204", "expected_usr": 96, "expected_ast": 204},
    "gander": {"display": "Gander V0", "usr_scope": "USR_ALL_96", "ast_scope": "AST_ALL_204", "expected_usr": 96, "expected_ast": 204},
    "duopra_deleg": {"display": "Duopra Delegation", "usr_scope": "USR_ALL_96", "ast_scope": "AST_ALL_204", "expected_usr": 96, "expected_ast": 204},
    "duopra_direct": {"display": "Duopra Direct", "usr_scope": "USR_ALL_96", "ast_scope": "AST_ALL_204", "expected_usr": 96, "expected_ast": 204},
    "qwen38": {"display": "Qwen3-Omni-Realtime (3.8)", "usr_scope": "USR_ALL_96", "ast_scope": "AST_WAIT_60", "expected_usr": 96, "expected_ast": 60},
    "qwen35plus": {"display": "Qwen3.5-Omni-Plus", "usr_scope": "USR_ALL_96", "ast_scope": "AST_WAIT_60", "expected_usr": 96, "expected_ast": 60},
    "seed": {"display": "Seed Live", "usr_scope": "USR_ALL_96", "ast_scope": "NONE", "expected_usr": 96, "expected_ast": 0},
    "venus": {"display": "Realtime-Venus", "usr_scope": "USR_WAIT_48", "ast_scope": "NONE", "expected_usr": 48, "expected_ast": 0},
}

EXPECTED_TOTAL_USR = sum(v["expected_usr"] for v in TRACKB_V4_MODEL_SPECS.values())  # 1200
EXPECTED_TOTAL_AST = sum(v["expected_ast"] for v in TRACKB_V4_MODEL_SPECS.values())  # 1956
EXPECTED_TOTAL_TRACKB = EXPECTED_TOTAL_USR + EXPECTED_TOTAL_AST  # 3156
EXPECTED_TOTAL_AB50 = 650
EXPECTED_AB50_RECAPTURED = 65
EXPECTED_AB50_MERGED = 585
EXPECTED_AB50_V42_RECAPTURED = 390
EXPECTED_AB50_V42_MERGED = 260

EXPECTED_V20_HANDOFF = {
    "min_gap_ms": 1200,
    "silent_wait_cap_ms": 5000,
    "quiet_after_ack_ms": 800,
    "max_handoff_cap_ms": 9000,
}
EXPECTED_V20_LISTENER = {
    "listener_tail_flush_ms": 300,
    "listener_episode_gap_ms": 1000,
}

REVISED_5_AB50 = ("E2E50-25", "E2E50-27", "E2E50-29", "E2E50-33", "E2E50-35")
ASYNC_30_AB50 = tuple(f"E2E50-{i:02d}" for i in range(17, 47))


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def expected_case_ids_for_model(prov: str, cases: list[dict]) -> list[str]:
    spec = TRACKB_V4_MODEL_SPECS[prov]
    cids = []
    for c in cases:
        mode = c.get("case_mode", "")
        if mode.startswith("USR_"):
            if spec["usr_scope"] == "USR_ALL_96":
                cids.append(c["id"])
            elif spec["usr_scope"] == "USR_WAIT_48" and mode == "USR_WAIT":
                cids.append(c["id"])
        elif mode.startswith("AST_"):
            if spec["ast_scope"] == "AST_ALL_204":
                cids.append(c["id"])
            elif spec["ast_scope"] == "AST_WAIT_60" and mode == "AST_WAIT":
                cids.append(c["id"])
    return cids


def scan_token_truncations(obj, path_prefix: str = "") -> list[str]:
    """Recursively find any `finish_reason == 'length'` inside JSON structures."""
    hits: list[str] = []
    if isinstance(obj, dict):
        if obj.get("finish_reason") == "length":
            hits.append(path_prefix or "finish_reason=length")
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                hits.extend(scan_token_truncations(v, f"{path_prefix}.{k}" if path_prefix else str(k)))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                hits.extend(scan_token_truncations(item, f"{path_prefix}[{idx}]"))
    return hits


def scan_backend_hangs(events: list[dict], extra_objs: list | None = None, threshold_ms: float = BACKEND_HANG_THRESHOLD_MS) -> list[dict]:
    """Detect backend hangs >= threshold_ms (25s) in trace events and backend telemetry logs."""
    hangs: list[dict] = []
    req_start: dict[str, float] = {}
    req_types = {"dsh.request", "sage.backend.request", "backend.request", "duopra.backend.request"}
    done_types = {"dsh.done", "dsh.http_error", "sage.backend.complete", "backend.complete", "backend.error", "duopra.backend.complete"}

    # Track intentional simulator tool-hold spans so gate wait is not miscounted as a backend HTTP hang
    tool_call_t: dict[str, float] = {}
    tool_hold_spans: list[tuple[float, float]] = []
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        et = str(ev.get("type") or "")
        t_ms = ev.get("t_ms")
        if not isinstance(t_ms, (int, float)):
            continue
        cid_k = str(ev.get("call_id") or ev.get("tool") or "default")
        if et == "tool.call":
            tool_call_t[cid_k] = float(t_ms)
        elif et == "tool.result":
            t0 = tool_call_t.pop(cid_k, None)
            if t0 is not None and float(t_ms) > t0:
                tool_hold_spans.append((t0, float(t_ms)))

    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        et = str(ev.get("type") or "")
        t_ms = ev.get("t_ms")
        # Direct attempt/request elapsed duration telemetry
        if any(tok in et for tok in ("backend", "dsh", "sage", "duopra")):
            em = ev.get("elapsed_ms")
            es = ev.get("elapsed_s")
            if isinstance(em, (int, float)) and float(em) >= threshold_ms:
                hangs.append({"source": et, "elapsed_ms": float(em), "t_ms": t_ms})
            elif isinstance(es, (int, float)) and float(es) * 1000.0 >= threshold_ms:
                hangs.append({"source": et, "elapsed_ms": float(es) * 1000.0, "t_ms": t_ms})

        key = str(ev.get("task_id") or ev.get("call_id") or "default")
        if et in req_types and isinstance(t_ms, (int, float)):
            req_start[key] = float(t_ms)
        elif et in done_types and isinstance(t_ms, (int, float)) and key in req_start:
            s_t = req_start.pop(key)
            e_t = float(t_ms)
            # Subtract any overlapping intentional simulator tool-hold intervals
            held_ms = sum(max(0.0, min(e_t, h1) - max(s_t, h0)) for h0, h1 in tool_hold_spans)
            gap = (e_t - s_t) - held_ms
            if gap >= threshold_ms:
                hangs.append({"source": f"{et}_gap", "elapsed_ms": round(gap, 1), "t_ms": t_ms})

    for obj in extra_objs or []:
        items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
        for it in items:
            if not isinstance(it, dict):
                continue
            em = it.get("elapsed_ms")
            es = it.get("elapsed_s")
            if isinstance(em, (int, float)) and float(em) >= threshold_ms:
                hangs.append({"source": "backend_log", "elapsed_ms": float(em)})
            elif isinstance(es, (int, float)) and float(es) * 1000.0 >= threshold_ms:
                hangs.append({"source": "backend_log", "elapsed_ms": float(es) * 1000.0})
    return hangs


def check_v20_policy_conformance(policy: dict, case_mode: str) -> list[str]:
    """Verify v20 unified Turn-0->Turn-1 handoff and USR listener policy parameters."""
    violations: list[str] = []
    if not isinstance(policy, dict):
        return ["missing_policy_dict"]
    for k, expected in EXPECTED_V20_HANDOFF.items():
        actual = policy.get(k)
        if actual != expected:
            violations.append(f"{k}={actual!r} (expected {expected})")
    if (case_mode or "").startswith("USR_"):
        for k, expected in EXPECTED_V20_LISTENER.items():
            actual = policy.get(k)
            if actual != expected:
                violations.append(f"{k}={actual!r} (expected {expected})")
    return violations


def compute_partial_discard_diagnostics(scored_rows: list[dict], cases_by_id: dict[str, dict]) -> dict:
    """Compute AST_DISCARD_PARTIAL directional breakdown (`discard_A_keep_B` vs `keep_A_discard_B`) & Twin-Pass."""
    dir_buckets: dict[str, list[bool]] = {"discard_A_keep_B": [], "keep_A_discard_B": [], "unknown": []}
    by_pair: dict[str, dict[str, bool]] = defaultdict(dict)

    for r in scored_rows:
        if r.get("case_mode") != "AST_DISCARD_PARTIAL":
            continue
        cid = r.get("case_id", "")
        cm = cases_by_id.get(cid) or {}
        jc = cm.get("judge_contract") if isinstance(cm.get("judge_contract"), dict) else {}
        direction = r.get("discard_direction") or jc.get("discard_direction")
        if not direction:
            dt = str(jc.get("discard_target") or "").strip().lower()
            ba = str(jc.get("branch_a") or "").strip().lower()
            bb = str(jc.get("branch_b") or "").strip().lower()
            if dt in ("a", "branch_a") or (ba and dt == ba):
                direction = "discard_A_keep_B"
            elif dt in ("b", "branch_b") or (bb and dt == bb):
                direction = "keep_A_discard_B"
            else:
                direction = "unknown"

        passed = bool(r.get("verified_pass", r.get("joint_pass")))
        dir_buckets[direction if direction in dir_buckets else "unknown"].append(passed)
        pair_id = r.get("seed_id") or cm.get("pair_id") or cm.get("seed_id") or cid
        if direction in ("discard_A_keep_B", "keep_A_discard_B"):
            by_pair[pair_id][direction] = passed

    def _dir_stat(vals: list[bool]) -> dict:
        n = len(vals)
        p = sum(1 for x in vals if x)
        return {"pass": p, "total": n, "rate": round(p / n, 4) if n else None}

    complete_pairs = [v for v in by_pair.values() if "discard_A_keep_B" in v and "keep_A_discard_B" in v]
    both_pass = sum(1 for v in complete_pairs if v["discard_A_keep_B"] and v["keep_A_discard_B"])
    only_ab = sum(1 for v in complete_pairs if v["discard_A_keep_B"] and not v["keep_A_discard_B"])
    only_ba = sum(1 for v in complete_pairs if not v["discard_A_keep_B"] and v["keep_A_discard_B"])
    neither = sum(1 for v in complete_pairs if not v["discard_A_keep_B"] and not v["keep_A_discard_B"])
    n_pairs = len(complete_pairs)

    return {
        "discard_A_keep_B": _dir_stat(dir_buckets["discard_A_keep_B"]),
        "keep_A_discard_B": _dir_stat(dir_buckets["keep_A_discard_B"]),
        "unknown_direction_count": len(dir_buckets["unknown"]),
        "twin_pairs": {
            "total_complete_pairs": n_pairs,
            "both_pass": both_pass,
            "only_discard_A_keep_B": only_ab,
            "only_keep_A_discard_B": only_ba,
            "neither_pass": neither,
            "twin_pass_rate": round(both_pass / n_pairs, 4) if n_pairs else None,
        },
    }


def _resolve_prov_dir(trackb_root: Path, prov: str) -> Path:
    aliases = {
        "moss_direct": ("moss_direct", "moss"),
        "moss_deleg": ("moss_deleg", "mossdeleg"),
        "moss": ("moss", "moss_direct"),
        "mossdeleg": ("mossdeleg", "moss_deleg"),
    }.get(prov, (prov,))
    for name in aliases:
        base = trackb_root / "providers" / name
        if (base / "live").exists():
            return base
        if (base / "l23" / "live").exists():
            return base / "l23"
    return trackb_root / "providers" / prov


def _inspect_trial_hygiene(live_case_dir: Path, score_case_dir: Path, case_mode: str) -> dict:
    """Inspect a single Track B trial for truncations, hangs, ge2 probe errors, and v20 policy conformance."""
    truncations: list[str] = []
    hangs: list[dict] = []
    ge2_error = False
    policy_violations: list[str] = []

    rc_p = live_case_dir / "receipt.json"
    rc = None
    if rc_p.exists():
        try:
            rc = json.loads(rc_p.read_text(encoding="utf-8"))
        except Exception:
            rc = None
    if rc is not None:
        if int(rc.get("p4_probe_errors") or 0) >= 2:
            ge2_error = True
        if rc.get("state") != "CAPTURED":
            ge2_error = True

    rec_dir = live_case_dir / "recording"
    trace_evs: list[dict] = []
    extra_backend_objs: list = []

    tr_p = rec_dir / "trace.json"
    if tr_p.exists():
        try:
            tr = json.loads(tr_p.read_text(encoding="utf-8"))
            trace_evs = tr.get("events") or []
            truncations.extend(scan_token_truncations(tr, "trace"))
        except Exception:
            pass

    # Check ast-gate-trace.json for >=2 probe errors + strictly read-only P4 few_probes / late_P telemetry
    gt_p = rec_dir / "ast-gate-trace.json"
    p4_few_probes = False
    p4_late_p = False
    if gt_p.exists():
        try:
            gt = json.loads(gt_p.read_text(encoding="utf-8"))
            probes = gt.get("probes") or []
            if sum(1 for pr in probes if pr.get("llm_err") or pr.get("asr_err")) >= 2:
                ge2_error = True
            dec = str(gt.get("decision") or gt.get("release_reason") or "")
            if "few_probes" in dec:
                p4_few_probes = True
                pre3s = [pr for pr in probes if isinstance(pr.get("voiced_ms"), (int, float)) and float(pr["voiced_ms"]) <= 3000.0 and pr.get("label") in ("P", "S")]
                if len(pre3s) >= 2 and pre3s[-1].get("label") == "P" and pre3s[-2].get("label") == "P":
                    p4_late_p = True
        except Exception:
            pass

    # Check backend telemetry & native event logs for finish_reason == "length" and hangs
    if rec_dir.exists():
        for fname in (
            "backend-attempt-errors.json",
            "backend-trace.json",
            "dsh-trace.json",
            "sage-backend.json",
            "duopra-backend.json",
        ):
            fp = rec_dir / fname
            if fp.exists():
                try:
                    obj = json.loads(fp.read_text(encoding="utf-8"))
                    truncations.extend(scan_token_truncations(obj, fname))
                    extra_backend_objs.append(obj)
                    if fname == "backend-attempt-errors.json":
                        n_err = len(obj) if isinstance(obj, list) else int(obj.get("count", 0) if isinstance(obj, dict) else 0)
                        if n_err >= 2:
                            ge2_error = True
                except Exception:
                    pass
        nf = rec_dir / "native-events.jsonl"
        if nf.exists():
            try:
                for line_no, line in enumerate(nf.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if '"finish_reason":"length"' in line or '"finish_reason": "length"' in line:
                        truncations.append(f"native-events.jsonl:L{line_no}")
            except Exception:
                pass

    # Check Judge responses for accidental token truncation too
    llm_dir = score_case_dir / "llm"
    if llm_dir.exists():
        for resp_p in sorted(llm_dir.glob("RESPONSE-*.json")):
            try:
                truncations.extend(scan_token_truncations(json.loads(resp_p.read_text(encoding="utf-8")), resp_p.name))
            except Exception:
                pass

    hangs = scan_backend_hangs(trace_evs, extra_backend_objs)

    # Check v20 policy conformance from input-capture.json or listener-decisions.json
    pol_obj = None
    for pname in ("input-capture.json", "listener-decisions.json"):
        pp = rec_dir / pname
        if pp.exists():
            try:
                pol_obj = json.loads(pp.read_text(encoding="utf-8")).get("policy")
                if isinstance(pol_obj, dict):
                    break
            except Exception:
                pass
    if pol_obj is not None:
        policy_violations = check_v20_policy_conformance(pol_obj, case_mode)
    elif tr_p.exists():
        policy_violations = ["missing_input_capture_policy"]

    return {
        "truncations": truncations,
        "hangs": hangs,
        "ge2_error": ge2_error,
        "policy_violations": policy_violations,
        "p4_few_probes": p4_few_probes,
        "p4_late_p": p4_late_p,
    }


def audit_trackb_v4(trackb_root: Path, cases_path: Path | None = None) -> dict:
    """Full forensic audit and metric aggregation for Track B L2/L3 v4.0 (target 3,156 trials)."""
    cpath = cases_path or (
        (trackb_root / "cases_300_v4.json") if (trackb_root / "cases_300_v4.json").exists() else (trackb_root / "cases_300.json")
    )
    cases: list[dict] = []
    if cpath.exists():
        raw = json.loads(cpath.read_text(encoding="utf-8"))
        cases = raw["cases"] if isinstance(raw, dict) and "cases" in raw else raw
    cases_by_id = {c["id"]: c for c in cases}

    models_out: dict[str, dict] = {}
    totals = {
        "expected_total": EXPECTED_TOTAL_TRACKB,
        "expected_usr": EXPECTED_TOTAL_USR,
        "expected_ast": EXPECTED_TOTAL_AST,
        "captured": 0,
        "scored": 0,
        "missing_capture": 0,
        "missing_score": 0,
        "token_truncations": 0,
        "backend_hangs": 0,
        "ge2_errors": 0,
        "policy_violations": 0,
        "p4_few_probes": 0,
        "p4_late_p": 0,
        "phase2_triggered": 0,
        "phase2_flipped": 0,
    }

    for prov, spec in TRACKB_V4_MODEL_SPECS.items():
        pdir = _resolve_prov_dir(trackb_root, prov)
        exp_cids = expected_case_ids_for_model(prov, cases) if cases else []
        exp_n = spec["expected_usr"] + spec["expected_ast"]
        if not exp_cids and (pdir / "live").exists():
            exp_cids = sorted(p.name for p in (pdir / "live").iterdir() if p.is_dir())

        captured_cids: list[str] = []
        missing_capture: list[str] = []
        missing_score: list[str] = []
        scored_rows: list[dict] = []
        trunc_cases: list[dict] = []
        hang_cases: list[dict] = []
        ge2_cases: list[str] = []
        pol_viol_cases: list[dict] = []
        few_probes_cnt = 0
        late_p_cnt = 0

        for cid in exp_cids:
            live_d = pdir / "live" / cid
            score_d = pdir / "v4_score" / cid
            rc_p = live_d / "receipt.json"
            sc_p = score_d / "scored.json"
            cm = cases_by_id.get(cid) or {}
            mode = cm.get("case_mode", "")

            is_cap = False
            if rc_p.exists():
                try:
                    is_cap = json.loads(rc_p.read_text(encoding="utf-8")).get("state") == "CAPTURED"
                except Exception:
                    is_cap = False
            if is_cap:
                captured_cids.append(cid)
            else:
                missing_capture.append(cid)

            if sc_p.exists():
                try:
                    sc = json.loads(sc_p.read_text(encoding="utf-8"))
                    if not mode:
                        mode = sc.get("case_mode", "")
                    scored_rows.append(sc)
                except Exception:
                    missing_score.append(cid)
            else:
                missing_score.append(cid)

            if is_cap and live_d.exists():
                hyg = _inspect_trial_hygiene(live_d, score_d, mode)
                if hyg["truncations"]:
                    trunc_cases.append({"case_id": cid, "hits": hyg["truncations"]})
                if hyg["hangs"]:
                    hang_cases.append({"case_id": cid, "hangs": hyg["hangs"]})
                if hyg["ge2_error"]:
                    ge2_cases.append(cid)
                if hyg["policy_violations"]:
                    pol_viol_cases.append({"case_id": cid, "violations": hyg["policy_violations"]})
                if hyg.get("p4_few_probes"):
                    few_probes_cnt += 1
                if hyg.get("p4_late_p"):
                    late_p_cnt += 1

        # Compute Track B metrics using joint_rubric_v4.aggregate_funnel
        funnel = jr4.aggregate_funnel(scored_rows) if scored_rows else {"overall": {}, "by_tier": {}, "by_mode": {}}
        usr_rows = [r for r in scored_rows if (r.get("case_mode") or "").startswith("USR_")]
        ast_rows = [r for r in scored_rows if (r.get("case_mode") or "").startswith("AST_")]
        usr_pass = sum(1 for r in usr_rows if r.get("verified_pass", r.get("joint_pass")))
        ast_pass = sum(1 for r in ast_rows if r.get("verified_pass", r.get("joint_pass")))
        tot_pass = usr_pass + ast_pass
        fc_counts = Counter(
            r.get("failure_category") or "unknown"
            for r in scored_rows
            if not r.get("verified_pass", r.get("joint_pass"))
        )
        p2_trig = sum(1 for r in scored_rows if r.get("phase2_triggered"))
        p2_flip = sum(1 for r in scored_rows if r.get("phase2_flipped"))
        partial_diag = compute_partial_discard_diagnostics(scored_rows, cases_by_id)

        models_out[prov] = {
            "provider": prov,
            "display": spec["display"],
            "expected_total": exp_n,
            "expected_usr": spec["expected_usr"],
            "expected_ast": spec["expected_ast"],
            "captured": len(captured_cids),
            "scored": len(scored_rows),
            "missing_capture_count": len(missing_capture),
            "missing_score_count": len(missing_score),
            "missing_capture_sample": missing_capture[:10],
            "missing_score_sample": missing_score[:10],
            "usr_scored": len(usr_rows),
            "usr_pass": usr_pass,
            "usr_rate": round(usr_pass / len(usr_rows), 4) if usr_rows else None,
            "ast_scored": len(ast_rows),
            "ast_pass": ast_pass,
            "ast_rate": round(ast_pass / len(ast_rows), 4) if ast_rows else None,
            "total_pass": tot_pass,
            "total_rate": round(tot_pass / len(scored_rows), 4) if scored_rows else None,
            "phase2_triggered": p2_trig,
            "phase2_flipped": p2_flip,
            "failure_categories": dict(fc_counts.most_common()),
            "partial_discard_diagnostics": partial_diag,
            "funnel": funnel,
            "hygiene": {
                "token_truncation_count": len(trunc_cases),
                "backend_hang_count": len(hang_cases),
                "ge2_error_count": len(ge2_cases),
                "policy_violation_count": len(pol_viol_cases),
                "p4_few_probes_count": few_probes_cnt,
                "p4_late_p_count": late_p_cnt,
                "token_truncations_sample": trunc_cases[:10],
                "backend_hangs_sample": hang_cases[:10],
                "ge2_errors_sample": ge2_cases[:10],
                "policy_violations_sample": pol_viol_cases[:10],
            },
        }

        totals["captured"] += len(captured_cids)
        totals["scored"] += len(scored_rows)
        totals["missing_capture"] += len(missing_capture) if exp_cids else exp_n
        totals["missing_score"] += len(missing_score) if exp_cids else exp_n
        totals["token_truncations"] += len(trunc_cases)
        totals["backend_hangs"] += len(hang_cases)
        totals["ge2_errors"] += len(ge2_cases)
        totals["policy_violations"] += len(pol_viol_cases)
        totals["p4_few_probes"] += few_probes_cnt
        totals["p4_late_p"] += late_p_cnt
        totals["phase2_triggered"] += p2_trig
        totals["phase2_flipped"] += p2_flip

    all_clean = (
        totals["captured"] == EXPECTED_TOTAL_TRACKB
        and totals["scored"] == EXPECTED_TOTAL_TRACKB
        and totals["missing_capture"] == 0
        and totals["missing_score"] == 0
        and totals["token_truncations"] == 0
        and totals["backend_hangs"] == 0
        and totals["ge2_errors"] == 0
        and totals["policy_violations"] == 0
    )
    return {
        "root": str(trackb_root),
        "cases_json": str(cpath),
        "cases_loaded": len(cases),
        "all_clean": all_clean,
        "totals": totals,
        "models": models_out,
    }


def audit_ab50_v41(ab50_root: Path) -> dict:
    """Forensic coverage & hygiene audit for AB50 v4.1 (target 650 = 65 recaptured + 585 merged)."""
    sum_p = ab50_root / "AB50_V41_SUMMARY.json"
    runs_dir = ab50_root / "runs"
    recaptured_ready = 0
    merged_total = 0
    reused_total = 0
    truncations = 0
    hangs = 0
    ge2_errors = 0
    missing_models: list[str] = []
    per_model: dict[str, dict] = {}

    summary_models: dict[str, dict] = {}
    if sum_p.exists():
        raw = json.loads(sum_p.read_text(encoding="utf-8"))
        for m in raw.get("models") or []:
            key = m.get("provider_key") or m.get("batch_name", "").replace("_ab50_v41", "")
            summary_models[key] = m

    expected_keys = [
        "gptlive", "duplex1", "gemini4", "moss", "mossdeleg",
        "qwen35plus", "qwen38", "seed", "sage", "gander",
        "duopra_deleg", "duopra_direct", "venus",
    ]
    for prov in expected_keys:
        m = summary_models.get(prov)
        bdir = runs_dir / f"{prov}_ab50_v41"
        m_trunc = 0
        m_hang = 0
        m_ge2 = 0
        for cid in REVISED_5_AB50:
            cdir = bdir / cid
            if not cdir.exists():
                continue
            hyg = _inspect_trial_hygiene(cdir, bdir / "trackb_v41" / cid, "AST_WAIT" if cid != "E2E50-25" else "USR_INTERRUPT")
            if hyg["truncations"]:
                m_trunc += 1
            if hyg["hangs"]:
                m_hang += 1
            if hyg["ge2_error"]:
                m_ge2 += 1
        truncations += m_trunc
        hangs += m_hang
        ge2_errors += m_ge2

        if m is None:
            missing_models.append(prov)
            per_model[prov] = {
                "present": False,
                "recaptured_ready": 0,
                "reused_count": 0,
                "total_cases": 0,
                "token_truncations": m_trunc,
                "backend_hangs": m_hang,
                "ge2_errors": m_ge2,
            }
            continue

        rev5 = m.get("revised_5_summary") or {}
        r_ready = int(rev5.get("recaptured_ready", 0))
        r_reused = int(rev5.get("reused_count", 0))
        n_cases = int((m.get("overall") or {}).get("n", 0))
        recaptured_ready += r_ready
        reused_total += r_reused
        merged_total += n_cases
        per_model[prov] = {
            "present": True,
            "display": m.get("display"),
            "recaptured_ready": r_ready,
            "reused_count": r_reused,
            "total_cases": n_cases,
            "joint_ab_pass": (m.get("overall") or {}).get("joint_ab_pass"),
            "b8_native_cancel_delta": m.get("b8_native_cancel_delta", 0),
            "token_truncations": m_trunc,
            "backend_hangs": m_hang,
            "ge2_errors": m_ge2,
        }

    all_clean = (
        len(missing_models) == 0
        and merged_total == EXPECTED_TOTAL_AB50
        and recaptured_ready == EXPECTED_AB50_RECAPTURED
        and reused_total == EXPECTED_AB50_MERGED
        and truncations == 0
        and hangs == 0
        and ge2_errors == 0
    )
    return {
        "root": str(ab50_root),
        "version": "v4.1",
        "summary_present": sum_p.exists(),
        "all_clean": all_clean,
        "totals": {
            "expected_total": EXPECTED_TOTAL_AB50,
            "expected_recaptured": EXPECTED_AB50_RECAPTURED,
            "expected_merged": EXPECTED_AB50_MERGED,
            "total_cases": merged_total,
            "recaptured_ready": recaptured_ready,
            "reused_merged": reused_total,
            "missing_models": missing_models,
            "token_truncations": truncations,
            "backend_hangs": hangs,
            "ge2_errors": ge2_errors,
        },
        "models": per_model,
    }


def audit_ab50_v42(ab50_root: Path) -> dict:
    """Forensic coverage & hygiene audit for AB50 v4.2 (target 650 = 390 async-30 recaptured + 260 frozen-20 merged)."""
    sum_p = ab50_root / "AB50_V42_SUMMARY.json"
    runs_dir = ab50_root / "runs"
    recaptured_ready = 0
    merged_total = 0
    reused_total = 0
    truncations = 0
    hangs = 0
    ge2_errors = 0
    missing_models: list[str] = []
    per_model: dict[str, dict] = {}

    summary_models: dict[str, dict] = {}
    if sum_p.exists():
        raw = json.loads(sum_p.read_text(encoding="utf-8"))
        for m in raw.get("models") or []:
            key = m.get("provider_key") or m.get("batch_name", "").replace("_ab50_v42", "")
            summary_models[key] = m

    expected_keys = [
        "gptlive", "duplex1", "gemini4", "moss", "mossdeleg",
        "qwen35plus", "qwen38", "seed", "sage", "gander",
        "duopra_deleg", "duopra_direct", "venus",
    ]
    for prov in expected_keys:
        m = summary_models.get(prov)
        bdir = runs_dir / f"{prov}_ab50_v42"
        m_trunc = 0
        m_hang = 0
        m_ge2 = 0
        m_cap_async = 0
        for cid in ASYNC_30_AB50:
            cdir = bdir / cid
            if not cdir.exists():
                continue
            is_cap_ab = False
            rc_p = cdir / "receipt.json"
            if rc_p.exists():
                try:
                    if json.loads(rc_p.read_text(encoding="utf-8")).get("state") == "CAPTURED":
                        m_cap_async += 1
                        is_cap_ab = True
                except Exception:
                    pass
            if not is_cap_ab:
                continue
            # E2E50-17..26 are USR_*, E2E50-27..46 are AST_*
            cnum = int(cid.split("-")[1])
            cmode = "USR_INTERRUPT" if cnum <= 26 else "AST_WAIT"
            hyg = _inspect_trial_hygiene(cdir, bdir / "trackb_v41" / cid, cmode)
            if hyg["truncations"]:
                m_trunc += 1
            if hyg["hangs"]:
                m_hang += 1
            if hyg["ge2_error"]:
                m_ge2 += 1
        truncations += m_trunc
        hangs += m_hang
        ge2_errors += m_ge2

        if m is None:
            missing_models.append(prov)
            per_model[prov] = {
                "present": False,
                "recaptured_ready": m_cap_async,
                "reused_count": 0,
                "total_cases": 0,
                "token_truncations": m_trunc,
                "backend_hangs": m_hang,
                "ge2_errors": m_ge2,
            }
            recaptured_ready += m_cap_async
            continue

        a30 = m.get("async_30_summary") or {}
        r_ready = int(a30.get("recaptured_ready", m_cap_async))
        r_reused = int(a30.get("reused_frozen_count", 20))
        n_cases = int((m.get("overall") or {}).get("n", 0))
        recaptured_ready += r_ready
        reused_total += r_reused
        merged_total += n_cases
        ov = m.get("overall") or {}
        per_model[prov] = {
            "present": True,
            "display": m.get("display"),
            "recaptured_ready": r_ready,
            "reused_count": r_reused,
            "total_cases": n_cases,
            "a_pass": ov.get("a_pass"),
            "b_pass": ov.get("b_pass"),
            "truth_pass": ov.get("truth_pass"),
            "joint_ab_pass": ov.get("joint_ab_pass"),
            "b8_native_cancel_delta": m.get("b8_native_cancel_delta", 0),
            "token_truncations": m_trunc,
            "backend_hangs": m_hang,
            "ge2_errors": m_ge2,
        }

    all_clean = (
        len(missing_models) == 0
        and merged_total == EXPECTED_TOTAL_AB50
        and recaptured_ready == EXPECTED_AB50_V42_RECAPTURED
        and reused_total == EXPECTED_AB50_V42_MERGED
        and truncations == 0
        and hangs == 0
        and ge2_errors == 0
    )
    return {
        "root": str(ab50_root),
        "version": "v4.2",
        "summary_present": sum_p.exists(),
        "all_clean": all_clean,
        "totals": {
            "expected_total": EXPECTED_TOTAL_AB50,
            "expected_recaptured": EXPECTED_AB50_V42_RECAPTURED,
            "expected_merged": EXPECTED_AB50_V42_MERGED,
            "total_cases": merged_total,
            "recaptured_ready": recaptured_ready,
            "reused_merged": reused_total,
            "missing_models": missing_models,
            "token_truncations": truncations,
            "backend_hangs": hangs,
            "ge2_errors": ge2_errors,
        },
        "models": per_model,
    }


def render_trackb_v4_markdown(report: dict) -> str:
    now = report.get("generated_at", time.strftime("%Y-%m-%d %H:%M %Z"))
    tb = report.get("trackb_v4") or {}
    ab = report.get("ab50_v42") or report.get("ab50_v41") or {}
    ab_ver = ab.get("version") or ("v4.2" if "ab50_v42" in report else "v4.1")
    tbt = tb.get("totals") or {}
    abt = ab.get("totals") or {}
    exp_ab_recap = abt.get("expected_recaptured", EXPECTED_AB50_V42_RECAPTURED if ab_ver == "v4.2" else EXPECTED_AB50_RECAPTURED)
    exp_ab_merge = abt.get("expected_merged", EXPECTED_AB50_V42_MERGED if ab_ver == "v4.2" else EXPECTED_AB50_MERGED)

    lines = [
        f"# Track B L2/L3 v4.0 与 AB50 {ab_ver} 法医审计与结果汇总",
        "",
        f"> **生成时间**：{now}",
        ">",
        "> **范围边界说明**：",
        f"> - 本汇总仅覆盖 **Track B L2/L3 v4.0**（300 题，目标 3,156 路 = 1,200 USR + 1,956 AST）与 **AB50 {ab_ver}**（{exp_ab_recap} 路重采 + {exp_ab_merge} 路离线合入，目标 650 路）。",
        "> - **Track B L1（240 题）不在 v4.0 修改与采评范围内**，本文不作 L1 封版或全量封版宣称。",
        "> - **AB50 历史冻结题中涉及双脑旧思考配置的情况正在单独核实中**，本文不宣称 AB50 50 题全量思考配置已统一。",
        "",
        "---",
        "",
        "## 一、法医卫生审计门禁总览",
        "",
        "| 审计项 | 目标口径 | 实测结果 | 状态 |",
        "|---|---|---:|---|",
        f"| Track B L2/L3 覆盖度 | `{EXPECTED_TOTAL_TRACKB}` (`{EXPECTED_TOTAL_USR}` USR + `{EXPECTED_TOTAL_AST}` AST) | `{tbt.get('scored', 0)}` scored / `{tbt.get('captured', 0)}` captured | {'PASS' if tbt.get('scored') == EXPECTED_TOTAL_TRACKB and tbt.get('missing_score', 1) == 0 else 'PENDING/CHECK'} |",
        f"| Track B Token 截断 (`finish_reason==length`) | `0` | `{tbt.get('token_truncations', 0)}` | {'PASS' if tbt.get('token_truncations', 0) == 0 else 'FAIL'} |",
        f"| Track B 后端挂起 (`>=25s`) | `0` | `{tbt.get('backend_hangs', 0)}` | {'PASS' if tbt.get('backend_hangs', 0) == 0 else 'FAIL'} |",
        f"| Track B `ge2` 探测/采集/重试错误 | `0` | `{tbt.get('ge2_errors', 0)}` | {'PASS' if tbt.get('ge2_errors', 0) == 0 else 'FAIL'} |",
        f"| Track B `v20` 交接与监听参数一致 (`1200/5000/800/9000`, `300/1000`) | `0` 违例 | `{tbt.get('policy_violations', 0)}` | {'PASS' if tbt.get('policy_violations', 0) == 0 else 'FAIL'} |",
        f"| AB50 {ab_ver} 覆盖度 | `{EXPECTED_TOTAL_AB50}` (`{exp_ab_recap}` 重采 + `{exp_ab_merge}` 合入) | `{abt.get('total_cases', 0)}` (`{abt.get('recaptured_ready', 0)}` 重采 + `{abt.get('reused_merged', 0)}` 合入) | {'PASS' if ab.get('all_clean') else 'PENDING/CHECK'} |",
        f"| AB50 {ab_ver} 卫生 (截断/挂起/ge2) | `0 / 0 / 0` | `{abt.get('token_truncations', 0)} / {abt.get('backend_hangs', 0)} / {abt.get('ge2_errors', 0)}` | {'PASS' if (abt.get('token_truncations', 0) == 0 and abt.get('backend_hangs', 0) == 0 and abt.get('ge2_errors', 0) == 0) else 'FAIL'} |",
        "",
        "---",
        "",
        "## 二、Track B L2/L3 v4.0 各模型成绩总览（`gemini-4-neon high` + Phase 2 盲听复核）",
        "",
        "| 模型 | 覆盖 (已评/目标) | USR 通过率 | AST 通过率 | L2/L3 适用总分 | Phase 2 (触发/翻正) | 卫生 (截断/挂起/ge2) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    models_sorted = sorted(
        (tb.get("models") or {}).values(),
        key=lambda m: (-(m.get("total_rate") if m.get("total_rate") is not None else -1.0), -m.get("total_pass", 0)),
    )
    for m in models_sorted:
        usr_str = f"{m['usr_pass']}/{m['usr_scored']} ({m['usr_rate'] * 100:.1f}%)" if m.get("usr_rate") is not None else "—"
        ast_str = f"{m['ast_pass']}/{m['ast_scored']} ({m['ast_rate'] * 100:.1f}%)" if m.get("ast_rate") is not None else "N/A"
        tot_str = f"**{m['total_pass']}/{m['scored']} ({m['total_rate'] * 100:.1f}%)**" if m.get("total_rate") is not None else "—"
        h = m.get("hygiene") or {}
        lines.append(
            f"| **{m['display']}** | {m['scored']}/{m['expected_total']} | {usr_str} | {ast_str} | {tot_str} | "
            f"{m['phase2_triggered']}/{m['phase2_flipped']} | "
            f"{h.get('token_truncation_count', 0)}/{h.get('backend_hang_count', 0)}/{h.get('ge2_error_count', 0)} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 三、`AST_DISCARD_PARTIAL` 双向拆解与 Twin-Pass 诊断（12 对反事实配对）",
        "",
        "| 模型 | 删 A 保 B (`discard_A_keep_B`) | 保 A 删 B (`keep_A_discard_B`) | **双向 Twin-Pass** | 仅删A保B | 仅保A删B | 双败 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models_sorted:
        if m["expected_ast"] < 204:
            continue
        pd = m.get("partial_discard_diagnostics") or {}
        ab_d = pd.get("discard_A_keep_B") or {}
        ba_d = pd.get("keep_A_discard_B") or {}
        tp = pd.get("twin_pairs") or {}
        ab_s = f"{ab_d.get('pass', 0)}/{ab_d.get('total', 0)} ({ab_d['rate'] * 100:.1f}%)" if ab_d.get("rate") is not None else "—"
        ba_s = f"{ba_d.get('pass', 0)}/{ba_d.get('total', 0)} ({ba_d['rate'] * 100:.1f}%)" if ba_d.get("rate") is not None else "—"
        tp_s = f"**{tp.get('both_pass', 0)}/{tp.get('total_complete_pairs', 0)} ({tp['twin_pass_rate'] * 100:.1f}%)**" if tp.get("twin_pass_rate") is not None else "—"
        lines.append(
            f"| **{m['display']}** | {ab_s} | {ba_s} | {tp_s} | "
            f"{tp.get('only_discard_A_keep_B', 0)} | {tp.get('only_keep_A_discard_B', 0)} | {tp.get('neither_pass', 0)} |"
        )

    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Track B v4.0 & AB50 v4.1 Forensic Auditor and Summary Generator.")
    ap.add_argument("--trackb-root", default=str(DEFAULT_TRACKB_ROOT), help=f"Track B v4 root (default: {DEFAULT_TRACKB_ROOT})")
    ap.add_argument("--ab50-root", default=str(DEFAULT_AB50_ROOT), help=f"AB50 v4.1 root (default: {DEFAULT_AB50_ROOT})")
    ap.add_argument("--cases-json", default=None, help="Path to cases_300_v4.json")
    ap.add_argument("--scope", choices=["all", "trackb", "ab50"], default="all")
    ap.add_argument("--allow-partial", action="store_true", help="Exit 0 even when full coverage is not yet reached")
    ap.add_argument("--out-json", default=None, help="Summary JSON output path (default: <trackb-root>/TRACKB_V4_SUMMARY.json)")
    ap.add_argument("--out-md", default=None, help="Summary Markdown output path (default: <trackb-root>/TRACKB_V4_SUMMARY.md)")
    args = ap.parse_args()

    tb_root = Path(args.trackb_root)
    ab_root = Path(args.ab50_root)
    out_json = Path(args.out_json) if args.out_json else (tb_root / "TRACKB_V4_SUMMARY.json")
    out_md = Path(args.out_md) if args.out_md else (tb_root / "TRACKB_V4_SUMMARY.md")

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scope": args.scope,
        "rubric_version": jr4.RUBRIC_VERSION,
        "l1_scope_note": "Track B L1 (240 cases) is outside v4.0 scope and untouched.",
        "ab50_historical_45_note": "AB50 historical 45 reused cases' dual-brain thinking config is under separate verification.",
    }
    if args.scope in ("all", "trackb"):
        report["trackb_v4"] = audit_trackb_v4(tb_root, Path(args.cases_json) if args.cases_json else None)
    if args.scope in ("all", "ab50"):
        is_v42 = (ab_root / "AB50_V42_SUMMARY.json").exists() or "v42" in ab_root.name.lower()
        if is_v42:
            report["ab50_v42"] = audit_ab50_v42(ab_root)
        else:
            report["ab50_v41"] = audit_ab50_v41(ab_root)

    all_clean = True
    if "trackb_v4" in report:
        all_clean = all_clean and bool(report["trackb_v4"]["all_clean"])
    if "ab50_v42" in report:
        all_clean = all_clean and bool(report["ab50_v42"]["all_clean"])
    if "ab50_v41" in report:
        all_clean = all_clean and bool(report["ab50_v41"]["all_clean"])
    report["all_clean"] = all_clean

    atomic_write_json(out_json, report)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_trackb_v4_markdown(report), encoding="utf-8")

    print(f"AUDIT_V4 DONE: all_clean={all_clean} -> {out_json} & {out_md}", flush=True)
    if not all_clean and not args.allow_partial:
        sys.exit(2)


if __name__ == "__main__":
    main()
