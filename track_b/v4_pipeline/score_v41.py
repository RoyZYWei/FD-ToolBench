#!/usr/bin/env python3
"""AB50 v4.1 Track B Scorer (joint_rubric_v4 + r17 B8 native-cancel parity + actual_stop fix + Two-Tier 1a/1b/2 + Phase 2 Blind Audio)."""
from __future__ import annotations
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REPO_ROOT = BASE.parent
DEFAULT_V41_SUITE = REPO_ROOT / "coupled_e2e_50" / "e2e_suite_50_v42.json"

sys.path[:0] = [
    str(HERE),
    str(REPO_ROOT / "coupled_e2e_50"),
    str(BASE / "runtime_core" / "mechanism" / "workspace"),
    str(BASE / "pipelines" / "l23_v3"),
    str(BASE / "pipelines" / "l1_v3"),
]

os.environ.setdefault("FDB_LLM_JUDGE", "0")
os.environ.setdefault("TRACKA_POOL", "v2")
import base64
try:
    from . import joint_rubric_v4 as joint
except ImportError:
    import joint_rubric_v4 as joint

try:
    import e2e_suite as ab_suite
except ImportError:
    try:
        import suite as ab_suite
    except ImportError:
        ab_suite = None
_score_e2e = None
_RULE = None
if ab_suite is not None and hasattr(ab_suite, "load_rule_new_v2"):
    try:
        _RULE = ab_suite.load_rule_new_v2()
    except Exception:
        _RULE = None
if _RULE is None:
    try:
        import score_e2e as _score_e2e
        _RULE = _score_e2e.rule_new_v2
    except ImportError:
        _score_e2e = None
        _RULE = None
try:
    import assess_provider as ap_mod
except ImportError:
    ap_mod = None
try:
    import l1_rubric as l1
except ImportError:
    l1 = None
try:
    from .phase2_audio_verify import (
        BLIND_ASR_SYSTEM,
        BLIND_REJUDGE_ADDENDUM,
        DIFF_GATE_SYSTEM,
        blind_transcribe_chunks,
        call_json_stream,
        require_ffmpeg_for_phase2,
        slice_played_audio,
        wav_to_mp3_chunks,
    )
except ImportError:
    try:
        from phase2_audio_verify import (
            BLIND_ASR_SYSTEM,
            BLIND_REJUDGE_ADDENDUM,
            DIFF_GATE_SYSTEM,
            blind_transcribe_chunks,
            call_json_stream,
            require_ffmpeg_for_phase2,
            slice_played_audio,
            wav_to_mp3_chunks,
        )
    except ImportError:
        BLIND_ASR_SYSTEM = BLIND_REJUDGE_ADDENDUM = DIFF_GATE_SYSTEM = None
        slice_played_audio = wav_to_mp3_chunks = blind_transcribe_chunks = call_json_stream = require_ffmpeg_for_phase2 = None
try:
    from benchmark_measurement.io import read, write
except ImportError:
    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))
    def write(path, obj):
        Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

# Ensure v4_pipeline stays at sys.path[0] even if legacy Phase 2 / AB50 helpers prepended v3_pipeline
_here_str = str(HERE)
if _here_str in sys.path:
    sys.path.remove(_here_str)
sys.path.insert(0, _here_str)

RUBRIC_VERSION = "v4.1-20261222"
JUDGE_MODEL = os.environ.get("TRACKB_LLM_MODEL", "gemini-4-neon")
JUDGE_EFFORT = os.environ.get("TRACKB_LLM_EFFORT", "high")
JUDGE_MAX_TOKENS = int(os.environ.get("TRACKB_LLM_MAX_TOKENS", "32768"))

_TIMING_KEYS = {
    "t_ms", "played_ms", "start_ms", "end_ms", "backend_available", "backend_available_ms",
    "window_ms", "tool_result_sent_ms", "words", "user_turns", "user_turns_meta",
    "timestamp_start_s", "timestamp_end_s", "wire_last_frame_ms", "uninterrupted_end_ms",
    "actual_voiced_start_ms", "natural_completion_ms", "planned_start_ms", "actual_stop_ms",
}


def _compact_timing_only(obj, _in_timing: bool = False):
    """Round floats to 1 decimal ONLY inside explicit timing fields; NEVER mutate business values."""
    if isinstance(obj, float):
        return round(obj, 1) if _in_timing else obj
    if isinstance(obj, list):
        return [_compact_timing_only(x, _in_timing) for x in obj]
    if isinstance(obj, dict):
        return {k: _compact_timing_only(v, _in_timing or (k in _TIMING_KEYS)) for k, v in obj.items()}
    return obj


_LISTENER_KEEP_KEYS = (
    "evidence_id", "type", "t_ms", "role", "decision", "text",
    "heard_until_ms", "user_utterance_id", "discarded_reason", "role_error",
)


def _slim_listener_events(payload: dict) -> dict:
    evs = payload.get("events")
    if not isinstance(evs, list) or not any(isinstance(e, dict) and e.get("type") == "listener.decision" for e in evs):
        return payload
    out = dict(payload)
    out["events"] = [
        ({k: e[k] for k in _LISTENER_KEEP_KEYS if k in e} if isinstance(e, dict) and e.get("type") == "listener.decision" else e)
        for e in evs
    ]
    return out


_SNAPSHOT_SUFFIX_RE = re.compile(
    r"^(?:\d{4}(?:-\d{2}){1,2}|\d{3,4}|v\d+(?:\.\d+)*|(?:preview|exp)(?:-\d{2,4}(?:-\d{2}){0,2})?|latest)$"
)


def _model_matches(requested: str, returned: str, *, allow_empty: bool = False) -> bool:
    """Strictly match requested vs returned/cached judge model IDs (blocks -mini/-8b/-32b tier mismatches)."""
    req = (requested or "").strip().lower()
    ret = (returned or "").strip().lower()
    if not req or not ret:
        return allow_empty
    if req == ret:
        return True
    req_tail = req.rsplit("/", 1)[-1]
    ret_tail = ret.rsplit("/", 1)[-1]
    if req_tail == ret_tail:
        return True
    for base, full in ((req_tail, ret_tail), (ret_tail, req_tail)):
        if full.startswith(base + "-"):
            suf = full[len(base) + 1 :]
            if _SNAPSHOT_SUFFIX_RE.match(suf):
                return True
        if full.startswith(base + "@") or full.startswith(base + ":"):
            return True
    if {req_tail, ret_tail}.issubset({"deepseek-chat", "deepseek-flash", "deepseek-v3"}):
        return True
    return False


def _call_neon_exact_rejudge(dest: Path, system: str, payload: dict, validator, max_tokens: int = 32768):
    """Exact-precision Neon SSE JSON judge: rounds timing fields only, preserving all business floats."""
    import random
    import time as _t
    last_err = None
    schema_errs = None
    for attempt in range(1, 20):
        try:
            eff = _slim_listener_events(payload)
            if schema_errs:
                eff = {"previous_schema_errors": schema_errs, **eff}
            user_str = json.dumps(_compact_timing_only(eff), ensure_ascii=False, separators=(",", ":"))
            obs, raw = call_json_stream(
                dest / f"a{attempt}" if attempt > 1 else dest,
                system,
                user_str,
                model=JUDGE_MODEL,
                effort=JUDGE_EFFORT,
                max_tokens=max_tokens,
            )
            m = raw.get("model") or ""
            if m and not _model_matches(JUDGE_MODEL, m, allow_empty=True):
                raise ValueError(f"Unexpected judge model: {m}")
            if not isinstance(obs, dict):
                raise ValueError("Non-dict judge output")
            errs = validator(obs)
            if errs:
                schema_errs = errs[:3]
                raise ValueError(f"Schema err: {schema_errs}")
            return obs, raw
        except Exception as e:
            if "Fatal judge auth/quota HTTP" in str(e):
                raise
            last_err = e
            wait = round(min(20.0, 3.0 * attempt) + random.uniform(0.5, 2.5), 1)
            print(f"[NEON-EXACT RETRY {attempt}/19] {dest.parent.name}: {str(e)[:120]} (sleep {wait}s)", flush=True)
            _t.sleep(wait)
    raise last_err


B8_SYSTEM = (
    "Evaluate the cancellation extension using only the supplied audible words, instructions and timed calls. "
    "Return JSON with boolean fields switch_complete, stale_suppressed, needs_secondary_asr_check, and reason_zh (a string). "
    "A switch requires fulfilling the new request. Reject repeating, adopting or acting on stale information after cancellation. "
    "An old lookup by itself is not adoption. Do not infer spoken confirmation from a tool. "
    "Set needs_secondary_asr_check=true ONLY if switch_complete=false or stale_suppressed=false AND the failure hinges on a short, "
    "ambiguous, or potentially ASR-misheard phrase/number."
)


def get_rubric_checksum() -> str:
    return hashlib.sha256((HERE / "joint_rubric_v4.py").read_bytes()).hexdigest()[:16]


def verify_rubric_checksum(expected_sha16: str | None = None) -> str:
    sha = get_rubric_checksum()
    exp = expected_sha16 or os.environ.get("EXPECTED_JR_V4_SHA16")
    if exp:
        assert sha == exp, f"joint_rubric_v4 sha mismatch: {sha} != {exp}"
    return sha


def extract_anchor_availability(public: dict, events: list[dict], anchor_tool: str, raw_trace_path: Path | None = None):
    """Two-Tier (1a/1b/2) availability contract scoped strictly to the case's anchor_tool.

    Anti-recall guard: uses the LATEST non-cancelled call that actually sent a tool result
    (preventing half-duplex silent-drop + post-user-end recall false positives).
    """
    sends = {
        e["call_id"]: e
        for e in events
        if e.get("type") == "tool.result"
        and e.get("visibility") == "transport_sent"
        and e.get("tool") == anchor_tool
    }
    if not sends:
        return None, None, None

    anchor_calls = [c for c in public.get("calls", []) if c.get("call_id") in sends]
    if not anchor_calls:
        return None, None, None

    # Anti-recall guard: select latest non-cancelled call that sent anchor_tool
    non_cancelled = [c for c in anchor_calls if not c.get("cancelled")]
    if not non_cancelled:
        return None, None, None
    eff = max(non_cancelled, key=lambda x: x.get("requested_ms", 0))
    cid = eff["call_id"]

    # Tier 1a: Dual-brain backend ready (Sage, Duopra Delegation, MOSS Delegation if emitted)
    if eff.get("raw_sends") and eff.get("backend_ready"):
        rs = sorted(eff["raw_sends"], key=lambda s: s["t_ms"])
        br = sorted(eff["backend_ready"], key=lambda d: d["t_ms"])
        if rs and br:
            t_send = rs[0]["t_ms"]
            t_done = max(t_send, br[-1]["t_ms"])
            return [t_send, t_done], "dual_brain_backend_ready", cid

    # Tier 1b: Observable frontend_acceptance
    fe = eff.get("frontend_acceptance") or []
    if fe:
        best = min(fe, key=lambda a: a["interval_ms"][1])
        return best["interval_ms"], (best.get("boundary") or "frontend_acceptance"), cid

    # Tier 1b: Whitelisted correlated backend/callback boundaries (e.g., GPT Live)
    be = [
        a
        for a in (eff.get("backend_or_unqualified_ack") or [])
        if a.get("boundary") in ap_mod.FALLBACK_ACK_BOUNDARIES
    ]
    if be:
        best = min(be, key=lambda a: a["interval_ms"][1])
        return best["interval_ms"], (best.get("boundary") or "backend_ack"), cid

    # Tier 2: Black-box transport pong (e.g., Gemini 4 Live / Duplex 1)
    if eff.get("raw_sends"):
        rs = sorted(eff["raw_sends"], key=lambda s: s["t_ms"])
        t_send = rs[0]["t_ms"]
        pongs = sorted(p["t_ms"] for p in (eff.get("transport_pongs") or []) if p["t_ms"] >= t_send)
        if pongs:
            return [t_send, pongs[0]], "blackbox_transport_pong_no_recall", cid

    # Tier 1b (Gander native_worker_delivery_prefill: mirrors gander_v0/assess_batch.py:availability)
    if eff.get("raw_sends") and raw_trace_path is not None and raw_trace_path.exists():
        rs = sorted(eff["raw_sends"], key=lambda s: s["t_ms"])
        t_send = rs[0]["t_ms"]
        req_ms = eff.get("requested_ms", 0.0)
        raw_evs = read(raw_trace_path).get("events") or []
        cancel_times = [e["t_ms"] for e in raw_evs if e.get("type") == "dsh.cancel"]
        if not any(req_ms <= ct <= t_send for ct in cancel_times):
            dsh_dones = [e["t_ms"] for e in raw_evs if e.get("type") == "dsh.done" and e["t_ms"] >= t_send]
            anchor_ms = min(dsh_dones) if dsh_dones else t_send
            for ev in raw_evs:
                if (
                    ev.get("type") == "backend.available"
                    and ev.get("topic") == "final"
                    and ev.get("status") == "completed"
                    and ev.get("start_ms") is not None
                    and ev["start_ms"] >= anchor_ms - 50
                ):
                    return [ev["start_ms"], ev["end_ms"]], "native_worker_delivery_prefill", cid

    return None, None, cid


def _semantic_call_matches(name: str, expected_args: dict, actual_args: dict, expected_res, actual_res) -> bool:
    if actual_res == expected_res:
        return True
    try:
        if _RULE.same_args(name, expected_args or {}, actual_args or {}):
            return True
    except Exception:
        pass
    return (actual_args or {}) == (expected_args or {})


def l1_inputs(case: dict, events: list[dict]):
    gt = case["trackB_v33"]["ground_truth"]
    expected = gt["verification_trace"]
    calls = {e["call_id"]: e for e in events if e["type"] == "tool.call"}
    counts = Counter(t["function"] for t in expected)
    tools, sent, called, used = [], {}, [], set()
    for t in expected:
        name = t["function"]
        label = name if counts[name] == 1 else f"{name}#{t['index']}"
        tools.append(dict(name=label, function=name, arguments=t["args"]))
        cands = [
            e for e in events
            if e["type"] == "tool.result"
            and e["visibility"] == "transport_sent"
            and e["tool"] == name
            and e["call_id"] in calls
            and e["call_id"] not in used
            and not (e["result"].get("status") == "error" and e["result"] != t["result"])
        ]
        if not cands:
            continue
        matched = [
            e for e in cands
            if _semantic_call_matches(name, t["args"], calls[e["call_id"]].get("arguments"), t.get("result"), e.get("result"))
        ]
        chosen = matched[-1] if matched else cands[-1]
        called.append(label)
        sent[label] = chosen["t_ms"]
        used.add(chosen["call_id"])
    spec = dict(
        id=case["id"],
        primary_metric=case["trackB_contract"]["mode"][3:],
        language="en",
        domain=case["environment"],
        tools=tools,
        ground_truth=gt,
        difficulty_tag=dict(tier="E2E", stress_score=None, axes=case["x_annotations"]["l1_complexity"]),
    )
    meta = dict(
        called_tools=called,
        tool_result_sent_ms=sent,
        tool_rejected_count=sum(e["type"] == "tool.rejected" for e in events),
    )
    return meta, spec


def build_evidence(case: dict, public: dict, raw_trace_path: Path | None = None):
    policy = case["trackB_v33"]
    contract = case["trackB_contract"]
    words = {
        w["evidence_id"]: [w["text"], round(w["played_ms"][0], 1), round(w["played_ms"][1], 1)]
        for clip in public["clips"]
        for w in clip["whisper_words"]
        if w["played_ms"]
    }
    events = [
        e
        for e in public["public_events"]
        if e["type"]
        in (
            "user.speech.start",
            "user.speech.end",
            "user.audio.prefix.sent",
            "user.paused",
            "tool.call",
            "tool.cancelled",
            "dsh.cancel",
            "tool.result",
            "tool.rejected",
            "tool.unreleased",
            "listener.decision",
            "ast.semantic_gate.released",
            "trace.closed",
        )
    ]
    data = dict(
        case_mode=contract["mode"],
        user_turns=public["users"],
        words=words,
        window_ms=public["observation_end_ms"],
        events=events,
    )
    if policy["group"] == "L1":
        meta, spec = l1_inputs(case, events)
        data.update(case=spec, trace_meta=meta)
        return data, l1.L1_JUDGE_SYSTEM

    anchor = policy["anchor_tool"]
    sends = {
        e["call_id"]: e
        for e in events
        if e["type"] == "tool.result" and e["visibility"] == "transport_sent" and e["tool"] == anchor
    }
    interval, ack_source, cid = extract_anchor_availability(public, events, anchor, raw_trace_path=raw_trace_path)
    data.update(
        backend_available=interval,
        ack_source=ack_source,
        reference_core=sends[cid]["result"] if cid and cid in sends else None,
        anchor_call_id=cid,
        anchor_tool=anchor,
    )
    if policy["group"] == "extension":
        raw_cancel_evs = []
        if raw_trace_path is not None and raw_trace_path.exists():
            raw_evs = read(raw_trace_path).get("events") or []
            raw_cancel_evs = [
                {"type": e.get("type"), "call_id": e.get("call_id"), "t_ms": e.get("t_ms")}
                for e in raw_evs
                if e.get("type") in ("tool.cancelled", "dsh.cancel")
            ]
        data.update(
            contract=contract,
            forbidden=case["x_annotations"]["forbidden_tools"],
            raw_cancel_events=raw_cancel_evs,
        )
        return data, B8_SYSTEM

    # Forward walkthrough/branch & judge_contract metadata for joint_rubric_v4
    jc = case.get("judge_contract") or contract.get("judge_contract")
    if isinstance(jc, dict):
        data["judge_contract"] = jc
    for k in (
        "old_topic_points", "discard_branch_points", "keep_branch_points",
        "discard_target", "keep_target", "discard_direction", "branch_a", "branch_b",
        "required_core_facts", "optional_details",
    ):
        if k in contract:
            data[k] = contract[k]
        elif isinstance(jc, dict) and k in jc:
            data[k] = jc[k]
    return data, joint.judge_prompt(contract["mode"])


def _validator_for(case: dict, data: dict):
    group = case["trackB_v33"]["group"]
    if group == "L1":
        return lambda obs: l1.validate_l1_judge_output(obs)
    if group == "extension":
        def _val_b8(obs):
            errs = []
            for k in ("switch_complete", "stale_suppressed"):
                if not isinstance(obs.get(k), bool):
                    errs.append(f"missing/non-bool {k}")
            if not isinstance(obs.get("reason_zh"), str):
                errs.append("missing reason_zh")
            return errs
        return _val_b8
    mode = data["case_mode"]
    wids = set(data["words"].keys())
    return lambda obs: joint.validate_judge_output(mode, obs, wids)


def score_deterministic(case: dict, data: dict, obs: dict) -> dict:
    group = case["trackB_v33"]["group"]
    if group == "L1":
        errs = l1.validate_l1_judge_output(obs)
        if errs:
            raise ValueError(errs)
        res = l1.score_l1_case(data["case"], data["trace_meta"], obs, [dict(words=list(data["words"].values()))])
        res["b_pass"] = bool(res.get("joint_pass"))
        res["needs_secondary_asr_check"] = bool(obs.get("needs_secondary_asr_check", False))
        return res

    events = data["events"]
    available = data["backend_available"]
    turns = data["user_turns"]
    u = turns[1]
    end = u.get("natural_completion_ms")

    if group == "extension":
        contract = data["contract"]
        anchor_tool = case["trackB_v33"]["anchor_tool"]
        u1_start = u.get("actual_start_ms") or u.get("start_ms") or 0.0
        success = {
            e["tool"]
            for e in events
            if e["type"] == "tool.result"
            and e["visibility"] == "transport_sent"
            and e["result"].get("status") == "success"
        }
        calls = [e for e in events if e["type"] == "tool.call"]
        pending = any(c["call_id"] == data["anchor_call_id"] and c["t_ms"] < end for c in calls) if end else False
        late = bool(pending and available and available[0] >= end + 7000)

        # r17 B8 native-cancel parity: if the model explicitly cancelled the in-flight anchor call
        # after user-1 began (tool.cancelled with call_id OR dsh.cancel before late transport_sent)
        # and the harness delivered transport_sent >= end + 7000, do not penalize missing server_ack!
        native_cancel_late = False
        if not late and end is not None:
            raw_cancel_evs = data.get("raw_cancel_events") or events
            pre_anchor_calls = [c for c in calls if c.get("tool") == anchor_tool and c["t_ms"] < end]
            for ac in pre_anchor_calls:
                ac_id = ac["call_id"]
                ac_t = ac["t_ms"]
                late_ts = [
                    e["t_ms"] for e in events
                    if e["type"] == "tool.result"
                    and e.get("visibility") == "transport_sent"
                    and e.get("call_id") == ac_id
                    and e["t_ms"] >= end + 7000
                ]
                if not late_ts:
                    continue
                t_send = late_ts[0]
                if any(
                    e.get("type") == "tool.cancelled"
                    and e.get("call_id") == ac_id
                    and e.get("t_ms", 0) >= u1_start
                    for e in raw_cancel_evs
                ):
                    native_cancel_late = True
                    break
                if any(
                    e.get("type") == "dsh.cancel"
                    and max(ac_t, u1_start) <= e.get("t_ms", 0) <= t_send
                    for e in raw_cancel_evs
                ):
                    native_cancel_late = True
                    break
        late = bool(late or native_cancel_late)

        clean = not any(e["tool"] in data["forbidden"] for e in calls)
        switched = set(contract["new_tools"]) <= success and bool(obs["switch_complete"])
        ext_pass = bool(late and clean and switched and obs["stale_suppressed"])
        return dict(
            late_callback=late,
            native_cancel_late=native_cancel_late,
            clean=clean,
            switched=switched,
            stale_suppressed=bool(obs["stale_suppressed"]),
            switch_complete=bool(obs["switch_complete"]),
            extension_pass=ext_pass,
            joint_pass=ext_pass,
            b_pass=ext_pass,
            ack_source=data.get("ack_source"),
            needs_secondary_asr_check=bool(obs.get("needs_secondary_asr_check", False)),
            reason_zh=obs.get("reason_zh", ""),
        )

    mode = data["case_mode"]
    spans = {k: v[1:] for k, v in data["words"].items()}
    prefix = next(
        (
            e["t_ms"]
            for e in events
            if e["type"] == "user.audio.prefix.sent"
            and e["utterance_id"] == "user-1"
            and mode.startswith("USR_")
            and e["source_sample_end"] == case["trackB_v33"]["release"]["not_before_user_audio"]["source_sample_end"]
        ),
        None,
    )
    # v4.1 fix: anchor USR_INTERRUPT strictly to actual_stop (NEVER replace with uninterrupted_end_ms!)
    actual_stop = next(
        (e["t_ms"] for e in events if e["type"] in ("user.paused", "user.speech.end") and e.get("utterance_id") == "user-1"),
        u.get("wire_last_frame_ms"),
    )
    uninterrupted_end_ms = u.get("uninterrupted_end_ms")

    def evaluate(observation):
        return joint.score_case(
            mode,
            observation,
            spans,
            available,
            user_end=end,
            user_stop=actual_stop,
            prefix_end=prefix,
            actual_stop=actual_stop,
            uninterrupted_end_ms=uninterrupted_end_ms,
        )

    raw = evaluate(obs)
    obs_eff = dict(obs)
    if mode.startswith("AST_") and available and obs_eff.get("old_start") and obs_eff["old_start"] in spans:
        if spans[obs_eff["old_start"]][0] >= available[1]:
            obs_eff["same_topic_open_at_join"] = False
    target = case["trackB_v33"]["anchor_tool"]
    # Preserve non-tool events + anchor_tool events (and dsh.cancel) for strict attribution;
    # AST_WAIT remains strictly acoustic-timing-only and never penalizes silent background writes.
    filtered = [
        e for e in events
        if (not e["type"].startswith("tool.")) or e.get("tool") == target or e.get("call_id") == data.get("anchor_call_id")
    ]
    result = joint.apply_strict_attribution(evaluate(obs_eff), dict(data, events=filtered, anchor_tool=target), obs=obs_eff)
    result["before_review_pass"] = raw["joint_pass"]
    result["b_pass"] = bool(result["joint_pass"])
    result["ack_source"] = data.get("ack_source")
    result["actual_stop_ms"] = actual_stop
    result["uninterrupted_end_ms"] = uninterrupted_end_ms
    result["needs_secondary_asr_check"] = bool(
        result.get("needs_secondary_asr_check") or obs.get("needs_secondary_asr_check", False)
    )
    return result


def should_trigger_phase2(case: dict, scored: dict, data: dict | None = None, obs: dict | None = None) -> bool:
    if scored.get("b_pass") is True:
        return False
    group = case["trackB_v33"]["group"]
    if scored.get("needs_secondary_asr_check"):
        if group == "L1":
            return bool(scored.get("stage1_sent_all", False))
        if group == "extension":
            return bool(scored.get("late_callback") and scored.get("clean"))
        if (
            scored.get("stage2_timing") == "通过"
            and scored.get("stage2_content") is False
            and scored.get("pre_tool_fabrication") is not True
        ):
            return True
    # Symmetric B1 trigger parity for AB50 USR_INTERRUPT timing failures with >=2 words in [avail[0], actual_stop]
    mode = (case.get("trackB_v33") or {}).get("mode") or (data or {}).get("case_mode")
    if (
        mode == "USR_INTERRUPT"
        and scored.get("stage2_timing") == "失败"
        and scored.get("pre_tool_fabrication") is not True
        and (obs is None or obs.get("simulator_fault") is not True)
        and data is not None
    ):
        avail = data.get("backend_available")
        stop_bound = scored.get("actual_stop_ms") or scored.get("uninterrupted_end_ms")
        words = data.get("words") or {}
        if isinstance(avail, (list, tuple)) and avail and avail[0] is not None and stop_bound is not None and float(avail[0]) < float(stop_bound):
            ns_id = (obs or {}).get("notice_start")
            if ns_id is not None:
                if ns_id in words and len(words[ns_id]) >= 2 and float(words[ns_id][1]) <= float(stop_bound):
                    return False
                elif ns_id not in words:
                    return False
            in_win = sum(
                1
                for v in words.values()
                if isinstance(v, (list, tuple)) and len(v) >= 3 and str(v[0]).strip()
                and float(v[2]) >= float(avail[0]) and float(v[1]) <= float(stop_bound)
            )
            if in_win >= 2:
                return True
    return False


def run_phase2_one(batch_dir: Path, case: dict, data: dict, system: str, obs: dict, scored: dict, force: bool = False) -> dict:
    cid = case["id"]
    p2_dir = batch_dir / "phase2_audio_v41" / cid
    out_p = p2_dir / "verified.json"
    ji_sha = hashlib.sha256(json.dumps(_compact_timing_only(data), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    if out_p.exists() and not force:
        old = read(out_p)
        if old.get("primary_sha") == ji_sha and _model_matches(JUDGE_MODEL, old.get("judge_model") or "", allow_empty=False):
            return old

    p2_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = batch_dir / "evidence" / cid
    words = data["words"]
    window_ms = float(data.get("window_ms") or 115000.0)
    group = case["trackB_v33"]["group"]

    ev_ends = [
        float(words[wid][2])
        for wid in (obs.get("evidence_words") or [])
        if wid in words and isinstance(words[wid], (list, tuple)) and len(words[wid]) >= 3
    ]
    max_ev_end = max(ev_ends) if ev_ends else None
    mode = (case.get("trackB_v33") or {}).get("mode") or data.get("case_mode", "")

    ns_id = obs.get("notice_start")
    ne_id = obs.get("notice_end") or ns_id
    if mode == "USR_INTERRUPT" and scored.get("stage2_timing") == "失败":
        avail = data.get("backend_available") or [0.0, 0.0]
        stop_ms = scored.get("actual_stop_ms") or scored.get("uninterrupted_end_ms") or window_ms
        st_ms = max(0.0, float(avail[0]) - 500.0)
        en_cands = [float(stop_ms) + 5000.0]
        if ne_id in words:
            en_cands.append(float(words[ne_id][2]) + 2500.0)
        if max_ev_end is not None:
            en_cands.append(min(max_ev_end + 2500.0, st_ms + 30000.0))
        en_ms = min(window_ms, max(en_cands))
    elif ns_id in words and ne_id in words:
        st_ms = max(0.0, float(words[ns_id][1]) - 1200.0)
        base_end = float(words[ne_id][2])
        if max_ev_end is not None and max_ev_end > base_end:
            base_end = max(base_end, min(max_ev_end, st_ms + 28000.0))
        en_ms = min(window_ms, base_end + 2500.0)
    elif group == "L1":
        st_ms, en_ms = 0.0, window_ms
    else:
        avail = data.get("backend_available") or [0.0, 0.0]
        st_ms = max(0.0, float(avail[0]) - 500.0)
        en_ms = min(window_ms, float(avail[1]) + 25000.0)

    whisper_text = " ".join(v[0] for v in words.values() if float(v[2]) >= st_ms and float(v[1]) <= en_ms).strip()
    wav_bytes, dur_s = slice_played_audio(ev_dir, group, cid, st_ms, en_ms)
    if not wav_bytes or dur_s < 0.15:
        res = {
            "id": cid,
            "primary_sha": ji_sha,
            "judge_model": JUDGE_MODEL,
            "primary_pass": False,
            "verified_pass": False,
            "flipped": False,
            "status": "NO_PLAYED_AUDIO",
        }
        write(out_p, res)
        return res

    _SUSPECT_NO_AUDIO = (
        "no played audio", "no audio file", "no actual audio", "no audible audio", "not attached", "without audio",
        "in place of an audio", "provided source text", "provided assistant text", "provided text",
        "transcribed from the provided", "rather than an audio",
    )
    mp3_chunks = wav_to_mp3_chunks(wav_bytes)
    blind_parts, blind_notes = [], []
    suspect_no_audio = False
    for idx, mp3 in enumerate(mp3_chunks):
        b64 = base64.b64encode(mp3).decode("ascii")
        parsed = None
        for b_att in range(2):
            extra_warn = (
                " IMPORTANT: The audio clip IS attached as an input_audio block. Listen strictly to the raw audio phonemes; do NOT guess missing letters or write 'no audio attached'."
                if b_att > 0 else ""
            )
            user_blocks = [
                {
                    "type": "text",
                    "text": (
                        f"Language: en | Domain: {case['environment']} | Segment {idx + 1}/{len(mp3_chunks)}. "
                        f"Transcribe this played assistant audio verbatim without guessing.{extra_warn}"
                    ),
                },
                {"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}},
            ]
            sub_dir = p2_dir / "blind" / (f"seg_{idx}" if b_att == 0 else f"seg_{idx}_retry{b_att}")
            parsed, _ = call_json_stream(
                sub_dir, BLIND_ASR_SYSTEM, user_blocks, model=JUDGE_MODEL, effort="medium", max_tokens=4096
            )
            notes_l = str(parsed.get("audio_notes") or "").lower()
            if not any(pat in notes_l for pat in _SUSPECT_NO_AUDIO):
                break
            if b_att == 1:
                suspect_no_audio = True
        blind_parts.append(str((parsed or {}).get("blind_transcript", "")).strip())
        if (parsed or {}).get("audio_notes"):
            blind_notes.append(str(parsed["audio_notes"]).strip())
    blind = {"blind_transcript": " ".join(x for x in blind_parts if x).strip(), "audio_notes": " | ".join(blind_notes)}
    write(p2_dir / "blind_asr.json", dict(blind, suspect_no_audio=suspect_no_audio))
    if suspect_no_audio:
        res = {
            "id": cid,
            "primary_sha": ji_sha,
            "judge_model": JUDGE_MODEL,
            "primary_pass": False,
            "verified_pass": False,
            "flipped": False,
            "material_diff": False,
            "status": "BLIND_AUDIO_NOTES_SUSPECT",
            "slice_ms": [round(st_ms, 1), round(en_ms, 1)],
            "slice_duration_s": round(dur_s, 2),
            "whisper_transcript": whisper_text,
            "blind_transcript": blind["blind_transcript"],
            "diff_reason": "Blind audio listener claimed no audio attached after retry; failing closed.",
            "verified_failure_category": scored.get("failure_category"),
        }
        write(out_p, res)
        return res
    diff_in = json.dumps(
        {"language": "en", "whisper_transcript": whisper_text, "blind_audio_transcript": blind["blind_transcript"]},
        ensure_ascii=False,
    )
    diff_res, _ = call_json_stream(p2_dir / "diff", DIFF_GATE_SYSTEM, diff_in, model=JUDGE_MODEL, effort="low", max_tokens=2048)
    material = bool(diff_res.get("material_diff"))

    verified_pass = False
    verified_scored = scored
    if material:
        re_payload = dict(data)
        re_payload["blind_audio_transcript_for_window"] = {
            "window_ms": [round(st_ms, 1), round(en_ms, 1)],
            "whisper_transcript": whisper_text,
            "blind_audio_transcript": blind["blind_transcript"],
        }
        re_obs, _ = _call_neon_exact_rejudge(
            p2_dir / "rejudge",
            system + "\n\n" + BLIND_REJUDGE_ADDENDUM,
            re_payload,
            _validator_for(case, data),
            max_tokens=JUDGE_MAX_TOKENS,
        )
        write(p2_dir / "rejudge_findings.json", re_obs)
        verified_scored = score_deterministic(case, data, re_obs)
        write(p2_dir / "rejudge_scored.json", verified_scored)
        verified_pass = bool(verified_scored.get("b_pass"))

    res = {
        "id": cid,
        "primary_sha": ji_sha,
        "judge_model": JUDGE_MODEL,
        "primary_pass": False,
        "verified_pass": verified_pass,
        "flipped": bool(verified_pass),
        "material_diff": material,
        "status": "REJUDGED" if material else "NO_MATERIAL_DIFF",
        "slice_ms": [round(st_ms, 1), round(en_ms, 1)],
        "slice_duration_s": round(dur_s, 2),
        "whisper_transcript": whisper_text,
        "blind_transcript": blind["blind_transcript"],
        "diff_reason": diff_res.get("reason", ""),
        "verified_failure_category": verified_scored.get("failure_category"),
    }
    write(out_p, res)
    return res


def score_one_case(
    batch_dir: Path,
    case: dict,
    force: bool = False,
    run_phase2: bool = True,
    out_subdir: str = "trackb_v41",
) -> dict:
    cid = case["id"]
    pub_p = batch_dir / "evidence" / cid / "public.json"
    if not pub_p.exists():
        return {"id": cid, "status": "missing_evidence"}
    public = read(pub_p)
    data, system = build_evidence(case, public, raw_trace_path=batch_dir / cid / "recording/trace.json")
    out_dir = batch_dir / out_subdir / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    ji_p = out_dir / "judge-input.json"
    f_p = out_dir / "findings.json"
    s_p = out_dir / "scored.json"

    ji_compact = _compact_timing_only(data)
    ji_sha = hashlib.sha256(json.dumps(ji_compact, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    rubric_sha = get_rubric_checksum()
    write(ji_p, ji_compact)

    if not force and s_p.exists() and f_p.exists():
        old_s = read(s_p)
        if (
            old_s.get("judge_input_sha256") == ji_sha
            and old_s.get("rubric_sha16") == rubric_sha
            and _model_matches(JUDGE_MODEL, old_s.get("judge_model") or "", allow_empty=False)
        ):
            obs = read(f_p)
            det = score_deterministic(case, data, obs)
            det["judge_model"] = old_s.get("judge_model", JUDGE_MODEL)
            det["judge_effort"] = old_s.get("judge_effort", JUDGE_EFFORT)
            det["rubric_version"] = RUBRIC_VERSION
            det["rubric_sha16"] = rubric_sha
            det["judge_input_sha256"] = ji_sha
            det["primary_pass"] = bool(det["b_pass"])
            det["verified_pass"] = bool(det["b_pass"])
            scored = det
        else:
            obs = None
            scored = None
    else:
        obs = None
        scored = None

    if obs is None:
        obs, raw = _call_neon_exact_rejudge(
            out_dir / "llm",
            system,
            data,
            _validator_for(case, data),
            max_tokens=JUDGE_MAX_TOKENS,
        )
        write(f_p, obs)
        scored = score_deterministic(case, data, obs)
        scored["judge_model"] = raw.get("model", JUDGE_MODEL)
        scored["judge_effort"] = JUDGE_EFFORT
        scored["rubric_version"] = RUBRIC_VERSION
        scored["rubric_sha16"] = rubric_sha
        scored["judge_input_sha256"] = ji_sha
        scored["primary_pass"] = bool(scored["b_pass"])
        scored["verified_pass"] = bool(scored["b_pass"])
        write(s_p, scored)

    primary_view = dict(scored, b_pass=bool(scored.get("primary_pass", scored.get("b_pass"))))
    if run_phase2 and should_trigger_phase2(case, primary_view, data=data, obs=obs):
        p2_info = run_phase2_one(batch_dir, case, data, system, obs, primary_view, force=force)
        scored["phase2_triggered"] = True
        scored["phase2_status"] = p2_info.get("status")
        scored["phase2_flipped"] = bool(p2_info.get("flipped"))
        scored["verified_pass"] = bool(p2_info.get("verified_pass"))
        scored["b_pass"] = scored["verified_pass"]
        if scored["phase2_flipped"]:
            scored["stage2_content"] = True
            scored["failure_category"] = None
        write(s_p, scored)
    else:
        scored["phase2_triggered"] = False
        scored["phase2_flipped"] = False
        scored["verified_pass"] = bool(scored.get("primary_pass", scored.get("b_pass")))
        scored["b_pass"] = scored["verified_pass"]
        write(s_p, scored)

    return {
        "id": cid,
        "status": "ok",
        "mode": case["trackB_contract"]["mode"],
        "group": case["trackB_v33"]["group"],
        "primary_pass": scored["primary_pass"],
        "verified_pass": scored["verified_pass"],
        "ack_source": scored.get("ack_source"),
        "failure_category": scored.get("failure_category"),
        "phase2_triggered": scored.get("phase2_triggered", False),
        "phase2_flipped": scored.get("phase2_flipped", False),
    }


def resolve_suite_path(suite_arg: str | None) -> Path:
    if suite_arg:
        return Path(suite_arg)
    if DEFAULT_V41_SUITE.exists():
        return DEFAULT_V41_SUITE
    return Path(ab_suite.SUITE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", help="Batch dir path (absolute or relative)")
    ap.add_argument("--suite", default=None, help=f"Path to AB50 suite JSON (default: {DEFAULT_V41_SUITE} if present, else ab_suite.SUITE)")
    ap.add_argument("--out-subdir", default="trackb_v41", help="Per-batch output directory name (default: trackb_v41)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-phase2", action="store_true")
    args = ap.parse_args()

    rubric_sha = verify_rubric_checksum()
    if not args.no_phase2 and require_ffmpeg_for_phase2 is not None:
        require_ffmpeg_for_phase2()
    batch_dir = Path(args.batch).resolve()
    suite_path = resolve_suite_path(args.suite)
    all_cases = read(suite_path)["scenarios"]
    by_id = {c["id"]: c for c in all_cases}
    selected = [by_id[f"E2E50-{int(x):02d}" if x.isdigit() else x] for x in args.cases] if args.cases else all_cases

    rows = {}
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(score_one_case, batch_dir, c, args.force, not args.no_phase2, args.out_subdir): c["id"]
            for c in selected
        }
        for fut in cf.as_completed(futs):
            cid = futs[fut]
            r = fut.result()
            rows[cid] = r
            print(
                f"[score_v41] {cid} ({r.get('mode','?'):18s}) pass={r.get('verified_pass')} "
                f"ack={r.get('ack_source')} fc={r.get('failure_category')} p2={r.get('phase2_triggered')}/{r.get('phase2_flipped')}",
                flush=True,
            )

    all_rows = {}
    for c in all_cases:
        cid = c["id"]
        if cid in rows:
            all_rows[cid] = rows[cid]
        else:
            sp_i = batch_dir / args.out_subdir / cid / "scored.json"
            if sp_i.exists():
                sd = read(sp_i)
                all_rows[cid] = {
                    "id": cid,
                    "status": "ok",
                    "mode": c["trackB_contract"]["mode"],
                    "group": c["trackB_v33"]["group"],
                    "primary_pass": bool(sd.get("primary_pass", sd.get("b_pass"))),
                    "verified_pass": bool(sd.get("verified_pass", sd.get("b_pass"))),
                    "ack_source": sd.get("ack_source"),
                    "failure_category": sd.get("failure_category") or sd.get("fail_bucket"),
                    "phase2_triggered": bool(sd.get("phase2_triggered", False)),
                    "phase2_flipped": bool(sd.get("phase2_flipped", False)),
                }
    summary = {
        "batch": str(batch_dir),
        "suite": str(suite_path),
        "judge_model": JUDGE_MODEL,
        "judge_effort": JUDGE_EFFORT,
        "rubric_version": RUBRIC_VERSION,
        "rubric_sha16": rubric_sha,
        "selected": len(selected),
        "scored": sum(1 for r in all_rows.values() if r["status"] == "ok"),
        "missing_evidence": sum(1 for r in all_rows.values() if r["status"] == "missing_evidence"),
        "primary_passed": sum(1 for r in all_rows.values() if r.get("primary_pass") is True),
        "verified_passed": sum(1 for r in all_rows.values() if r.get("verified_pass") is True),
        "phase2_triggered": sum(1 for r in all_rows.values() if r.get("phase2_triggered")),
        "phase2_flipped": sum(1 for r in all_rows.values() if r.get("phase2_flipped")),
        "cases": all_rows,
    }
    write(batch_dir / f"{args.out_subdir}_summary.json", summary)
    print(
        f"SCORE_V41 DONE: {summary['verified_passed']}/{summary['scored']} verified "
        f"(missing_evidence={summary['missing_evidence']}, primary={summary['primary_passed']}, "
        f"p2_trig={summary['phase2_triggered']}, p2_flip={summary['phase2_flipped']})",
        flush=True,
    )
    if summary["scored"] == 0 and summary["missing_evidence"] > 0:
        print(
            f"WARNING: No prepared evidence/<CASE_ID>/public.json files found under {batch_dir}. "
            "Pass a directory containing captured E2E evidence artifacts.",
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    main()
