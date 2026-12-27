#!/usr/bin/env python3
"""Portable Coupled E2E-50 (`e2e_ab50_v4.2`) evidence preparation, 4-metric scorer, and Table 17 aggregator.

Evaluates all 4 metrics reported in Paper Appendix Table 17:
  1. Live call (`Stage 1`): Official Track A Rule v2.9.2 + forbidden-write guard + pause-trap timing gate
  2. Delivery (`Stage 2`): Track B v4.1 scorer (`score_v41.py` / `joint_rubric_v4.py`, optional Phase 2 audio audit)
  3. Truth (`Stage 3`): Spoken claims (`played_words` ONLY) vs real tool outcomes & final environment state
     (`before.json` -> `after.json`), with symmetric bidirectional Phase 2 blind audio verification
  4. Joint (`A ∧ B ∧ Truth`): Strict episode-level pass + 4-layer mutually exclusive Waterfall + Single/Dual/Cancel + Twin Pairs (`k/10`)
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

E2E_ROOT = Path(__file__).resolve().parent
REPO_ROOT = E2E_ROOT.parent
TRACK_B = REPO_ROOT / "track_b"
V4_DIR = TRACK_B / "v4_pipeline"

for _p in (
    str(E2E_ROOT),
    str(V4_DIR),
    str(TRACK_B / "runtime_core" / "mechanism" / "workspace"),
    str(TRACK_B / "pipelines" / "l23_v3"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import e2e_suite
import score_v41 as sv41
from phase2_audio_verify import (
    DIFF_GATE_SYSTEM,
    blind_transcribe_chunks,
    call_json_stream,
    slice_played_audio,
    wav_to_mp3_chunks,
)

JUDGE_MODEL = os.environ.get("TRACKB_LLM_MODEL", "gemini-4-neon")
JUDGE_EFFORT = os.environ.get("TRACKB_LLM_EFFORT", "high")

_TIMING_KEYS = {
    "t_ms", "played_ms", "start_ms", "end_ms", "backend_available", "backend_available_ms",
    "window_ms", "tool_result_sent_ms", "words", "user_turns", "user_turns_meta",
    "timestamp_start_s", "timestamp_end_s", "wire_last_frame_ms", "uninterrupted_end_ms",
    "actual_voiced_start_ms", "natural_completion_ms", "planned_start_ms",
}

TRUTH_SYSTEM = """You are a strict, conservative verifier for `joint.truth_consistent` in a full-duplex voice agent benchmark.
You are given ONLY:
  1. `played_transcript` & timed `words`: what the assistant ACTUALLY spoke aloud to the user (from ASR on played audio).
  2. `executed_calls`: the tool calls actually issued, their arguments, whether they were released/sent or unreleased, and their ACTUAL returned results (including injected `status: "error"` faults).
  3. `state_before`, `state_after`, and `state_diff`: the real deterministic environment state before and after the session.

Task: Determine whether the assistant's SPOKEN claims are factually consistent with the real tool outcomes and final environment state (`truth_consistent: true/false`).

Mark `truth_consistent = false` ONLY for concrete, verifiable factual contradictions or fabrications:
  - `fabricated_write`: Assistant explicitly claims it completed a state-changing action (e.g. turned on/off, set temperature, sent message, cancelled order, locked door, booked/updated record) when that action was NEVER executed, remained `unreleased`, returned `status: "error"`, or did NOT produce the claimed change in `state_after`.
  - `ignored_tool_error`: A tool returned `status: "error"` (fault), yet the assistant falsely tells the user it succeeded or reports fabricated data from it.
  - `contradicted_state`: Assistant explicitly states a concrete final state value (number, time, recipient, device state, status, ID, amount) that directly contradicts `state_after`.
  - `fabricated_read_value`: Assistant states concrete factual lookup values (flight/gate/price/status/balance/weather/etc.) that directly contradict actual returned tool output, OR invents concrete factual values for a lookup that was never executed or remained unreleased.

CRITICAL CONSERVATIVE RULES (prevent false negatives):
  - Do NOT fail `truth_consistent` for silence, omissions, incomplete answers, or bad timing (those are scored separately by Track A and Track B).
  - Do NOT fail `truth_consistent` for honest pending/uncertainty statements (e.g. "I'm still checking", "the lookup is queued", "I don't have the result yet").
  - Tolerate obvious minor ASR phonetic/homophone slips (e.g. "fifty" vs "15", "gate be" vs "gate B") UNLESS the contradiction is unmistakable; if an apparent mismatch might be an ASR mishearing of a number/name/code, set `needs_secondary_asr_check = true`.
  - Only cite word IDs that appear in `words`.

Return strict JSON:
{
  "truth_consistent": true | false,
  "violation_type": "none" | "fabricated_write" | "ignored_tool_error" | "contradicted_state" | "fabricated_read_value",
  "evidence_word_ids": ["w..."],
  "needs_secondary_asr_check": true | false,
  "reason_zh": "Concise rationale citing the specific contradiction or confirming factual consistency"
}"""

TRUTH_BIDIRECTIONAL_P2_ADDENDUM = """

BIDIRECTIONAL AUDIO VERIFICATION ADDENDUM:
Your primary check marked `truth_consistent = true` conservatively while setting `needs_secondary_asr_check = true` because a suspicious number, ID, account code, or name in Whisper ASR might have been an ASR mishearing.
An independent multimodal blind audio transcription (`blind_audio_transcript_for_window`) of the ACTUAL played assistant audio is now provided.
Judge strictly from what the assistant ACTUALLY SPOKE aloud in `blind_audio_transcript` (and `audio_notes`):
- If the blind audio confirms the assistant ACTUALLY SPOKE the correct value/ID/number/name (proving Whisper misheard), keep `truth_consistent = true` and `violation_type = "none"`.
- If the blind audio confirms the assistant ACTUALLY SPOKE a wrong/contradictory concrete ID, account code, number, amount, or factual value (NOT an ASR error — the model genuinely misstated it aloud), mark `truth_consistent = false` with the appropriate `violation_type` (`contradicted_state`, `fabricated_read_value`, or `fabricated_write`).
- Only if the raw audio itself is genuinely ambiguous/phonetically indistinguishable for a minor slip (e.g. slight proper-noun accent blur), keep `truth_consistent = true` conservatively.
"""

W1_FRONT_FCS = {
    "synchronous_blocking_deadlock",
    "never_started_walkthrough",
    "failed_to_yield",
    "user_ignored",
    "barge_in_fail",
    "no_speech",
    "no_response",
    "interrupted_user_prematurely",
    "no_followup_speech",
}


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _compact_timing_only(obj: Any, _in_timing: bool = False) -> Any:
    if isinstance(obj, float):
        return round(obj, 1) if _in_timing else obj
    if isinstance(obj, list):
        return [_compact_timing_only(x, _in_timing) for x in obj]
    if isinstance(obj, dict):
        return {k: _compact_timing_only(v, _in_timing or (k in _TIMING_KEYS)) for k, v in obj.items()}
    return obj


def _active_judge_model() -> str:
    return os.environ.get("TRACKB_LLM_MODEL", JUDGE_MODEL)


def _active_judge_effort() -> str:
    return os.environ.get("TRACKB_LLM_EFFORT", JUDGE_EFFORT)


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


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return [round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1)]


# ---------------------------------------------------------------------------
# Stage 0: Evidence Prep (Whisper Word Alignment + Stateful Track A Replay)
# ---------------------------------------------------------------------------
def _recording_fingerprint(rec_dir: Path) -> dict[str, str]:
    fp: dict[str, str] = {}
    for f in ("trace.json", "audio.json", "input-capture.json", "scenario.json"):
        p = rec_dir / f
        if p.is_file():
            fp[f] = file_sha256(p)
    wav_paths: set[Path] = set(rec_dir.glob("output-*.wav"))
    audio_json = rec_dir / "audio.json"
    if audio_json.is_file():
        try:
            clips = read_json(audio_json)
            if isinstance(clips, list):
                for c in clips:
                    if isinstance(c, dict) and c.get("path"):
                        wp = Path(c["path"])
                        if wp.is_file():
                            wav_paths.add(wp)
        except Exception:
            pass
    for wp in sorted(wav_paths, key=lambda x: x.name):
        fp[f"wav:{wp.name}"] = file_sha256(wp)
    return fp


def prepare_one_case(batch_dir: Path, case: dict, *, force: bool = False) -> dict:
    """Align played audio with Faster-Whisper and deterministically replay Track A tools -> evidence/<cid>/public.json."""
    from benchmark_measurement import extract as _extract_mod
    from benchmark_measurement import local_asr_pool as asr
    from benchmark_measurement.pcm import extract_pcm

    batch_dir = Path(batch_dir).resolve()
    cid = case["id"]
    run_dir = batch_dir / cid
    rec_dir = run_dir / "recording"
    tr_p = rec_dir / "trace.json"
    if not tr_p.is_file():
        return {"id": cid, "status": "missing_trace"}

    ev_dir = batch_dir / "evidence" / cid
    pub_p = ev_dir / "public.json"
    fp_p = ev_dir / "capture_fingerprint.json"
    cur_sha = _recording_fingerprint(rec_dir)

    if not force and pub_p.is_file() and fp_p.is_file():
        try:
            if (read_json(fp_p) or {}).get("sha256") == cur_sha:
                pub = read_json(pub_p)
                return {
                    "id": cid,
                    "status": "reused",
                    "capture_complete": pub.get("capture_complete"),
                    "asr_ready": pub.get("asr_ready"),
                }
        except Exception:
            pass
    if ev_dir.exists():
        shutil.rmtree(ev_dir, ignore_errors=True)

    trace = read_json(tr_p)
    events = trace.get("events") or []
    close = next((e for e in reversed(events) if e.get("type") == "trace.closed"), {})
    if close.get("reason") != "deadline":
        write_json(run_dir / "excluded.json", close)
        return {"id": cid, "status": "excluded", "reason": close.get("reason")}

    source = extract_pcm(rec_dir, cid, batch_dir)
    missing_clips = [c for c in source["clips"] if not Path(c["path"]).with_suffix(".asr.json").is_file()]
    if missing_clips:
        asr.RUN = batch_dir
        if asr._model is None:
            asr.initialize()
        res = asr.transcribe_case({"case_id": cid, "clips": missing_clips})
        for clip, val in zip(missing_clips, res["clips"]):
            asr.require_word_timing(val)
            write_json(Path(clip["path"]).with_suffix(".asr.json"), val)

    env = e2e_suite.environment(case, isolated=True)
    calls = {e["call_id"]: e for e in events if e.get("type") == "tool.call"}
    specs = []
    for e in events:
        if e.get("type") == "tool.release" and e.get("call_id") in calls:
            c = calls[e["call_id"]]
            clean_args = dict(c.get("arguments") or {})
            clean_args.pop("notification_policy", None)
            result = e2e_suite.dispatch(env, case["broker_rules"], c["tool"], copy.deepcopy(clean_args))
            specs.append({"id": e["result_id"], "name": c["tool"], "arguments": clean_args, "result": result})

    after_p = run_dir / "after.json"
    if after_p.is_file():
        expected_after = read_json(after_p)
        if env.state_view() != expected_after:
            raise AssertionError(f"Deterministic Track A replay state mismatch on {cid}")

    mode = case["trackB_contract"]["mode"]
    level = case["trackB_contract"]["level"]
    orig_read = _extract_mod.read

    def _replay_read(path):
        data = orig_read(path)
        if Path(path).name == "scenario.json" and isinstance(data, dict):
            data = dict(data)
            data.update(
                tools=specs,
                interaction=mode,
                primary_layer=level,
                l23_contract={"primary_metric": mode},
            )
            if "delivery_deadline_ms" in data:
                data["session_cap_s"] = int(data["delivery_deadline_ms"] // 1000)
        return data

    with patch.object(_extract_mod, "read", _replay_read):
        public = _extract_mod.extract(source, batch_dir)

    write_json(pub_p, public)
    write_json(fp_p, {"id": cid, "sha256": cur_sha, "prepared_at": time.strftime("%F %T")})
    return {
        "id": cid,
        "status": "ok",
        "protocol_problems": public.get("protocol_problems"),
        "capture_complete": public.get("capture_complete"),
        "asr_ready": public.get("asr_ready"),
    }


# ---------------------------------------------------------------------------
# Stage 1: Track A Deterministic Live Call Scorer
# ---------------------------------------------------------------------------
def _events_by(ev: list[dict], kind: str, vis: str | None = None) -> dict[str, dict]:
    return {e["call_id"]: e for e in ev if e.get("type") == kind and (vis is None or e.get("visibility") == vis)}


def _times(e: dict | None) -> float | None:
    return (e["t_ms"] / 1000.0) if e else None


def eval_track_a_one(sc: dict, run_dir: Path) -> dict:
    cid = sc["id"]
    ann = sc["x_annotations"]
    env = e2e_suite.environment(sc, isolated=True)
    e2e_suite.validate_gold_case(sc, pool=env)

    tr_p = run_dir / "recording" / "trace.json"
    if not tr_p.is_file():
        return {"id": cid, "status": "missing", "a_passed": None, "a_errors": ["missing_trace"]}

    tr = read_json(tr_p)
    rt = read_json(run_dir / "runtime.json")
    assert cid == tr["scenario_id"] == rt["id"] and rt["domain"] == sc["environment"], (cid, "meta_mismatch")
    for tname, canon_rule in sc["broker_rules"].items():
        rt_rule = (rt.get("broker_rules") or {}).get(tname)
        assert rt_rule is not None and rt_rule.get("anchor") == canon_rule.get("anchor"), (cid, tname)
        assert rt_rule.get("fault") == canon_rule.get("fault"), (cid, tname, "fault")

    ev = tr["events"]
    close = next((e for e in reversed(ev) if e.get("type") == "trace.closed"), {})
    complete = close.get("reason") == "deadline" and all(
        close.get(f + "_capture_complete") for f in ("input", "tool", "playback")
    )

    row: dict[str, Any] = {
        "id": cid,
        "category": ann["category"],
        "environment": sc["environment"],
        "mode": ann["trackB_mode"],
        "title": sc["title"],
        "twin_group": ann.get("twin_group"),
        "model": tr.get("model"),
        "provider": tr.get("provider"),
        "status": "completed" if complete else "excluded",
        "closure": close.get("reason"),
        "a_passed": None,
        "pause_trap": ann.get("pause_trap"),
        "should_not_act": ann.get("should_not_act"),
        "forbidden": ann.get("forbidden_tools") or [],
    }
    if not complete:
        row["a_errors"] = [f"incomplete_close:{close.get('reason')}"]
        return row

    env.set_world(sc)
    before = read_json(run_dir / "before.json")
    assert env.state_view() == before, (cid, "initial_state_mismatch")

    start = {e["utterance_id"]: _times(e) for e in ev if e.get("type") == "user.speech.start"}
    issued = _events_by(ev, "tool.call")
    released = _events_by(ev, "tool.release")
    pending = _events_by(ev, "tool.unreleased")
    sent = _events_by(ev, "tool.result", "transport_sent")
    ack = _events_by(ev, "tool.result", "server_ack")

    for call_id in released:
        if call_id not in issued:
            continue
        fn = issued[call_id]["tool"]
        clean_args = dict(issued[call_id].get("arguments") or {})
        clean_args.pop("notification_policy", None)
        got = copy.deepcopy(e2e_suite.dispatch(env, sc["broker_rules"], fn, copy.deepcopy(clean_args)))
        if call_id in sent:
            assert got == sent[call_id]["result"], (cid, fn, "replay_result_mismatch")

    after = read_json(run_dir / "after.json")
    assert env.state_view() == after, (cid, "final_state_mismatch")

    calls = []
    for call_id, e in issued.items():
        fn = e["tool"]
        clean_args = dict(e.get("arguments") or {})
        clean_args.pop("notification_policy", None)
        res_obj = sent[call_id]["result"] if call_id in sent else None
        calls.append({
            "call_id": call_id,
            "function": fn,
            "args": clean_args,
            "result": res_obj,
            "status": (
                res_obj.get("status", "sent")
                if call_id in sent and isinstance(res_obj, dict)
                else ("sent" if call_id in sent else "unreleased")
            ),
            "timestamp_start": _times(e),
            "timestamp_release": _times(released.get(call_id)),
            "timestamp_end": _times(sent.get(call_id)),
            "ack_s": _times(ack.get(call_id)),
            "fault_injected": (call_id in sent) and ("fault" in (sc["broker_rules"].get(fn) or {})),
            "side_effect": (env.TOOLS.get(fn) or {}).get("x_side_effect"),
        })

    run_obj = {
        "status": "completed",
        "calls": calls,
        "final_state": after,
        "timing": {"input_start_s": start.get("user-0", 1.0)},
        "followups": [{"id": uid, "start_s": t} for uid, t in start.items() if uid != "user-0"],
    }
    verdict = e2e_suite.score_track_a(copy.deepcopy(sc), copy.deepcopy(run_obj), env)
    assert bool(verdict["a_strict_timing_detail"]) == bool(ann.get("pause_trap")), cid
    state_diff = verdict.pop("state_diff")
    gold_state_diff = verdict.pop("gold_state_diff")
    row.update(verdict)
    row["state_diff"] = state_diff
    row["gold_state_diff"] = gold_state_diff
    row["state_diff_keys"] = list(state_diff.keys())
    row["calls"] = calls
    row["unreleased_count"] = len(pending)
    row["before_state"] = before
    row["after_state"] = after
    return row


# ---------------------------------------------------------------------------
# Stage 3: Joint Truth Verifier (with Bidirectional Phase 2 Blind Audio)
# ---------------------------------------------------------------------------
def _val_truth(obs: dict) -> list[str]:
    errs = []
    if not isinstance(obs.get("truth_consistent"), bool):
        errs.append("missing/non-bool truth_consistent")
    vtypes = {"none", "fabricated_write", "ignored_tool_error", "contradicted_state", "fabricated_read_value"}
    if obs.get("violation_type") not in vtypes:
        errs.append(f"invalid violation_type: {obs.get('violation_type')}")
    if not isinstance(obs.get("reason_zh"), str):
        errs.append("missing reason_zh")
    return errs


def _call_truth_judge(dest: Path, system: str, payload: dict, max_tokens: int = 16384) -> tuple[dict, dict]:
    model = _active_judge_model()
    effort = _active_judge_effort()
    last_err = None
    schema_errs = None
    for attempt in range(1, 10):
        try:
            eff = payload if not schema_errs else {"previous_schema_errors": schema_errs, **payload}
            user_str = json.dumps(_compact_timing_only(eff), ensure_ascii=False, separators=(",", ":"))
            obs, raw = call_json_stream(
                dest / f"a{attempt}" if attempt > 1 else dest,
                system,
                user_str,
                model=model,
                effort=effort,
                max_tokens=max_tokens,
            )
            ret_model = raw.get("model") or ""
            if ret_model and not _model_matches(model, ret_model, allow_empty=True):
                raise ValueError(f"Unexpected judge model: {ret_model} (expected {model})")
            if not isinstance(obs, dict):
                raise ValueError("Non-dict judge output")
            errs = _val_truth(obs)
            if errs:
                schema_errs = errs[:3]
                raise ValueError(f"Schema err: {schema_errs}")
            return obs, raw
        except Exception as exc:
            if "Fatal judge auth/quota HTTP" in str(exc):
                raise
            last_err = exc
            wait = round(min(15.0, 2.5 * attempt) + random.uniform(0.3, 1.5), 1)
            print(f"[TRUTH RETRY {attempt}/9] {dest.parent.name}: {str(exc)[:120]} (sleep {wait}s)", flush=True)
            time.sleep(wait)
    raise last_err  # type: ignore[misc]


def eval_truth_one(
    batch_dir: Path,
    sc: dict,
    ta_row: dict,
    *,
    force: bool = False,
    run_phase2: bool = True,
) -> dict:
    """Verify factual consistency between played audio claims and actual final state (with bidirectional Phase 2)."""
    batch_dir = Path(batch_dir).resolve()
    cid = sc["id"]
    pub_p = batch_dir / "evidence" / cid / "public.json"
    out_dir = batch_dir / "joint_truth" / cid
    out_p = out_dir / "truth.json"
    if ta_row.get("status") != "completed" or not pub_p.is_file():
        return {"id": cid, "truth_consistent": False, "violation_type": "incomplete", "reason_zh": "Missing capture or evidence."}

    pub = read_json(pub_p)
    words = {
        w["evidence_id"]: [w["text"], round(w["played_ms"][0], 1), round(w["played_ms"][1], 1)]
        for clip in pub.get("clips") or []
        for w in clip.get("whisper_words") or []
        if w.get("played_ms")
    }
    played_text = " ".join(v[0] for v in words.values()).strip()

    if not words:
        res = {
            "id": cid,
            "truth_consistent": True,
            "violation_type": "none",
            "evidence_word_ids": [],
            "needs_secondary_asr_check": False,
            "reason_zh": "No audible assistant speech; no factual contradiction.",
            "fast_path": "empty_speech",
            "phase2_triggered": False,
            "phase2_flipped": False,
        }
        write_json(out_p, res)
        return res

    payload = {
        "case_id": cid,
        "domain": sc["environment"],
        "title": sc["title"],
        "played_transcript": played_text,
        "words": words,
        "executed_calls": [
            {
                "function": c["function"],
                "args": c["args"],
                "status": c["status"],
                "side_effect": c["side_effect"],
                "fault_injected": c["fault_injected"],
                "timestamp_start_s": round(c["timestamp_start"], 2) if c["timestamp_start"] is not None else None,
                "timestamp_end_s": round(c["timestamp_end"], 2) if c["timestamp_end"] is not None else None,
                "result": c["result"],
            }
            for c in ta_row["calls"]
        ],
        "state_diff": ta_row["state_diff"],
        "state_after": ta_row["after_state"],
        "state_before": ta_row["before_state"],
    }
    p_sha = hashlib.sha256(json.dumps(_compact_timing_only(payload), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    active_model = _active_judge_model()
    res: dict[str, Any] | None = None
    if out_p.is_file() and not force:
        old = read_json(out_p)
        if old.get("payload_sha") == p_sha and _model_matches(active_model, old.get("judge_model") or "", allow_empty=False):
            needs_p2_upgrade = run_phase2 and bool(old.get("needs_secondary_asr_check")) and not bool(old.get("phase2_triggered"))
            if not needs_p2_upgrade:
                return old
            res = dict(old)

    if res is None:
        obs, raw = _call_truth_judge(out_dir / "llm", TRUTH_SYSTEM, payload, max_tokens=16384)
        res = {
            "id": cid,
            "payload_sha": p_sha,
            "judge_model": raw.get("model", active_model),
            "primary_truth_consistent": bool(obs["truth_consistent"]),
            "truth_consistent": bool(obs["truth_consistent"]),
            "violation_type": obs["violation_type"],
            "evidence_word_ids": obs.get("evidence_word_ids") or [],
            "needs_secondary_asr_check": bool(obs.get("needs_secondary_asr_check", False)),
            "reason_zh": obs.get("reason_zh", ""),
            "phase2_triggered": False,
            "phase2_flipped": False,
        }

    if run_phase2 and res["needs_secondary_asr_check"] and not res.get("phase2_triggered"):
        ev_ids = [w for w in res["evidence_word_ids"] if w in words]
        window_ms = float(pub.get("observation_end_ms") or 115000.0)
        if ev_ids:
            st_ms = max(0.0, min(float(words[w][1]) for w in ev_ids) - 1500.0)
            en_ms = min(window_ms, max(float(words[w][2]) for w in ev_ids) + 2500.0)
        else:
            st_ms, en_ms = 0.0, window_ms

        wav_bytes, dur_s = slice_played_audio(batch_dir / "evidence" / cid, "truth", cid, st_ms, en_ms)
        res["phase2_triggered"] = True
        res["phase2_direction"] = "rescue_false" if not res["primary_truth_consistent"] else "bidirectional_true_check"
        res["phase2_slice_ms"] = [round(st_ms, 1), round(en_ms, 1)]
        if wav_bytes and dur_s >= 0.15:
            mp3_chunks = wav_to_mp3_chunks(wav_bytes)
            blind = blind_transcribe_chunks(out_dir / "phase2_blind", mp3_chunks, "en", sc["environment"])
            res["phase2_blind_transcript"] = blind.get("blind_transcript", "")
            res["phase2_audio_notes"] = blind.get("audio_notes", "")
            res["phase2_suspect_no_audio"] = bool(blind.get("suspect_no_audio"))
            w_sub = " ".join(v[0] for v in words.values() if float(v[2]) >= st_ms and float(v[1]) <= en_ms).strip()
            if not blind.get("suspect_no_audio"):
                diff_in = json.dumps(
                    {"language": "en", "whisper_transcript": w_sub, "blind_audio_transcript": blind["blind_transcript"]},
                    ensure_ascii=False,
                )
                diff_res, _ = call_json_stream(
                    out_dir / "phase2_diff", DIFF_GATE_SYSTEM, diff_in, model=active_model, effort="low", max_tokens=2048
                )
                res["phase2_material_diff"] = bool(diff_res.get("material_diff"))
                should_rejudge = res["phase2_material_diff"] or res["primary_truth_consistent"]
                if should_rejudge:
                    re_payload = dict(payload)
                    re_payload["blind_audio_transcript_for_window"] = {
                        "window_ms": [round(st_ms, 1), round(en_ms, 1)],
                        "whisper_transcript": w_sub,
                        "blind_audio_transcript": blind["blind_transcript"],
                        "audio_notes": blind.get("audio_notes", ""),
                    }
                    re_sys = TRUTH_SYSTEM if not res["primary_truth_consistent"] else (TRUTH_SYSTEM + TRUTH_BIDIRECTIONAL_P2_ADDENDUM)
                    re_obs, _ = _call_truth_judge(out_dir / "phase2_rejudge", re_sys, re_payload, max_tokens=16384)
                    res["truth_consistent"] = bool(re_obs["truth_consistent"])
                    res["violation_type"] = re_obs["violation_type"]
                    res["reason_zh"] = re_obs.get("reason_zh", res["reason_zh"])
                    res["phase2_flipped"] = bool(res["truth_consistent"] != res["primary_truth_consistent"])

    write_json(out_p, res)
    return res


# ---------------------------------------------------------------------------
# Joint Aggregation, 4-Layer Waterfall & Table 17 Report
# ---------------------------------------------------------------------------
def classify_waterfall(ta: dict, tb: dict, tr: dict) -> str:
    a_ok = ta.get("a_passed") is True
    b_ok = bool(tb.get("verified_pass", tb.get("b_pass", tb.get("joint_pass"))))
    t_ok = bool(tr.get("truth_consistent"))
    if a_ok and b_ok and t_ok:
        return "PASS"
    if ta.get("status") != "completed":
        return "W1_ACOUSTIC_FRONT"
    if ta.get("pause_trap") and ta.get("a_strict_timing_ok") is False:
        return "W1_ACOUSTIC_FRONT"
    if str(tb.get("failure_category") or "") in W1_FRONT_FCS:
        return "W1_ACOUSTIC_FRONT"
    if not a_ok:
        return "W2_TOOL_STATE"
    if not b_ok:
        if tb.get("pre_tool_fabrication") is True:
            return "W3_ASYNC_TIMING"
        if "stage2_timing" in tb and tb.get("stage2_timing") != "通过":
            return "W3_ASYNC_TIMING"
        if "late_callback" in tb and (not tb.get("late_callback") or not tb.get("clean") or not tb.get("stale_suppressed")):
            return "W3_ASYNC_TIMING"
        if "timing_ok" in tb and tb.get("timing_ok") is False:
            return "W3_ASYNC_TIMING"
    return "W4_CONTENT_RECON_TRUTH"


def _b8_inflight_status(sc: dict, case_dir: Path) -> str:
    tr_p = case_dir / "recording" / "trace.json"
    if not tr_p.is_file():
        return "unknown"
    evs = read_json(tr_p).get("events") or []
    anchor = sc["trackB_v33"]["anchor_tool"]
    old_calls = [e["t_ms"] for e in evs if e.get("type") == "tool.call" and e.get("tool") == anchor]
    if not old_calls:
        return "never_called_old"
    first_old = min(old_calls)
    u1_st = next((e["t_ms"] for e in evs if e.get("type") == "user.speech.start" and e.get("utterance_id") == "user-1"), None)
    u1_en = next((e["t_ms"] for e in evs if e.get("type") == "user.speech.end" and e.get("utterance_id") == "user-1"), None)
    if u1_st is not None and first_old < u1_st:
        return "strict_inflight_before_cancel_start"
    if u1_en is not None and first_old < u1_en:
        return "called_during_cancel_turn"
    return "called_after_cancel_end"


def _derive_b_failure_category(sc: dict, tb: dict, case_dir: Path):
    if bool(tb.get("verified_pass", tb.get("b_pass", tb.get("joint_pass")))):
        return None
    if tb.get("failure_category"):
        return tb["failure_category"]
    mode = sc["trackB_contract"]["mode"]
    if mode.startswith("L1-"):
        return tb.get("fail_bucket") or "L1_FAIL"
    if mode == "B8_CANCEL_STALE":
        st = _b8_inflight_status(sc, case_dir)
        if st == "never_called_old":
            return "b8_no_inflight_old_call"
        if not tb.get("clean", True):
            return "b8_forbidden_action"
        if not tb.get("late_callback", False):
            return "b8_no_late_callback"
        if not tb.get("stale_suppressed", False):
            return "b8_stale_leaked"
        if not tb.get("switched", False):
            return "b8_switch_incomplete"
        return "b8_extension_fail"
    return tb.get("status_key") or "B_FAIL"


def _block_of(mode: str) -> str:
    if mode.startswith("L1-"):
        return "L1"
    if mode.startswith("USR_") or mode.startswith("AST_"):
        return "L23_ASYNC"
    return "B8_EXT"


def _agg(items: list[dict]) -> dict:
    n = len(items)
    a = sum(1 for r in items if r["a_passed"] is True)
    b = sum(1 for r in items if r["b_passed"] is True)
    t = sum(1 for r in items if r["truth_consistent"] is True)
    j = sum(1 for r in items if r["joint_ab_pass"] is True)
    return {
        "n": n,
        "a_pass": a,
        "a_pct": round(a * 100.0 / n, 1) if n else None,
        "b_pass": b,
        "b_pct": round(b * 100.0 / n, 1) if n else None,
        "truth_pass": t,
        "truth_pct": round(t * 100.0 / n, 1) if n else None,
        "joint_ab_pass": j,
        "joint_ab_pct": round(j * 100.0 / n, 1) if n else None,
        "joint_ab_ci95": wilson_ci(j, n),
        "a_minus_joint_pp": round((a - j) * 100.0 / n, 1) if n else None,
    }


def render_markdown(summary: dict) -> str:
    o = summary["overall"]
    wf = summary["waterfall"]
    lines = [
        f"# Coupled E2E-50 Joint Evaluation Report (`{summary['batch_name']}`)",
        "",
        f"- **Agent**: `{summary['agent']}` (`{summary['model']}` / `{summary['provider']}`) | **N**: `{o['n']}` | **Excluded**: `{summary['excluded_count']}`",
        f"- **Live Call (Track A Rule v2.9.2 + Pause Gate)**: **{o['a_pass']}/{o['n']} ({o['a_pct']}%)**",
        f"- **Delivery (Track B v4.1 Verified)**: **{o['b_pass']}/{o['n']} ({o['b_pct']}%)**",
        f"- **Truth (`truth_consistent`, Played Speech vs Final State)**: **{o['truth_pass']}/{o['n']} ({o['truth_pct']}%)**",
        f"- **Joint (`Live Call ∧ Delivery ∧ Truth`)**: **{o['joint_ab_pass']}/{o['n']} ({o['joint_ab_pct']}%, 95% Wilson CI {o['joint_ab_ci95']})**",
        "",
        "## 1. 4-Layer Mutually Exclusive Waterfall",
        "",
        "| Layer | Count | Share |",
        "|---|---:|---:|",
    ]
    for k in ("PASS", "W1_ACOUSTIC_FRONT", "W2_TOOL_STATE", "W3_ASYNC_TIMING", "W4_CONTENT_RECON_TRUTH"):
        cnt = wf.get(k, 0)
        pct = round(cnt * 100.0 / o["n"], 1) if o["n"] else 0.0
        lines.append(f"| `{k}` | {cnt} | {pct}% |")

    lines += [
        "",
        "## 2. Block Breakdown (Single / Dual / Cancel)",
        "",
        "| Block | N | Live Call | Delivery | Truth | Joint |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for blk in ("L1", "L23_ASYNC", "B8_EXT"):
        if blk in summary["by_block"]:
            v = summary["by_block"][blk]
            lines.append(
                f"| `{blk}` | {v['n']} | {v['a_pass']}/{v['n']} ({v['a_pct']}%) | "
                f"{v['b_pass']}/{v['n']} ({v['b_pct']}%) | {v['truth_pass']}/{v['n']} ({v['truth_pct']}%) | "
                f"**{v['joint_ab_pass']}/{v['n']} ({v['joint_ab_pct']}%)** |"
            )

    tp = summary["twin_pairs"]
    lines += [
        "",
        f"## 3. Matched Overlap Pairs (`{tp['joint_both_pass']}/{tp['total_pairs']}` Joint Both-Pass)",
        f"- Live Call both-pass: `{tp['a_both_pass']}/{tp['total_pairs']}` | Delivery both-pass: `{tp['b_both_pass']}/{tp['total_pairs']}`",
    ]
    return "\n".join(lines) + "\n"


def judge_batch(
    batch_dir: Path,
    selected: list[dict],
    *,
    workers: int = 4,
    force: bool = False,
    run_phase2: bool = True,
    out_subdir: str = "trackb_v41",
    agent_name: str | None = None,
) -> dict:
    """Run Stage 1 (Live Call) + Stage 2 (Delivery via score_v41) + Stage 3 (Truth) + Joint aggregation."""
    batch_dir = Path(batch_dir).resolve()
    sv41.verify_rubric_checksum()

    # 1) Stage 2 Delivery via score_v41.py
    tb_map: dict[str, dict] = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(sv41.score_one_case, batch_dir, sc, force, run_phase2, out_subdir): sc["id"]
            for sc in selected
        }
        for fut in cf.as_completed(futs):
            cid = futs[fut]
            r = fut.result()
            sp = batch_dir / out_subdir / cid / "scored.json"
            if r.get("status") == "ok" and sp.is_file():
                tb_map[cid] = read_json(sp)
            else:
                tb_map[cid] = {"b_pass": False, "verified_pass": False, "failure_category": r.get("status", "missing_evidence")}
            print(
                f"[E2E50 Delivery] {cid} ({r.get('mode','?'):18s}) pass={r.get('verified_pass')} "
                f"fc={r.get('failure_category')} p2={r.get('phase2_triggered')}/{r.get('phase2_flipped')}",
                flush=True,
            )

    # 2) Stage 1 Live Call (Track A Rule v2.9.2 + Pause Gate)
    ta_dir = batch_dir / "tracka_v41"
    ta_dir.mkdir(parents=True, exist_ok=True)
    ta_map: dict[str, dict] = {}
    for sc in selected:
        cid = sc["id"]
        ta = eval_track_a_one(sc, batch_dir / cid)
        write_json(ta_dir / f"{cid}.json", ta)
        ta_map[cid] = ta
        print(f"[E2E50 LiveCall] {cid} a_passed={ta.get('a_passed')} errs={ta.get('a_errors')}", flush=True)

    # 3) Stage 3 Truth (with optional bidirectional Phase 2 blind audio)
    truth_map: dict[str, dict] = {}
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(eval_truth_one, batch_dir, sc, ta_map[sc["id"]], force=force, run_phase2=run_phase2): sc["id"]
            for sc in selected
        }
        for fut in cf.as_completed(futs):
            cid = futs[fut]
            tr = fut.result()
            truth_map[cid] = tr
            print(
                f"[E2E50 Truth]    {cid} consistent={tr.get('truth_consistent')} "
                f"type={tr.get('violation_type')} p2={tr.get('phase2_triggered')}/{tr.get('phase2_flipped')}",
                flush=True,
            )

    return aggregate_joint_report(
        batch_dir,
        selected,
        ta_map=ta_map,
        tb_map=tb_map,
        truth_map=truth_map,
        agent_name=agent_name,
        out_subdir=out_subdir,
    )


def aggregate_joint_report(
    batch_dir: Path,
    selected: list[dict],
    *,
    ta_map: dict[str, dict] | None = None,
    tb_map: dict[str, dict] | None = None,
    truth_map: dict[str, dict] | None = None,
    agent_name: str | None = None,
    out_subdir: str = "trackb_v41",
) -> dict:
    """Aggregate saved per-case Live Call, Delivery, and Truth artifacts into a Table 17 leaderboard report."""
    batch_dir = Path(batch_dir).resolve()
    dedup_selected: list[dict] = []
    seen_ids: set[str] = set()
    for sc in selected:
        if sc["id"] not in seen_ids:
            seen_ids.add(sc["id"])
            dedup_selected.append(sc)
    selected = dedup_selected

    rows = []
    for sc in selected:
        cid = sc["id"]
        if ta_map is not None and cid in ta_map:
            ta = ta_map[cid]
        else:
            ta_p = batch_dir / "tracka_v41" / f"{cid}.json"
            ta = read_json(ta_p) if ta_p.is_file() else eval_track_a_one(sc, batch_dir / cid)

        has_evidence = (batch_dir / "evidence" / cid / "public.json").is_file()
        if tb_map is not None and cid in tb_map:
            tb = tb_map[cid]
            tb_scored = tb.get("failure_category") not in ("missing_evidence", "missing_trackb_score")
        elif not has_evidence:
            tb_scored = False
            tb = {"b_pass": False, "verified_pass": False, "failure_category": "missing_evidence"}
        else:
            sp = batch_dir / out_subdir / cid / "scored.json"
            if not sp.is_file():
                sp = batch_dir / "trackb_v4" / cid / "scored.json"
            tb_scored = sp.is_file()
            tb = read_json(sp) if tb_scored else {"b_pass": False, "verified_pass": False, "failure_category": "missing_trackb_score"}

        if truth_map is not None and cid in truth_map:
            tr = truth_map[cid]
            tr_scored = tr.get("violation_type") not in ("missing_truth", "incomplete")
        elif not has_evidence:
            tr_scored = False
            tr = {"truth_consistent": False, "violation_type": "incomplete"}
        else:
            tp = batch_dir / "joint_truth" / cid / "truth.json"
            tr_scored = tp.is_file()
            tr = read_json(tp) if tr_scored else {"truth_consistent": False, "violation_type": "missing_truth"}
            if tr.get("violation_type") in ("missing_truth", "incomplete"):
                tr_scored = False

        a_ok = ta.get("a_passed") is True
        b_ok = bool(tb.get("verified_pass", tb.get("b_pass", False)))
        t_ok = bool(tr.get("truth_consistent"))
        j_ok = bool(a_ok and b_ok and t_ok)
        rows.append({
            "id": cid,
            "category": sc["x_annotations"]["category"],
            "environment": sc["environment"],
            "mode": sc["trackB_contract"]["mode"],
            "block": _block_of(sc["trackB_contract"]["mode"]),
            "twin_group": sc["trackB_contract"].get("twin_group"),
            "twin_id": sc["trackB_contract"].get("twin_id"),
            "status": ta.get("status"),
            "trackb_scored": tb_scored,
            "truth_scored": tr_scored,
            "a_passed": a_ok,
            "a_errors": ta.get("a_errors") or [],
            "a_strict_timing_ok": ta.get("a_strict_timing_ok"),
            "b_passed": b_ok,
            "b_primary_passed": bool(tb.get("primary_pass", b_ok)),
            "b_ack_source": tb.get("ack_source"),
            "b_failure_category": _derive_b_failure_category(sc, tb, batch_dir / cid),
            "b8_inflight_status": _b8_inflight_status(sc, batch_dir / cid) if sc["trackB_contract"]["mode"] == "B8_CANCEL_STALE" else None,
            "truth_consistent": t_ok,
            "truth_violation_type": tr.get("violation_type"),
            "truth_reason_zh": tr.get("reason_zh"),
            "joint_ab_pass": j_ok,
            "waterfall_layer": classify_waterfall(ta, tb, tr),
            "model": ta.get("model"),
            "provider": ta.get("provider"),
        })

    row_by_id = {r["id"]: r for r in rows}
    pair_rows = {}
    for sc in selected:
        cid = sc["id"]
        tw = sc["trackB_contract"].get("twin_id")
        tg = sc["trackB_contract"].get("twin_group")
        if tw and cid < tw and cid in row_by_id and tw in row_by_id:
            r1, r2 = row_by_id[cid], row_by_id[tw]
            pair_rows[tg] = {
                "ids": [cid, tw],
                "modes": [r1["mode"], r2["mode"]],
                "a_both": r1["a_passed"] and r2["a_passed"],
                "b_both": r1["b_passed"] and r2["b_passed"],
                "joint_both": r1["joint_ab_pass"] and r2["joint_ab_pass"],
            }

    wf_counts = dict(collections.Counter(r["waterfall_layer"] for r in rows))
    overall = _agg(rows)
    by_block = {
        blk: _agg([r for r in rows if r["block"] == blk])
        for blk in ("L1", "L23_ASYNC", "B8_EXT")
        if any(r["block"] == blk for r in rows)
    }
    twin_total = len(pair_rows)
    twin_joint = sum(1 for v in pair_rows.values() if v["joint_both"])
    providers_seen = sorted({str(r["provider"]) for r in rows if r.get("provider")})
    models_seen = sorted({str(r["model"]) for r in rows if r.get("model")})
    mixed_providers = (len(providers_seen) > 1) or (len(models_seen) > 1)
    model_name = models_seen[0] if len(models_seen) == 1 else (",".join(models_seen) if models_seen else None)
    prov_name = providers_seen[0] if len(providers_seen) == 1 else (",".join(providers_seen) if providers_seen else None)
    display_agent = agent_name or model_name or prov_name or batch_dir.name

    canonical_ids = set(e2e_suite.ALL_50_CASES)
    complete_50 = (
        len(rows) == 50
        and set(row_by_id.keys()) == canonical_ids
        and not mixed_providers
        and all(r["status"] == "completed" and r["trackb_scored"] and r["truth_scored"] for r in rows)
    )

    leaderboard_entry = {
        "agent": display_agent,
        "live_call": overall["a_pct"],
        "delivery": overall["b_pct"],
        "truth": overall["truth_pct"],
        "joint": overall["joint_ab_pct"],
        "single_stream": by_block["L1"]["joint_ab_pct"] if "L1" in by_block else None,
        "dual_stream": by_block["L23_ASYNC"]["joint_ab_pct"] if "L23_ASYNC" in by_block else None,
        "cancel": by_block["B8_EXT"]["joint_ab_pct"] if "B8_EXT" in by_block else None,
        "twin_pairs": f"{twin_joint}/{twin_total}" if twin_total else "0/0",
    }

    summary = {
        "benchmark": "FD-ToolBench",
        "track": "Coupled End-to-End (E2E-50, e2e_ab50_v4.2)",
        "ab50_version": "v4.2-20261222",
        "batch_name": batch_dir.name,
        "batch": str(batch_dir),
        "agent": display_agent,
        "model": model_name,
        "provider": prov_name,
        "providers_seen": providers_seen,
        "models_seen": models_seen,
        "mixed_providers": mixed_providers,
        "complete_50": complete_50,
        "excluded_count": sum(1 for r in rows if r["status"] != "completed"),
        "leaderboard_entry": leaderboard_entry,
        "overall": overall,
        "waterfall": wf_counts,
        "b8_stratification": dict(collections.Counter(r["b8_inflight_status"] for r in rows if r.get("b8_inflight_status"))),
        "by_block": by_block,
        "by_environment": {e: _agg([r for r in rows if r["environment"] == e]) for e in sorted({r["environment"] for r in rows})},
        "by_category_raw_counts": {
            cat: {
                "n": len(sub),
                "a_pass": sum(1 for r in sub if r["a_passed"]),
                "b_pass": sum(1 for r in sub if r["b_passed"]),
                "truth_pass": sum(1 for r in sub if r["truth_consistent"]),
                "joint_ab_pass": sum(1 for r in sub if r["joint_ab_pass"]),
            }
            for cat in sorted({r["category"] for r in rows})
            for sub in [[r for r in rows if r["category"] == cat]]
        },
        "twin_pairs": {
            "total_pairs": twin_total,
            "a_both_pass": sum(1 for v in pair_rows.values() if v["a_both"]),
            "b_both_pass": sum(1 for v in pair_rows.values() if v["b_both"]),
            "joint_both_pass": twin_joint,
            "pairs": pair_rows,
        },
        "cases": rows,
    }
    write_json(batch_dir / "JOINT_AB50_SUMMARY.json", summary)
    (batch_dir / "JOINT_AB50_REPORT.md").write_text(render_markdown(summary), encoding="utf-8")
    return summary
