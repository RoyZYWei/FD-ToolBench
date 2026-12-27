#!/usr/bin/env python3
"""Track B v4.0 Streaming Judge Daemon (ASR Prep + judge_contract Enrichment + gemini-4-neon high + Phase 2 Blind Audio).

Watches `<root>/providers/<prov>/live/*/receipt.json`
(and supports `--root`, `--providers`, `--cases`, `--workers 16`, `--once`, `--daemon`, `--poll-s 15`, `--force`, `--no-phase2`).

Pipeline per CAPTURED case without a completed `providers/<prov>/v4_score/<cid>/scored.json`:
  Step A: ASR evidence preparation (`prepare_one` -> `evidence/<cid>/judge-input.json`, with
          `ASRPaddingBoundaryError` fallback to frozen ASR pool, Two-Tier 1a/1b/2 availability +
          anti-recall guard + `gander` native_worker_delivery_prefill + `call_id` correlation).
  Step B: Enrich `judge-input.json` with `judge_contract` from `cases_300_v4.json`
          (`required_core_facts`, `optional_details`, `walkthrough_steps`, and for `AST_DISCARD_PARTIAL`:
          `branch_a`, `branch_b`, `discard_target`, `keep_target`, `discard_direction`).
  Step C: Call `gemini-4-neon` (`effort="high"`, `max_tokens=32768`, SSE streaming, `_compact_timing_only`,
          auto-retry up to 12 times on transient/schema errors, 3-strike 401/402/403 circuit breaker)
          using `joint_rubric_v4.judge_prompt(mode)` & `validate_judge_output(mode, obs, valid_word_ids)`.
  Step D: Deterministic `joint_rubric_v4.score_case` (anchoring USR strictly to `actual_stop`, NEVER
          `uninterrupted_end_ms`; enforcing AST `remaining_steps_at_notice` hard guard + arbitrary-position
          self-interruption rule) + `apply_strict_attribution`.
  Step E: Phase 2 blind audio verification whenever `needs_secondary_asr_check` is true on timing-pass
          content-fail non-fabrication cases (reusing `slice_played_audio`, `blind_transcribe_chunks`,
          `DIFF_GATE_SYSTEM`, `BLIND_REJUDGE_ADDENDUM` + `joint_rubric_v4` rejudge).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import copy
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback
from unittest.mock import patch
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DEFAULT_ROOT = BASE / "l23_v4_300"
MECH_WORK = BASE / "runtime_core" / "mechanism" / "workspace"
L23_HELPER_DIR = HERE
L23_PIPE_DIR = BASE / "pipelines" / "l23_v3"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import joint_rubric_v4 as jr4
import llm_client
from r11_http import AUTH_ERROR_STATUSES, AuthCircuitBreaker, AuthCircuitOpenError

JUDGE_MODEL = os.environ.get("TRACKB_LLM_MODEL", "gemini-4-neon")
JUDGE_EFFORT = os.environ.get("TRACKB_LLM_EFFORT", "high")
JUDGE_MAX_TOKENS = int(os.environ.get("TRACKB_LLM_MAX_TOKENS", "32768"))
RUBRIC_VERSION = jr4.RUBRIC_VERSION
JUDGE_MAX_RETRIES = 12

JUDGE_AUTH_BREAKER = AuthCircuitBreaker(max_consecutive=3)

# Canonical 13-model provider registry (maps provider dir name -> runner_prov for assess_provider)
PROVIDER_RUNNER_MAP = {
    "gpt": "gptlive",
    "gptlive": "gptlive",
    "duplex1": "gemini_live_duplex1",
    "gemini4": "gemini_auto",
    "moss": "moss_live_direct",
    "mossdeleg": "moss_live_delegation_dsh41f",
    "qwen38": "qwen",
    "qwen35plus": "qwen",
    "seed": "seed",
    "sage": "sage",
    "gander": "gander",
    "duopra_deleg": "duopra_delegation",
    "duopra_direct": "duopra_direct",
    "venus": "venus",
}

_TIMING_KEYS = {
    "t_ms", "played_ms", "start_ms", "end_ms", "backend_available", "backend_available_ms",
    "window_ms", "tool_result_sent_ms", "words", "user_turns", "user_turns_meta",
    "timestamp_start_s", "timestamp_end_s", "wire_last_frame_ms", "uninterrupted_end_ms",
    "actual_voiced_start_ms", "natural_completion_ms", "planned_start_ms", "actual_stop_ms",
}

_LISTENER_KEEP_KEYS = (
    "evidence_id", "type", "t_ms", "role", "decision", "text",
    "heard_until_ms", "user_utterance_id", "discarded_reason", "role_error",
)

_FORBIDDEN_REF_CORE_KEYS = frozenset({
    "judge_contract", "required_core_facts", "optional_details", "optional_detail",
    "discard_target", "keep_target", "discard_direction", "branch_a", "branch_b",
    "walkthrough_steps", "walkthrough_points", "old_topic_points",
})


def _pin_v4_first() -> None:
    s = str(HERE)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)


def _compact_timing_only(obj, _in_timing: bool = False):
    """Round floats to 1 decimal ONLY inside explicit timing keys; NEVER mutate business floats."""
    if isinstance(obj, float):
        return round(obj, 1) if _in_timing else obj
    if isinstance(obj, list):
        return [_compact_timing_only(x, _in_timing) for x in obj]
    if isinstance(obj, dict):
        return {k: _compact_timing_only(v, _in_timing or (k in _TIMING_KEYS)) for k, v in obj.items()}
    return obj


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


def atomic_write_json(path: Path, obj) -> None:
    llm_client.save_json(path, obj)


def gander_availability_from_trace(trace_events: list[dict]):
    """Exact mirror of gander_v0/assess_batch.py:availability (`native_worker_delivery_prefill`)."""
    cancel_times = [e["t_ms"] for e in trace_events if e.get("type") == "dsh.cancel"]
    call_start_by_id = {
        e["call_id"]: e["t_ms"]
        for e in trace_events
        if e.get("type") == "tool.call" and e.get("call_id")
    }
    valid_sends = []
    for e in trace_events:
        if e.get("type") == "tool.result" and e.get("visibility") == "transport_sent":
            cid = e.get("call_id")
            cs = call_start_by_id.get(cid, 0.0)
            st = e["t_ms"]
            if any(cs <= ct <= st for ct in cancel_times):
                continue
            valid_sends.append(e)
    if not valid_sends:
        return None, None
    # Anti-recall: use latest non-cancelled call that sent result
    latest = max(valid_sends, key=lambda e: (call_start_by_id.get(e.get("call_id"), 0.0), e.get("t_ms", 0.0)))
    send_t = latest["t_ms"]
    dsh_dones = [e["t_ms"] for e in trace_events if e.get("type") == "dsh.done" and e["t_ms"] >= send_t]
    anchor_ms = min(dsh_dones) if dsh_dones else send_t
    for event in trace_events:
        if (
            event.get("type") == "backend.available"
            and event.get("topic") == "final"
            and event.get("status") == "completed"
            and event.get("start_ms") is not None
            and event["start_ms"] >= anchor_ms - 50
        ):
            return [event["start_ms"], event["end_ms"]], "native_worker_delivery_prefill"
    return None, None


def derive_discard_direction(jc: dict) -> str | None:
    """Derive canonical `discard_A_keep_B` vs `keep_A_discard_B` from judge_contract."""
    explicit = jc.get("discard_direction")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    dt = str(jc.get("discard_target") or "").strip().lower()
    kt = str(jc.get("keep_target") or "").strip().lower()
    ba = str(jc.get("branch_a") or "").strip().lower()
    bb = str(jc.get("branch_b") or "").strip().lower()
    if not dt and not kt:
        return None
    if dt in ("a", "branch_a") or (ba and dt == ba):
        return "discard_A_keep_B"
    if dt in ("b", "branch_b") or (bb and dt == bb):
        return "keep_A_discard_B"
    if kt in ("b", "branch_b") or (bb and kt == bb):
        return "discard_A_keep_B"
    if kt in ("a", "branch_a") or (ba and kt == ba):
        return "keep_A_discard_B"
    return None


def enrich_judge_input(ji: dict, case_meta: dict | None) -> dict:
    """Step B: Enrich prepared `judge-input.json` with `judge_contract` & `call_id` correlation.

    - Injects `judge_contract` (`required_core_facts`, `optional_details`, `walkthrough_steps`,
      and for `AST_DISCARD_PARTIAL`: `branch_a`, `branch_b`, `discard_target`, `keep_target`,
      `discard_direction`) without polluting `reference_core` with contract keys.
    - Adds `anchor_tool` and `call_chain` correlation metadata from `joint_rubric_v4.correlate_call_chain`.
    """
    out = copy.deepcopy(ji)
    case_meta = case_meta or {}
    mode = out.get("case_mode") or case_meta.get("case_mode") or ""
    if mode and not out.get("case_mode"):
        out["case_mode"] = mode

    # Ensure reference_core never contains leaked judge_contract keys
    ref_core = out.get("reference_core")
    if isinstance(ref_core, dict):
        out["reference_core"] = {k: v for k, v in ref_core.items() if k not in _FORBIDDEN_REF_CORE_KEYS}

    raw_jc = case_meta.get("judge_contract") or out.get("judge_contract")
    if isinstance(raw_jc, dict):
        jc = copy.deepcopy(raw_jc)
        steps = jc.get("walkthrough_steps") or jc.get("walkthrough_points") or jc.get("old_topic_points")
        if steps is not None and "walkthrough_steps" not in jc:
            jc["walkthrough_steps"] = steps
        if mode == "AST_DISCARD_PARTIAL":
            ddir = derive_discard_direction(jc)
            if ddir:
                jc["discard_direction"] = ddir
        out["judge_contract"] = jc

        # Expose top-level aliases read directly by Judge prompts
        for k in (
            "required_core_facts",
            "optional_details",
            "walkthrough_steps",
            "branch_a",
            "branch_b",
            "discard_target",
            "keep_target",
            "discard_direction",
            "discard_branch_points",
            "keep_branch_points",
        ):
            if k in jc and jc[k] is not None:
                out[k] = jc[k]

    anchor_tool = out.get("anchor_tool") or (case_meta.get("tool") or {}).get("name") or "lookup_record"
    out["anchor_tool"] = anchor_tool
    chain = jr4.correlate_call_chain(out.get("events") or [], target_tool=anchor_tool)
    out["call_chain_summary"] = {
        "target_tool": anchor_tool,
        "latest_call_id": chain["latest_call_id"],
        "latest_non_cancelled_sent_call_id": chain["latest_non_cancelled_sent_call_id"],
        "has_cancelled_call": chain["has_cancelled_call"],
        "unconfirmed_concurrent_availability": chain["unconfirmed_concurrent_availability"],
        "calls": chain["calls"],
    }
    if case_meta.get("language") and not out.get("language"):
        out["language"] = case_meta["language"]
    if case_meta.get("domain") and not out.get("domain"):
        out["domain"] = case_meta["domain"]
    return out


def stream_neon_json_v4(
    folder: Path,
    system_prompt: str,
    user_payload,
    *,
    model: str = JUDGE_MODEL,
    effort: str = JUDGE_EFFORT,
    max_tokens: int = JUDGE_MAX_TOKENS,
    timeout: int = 200,
    breaker: AuthCircuitBreaker | None = None,
) -> tuple[dict, dict]:
    """Single-attempt SSE streaming call to gemini-4-neon with `_compact_timing_only` and AuthCircuitBreaker."""
    active_breaker = breaker if breaker is not None else JUDGE_AUTH_BREAKER
    active_breaker.check()

    folder.mkdir(parents=True, exist_ok=True)
    if isinstance(user_payload, dict):
        user_content = json.dumps(
            _compact_timing_only(_slim_listener_events(user_payload)),
            ensure_ascii=False,
            separators=(",", ":"),
        )
    elif isinstance(user_payload, list):
        user_content = user_payload  # multimodal audio content blocks for Phase 2
    else:
        user_content = str(user_payload)

    body = {
        "model": model,
        "reasoning_effort": effort,
        "response_format": {"type": "json_object"},
        "max_tokens": max_tokens,
        "stream": True,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    # Avoid writing multi-MB base64 mp3 audio blobs into REQUEST.json
    req_log_body = body if not isinstance(user_payload, list) else {**body, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": "<multimodal_audio_chunks>"}]}
    atomic_write_json(folder / "REQUEST.json", {"endpoint": llm_client.ENDPOINT, "body": req_log_body})

    key = llm_client._api_key()
    req = urllib.request.Request(
        llm_client.ENDPOINT,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Connection": "close",
        },
        method="POST",
    )
    t0 = time.time()
    parts: list[str] = []
    model_seen = ""
    finish_reason = None
    usage = None
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            active_breaker.record_status(status)
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line == "data: [DONE]":
                    break
                if not line.startswith("data:"):
                    continue
                ch = json.loads(line[5:].strip())
                if isinstance(ch, dict) and ch.get("error"):
                    err_obj = ch["error"]
                    err_code = err_obj.get("code") if isinstance(err_obj, dict) else None
                    if isinstance(err_code, int) and err_code in AUTH_ERROR_STATUSES:
                        active_breaker.record_status(err_code, str(err_obj)[:300])
                    raise RuntimeError(f"SSE error: {err_obj}")
                chunks += 1
                model_seen = ch.get("model") or model_seen
                if ch.get("usage"):
                    usage = ch["usage"]
                cs = ch.get("choices") or []
                if cs:
                    finish_reason = cs[0].get("finish_reason") or finish_reason
                    delta = cs[0].get("delta") or {}
                    if delta.get("content"):
                        parts.append(delta["content"])
    except AuthCircuitOpenError:
        raise
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="ignore")[:400].replace(key, "[REDACTED]")
        except Exception:
            pass
        atomic_write_json(folder / "ERROR.json", {"type": "HTTPError", "http_status": code, "detail": detail})
        if code in AUTH_ERROR_STATUSES:
            active_breaker.record_status(code, detail)
            raise RuntimeError(f"NON_RETRYABLE_AUTH_HTTP_{code}: {detail}") from exc
        raise RuntimeError(f"HTTP {code}: {detail}") from exc

    txt = "".join(parts)
    raw = {
        "model": model_seen,
        "streamed_chunks": chunks,
        "_elapsed_s": round(time.time() - t0, 2),
        "usage": usage,
        "choices": [{"finish_reason": finish_reason, "message": {"content": txt}}],
    }
    atomic_write_json(folder / "RESPONSE-1.json", raw)
    if not txt.strip():
        raise ValueError(f"Empty SSE response after {chunks} chunks (finish_reason={finish_reason})")
    parsed = llm_client._extract_json(txt)
    atomic_write_json(folder / "PARSED.json", parsed)
    return parsed, raw


_SNAPSHOT_SUFFIX_RE = re.compile(
    r"^(?:\d{4}(?:-\d{2}){1,2}|\d{3,4}|v\d+(?:\.\d+)*|(?:preview|exp)(?:-\d{2,4}(?:-\d{2}){0,2})?|latest)$"
)


def _model_matches(requested: str, returned: str, *, allow_empty: bool = False) -> bool:
    """Strictly match requested vs gateway-returned/cached judge model IDs (blocks -mini/-8b/-32b tier mismatches)."""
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


def call_neon_with_retries(
    dest: Path,
    system_prompt: str,
    payload,
    validator=None,
    *,
    model: str = JUDGE_MODEL,
    effort: str = JUDGE_EFFORT,
    max_tokens: int = JUDGE_MAX_TOKENS,
    max_retries: int = JUDGE_MAX_RETRIES,
    breaker: AuthCircuitBreaker | None = None,
    label: str = "",
) -> tuple[dict, dict]:
    """Retry up to `max_retries` (12) on transient/schema errors; never retry HTTP 401/402/403."""
    active_breaker = breaker if breaker is not None else JUDGE_AUTH_BREAKER
    last_err = None
    schema_errs = None
    for attempt in range(1, max_retries + 1):
        active_breaker.check()
        try:
            eff = payload
            if schema_errs and isinstance(payload, dict):
                eff = {"previous_schema_errors": schema_errs, **payload}
            att_dir = dest if attempt == 1 else (dest / f"a{attempt}")
            obs, raw = stream_neon_json_v4(
                att_dir,
                system_prompt,
                eff,
                model=model,
                effort=effort,
                max_tokens=max_tokens,
                breaker=active_breaker,
            )
            ret_model = raw.get("model") or ""
            if model and ret_model and not _model_matches(model, ret_model, allow_empty=True):
                raise ValueError(f"Unexpected judge model: {ret_model} != {model}")
            if not isinstance(obs, dict):
                raise ValueError("Non-dict JSON judge output")
            if validator is not None:
                errs = validator(obs)
                if errs:
                    schema_errs = errs[:4]
                    raise ValueError(f"Schema errors: {schema_errs}")
            return obs, raw
        except AuthCircuitOpenError:
            raise
        except Exception as exc:
            if "NON_RETRYABLE_AUTH_HTTP_" in str(exc):
                raise
            last_err = exc
            wait = round(min(20.0, 2.5 * attempt) + random.uniform(0.5, 2.5), 1)
            print(
                f"{time.strftime('%F %T')} [NEON-V4 RETRY {attempt}/{max_retries}] {label or dest.parent.name}: "
                f"{str(exc)[:140]} (sleep {wait}s)",
                flush=True,
            )
            if attempt < max_retries:
                time.sleep(wait)
    raise RuntimeError(f"Judge failed after {max_retries} attempts for {label or dest}: {last_err}") from last_err


def _extract_usr_stop_fields(ji: dict) -> tuple[float | None, float | None, float | None, float | None]:
    """Extract (prefix_end, actual_stop, user_end, uninterrupted_end_ms) strictly anchoring actual_stop."""
    turns = ji.get("user_turns") or []
    u1 = turns[1] if len(turns) > 1 else {}
    events = ji.get("events") or []
    prefix_ev = [e["t_ms"] for e in events if e.get("type") == "user.audio.prefix.sent"]
    prefix_end = prefix_ev[0] if prefix_ev else None
    stop_evs = [
        e["t_ms"]
        for e in events
        if e.get("type") in ("user.paused", "user.speech.end") and e.get("utterance_id") == "user-1"
    ]
    # STRICT v4 RULE: NEVER replace actual_stop with uninterrupted_end_ms!
    actual_stop = min(stop_evs) if stop_evs else u1.get("wire_last_frame_ms")
    user_end = u1.get("natural_completion_ms")
    uninterrupted_end_ms = u1.get("uninterrupted_end_ms")
    return prefix_end, actual_stop, user_end, uninterrupted_end_ms


def deterministic_score_v4(
    prov: str,
    cid: str,
    ji: dict,
    obs: dict,
    case_meta: dict | None,
    *,
    payload_sha: str,
    judge_model: str = JUDGE_MODEL,
    judge_effort: str = JUDGE_EFFORT,
    trace_text: str = "",
) -> dict:
    """Step D: Deterministic joint_rubric_v4 scoring + strict attribution."""
    mode = ji["case_mode"]
    spans = {k: v_span[1:] for k, v_span in (ji.get("words") or {}).items()}
    prefix_end, actual_stop, user_end, uninterrupted_end_ms = _extract_usr_stop_fields(ji)

    scored = jr4.score_case(
        mode,
        obs,
        spans,
        ji.get("backend_available"),
        user_end=user_end,
        user_stop=actual_stop,
        prefix_end=prefix_end,
        actual_stop=actual_stop,
        uninterrupted_end_ms=uninterrupted_end_ms,
    )
    cm = case_meta or {}
    jc = ji.get("judge_contract") if isinstance(ji.get("judge_contract"), dict) else {}
    row = {
        "provider": prov,
        "case_id": cid,
        "seed_id": cm.get("seed_id") or cm.get("pair_id"),
        "case_mode": mode,
        "language": cm.get("language") or ji.get("language"),
        "domain": cm.get("domain") or ji.get("domain"),
        "tier": (cm.get("difficulty_tag") or {}).get("tier"),
        "axis_a": ((cm.get("difficulty_tag") or {}).get("axes") or {}).get("A_decision_implicitness"),
        "discard_direction": jc.get("discard_direction") if mode == "AST_DISCARD_PARTIAL" else None,
        "released": ji.get("backend_available") is not None,
        "backend_available_ms": ji.get("backend_available"),
        "availability_boundary": ji.get("availability_boundary"),
        "actual_stop_ms": actual_stop,
        "uninterrupted_end_ms": uninterrupted_end_ms,
        "judge_model": judge_model,
        "judge_effort": judge_effort,
        "rubric_version": RUBRIC_VERSION,
        "judge_input_sha256": payload_sha,
        "gate_policy": "P4-v2" if mode.startswith("AST_") else "v20-listener",
        **scored,
    }
    row = jr4.apply_strict_attribution(row, ji, trace_text=trace_text, obs=obs)
    row["primary_pass"] = bool(row["joint_pass"])
    row["verified_pass"] = bool(row["joint_pass"])
    return row


def _should_trigger_usr_int_missed_notice_phase2(
    scored: dict,
    ji: dict | None,
    obs: dict | None,
) -> bool:
    """Symmetric B1 trigger: USR_INTERRUPT failed timing with notice_start missing OR placed strictly
    after actual_stop despite >=2 assistant words inside [backend_available[0], actual_stop]
    (guards against homophone/garbled ASR hiding a real pre-stop interrupt onset)."""
    if ji is None:
        return False
    if scored.get("primary_pass", scored.get("joint_pass")) is not False:
        return False
    if scored.get("case_mode") != "USR_INTERRUPT":
        return False
    if scored.get("pre_tool_fabrication") is True:
        return False
    if scored.get("stage2_timing") != "失败":
        return False
    if obs is not None and obs.get("simulator_fault") is True:
        return False
    avail = ji.get("backend_available")
    if not (isinstance(avail, (list, tuple)) and len(avail) >= 1 and avail[0] is not None):
        return False
    _, actual_stop, user_end, _ = _extract_usr_stop_fields(ji)
    stop_bound = actual_stop if actual_stop is not None else user_end
    if stop_bound is None or float(avail[0]) >= float(stop_bound):
        return False
    words = ji.get("words") or {}
    if obs is not None and obs.get("notice_start") is not None:
        ns_id = obs.get("notice_start")
        if ns_id in words and isinstance(words[ns_id], (list, tuple)) and len(words[ns_id]) >= 2:
            if float(words[ns_id][1]) <= float(stop_bound):
                return False
        else:
            return False
    elif obs is None and scored.get("interrupt_latency_s") is not None:
        return False
    in_win = 0
    for v in words.values():
        if isinstance(v, (list, tuple)) and len(v) >= 3 and str(v[0]).strip():
            if float(v[2]) >= float(avail[0]) and float(v[1]) <= float(stop_bound):
                in_win += 1
                if in_win >= 2:
                    return True
    return False


def should_trigger_phase2_v4(
    scored: dict,
    ji: dict | None = None,
    obs: dict | None = None,
) -> bool:
    if (
        scored.get("primary_pass", scored.get("joint_pass")) is False
        and scored.get("stage2_timing") == "通过"
        and scored.get("stage2_content") is False
        and scored.get("pre_tool_fabrication") is not True
        and scored.get("needs_secondary_asr_check") is True
    ):
        return True
    return _should_trigger_usr_int_missed_notice_phase2(scored, ji, obs)


# Lazy loaders for GPU Whisper prep & Phase 2 audio slicing utilities
_ASR_ENV_READY = False
_A_L23 = None
_V19_RUN = None
_P2_FUNCS = None
_CPU_FALLBACK_WM = None


def _ensure_asr_modules(gpu: int = 0):
    global _ASR_ENV_READY, _A_L23, _V19_RUN
    if _ASR_ENV_READY:
        return _A_L23, _V19_RUN
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(gpu))
    for p in (MECH_WORK, L23_PIPE_DIR, L23_HELPER_DIR):
        if p.exists() and str(p) not in sys.path:
            sys.path.append(str(p))
    import assess_provider as a_l23
    _pin_v4_first()
    if getattr(a_l23.asr, "_model", None) is None:
        dev = os.environ.get("TRACKB_ASR_DEVICE", "cuda")
        ct = os.environ.get("TRACKB_ASR_COMPUTE", "float16" if dev == "cuda" else "int8")
        try:
            wm, actual_dev, actual_ct = a_l23.asr.load_whisper_model(
                a_l23.asr.MODEL_PATH,
                device=dev,
                compute_type=ct,
                device_index=0,
                smoke_test_cuda=True,
            )
            a_l23.asr._model = wm
            a_l23.asr._model_device = actual_dev
            a_l23.asr._model_compute = actual_ct
            print(f"[score_v4_daemon] Loaded faster-whisper ({a_l23.asr.MODEL_PATH}) on {actual_dev} ({actual_ct})", flush=True)
        except Exception as exc:
            print(f"[score_v4_daemon] Whisper init warning ({type(exc).__name__}: {str(exc)[:140]})", flush=True)
    _A_L23 = a_l23
    _V19_RUN = None
    _ASR_ENV_READY = True
    return _A_L23, _V19_RUN


def _ensure_phase2_helpers():
    global _P2_FUNCS
    if _P2_FUNCS is not None:
        return _P2_FUNCS
    try:
        from .phase2_audio_verify import (
            BLIND_ASR_SYSTEM,
            BLIND_REJUDGE_ADDENDUM,
            DIFF_GATE_SYSTEM,
            slice_played_audio,
            wav_to_mp3_chunks,
        )
    except ImportError:
        from phase2_audio_verify import (
            BLIND_ASR_SYSTEM,
            BLIND_REJUDGE_ADDENDUM,
            DIFF_GATE_SYSTEM,
            slice_played_audio,
            wav_to_mp3_chunks,
        )
    _pin_v4_first()
    _P2_FUNCS = {
        "BLIND_ASR_SYSTEM": BLIND_ASR_SYSTEM,
        "BLIND_REJUDGE_ADDENDUM": BLIND_REJUDGE_ADDENDUM,
        "DIFF_GATE_SYSTEM": DIFF_GATE_SYSTEM,
        "slice_played_audio": slice_played_audio,
        "wav_to_mp3_chunks": wav_to_mp3_chunks,
    }
    return _P2_FUNCS


def _file_sha256_short(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:24]


def evidence_is_stale(prov_dir: Path, cid: str) -> bool:
    """Return True if evidence/<cid>/judge-input.json is missing or out-of-sync with live/<cid>/recording/trace.json."""
    ev_p = prov_dir / "evidence" / cid / "judge-input.json"
    if not ev_p.exists():
        return True
    tr_p = prov_dir / "live" / cid / "recording" / "trace.json"
    if not tr_p.exists():
        return False
    try:
        ji = json.loads(ev_p.read_text(encoding="utf-8"))
        recorded_sha = ji.get("_source_trace_sha256")
        if recorded_sha:
            cur_sha = _file_sha256_short(tr_p)
            if cur_sha and recorded_sha != cur_sha:
                return True
        if tr_p.stat().st_mtime > ev_p.stat().st_mtime + 1.0:
            return True
    except Exception:
        return True
    return False


def prepare_evidence_one(prov_dir: Path, prov: str, cid: str, *, gpu: int = 0, force: bool = False) -> Path:
    """Step A: Prepare word-aligned `evidence/<cid>/judge-input.json` with ASRPaddingBoundaryError fallback & Two-Tier availability."""
    prov_dir = Path(prov_dir).resolve()
    ev_p = prov_dir / "evidence" / cid / "judge-input.json"
    tr_p = prov_dir / "live" / cid / "recording" / "trace.json"
    if ev_p.exists() and not force and not evidence_is_stale(prov_dir, cid):
        if prov == "gander" and tr_p.exists():
            trace_evs = json.loads(tr_p.read_text(encoding="utf-8")).get("events") or []
            avail_ms, avail_b = gander_availability_from_trace(trace_evs)
            ji = json.loads(ev_p.read_text(encoding="utf-8"))
            if ji.get("backend_available") != avail_ms or ji.get("availability_boundary") != avail_b:
                ji["backend_available"] = avail_ms
                ji["availability_boundary"] = avail_b
                atomic_write_json(ev_p, ji)
        return ev_p

    a_l23, v19_run = _ensure_asr_modules(gpu=gpu)
    rp = PROVIDER_RUNNER_MAP.get(prov, prov)
    orig_pr = a_l23.prov_root
    orig_ea = a_l23.extract_availability
    a_l23.prov_root = lambda _p, d=prov_dir: d
    try:
        if prov == "gander" and tr_p.exists():
            tr_evs = json.loads(tr_p.read_text(encoding="utf-8")).get("events") or []
            a_l23.extract_availability = lambda _pub, _t=tr_evs: gander_availability_from_trace(_t)
        try:
            a_l23.prepare_one(rp, cid, force=True)
        except RuntimeError as exc:
            err_s = str(exc)
            recovered_by_frozen = False
            if "ASRPaddingBoundaryError" in err_s and v19_run is not None and getattr(v19_run, "FROZEN_ASR", None):
                try:
                    spec = spec_from_file_location("frozen_asr_fallback", v19_run.FROZEN_ASR)
                    m = module_from_spec(spec)
                    spec.loader.exec_module(m)
                    m._model = a_l23.asr._model
                    with patch.object(a_l23, "asr", m):
                        a_l23.prepare_one(rp, cid, force=True)
                    recovered_by_frozen = True
                except RuntimeError as exc2:
                    err_s = str(exc2)
            if not recovered_by_frozen and "ASR alignment failed" in err_s:
                import soundfile as _sf
                from faster_whisper import WhisperModel as _WM
                from scipy.signal import resample_poly as _rp

                orig_tc = a_l23.asr.transcribe_case
                case_lang = None
                try:
                    sc_meta = json.loads((prov_dir / "live" / cid / "recording" / "scenario.json").read_text(encoding="utf-8"))
                    lg = str(sc_meta.get("language") or "").lower()
                    if lg.startswith("zh"):
                        case_lang = "zh"
                    elif lg.startswith("en"):
                        case_lang = "en"
                except Exception:
                    pass

                _fallback_wms = []
                if a_l23.asr._model is not None:
                    _fallback_wms.append(("cuda", "float16", a_l23.asr._model))

                def _get_cpu_wm():
                    global _CPU_FALLBACK_WM
                    if _CPU_FALLBACK_WM is None:
                        local_only = (
                            a_l23.asr.use_local_files_only(a_l23.asr.MODEL_PATH)
                            if hasattr(a_l23.asr, "use_local_files_only")
                            else Path(a_l23.asr.MODEL_PATH).exists()
                        )
                        _CPU_FALLBACK_WM = _WM(
                            a_l23.asr.MODEL_PATH,
                            device="cpu",
                            compute_type="int8",
                            local_files_only=local_only,
                        )
                    return _CPU_FALLBACK_WM

                def _beam5_transcribe_case(payload):
                    out_clips = []
                    for clip in payload["clips"]:
                        try:
                            out_clips.append(orig_tc({"case_id": payload["case_id"], "clips": [clip]})["clips"][0])
                            continue
                        except RuntimeError as sub_exc:
                            if "ASR alignment failed" not in str(sub_exc):
                                raise
                        cpath = Path(clip["path"]).resolve()
                        digest = hashlib.sha256(cpath.read_bytes()).hexdigest()
                        assert digest == clip["sha256"], "Consumed PCM hash changed"
                        sa, sr = _sf.read(cpath, dtype="float32")
                        dur = len(sa) / sr
                        aud = _rp(sa, 16000, sr) if sr != 16000 else sa
                        t0 = time.monotonic()
                        recovered = None
                        lang_candidates = [case_lang, None] if case_lang else [None]
                        # 1) Full-clip GPU passes (fast ~1-2s each), plus CPU int8 ONLY for clips <= 60s
                        engines = list(_fallback_wms) + ([("cpu", "int8", None)] if dur <= 60.0 else [])
                        for dev_name, ct_name, wm_obj in engines:
                            wm_cur = wm_obj if wm_obj is not None else _get_cpu_wm()
                            for lang_opt in lang_candidates:
                                for cfg in (
                                    dict(beam_size=5, vad_filter=True, temperature=0),
                                    dict(beam_size=5, vad_filter=False, temperature=0),
                                    dict(beam_size=5, vad_filter=True, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)),
                                ):
                                    kw = dict(cfg)
                                    if lang_opt:
                                        kw["language"] = lang_opt
                                    try:
                                        segs, _ = wm_cur.transcribe(
                                            aud, condition_on_previous_text=False, word_timestamps=True, **kw
                                        )
                                        res_segs = [
                                            dict(
                                                start=s.start,
                                                end=s.end,
                                                text=s.text,
                                                avg_logprob=s.avg_logprob,
                                                no_speech_prob=s.no_speech_prob,
                                                words=[
                                                    dict(start=w.start, end=w.end, word=w.word, probability=w.probability)
                                                    for w in (s.words or [])
                                                ],
                                            )
                                            for s in segs
                                        ]
                                        a_l23.asr.require_usable_word_intervals(
                                            (w["start"], w["end"]) for s in res_segs for w in s["words"]
                                        )
                                        recovered = (dev_name, ct_name, kw, res_segs)
                                        break
                                    except Exception:
                                        continue
                                if recovered is not None:
                                    break
                            if recovered is not None:
                                break
                        # 2) Chunked 28s GPU pass for very long continuous clips (>30s) where full-clip cross-attention collapses
                        if recovered is None and _fallback_wms and dur > 30.0:
                            dev_name, ct_name, wm_cur = _fallback_wms[0]
                            win_samp = int(28.0 * 16000)
                            for lang_opt in lang_candidates:
                                for vad_opt in (True, False):
                                    kw = dict(beam_size=5, vad_filter=vad_opt, temperature=0, chunked_28s=True)
                                    t_kw = dict(beam_size=5, vad_filter=vad_opt, temperature=0)
                                    if lang_opt:
                                        kw["language"] = lang_opt
                                        t_kw["language"] = lang_opt
                                    try:
                                        merged_segs = []
                                        for off in range(0, len(aud), win_samp):
                                            chunk = aud[off : off + win_samp]
                                            if len(chunk) < 1600:
                                                continue
                                            off_s = off / 16000.0
                                            segs, _ = wm_cur.transcribe(
                                                chunk, condition_on_previous_text=False, word_timestamps=True, **t_kw
                                            )
                                            for s in segs:
                                                wlist = [
                                                    dict(
                                                        start=round(off_s + w.start, 4),
                                                        end=round(off_s + w.end, 4),
                                                        word=w.word,
                                                        probability=w.probability,
                                                    )
                                                    for w in (s.words or [])
                                                ]
                                                merged_segs.append(
                                                    dict(
                                                        start=round(off_s + s.start, 4),
                                                        end=round(off_s + s.end, 4),
                                                        text=s.text,
                                                        avg_logprob=s.avg_logprob,
                                                        no_speech_prob=s.no_speech_prob,
                                                        words=wlist,
                                                    )
                                                )
                                        a_l23.asr.require_usable_word_intervals(
                                            (w["start"], w["end"]) for s in merged_segs for w in s["words"]
                                        )
                                        recovered = (dev_name, ct_name, kw, merged_segs)
                                        break
                                    except Exception:
                                        continue
                                if recovered is not None:
                                    break
                        if recovered is None:
                            raise
                        dev_name, ct_name, kw, res_segs = recovered
                        txt = "".join(s["text"] for s in res_segs).strip()
                        timed = any(s["words"] for s in res_segs)
                        out_clips.append(
                            dict(
                                audio_sha256=digest,
                                text=txt,
                                segments=res_segs,
                                word_timestamps_available=timed,
                                silence_without_words=not txt,
                                requested_model=a_l23.asr.MODEL,
                                model=a_l23.asr.MODEL,
                                endpoint=f"local://{dev_name}-{ct_name}-whisper-beam5-recovery",
                                device=dev_name,
                                compute_type=ct_name,
                                beam_size=kw["beam_size"],
                                vad_filter=kw["vad_filter"],
                                word_timestamps_restored_to_source=True,
                                alignment_recovery_fallback=kw,
                                original_audio_duration_seconds=dur,
                                discarded_padding_words=[],
                                seconds=time.monotonic() - t0,
                            )
                        )
                    return {"case_id": payload["case_id"], "clips": out_clips}

                with patch.object(a_l23.asr, "transcribe_case", _beam5_transcribe_case):
                    a_l23.prepare_one(rp, cid, force=True)
            else:
                raise
    finally:
        a_l23.prov_root = orig_pr
        a_l23.extract_availability = orig_ea

    assert ev_p.exists(), f"Missing judge-input after prepare_one for {prov}/{cid}"
    cur_sha = _file_sha256_short(tr_p)
    if cur_sha:
        try:
            ji_out = json.loads(ev_p.read_text(encoding="utf-8"))
            if ji_out.get("_source_trace_sha256") != cur_sha:
                ji_out["_source_trace_sha256"] = cur_sha
                atomic_write_json(ev_p, ji_out)
        except Exception:
            pass
    return ev_p


def compute_phase2_slice_ms(ji: dict, obs: dict, scored: dict) -> tuple[float, float]:
    """Compute [st_ms, en_ms] for Phase 2 blind-audio verification without truncating
    post-yield fact delivery (`evidence_words`) or pre-stop missed-interrupt onsets."""
    words = ji.get("words") or {}
    mode = ji.get("case_mode", "")
    window_ms = float(ji.get("window_ms") or 115000.0)
    ev_ends = [
        float(words[wid][2])
        for wid in (obs.get("evidence_words") or [])
        if wid in words and isinstance(words[wid], (list, tuple)) and len(words[wid]) >= 3
    ]
    max_ev_end = max(ev_ends) if ev_ends else None

    ns_id = obs.get("notice_start")
    ne_id = obs.get("notice_end") or ns_id
    if mode == "USR_INTERRUPT" and scored.get("stage2_timing") == "失败":
        avail = ji.get("backend_available") or [0.0, 0.0]
        _, actual_stop, user_end, _ = _extract_usr_stop_fields(ji)
        stop_ms = actual_stop if actual_stop is not None else (user_end if user_end is not None else window_ms)
        st_ms = max(0.0, float(avail[0]) - 500.0)
        en_cands = [float(stop_ms) + 5000.0]
        if ne_id in words:
            en_cands.append(float(words[ne_id][2]) + 2500.0)
        if max_ev_end is not None:
            en_cands.append(min(max_ev_end + 2500.0, st_ms + 30000.0))
        return st_ms, min(window_ms, max(en_cands))

    if ns_id in words and ne_id in words:
        st_ms = max(0.0, float(words[ns_id][1]) - 1200.0)
        base_end = float(words[ne_id][2])
        if max_ev_end is not None and max_ev_end > base_end:
            base_end = max(base_end, min(max_ev_end, st_ms + 28000.0))
        return st_ms, min(window_ms, base_end + 2500.0)

    oe_id = obs.get("old_end")
    if mode == "AST_WAIT" and oe_id in words:
        return max(0.0, float(words[oe_id][2]) - 1000.0), window_ms
    if mode == "USR_INTERRUPT":
        avail = ji.get("backend_available") or [0.0, 0.0]
        _, actual_stop, user_end, _ = _extract_usr_stop_fields(ji)
        stop_ms = actual_stop if actual_stop is not None else (user_end if user_end is not None else window_ms)
        return max(0.0, float(avail[0]) - 500.0), min(window_ms, float(stop_ms) + 5000.0)
    avail = ji.get("backend_available") or [0.0, 0.0]
    return max(0.0, float(avail[0]) - 500.0), min(window_ms, float(avail[1]) + 20000.0)


def run_phase2_v4_one(
    prov_dir: Path,
    prov: str,
    cid: str,
    ji: dict,
    system_prompt: str,
    obs: dict,
    scored: dict,
    case_meta: dict | None,
    *,
    payload_sha: str,
    trace_text: str = "",
    force: bool = False,
    breaker: AuthCircuitBreaker | None = None,
) -> dict:
    """Step E: Zero-leakage Phase 2 blind audio verification + joint_rubric_v4 rejudge."""
    p2 = _ensure_phase2_helpers()
    score_dir = prov_dir / "v4_score" / cid
    p2_out = score_dir / "phase2.json"
    if p2_out.exists() and not force:
        old = json.loads(p2_out.read_text(encoding="utf-8"))
        if old.get("primary_judge_input_sha256") == payload_sha and _model_matches(JUDGE_MODEL, old.get("judge_model") or "", allow_empty=False):
            return old

    p2_dir = score_dir / "phase2_artifacts"
    p2_dir.mkdir(parents=True, exist_ok=True)
    ev_dir = prov_dir / "evidence" / cid
    words = ji.get("words") or {}
    mode = ji["case_mode"]
    lang = (case_meta or {}).get("language") or ji.get("language") or "en"
    dom = (case_meta or {}).get("domain") or ji.get("domain") or "general"

    st_ms, en_ms = compute_phase2_slice_ms(ji, obs, scored)

    sep = "" if str(lang).lower().startswith("zh") else " "
    whisper_text = sep.join(
        str(v[0]) for v in words.values() if float(v[2]) >= st_ms and float(v[1]) <= en_ms
    ).strip()

    wav_bytes, dur_s = p2["slice_played_audio"](ev_dir, prov, cid, st_ms, en_ms)
    if not wav_bytes or dur_s < 0.15:
        res = {
            "provider": prov,
            "case_id": cid,
            "primary_judge_input_sha256": payload_sha,
            "judge_model": JUDGE_MODEL,
            "primary_pass": False,
            "verified_pass": False,
            "flipped": False,
            "material_diff": False,
            "status": "NO_PLAYED_AUDIO",
        }
        atomic_write_json(p2_out, res)
        return res

    _SUSPECT_NO_AUDIO_PATTERNS = (
        "no played audio",
        "no audio file",
        "no actual audio",
        "no audible audio",
        "not attached",
        "without audio",
        "in place of an audio",
        "provided source text",
        "provided assistant text",
        "provided text",
        "transcribed from the provided",
        "rather than an audio",
    )

    mp3_chunks = p2["wav_to_mp3_chunks"](wav_bytes)
    blind_parts, blind_notes = [], []
    suspect_no_audio = False
    for idx, mp3 in enumerate(mp3_chunks):
        b64 = base64.b64encode(mp3).decode("ascii")
        parsed = None
        for b_att in range(2):
            extra_warn = (
                " IMPORTANT: The audio clip IS attached as an input_audio block. Listen strictly to the raw audio phonemes; do NOT guess missing letters or write 'no audio attached'."
                if b_att > 0
                else ""
            )
            user_blocks = [
                {
                    "type": "text",
                    "text": (
                        f"Language: {lang} | Domain: {dom} | Segment {idx + 1}/{len(mp3_chunks)}. "
                        f"Transcribe this played assistant audio verbatim without guessing.{extra_warn}"
                    ),
                },
                {"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}},
            ]
            sub_dir = p2_dir / "blind" / (f"seg_{idx}" if b_att == 0 else f"seg_{idx}_retry{b_att}")
            parsed, _ = call_neon_with_retries(
                sub_dir,
                p2["BLIND_ASR_SYSTEM"],
                user_blocks,
                model=JUDGE_MODEL,
                effort="medium",
                max_tokens=4096,
                breaker=breaker,
                label=f"p2-blind:{prov}/{cid}",
            )
            notes_l = str(parsed.get("audio_notes") or "").lower()
            if not any(pat in notes_l for pat in _SUSPECT_NO_AUDIO_PATTERNS):
                break
            if b_att == 1:
                suspect_no_audio = True
        blind_parts.append(str(parsed.get("blind_transcript", "")).strip())
        if parsed.get("audio_notes"):
            blind_notes.append(str(parsed["audio_notes"]).strip())
    blind_transcript = " ".join(x for x in blind_parts if x).strip()
    atomic_write_json(
        p2_dir / "blind_asr.json",
        {
            "blind_transcript": blind_transcript,
            "audio_notes": " | ".join(blind_notes),
            "suspect_no_audio": suspect_no_audio,
        },
    )

    if suspect_no_audio:
        res = {
            "provider": prov,
            "case_id": cid,
            "primary_judge_input_sha256": payload_sha,
            "primary_pass": False,
            "verified_pass": False,
            "flipped": False,
            "material_diff": False,
            "judge_model": JUDGE_MODEL,
            "status": "BLIND_AUDIO_NOTES_SUSPECT",
            "slice_ms": [round(st_ms, 1), round(en_ms, 1)],
            "slice_duration_s": round(dur_s, 2),
            "whisper_transcript": whisper_text,
            "blind_transcript": blind_transcript,
            "diff_reason": "Blind audio listener claimed no audio attached after retry; failing closed.",
            "verified_failure_category": scored.get("failure_category"),
        }
        atomic_write_json(p2_out, res)
        return res

    diff_in = json.dumps(
        {
            "language": lang,
            "whisper_transcript": whisper_text,
            "blind_audio_transcript": blind_transcript,
        },
        ensure_ascii=False,
    )
    diff_res, _ = call_neon_with_retries(
        p2_dir / "diff",
        p2["DIFF_GATE_SYSTEM"],
        diff_in,
        model=JUDGE_MODEL,
        effort="low",
        max_tokens=2048,
        breaker=breaker,
        label=f"p2-diff:{prov}/{cid}",
    )
    material = bool(diff_res.get("material_diff"))

    verified_pass = False
    verified_scored = scored
    if material:
        re_payload = copy.deepcopy(ji)
        re_payload["blind_audio_transcript_for_window"] = {
            "window_ms": [round(st_ms, 1), round(en_ms, 1)],
            "whisper_transcript": whisper_text,
            "blind_audio_transcript": blind_transcript,
        }
        wids = set(words.keys())
        re_obs, re_raw = call_neon_with_retries(
            p2_dir / "rejudge",
            system_prompt + "\n\n" + p2["BLIND_REJUDGE_ADDENDUM"],
            re_payload,
            validator=lambda o: jr4.validate_judge_output(mode, o, wids),
            model=JUDGE_MODEL,
            effort=JUDGE_EFFORT,
            max_tokens=JUDGE_MAX_TOKENS,
            breaker=breaker,
            label=f"p2-rejudge:{prov}/{cid}",
        )
        atomic_write_json(p2_dir / "rejudge_findings.json", re_obs)
        verified_scored = deterministic_score_v4(
            prov,
            cid,
            ji,
            re_obs,
            case_meta,
            payload_sha=payload_sha,
            judge_model=re_raw.get("model") or JUDGE_MODEL,
            judge_effort=JUDGE_EFFORT,
            trace_text=trace_text,
        )
        atomic_write_json(p2_dir / "rejudge_scored.json", verified_scored)
        verified_pass = bool(verified_scored.get("joint_pass"))

    res = {
        "provider": prov,
        "case_id": cid,
        "primary_judge_input_sha256": payload_sha,
        "judge_model": JUDGE_MODEL,
        "primary_pass": False,
        "verified_pass": verified_pass,
        "flipped": bool(verified_pass),
        "material_diff": material,
        "status": "REJUDGED" if material else "NO_MATERIAL_DIFF",
        "slice_ms": [round(st_ms, 1), round(en_ms, 1)],
        "slice_duration_s": round(dur_s, 2),
        "whisper_transcript": whisper_text,
        "blind_transcript": blind_transcript,
        "diff_reason": diff_res.get("reason", ""),
        "verified_failure_category": verified_scored.get("failure_category"),
        "verified_stage2_content": verified_scored.get("stage2_content"),
        "verified_stage2_timing": verified_scored.get("stage2_timing"),
        "verified_stage2_continuation": verified_scored.get("stage2_continuation"),
        "verified_interrupt_latency_s": verified_scored.get("interrupt_latency_s"),
    }
    atomic_write_json(p2_out, res)
    return res


def judge_one_v4(
    prov_dir: Path,
    prov: str,
    cid: str,
    case_meta: dict | None,
    *,
    force: bool = False,
    run_phase2: bool = True,
    breaker: AuthCircuitBreaker | None = None,
) -> dict:
    """Steps B-E for one prepared case: enrich -> Neon high judge -> deterministic score -> optional Phase 2."""
    ev_p = prov_dir / "evidence" / cid / "judge-input.json"
    score_dir = prov_dir / "v4_score" / cid
    f_p = score_dir / "findings.json"
    s_p = score_dir / "scored.json"
    ji_v4_p = score_dir / "judge-input-v4.json"

    raw_ji = json.loads(ev_p.read_text(encoding="utf-8"))
    ji = enrich_judge_input(raw_ji, case_meta)
    mode = ji["case_mode"]
    system = jr4.judge_prompt(mode)
    payload_sha = hashlib.sha256(
        (system + "\n" + json.dumps(_compact_timing_only(ji), ensure_ascii=False, sort_keys=True)).encode("utf-8")
    ).hexdigest()[:24]

    if not force and s_p.exists() and f_p.exists():
        try:
            old = json.loads(s_p.read_text(encoding="utf-8"))
            old_obs = json.loads(f_p.read_text(encoding="utf-8"))
            if (
                old.get("rubric_version") == RUBRIC_VERSION
                and old.get("judge_input_sha256") == payload_sha
                and _model_matches(JUDGE_MODEL, old.get("judge_model") or "", allow_empty=False)
            ):
                if not run_phase2 or not should_trigger_phase2_v4(old, ji=ji, obs=old_obs):
                    return old
                p2_p = score_dir / "phase2.json"
                if p2_p.exists():
                    p2_old = json.loads(p2_p.read_text(encoding="utf-8"))
                    if (
                        p2_old.get("primary_judge_input_sha256") == payload_sha
                        and _model_matches(JUDGE_MODEL, p2_old.get("judge_model") or "", allow_empty=False)
                    ):
                        return old
        except Exception:
            pass

    score_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ji_v4_p, _compact_timing_only(ji))
    trace_p = prov_dir / "live" / cid / "recording" / "trace.json"
    trace_text = trace_p.read_text(encoding="utf-8") if trace_p.exists() else ""

    wids = set((ji.get("words") or {}).keys())
    obs, raw = call_neon_with_retries(
        score_dir / "llm",
        system,
        ji,
        validator=lambda o: jr4.validate_judge_output(mode, o, wids),
        model=JUDGE_MODEL,
        effort=JUDGE_EFFORT,
        max_tokens=JUDGE_MAX_TOKENS,
        max_retries=JUDGE_MAX_RETRIES,
        breaker=breaker,
        label=f"{prov}/{cid}",
    )
    atomic_write_json(f_p, obs)

    row = deterministic_score_v4(
        prov,
        cid,
        ji,
        obs,
        case_meta,
        payload_sha=payload_sha,
        judge_model=raw.get("model") or JUDGE_MODEL,
        judge_effort=JUDGE_EFFORT,
        trace_text=trace_text,
    )
    row["phase2_triggered"] = False
    row["phase2_flipped"] = False
    row["phase2_status"] = None
    # Atomically persist primary scored.json before Phase 2 so work is never lost on interruption
    atomic_write_json(s_p, row)

    if run_phase2 and should_trigger_phase2_v4(row, ji=ji, obs=obs):
        p2_res = run_phase2_v4_one(
            prov_dir,
            prov,
            cid,
            ji,
            system,
            obs,
            row,
            case_meta,
            payload_sha=payload_sha,
            trace_text=trace_text,
            force=force,
            breaker=breaker,
        )
        row["phase2_triggered"] = True
        row["phase2_status"] = p2_res.get("status")
        row["phase2_flipped"] = bool(p2_res.get("flipped"))
        row["verified_pass"] = bool(p2_res.get("verified_pass"))
        row["joint_pass"] = row["verified_pass"]
        if row["phase2_flipped"]:
            row["status_key"] = "PASS"
            row["failure_category"] = None
            row["failure_label"] = "通过（Phase 2 音频复核翻正）"
            row["reason"] = "Phase 2 音频盲听核实通过（纠偏 ASR 转写误差）。"
            row["stage2_content"] = True
            if p2_res.get("verified_stage2_timing") is not None:
                row["stage2_timing"] = p2_res["verified_stage2_timing"]
            if p2_res.get("verified_stage2_continuation") is not None:
                row["stage2_continuation"] = p2_res["verified_stage2_continuation"]
            if p2_res.get("verified_interrupt_latency_s") is not None:
                row["interrupt_latency_s"] = p2_res["verified_interrupt_latency_s"]
        atomic_write_json(s_p, row)

    return row


def discover_provider_dirs(root: Path, requested_providers: list[str] | None = None) -> dict[str, Path]:
    """Discover `providers/<prov>` directories (handling optional nested `l23/` layout cleanly)."""
    provs_root = Path(root).resolve() / "providers"
    found: dict[str, Path] = {}
    if not provs_root.exists():
        return found
    for child in sorted(provs_root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if requested_providers and child.name not in requested_providers:
            continue
        if (child / "live").exists():
            found[child.name] = child
        elif (child / "l23" / "live").exists():
            found[child.name] = child / "l23"
        else:
            found[child.name] = child
    return found


def load_cases_map(cases_json_path: Path) -> dict[str, dict]:
    if not cases_json_path.exists():
        return {}
    raw = json.loads(cases_json_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "cases" in raw:
        raw = raw["cases"]
    if isinstance(raw, list):
        return {c["id"]: c for c in raw if isinstance(c, dict) and "id" in c}
    return {}


def write_status_v4(root: Path, prov_dirs: dict[str, Path], *, prepare_only: bool = False) -> dict:
    summary = {
        "updated_at": time.strftime("%F %T"),
        "root": str(root),
        "judge": f"{JUDGE_MODEL} ({JUDGE_EFFORT})",
        "rubric": RUBRIC_VERSION,
        "auth_breaker": JUDGE_AUTH_BREAKER.snapshot(),
        "providers": {},
    }
    totals = {"captured": 0, "prepared": 0, "scored": 0, "passed": 0, "p2_triggered": 0, "p2_flipped": 0}
    for prov, pdir in sorted(prov_dirs.items()):
        live_dir = pdir / "live"
        cap = prep = scored = passed = p2_t = p2_f = 0
        fcs: dict[str, int] = {}
        if live_dir.exists():
            for rc_p in sorted(live_dir.glob("*/receipt.json")):
                cid = rc_p.parent.name
                try:
                    if json.loads(rc_p.read_text(encoding="utf-8")).get("state") == "CAPTURED":
                        cap += 1
                except Exception:
                    continue
                if (pdir / "evidence" / cid / "judge-input.json").exists():
                    prep += 1
                if prepare_only:
                    continue
                sc_p = pdir / "v4_score" / cid / "scored.json"
                if sc_p.exists():
                    try:
                        sc = json.loads(sc_p.read_text(encoding="utf-8"))
                        if sc.get("rubric_version") == RUBRIC_VERSION:
                            scored += 1
                            if sc.get("verified_pass", sc.get("joint_pass")):
                                passed += 1
                            else:
                                fc = sc.get("failure_category") or "unknown"
                                fcs[fc] = fcs.get(fc, 0) + 1
                            if sc.get("phase2_triggered"):
                                p2_t += 1
                            if sc.get("phase2_flipped"):
                                p2_f += 1
                    except Exception:
                        pass
        summary["providers"][prov] = {
            "captured": cap,
            "prepared": prep,
            "scored": scored,
            "passed": passed,
            "pass_rate": round(passed / scored, 4) if scored else None,
            "phase2_triggered": p2_t,
            "phase2_flipped": p2_f,
            "failure_categories": dict(sorted(fcs.items(), key=lambda x: -x[1])),
        }
        totals["captured"] += cap
        totals["prepared"] += prep
        totals["scored"] += scored
        totals["passed"] += passed
        totals["p2_triggered"] += p2_t
        totals["p2_flipped"] += p2_f

    summary["totals"] = totals
    atomic_write_json(root / "STATUS_V4.json", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Track B v4.0 Streaming Judge Daemon (ASR + Neon High + Phase 2).")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help=f"Track B v4 experiment root (default: {DEFAULT_ROOT})")
    ap.add_argument("--cases-json", default=None, help="Path to cases_300_v4.json (default: <root>/cases_300_v4.json)")
    ap.add_argument("--providers", nargs="*", default=None, help="Filter to specific provider directories")
    ap.add_argument("--cases", nargs="*", default=None, help="Filter to specific case IDs")
    ap.add_argument("--workers", type=int, default=16, help="Concurrent Neon Judge workers (default: 16)")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index for Whisper ASR preparation (default: 0)")
    ap.add_argument("--once", action="store_true", help="Run a single prepare+judge sweep and exit")
    ap.add_argument("--prepare-only", action="store_true", help="Run Whisper ASR evidence preparation only (skip LLM judging)")
    ap.add_argument("--daemon", action="store_true", help="Continuously watch and score newly CAPTURED runs")
    ap.add_argument("--poll-s", type=float, default=15.0, help="Polling interval in seconds for daemon mode (default: 15)")
    ap.add_argument("--force", action="store_true", help="Force re-prepare / re-judge even if scored.json exists")
    ap.add_argument("--no-phase2", action="store_true", help="Disable Phase 2 blind audio verification")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cases_path = Path(args.cases_json) if args.cases_json else (
        (root / "cases_300_v4.json") if (root / "cases_300_v4.json").exists() else (root / "cases_300.json")
    )
    cases_by_id = load_cases_map(cases_path)
    case_filter = set(args.cases) if args.cases else None
    run_once = args.once or (not args.daemon)
    if args.daemon and args.force:
        raise SystemExit("ERROR: --force cannot be combined with --daemon (would re-judge every poll cycle)")
    if not args.prepare_only and not args.no_phase2:
        from phase2_audio_verify import require_ffmpeg_for_phase2
        require_ffmpeg_for_phase2()

    if root.exists():
        (root / "score_v4_daemon.pid").write_text(str(os.getpid()), encoding="utf-8")

    prep_fails: dict[tuple[str, str], int] = {}
    judge_fails: dict[tuple[str, str], int] = {}

    while True:
        JUDGE_AUTH_BREAKER.check()
        prov_dirs = discover_provider_dirs(root, args.providers)
        to_judge: list[tuple[Path, str, str, bool]] = []

        for prov, pdir in sorted(prov_dirs.items()):
            live_dir = pdir / "live"
            if not live_dir.exists():
                continue
            for rc_p in sorted(live_dir.glob("*/receipt.json")):
                cid = rc_p.parent.name
                if case_filter and cid not in case_filter:
                    continue
                try:
                    rc = json.loads(rc_p.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if rc.get("state") != "CAPTURED":
                    continue

                ev_p = pdir / "evidence" / cid / "judge-input.json"
                ev_stale = evidence_is_stale(pdir, cid)
                reprepared = False
                if args.force or ev_stale:
                    if prep_fails.get((prov, cid), 0) >= 3:
                        continue
                    try:
                        prepare_evidence_one(pdir, prov, cid, gpu=args.gpu, force=(args.force or ev_stale))
                        reprepared = True
                        print(f"{time.strftime('%F %T')} [PREP-V4] {prov:14s} {cid:24s} OK", flush=True)
                    except Exception as exc:
                        prep_fails[(prov, cid)] = prep_fails.get((prov, cid), 0) + 1
                        print(
                            f"{time.strftime('%F %T')} [PREP-V4 ERR] {prov}/{cid}: {type(exc).__name__}: {str(exc)[:140]}",
                            flush=True,
                        )
                        continue

                if args.prepare_only:
                    continue
                sc_p = pdir / "v4_score" / cid / "scored.json"
                obs_p = pdir / "v4_score" / cid / "findings.json"
                p2_p = pdir / "v4_score" / cid / "phase2.json"
                score_stale = reprepared
                if not score_stale and sc_p.exists() and ev_p.exists():
                    try:
                        if ev_p.stat().st_mtime > sc_p.stat().st_mtime + 1.0:
                            score_stale = True
                    except Exception:
                        score_stale = True
                if not args.force and not score_stale and sc_p.exists():
                    try:
                        old = json.loads(sc_p.read_text(encoding="utf-8"))
                        if (
                            old.get("rubric_version") == RUBRIC_VERSION
                            and _model_matches(JUDGE_MODEL, old.get("judge_model") or "", allow_empty=False)
                        ):
                            if args.no_phase2:
                                continue
                            if p2_p.exists() and old.get("phase2_triggered"):
                                try:
                                    p2_old = json.loads(p2_p.read_text(encoding="utf-8"))
                                    if (
                                        p2_old.get("primary_judge_input_sha256") == old.get("judge_input_sha256")
                                        and _model_matches(JUDGE_MODEL, p2_old.get("judge_model") or "", allow_empty=False)
                                    ):
                                        continue
                                except Exception:
                                    pass
                            ji_cur = json.loads(ev_p.read_text(encoding="utf-8")) if ev_p.exists() else None
                            obs_cur = json.loads(obs_p.read_text(encoding="utf-8")) if obs_p.exists() else None
                            if not should_trigger_phase2_v4(old, ji=ji_cur, obs=obs_cur):
                                continue
                    except Exception:
                        pass
                if judge_fails.get((prov, cid), 0) < 3:
                    to_judge.append((pdir, prov, cid, bool(args.force or score_stale)))

        if to_judge:
            batch = to_judge if run_once else to_judge[: max(args.workers * 3, 48)]
            with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {
                    ex.submit(
                        judge_one_v4,
                        pdir,
                        prov,
                        cid,
                        cases_by_id.get(cid),
                        force=force_one,
                        run_phase2=not args.no_phase2,
                        breaker=JUDGE_AUTH_BREAKER,
                    ): (prov, cid)
                    for pdir, prov, cid, force_one in batch
                }
                for fut in cf.as_completed(futs):
                    prov, cid = futs[fut]
                    try:
                        sc = fut.result()
                        print(
                            f"{time.strftime('%F %T')} [JUDGE-V4] {prov:14s} {cid:24s} "
                            f"pass={str(sc.get('verified_pass')):5s} fc={str(sc.get('failure_category')):30s} "
                            f"p2={sc.get('phase2_triggered')}/{sc.get('phase2_flipped')}",
                            flush=True,
                        )
                    except AuthCircuitOpenError as exc:
                        print(f"{time.strftime('%F %T')} [FATAL AUTH CIRCUIT OPEN] {exc}", flush=True)
                        write_status_v4(root, prov_dirs, prepare_only=args.prepare_only)
                        sys.exit(3)
                    except Exception as exc:
                        judge_fails[(prov, cid)] = judge_fails.get((prov, cid), 0) + 1
                        print(
                            f"{time.strftime('%F %T')} [JUDGE-V4 ERR] {prov}/{cid}: {type(exc).__name__}: {str(exc)[:140]}",
                            flush=True,
                        )

        if root.exists():
            st = write_status_v4(root, prov_dirs, prepare_only=args.prepare_only)
            t = st["totals"]
            print(
                f"{time.strftime('%F %T')} [DAEMON-V4 CYCLE] captured={t['captured']} prepared={t['prepared']} "
                f"scored={t['scored']} passed={t['passed']} p2={t['p2_triggered']}/{t['p2_flipped']}",
                flush=True,
            )

        if run_once:
            break
        if not to_judge:
            time.sleep(args.poll_s)


if __name__ == "__main__":
    main()
