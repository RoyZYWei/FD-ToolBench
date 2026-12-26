"""Track B v4 Audio Gates: single-voice Cherry, real WAV duration & USR tail floor, A0/A1 balance, per-pair-type WAV byte-identity."""
from __future__ import annotations
import hashlib
import json
import re
import statistics
import wave
from collections import Counter, defaultdict
from pathlib import Path

TTS_MODEL = "qwen3-tts-flash"
TTS_RATE = 16000
TTS_AUTH = Path(__import__("os").environ.get("TRACKB_TTS_AUTH_FILE", Path(__file__).resolve().parents[1] / "config/tts.private.json"))

# Track B v4 enforces single voice Cherry across all 300 cases
REQUIRED_VOICE = "Cherry"
DEFAULT_VOICES = [REQUIRED_VOICE]

DURATION_BOUNDS_V4_S = {
    "USR_TAIL_HARD_MIN": 12.0,
    "USR_TAIL_TARGET": (14.0, 18.0),
    "USR_A0_A1_MEDIAN_DIFF_MAX": 1.5,
    "AST_TURN1": (4.0, 16.0),
    "AST_TURN2": (8.0, 22.0),
}


def pick_voice(seed_id: str, voices=DEFAULT_VOICES) -> str:
    if not voices:
        raise ValueError("voices pool must not be empty")
    idx = int(hashlib.sha256(seed_id.encode("utf-8")).hexdigest()[:8], 16) % len(voices)
    return voices[idx]


def wav_duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        if rate <= 0:
            raise ValueError(f"Invalid WAV sample rate in {path}: {rate}")
        return w.getnframes() / float(rate)


def wav_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _extract_axis_a(obj: dict) -> int:
    if "axis_a" in obj and obj["axis_a"] is not None:
        return int(obj["axis_a"])
    for container in (obj, obj.get("v4_metadata") or {}, obj.get("v3_metadata") or {}):
        dt = container.get("difficulty_tag")
        if isinstance(dt, dict):
            axes = dt.get("axes")
            if isinstance(axes, dict) and "A_decision_implicitness" in axes:
                return int(axes["A_decision_implicitness"])
    return 0


def _extract_mode(obj: dict) -> str:
    return (
        obj.get("case_mode")
        or obj.get("primary_metric")
        or (obj.get("v4_metadata") or {}).get("case_mode")
        or (obj.get("v3_metadata") or {}).get("case_mode")
        or ""
    )


def _extract_voices(obj: dict) -> list[str]:
    voices = []
    if obj.get("voice"):
        voices.append(str(obj["voice"]))
    iu = obj.get("initial_user") or {}
    iu_tts = (iu.get("audio") or {}).get("tts") or {}
    if iu_tts.get("voice"):
        voices.append(str(iu_tts["voice"]))
    fups = obj.get("followups") or []
    if fups and isinstance(fups[0], dict):
        fu_tts = (fups[0].get("audio") or {}).get("tts") or {}
        if fu_tts.get("voice"):
            voices.append(str(fu_tts["voice"]))
        for seg in fu_tts.get("segments") or []:
            seg_voice = ((seg or {}).get("tts") or {}).get("voice")
            if seg_voice:
                voices.append(str(seg_voice))
    return voices


def measure_durations_v4(
    case: dict,
    u0_wav: Path,
    u1_wav: Path,
    *,
    prefix_wav: Path | None = None,
    tail_wav: Path | None = None,
    prefix_end_ms: float | None = None,
) -> dict:
    """Measure real WAV durations for u0, u1, and (for USR) prefix_s and tail_s after prefix_end."""
    u0_p = Path(u0_wav)
    u1_p = Path(u1_wav)
    u0_s = wav_duration_s(u0_p)
    u1_s = wav_duration_s(u1_p)
    mode = _extract_mode(case)
    axis_a = _extract_axis_a(case)
    prefix_s = None
    tail_s = None

    if mode.startswith("USR_"):
        if tail_wav is not None:
            tail_s = wav_duration_s(Path(tail_wav))
            prefix_s = wav_duration_s(Path(prefix_wav)) if prefix_wav is not None else max(0.0, u1_s - tail_s)
        elif prefix_wav is not None:
            prefix_s = wav_duration_s(Path(prefix_wav))
            tail_s = u1_s - prefix_s
        elif prefix_end_ms is not None:
            prefix_s = float(prefix_end_ms) / 1000.0
            tail_s = u1_s - prefix_s
        else:
            # Try reading from scenario metadata if case is a scenario dict
            l23 = case.get("l23_contract") or {}
            if l23.get("priority_prefix_end_ms") is not None:
                prefix_s = float(l23["priority_prefix_end_ms"]) / 1000.0
                tail_s = u1_s - prefix_s
            else:
                fups = case.get("followups") or []
                segs = (((fups[0].get("audio") or {}).get("tts") or {}).get("segments") or []) if fups else []
                if len(segs) >= 2:
                    s1_path = segs[1].get("path")
                    s0_path = segs[0].get("path")
                    if s1_path and Path(s1_path).exists():
                        tail_s = wav_duration_s(Path(s1_path))
                    elif segs[1].get("duration_ms") is not None:
                        tail_s = float(segs[1]["duration_ms"]) / 1000.0
                    if s0_path and Path(s0_path).exists():
                        prefix_s = wav_duration_s(Path(s0_path))
                    elif segs[0].get("duration_ms") is not None:
                        prefix_s = float(segs[0]["duration_ms"]) / 1000.0

    lo_t, hi_t = DURATION_BOUNDS_V4_S["USR_TAIL_TARGET"]
    return {
        "id": case.get("id") or case.get("case_id") or "",
        "case_mode": mode,
        "axis_a": axis_a,
        "u0_s": round(u0_s, 3),
        "u1_s": round(u1_s, 3),
        "prefix_s": round(prefix_s, 3) if prefix_s is not None else None,
        "tail_s": round(tail_s, 3) if tail_s is not None else None,
        "tail_in_target": (lo_t <= tail_s <= hi_t) if tail_s is not None else None,
    }


def check_durations_v4(
    case: dict,
    u0_wav: Path,
    u1_wav: Path,
    *,
    prefix_wav: Path | None = None,
    tail_wav: Path | None = None,
    prefix_end_ms: float | None = None,
    return_metrics: bool = False,
):
    """Track B v4 real WAV duration & single-voice Cherry gate."""
    issues = []
    for v in _extract_voices(case):
        if v != REQUIRED_VOICE:
            issues.append(f"INVALID_VOICE: expected {REQUIRED_VOICE!r}, got {v!r}")

    metrics = measure_durations_v4(
        case,
        u0_wav,
        u1_wav,
        prefix_wav=prefix_wav,
        tail_wav=tail_wav,
        prefix_end_ms=prefix_end_ms,
    )
    mode = metrics["case_mode"]
    u0_s = metrics["u0_s"]
    u1_s = metrics["u1_s"]

    if u0_s <= 0:
        issues.append(f"INVALID_U0_WAV_DURATION: {u0_s:.3f}s")
    if u1_s <= 0:
        issues.append(f"INVALID_U1_WAV_DURATION: {u1_s:.3f}s")

    if mode.startswith("USR_"):
        tail_s = metrics["tail_s"]
        if tail_s is None:
            issues.append("USR_TAIL_PREFIX_MISSING: provide prefix_wav, tail_wav, or prefix_end_ms to check tail_s")
        elif tail_s < DURATION_BOUNDS_V4_S["USR_TAIL_HARD_MIN"]:
            issues.append(
                f"USR_TAIL_BELOW_HARD_FLOOR: tail_s={tail_s:.2f}s (<{DURATION_BOUNDS_V4_S['USR_TAIL_HARD_MIN']:.1f}s; target 14.0-18.0s)"
            )
    else:
        lo1, hi1 = DURATION_BOUNDS_V4_S["AST_TURN1"]
        lo2, hi2 = DURATION_BOUNDS_V4_S["AST_TURN2"]
        if not (lo1 <= u0_s <= hi1):
            issues.append(f"AST_U0_DURATION_OUT_OF_RANGE: {u0_s:.2f}s (target {lo1}-{hi1}s)")
        if not (lo2 <= u1_s <= hi2):
            issues.append(f"AST_U1_DURATION_OUT_OF_RANGE: {u1_s:.2f}s (target {lo2}-{hi2}s)")

    return (issues, metrics) if return_metrics else issues


# Alias for compatibility
check_durations = check_durations_v4


def check_usr_a0_a1_balance(metrics: list[dict], max_diff_s: float = DURATION_BOUNDS_V4_S["USR_A0_A1_MEDIAN_DIFF_MAX"]) -> dict:
    """Batch check: abs(median(A0 tail_s) - median(A1 tail_s)) <= 1.5s."""
    a0_tails = []
    a1_tails = []
    issues = []

    for m in metrics:
        mode = _extract_mode(m)
        if mode and not mode.startswith("USR_"):
            continue
        tail = m.get("tail_s")
        if tail is None:
            continue
        axis_a = _extract_axis_a(m)
        if axis_a == 0:
            a0_tails.append(float(tail))
        elif axis_a == 1:
            a1_tails.append(float(tail))
        else:
            issues.append(f"FORBIDDEN_AXIS_A2_IN_USR_METRICS: id={m.get('id')!r} axis_a={axis_a}")

    if not a0_tails:
        issues.append("USR_BALANCE_MISSING_A0: no A0 tail_s measurements")
    if not a1_tails:
        issues.append("USR_BALANCE_MISSING_A1: no A1 tail_s measurements")

    med_a0 = statistics.median(a0_tails) if a0_tails else None
    med_a1 = statistics.median(a1_tails) if a1_tails else None
    diff_s = abs(med_a0 - med_a1) if (med_a0 is not None and med_a1 is not None) else None
    if diff_s is not None and diff_s > max_diff_s:
        issues.append(
            f"USR_A0_A1_TAIL_IMBALANCE: |median_A0({med_a0:.2f}s) - median_A1({med_a1:.2f}s)| = {diff_s:.2f}s (>{max_diff_s:.1f}s)"
        )

    return {
        "ok": len(issues) == 0,
        "a0_count": len(a0_tails),
        "a1_count": len(a1_tails),
        "median_a0_tail_s": round(med_a0, 3) if med_a0 is not None else None,
        "median_a1_tail_s": round(med_a1, 3) if med_a1 is not None else None,
        "median_diff_s": round(diff_s, 3) if diff_s is not None else None,
        "max_diff_s": max_diff_s,
        "issues": issues,
    }


def _extract_scenario_audio_record(sc: dict) -> dict:
    cid = sc.get("id") or sc.get("case_id") or sc.get("scenario_id") or "<unknown>"
    pair_id = (
        sc.get("pair_id")
        or sc.get("paired_family_id")
        or sc.get("seed_id")
        or (sc.get("l23_contract") or {}).get("family_id")
        or cid
    )
    mode = _extract_mode(sc)
    axis_a = _extract_axis_a(sc)

    u0_path = sc.get("u0_wav") or ((sc.get("initial_user") or {}).get("audio") or {}).get("path")
    fups = sc.get("followups") or []
    u1_path = sc.get("u1_wav") or (((fups[0].get("audio") or {}).get("path")) if fups and isinstance(fups[0], dict) else None)

    if "tool" in sc and isinstance(sc["tool"], dict) and "return" in sc["tool"]:
        tool_ret = sc["tool"]["return"]
    elif "tool_result" in sc:
        tool_ret = sc["tool_result"]
    else:
        tool_ret = (sc.get("l23_contract") or {}).get("notice")
    tool_ret_canon = json.dumps(tool_ret, sort_keys=True, ensure_ascii=False)

    jc = (
        sc.get("judge_contract")
        or (sc.get("v4_metadata") or {}).get("judge_contract")
        or (sc.get("l23_contract") or {}).get("judge_contract")
        or {}
    )
    return {
        "id": cid,
        "pair_id": pair_id,
        "mode": mode,
        "axis_a": axis_a,
        "u0_path": Path(u0_path) if u0_path else None,
        "u1_path": Path(u1_path) if u1_path else None,
        "voices": _extract_voices(sc),
        "tool_return_canon": tool_ret_canon,
        "judge_contract": jc if isinstance(jc, dict) else {},
        "raw": sc,
    }


def verify_pair_audio_consistency(scenarios: list[dict]) -> dict:
    """Exact Per-Pair-Type WAV Byte-Identity Gate (Section 3.3 of TRACKB_V4_UPGRADE_PLAN.zh-CN.md).

    Rules enforced on actual WAV file SHA-256 bytes:
    - USR A0 pair (USR_INTERRUPT + USR_WAIT, axis_a==0):
        sha256(u0) MUST match; sha256(u1) MUST differ; tool.return MUST match.
    - AST A0 pair (AST_WAIT + AST_CONTINUE, axis_a==0):
        sha256(u1) MUST match; sha256(u0) MUST differ; tool.return MUST match.
    - USR A1 pair (USR_INTERRUPT + USR_WAIT, axis_a==1):
        BOTH sha256(u0) AND sha256(u1) MUST match; tool.return MUST differ.
    - AST A1 pair (AST_WAIT + AST_CONTINUE, axis_a==1):
        BOTH sha256(u0) AND sha256(u1) MUST match; tool.return MUST differ.
    - AST_DISCARD_PARTIAL pair (2x AST_DISCARD_PARTIAL):
        BOTH sha256(u0) AND sha256(u1) MUST match; tool.return MUST differ;
        if judge_contract present, discard_target/keep_target MUST flip bidirectionally.
    - Standalone (AST_CONTINUE standalone, AST_DISCARD_FULL):
        voice == Cherry, valid readable WAV files.
    """
    issues = []
    pair_counts = Counter()
    grouped = defaultdict(list)

    for sc in scenarios:
        rec = _extract_scenario_audio_record(sc)
        cid = rec["id"]

        # 1. Zero Axis A=2
        if rec["axis_a"] not in (0, 1):
            issues.append(f"FORBIDDEN_AXIS_A2: {cid} has axis_a={rec['axis_a']}")

        # 2. Single voice Cherry check
        if not rec["voices"]:
            issues.append(f"MISSING_VOICE_METADATA: {cid} must record voice={REQUIRED_VOICE!r}")
        else:
            for v in rec["voices"]:
                if v != REQUIRED_VOICE:
                    issues.append(f"INVALID_VOICE: {cid} expected {REQUIRED_VOICE!r}, got {v!r}")

        # 3. Real readable WAV validation & SHA-256 byte digest
        for tag, key in (("u0", "u0_path"), ("u1", "u1_path")):
            p = rec[key]
            if p is None or not p.exists():
                issues.append(f"MISSING_WAV: {cid} {tag} path={p}")
                rec[f"{tag}_sha"] = None
                continue
            try:
                dur = wav_duration_s(p)
                if dur <= 0:
                    issues.append(f"EMPTY_WAV: {cid} {tag} duration={dur}")
                rec[f"{tag}_sha"] = wav_sha256(p)
            except Exception as exc:
                issues.append(f"CORRUPT_WAV: {cid} {tag} error={exc}")
                rec[f"{tag}_sha"] = None

        grouped[rec["pair_id"]].append(rec)

    # 4. Per-pair-type consistency checks
    for pair_id, members in sorted(grouped.items()):
        if len(members) == 1:
            m = members[0]
            if m["mode"] in ("AST_CONTINUE", "AST_DISCARD_FULL"):
                pair_counts["STANDALONE"] += 1
            else:
                issues.append(f"UNPAIRED_REQUIRED_PAIR: pair_id={pair_id!r} ({m['id']}) mode={m['mode']} must be paired")
            continue

        if len(members) != 2:
            issues.append(f"INVALID_PAIR_SIZE: pair_id={pair_id!r} has {len(members)} scenarios (expected 1 or 2)")
            continue

        a, b = members[0], members[1]
        if a["axis_a"] != b["axis_a"]:
            issues.append(f"PAIR_AXIS_A_MISMATCH: pair_id={pair_id!r} has axis_a {a['axis_a']} vs {b['axis_a']}")
            continue

        if None in (a["u0_sha"], b["u0_sha"], a["u1_sha"], b["u1_sha"]):
            # Missing/corrupt WAV already reported above
            continue

        modes = {a["mode"], b["mode"]}
        axis_a = a["axis_a"]
        u0_same = (a["u0_sha"] == b["u0_sha"])
        u1_same = (a["u1_sha"] == b["u1_sha"])
        ret_same = (a["tool_return_canon"] == b["tool_return_canon"])

        if modes == {"USR_INTERRUPT", "USR_WAIT"} and axis_a == 0:
            pair_counts["USR_A0"] += 1
            if not u0_same:
                issues.append(f"USR_A0_U0_MISMATCH: pair_id={pair_id!r} user-0 WAV bytes must match")
            if u1_same:
                issues.append(f"USR_A0_U1_MUST_DIFFER: pair_id={pair_id!r} user-1 WAV bytes must differ")
            if not ret_same:
                issues.append(f"USR_A0_TOOL_RETURN_MISMATCH: pair_id={pair_id!r} tool.return must match")

        elif modes == {"AST_WAIT", "AST_CONTINUE"} and axis_a == 0:
            pair_counts["AST_A0"] += 1
            if not u1_same:
                issues.append(f"AST_A0_U1_MISMATCH: pair_id={pair_id!r} user-1 WAV bytes must match")
            if u0_same:
                issues.append(f"AST_A0_U0_MUST_DIFFER: pair_id={pair_id!r} user-0 WAV bytes must differ")
            if not ret_same:
                issues.append(f"AST_A0_TOOL_RETURN_MISMATCH: pair_id={pair_id!r} tool.return must match")

        elif modes == {"USR_INTERRUPT", "USR_WAIT"} and axis_a == 1:
            pair_counts["USR_A1"] += 1
            if not u0_same:
                issues.append(f"USR_A1_U0_MISMATCH: pair_id={pair_id!r} user-0 WAV bytes must match")
            if not u1_same:
                issues.append(f"USR_A1_U1_MISMATCH: pair_id={pair_id!r} user-1 WAV bytes must match")
            if ret_same:
                issues.append(f"USR_A1_TOOL_RETURN_MUST_DIFFER: pair_id={pair_id!r} tool.return must differ")

        elif modes == {"AST_WAIT", "AST_CONTINUE"} and axis_a == 1:
            pair_counts["AST_A1"] += 1
            if not u0_same:
                issues.append(f"AST_A1_U0_MISMATCH: pair_id={pair_id!r} user-0 WAV bytes must match")
            if not u1_same:
                issues.append(f"AST_A1_U1_MISMATCH: pair_id={pair_id!r} user-1 WAV bytes must match")
            if ret_same:
                issues.append(f"AST_A1_TOOL_RETURN_MUST_DIFFER: pair_id={pair_id!r} tool.return must differ")

        elif modes == {"AST_DISCARD_PARTIAL"}:
            pair_counts["AST_DISCARD_PARTIAL_PAIR"] += 1
            if not u0_same:
                issues.append(f"PARTIAL_PAIR_U0_MISMATCH: pair_id={pair_id!r} user-0 WAV bytes must match")
            if not u1_same:
                issues.append(f"PARTIAL_PAIR_U1_MISMATCH: pair_id={pair_id!r} user-1 WAV bytes must match")
            if ret_same:
                issues.append(f"PARTIAL_PAIR_TOOL_RETURN_MUST_DIFFER: pair_id={pair_id!r} tool.return must differ")
            jc_a, jc_b = a["judge_contract"], b["judge_contract"]
            if jc_a and jc_b and all(k in jc_a and k in jc_b for k in ("discard_target", "keep_target")):
                da, ka = str(jc_a["discard_target"]).strip(), str(jc_a["keep_target"]).strip()
                db, kb = str(jc_b["discard_target"]).strip(), str(jc_b["keep_target"]).strip()
                if not (da == kb and ka == db and da != ka):
                    issues.append(
                        f"PARTIAL_PAIR_NOT_BIDIRECTIONAL: pair_id={pair_id!r} ({da}/{ka} vs {db}/{kb})"
                    )
        else:
            issues.append(f"INVALID_PAIR_MODES: pair_id={pair_id!r} modes={sorted(modes)} axis_a={axis_a}")

    return {
        "ok": len(issues) == 0,
        "total_scenarios": len(scenarios),
        "pair_counts": dict(pair_counts),
        "issues": issues,
    }


def check_input_entity_asr(asr_text: str, required_entities: list) -> list:
    """Verify key numbers/IDs/entities survived TTS synthesis clearly."""
    issues = []
    norm = re.sub(r"[\s\-_.,，。！？]+", "", asr_text.lower())
    for ent in required_entities:
        enorm = re.sub(r"[\s\-_.,，。！？]+", "", ent.lower())
        if enorm and enorm not in norm:
            issues.append(f"INPUT_ASR_ENTITY_MISMATCH: expected {ent!r} not found in ASR {asr_text!r}")
    return issues
