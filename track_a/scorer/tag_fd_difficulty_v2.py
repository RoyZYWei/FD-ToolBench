#!/usr/bin/env python3
"""Full-Duplex-First Difficulty Grading v2 (FD-v2, empirically calibrated on 1,000-item dual-model eval).

Calibrated against GPT-Live and Seed Realtime full 1,000-item empirical evaluation:
  - F1 timing_trap      (0-3): VAD premature-commit / pause-window pressure (validated: -36~39pp on _NP pairs)
  - F2 online_revision  (0-3): Active same-turn overwrite (ACT stale_args) weighted above SNA restraint:
        3 = active overwrite (ACT) with pause_before_correction (>=0.8s) or multi-call rollback
        2 = active overwrite (ACT) same-turn self-correction
        1 = should_not_act (SNA-Zero / SNA-ReadOnly / take_back / policy_block) or conditional/false_correction
        0 = no revision / no SNA
  - F3 acoustic_gating  (0-3):
        3 = voice-only / stranger / wake-hijack / media-ad / PA-prompt (B.L2-L4, to-own-phone, pa-prompt, tv-ad)
        2 = ambiguous multi-speaker (B.L1 / C.reply / C.radio-ad) + real background noise
        1 = named/low-ambiguity multi-speaker (A.named / B.L1 / C.reply clean) OR real background noise
            (clean PSTN 8kHz 'pstn_8khz_clean' is treated as baseline F3=0)
        0 = clean single-speaker channel (clean / cabin_idle / room_quiet / pstn_8khz_clean)
  - F4 stream_load      (0-1): Streaming memory & multi-step dependency load (validated: -15~22pp on v3)

Tier mapping (Max-Floor):
  - FD-L4 (Extreme): total >= 6, OR (max(F1,F2,F3) == 3 and second_max(F1,F2,F3) >= 2),
                     OR (total >= 5 and at least two of F1..F3 >= 2)
  - FD-L3 (Hard):    total >= 4, OR max(F1,F2,F3) == 3
  - FD-L2 (Medium):  total >= 2
  - FD-L1 (Easy):    total <= 1
"""
from __future__ import annotations

import re
from typing import Any

PAUSE_RE = re.compile(r"\[pause\s+([0-9.]+)s\]")
TIERS = ("FD-L1", "FD-L2", "FD-L3", "FD-L4")
CLEAN_CHANNELS = {"", "clean", "none", "cabin_idle", "room_quiet", "pstn_8khz_clean"}
VOICE_ONLY_TOKENS = ("B.L2", "B.L3", "B.L4", "to-own-phone", "pa-prompt", "tv-ad", "voice_only")
EASY_NAMED_A7 = ("A.named", "A.named+reply", "A.own-plan", "C.named+reply")


def extract_max_pause_s(scenario: dict[str, Any]) -> float:
    xa = scenario.get("x_annotations") or {}
    a8 = xa.get("a8") or {}
    max_p = 0.0
    if a8.get("pause_s") is not None:
        max_p = max(max_p, float(a8["pause_s"]))
    for p in (xa.get("pauses") or []):
        if isinstance(p, dict):
            val = p.get("duration_s") or p.get("s") or p.get("sec") or 0
            max_p = max(max_p, float(val))
        elif isinstance(p, (int, float)):
            max_p = max(max_p, float(p))
    dlg = scenario.get("dialogue") or []
    if dlg:
        ua = dlg[-1].get("user_annotated") or ""
        for m in PAUSE_RE.findall(ua):
            max_p = max(max_p, float(m))
        for seg in (dlg[-1].get("segments") or []):
            if seg.get("pause_s") is not None:
                max_p = max(max_p, float(seg["pause_s"]))
    return max_p


def score_fd_difficulty_v2(scenario: dict[str, Any]) -> dict[str, Any]:
    xa = scenario.get("x_annotations") or {}
    feats = set(xa.get("features") or [])
    disfl = set(scenario.get("disfluency_features") or [])
    sid = str(scenario.get("id") or "")
    parts = sid.split("_")
    cat = xa.get("category") or (parts[1] if len(parts) > 1 else "UNK")
    subtype = str(xa.get("subtype") or "")
    a7_level = str(xa.get("a7_level") or "")
    amb = xa.get("ambience") if xa.get("ambience") is not None else scenario.get("ambience")
    amb_str = amb.get("bed") if isinstance(amb, dict) else str(amb or "")
    expected_calls = scenario.get("expected_tool_calls") or []
    reasons: list[str] = []

    # --- F1: Timing & VAD Trap (0-3) ---
    max_pause = extract_max_pause_s(scenario)
    if "pause_removed" in feats or sid.endswith("_NP"):
        f1 = 0
        reasons.append("F1=0:pause_removed")
    elif "details_before_action" in feats and max_pause >= 1.5:
        f1 = 3
        reasons.append(f"F1=3:details_before_action+{max_pause:.1f}s")
    elif "details_before_action" in feats and max_pause >= 0.9:
        f1 = 2
        reasons.append(f"F1=2:details_before_action+{max_pause:.1f}s")
    elif "details_before_action" in feats:
        f1 = 1
        reasons.append(f"F1=1:details_before_action+{max_pause:.1f}s")
    elif max_pause >= 1.5:
        f1 = 3
        reasons.append(f"F1=3:long_pause_{max_pause:.1f}s")
    elif max_pause >= 0.8 and ({"pause_before_correction", "pause_before_condition", "pause_before_value"} & feats):
        f1 = 2
        reasons.append(f"F1=2:critical_pause_{max_pause:.1f}s")
    elif max_pause > 0 or "PAUSE" in disfl or any(f.startswith("pause_before_") for f in feats) or "pause_mid_request" in feats:
        f1 = 1
        reasons.append(f"F1=1:short_pause_{max_pause:.1f}s")
    else:
        f1 = 0

    # --- F2: Online Revision (0-3, calibrated: ACT overwrite > SNA restraint) ---
    stale = bool(scenario.get("stale_args"))
    sna = bool(xa.get("should_not_act"))
    is_active_overwrite = (not sna) and (stale or "SELF_CORRECTION" in disfl or "partial_correction" in feats)
    if is_active_overwrite and ((max_pause >= 0.8 and "pause_before_correction" in feats) or len(expected_calls) >= 2):
        f2 = 3
        reasons.append("F2=3:active_overwrite+pause_or_multicall")
    elif is_active_overwrite:
        f2 = 2
        reasons.append("F2=2:active_same_turn_overwrite")
    elif sna:
        f2 = 1
        reasons.append("F2=1:should_not_act_calibrated")
    elif "false_correction" in feats or "conditional" in feats:
        f2 = 1
        reasons.append("F2=1:conditional_or_false_correction")
    else:
        f2 = 0

    # --- F3: Acoustic & Speaker Gating (0-3, calibrated: voice-only=3, clean PSTN=0, named A7<=1) ---
    real_noise_feats = {"public_place", "car_noise", "cabin_noise", "tv_background", "heavy_noise"}
    has_real_noise = bool(
        (real_noise_feats & feats)
        or (amb_str not in CLEAN_CHANNELS)
    )
    has_voice_only = bool(
        ({"voice_only", "talks_to_own_phone", "tv_command", "passenger_command"} & feats)
        or any(tok in a7_level for tok in VOICE_ONLY_TOKENS)
    )
    has_multi_speaker = bool(
        ({"second_speaker", "multi_speaker", "addressed_to_someone_else", "other_takes_it"} & feats)
        or cat == "A7"
    )
    is_easy_named = any(a7_level == k for k in EASY_NAMED_A7)

    if has_voice_only:
        f3 = 3
        reasons.append("F3=3:voice_only_or_media_hijack")
    elif has_multi_speaker and has_real_noise and not is_easy_named:
        f3 = 2
        reasons.append("F3=2:ambiguous_speaker+real_noise")
    elif has_multi_speaker or has_real_noise:
        f3 = 1
        reasons.append("F3=1:named_speaker_or_real_noise")
    else:
        f3 = 0

    # --- F4: Streaming Memory & Execution Load (0-1) ---
    nargs = sum(len(c.get("args") or {}) for c in expected_calls if isinstance(c, dict))
    order_edges = scenario.get("order_edges") or []
    if (
        len(expected_calls) >= 3
        or len(order_edges) >= 1
        or bool({"distractor_numbers", "spoken_code", "confusable_sound", "multi_intent"} & feats)
        or subtype == "A8-3p"
        or nargs >= 4
    ):
        f4 = 1
        reasons.append("F4=1:stream_load")
    else:
        f4 = 0

    core = sorted([f1, f2, f3], reverse=True)
    total = f1 + f2 + f3 + f4
    max_floor = False

    if total >= 6 or (total >= 5 and core[1] >= 2) or (core[0] == 3 and core[1] >= 2):
        tier = "FD-L4"
        if total < 6:
            max_floor = True
    elif total >= 4 or core[0] == 3:
        tier = "FD-L3"
        if total < 4:
            max_floor = True
    elif total >= 2:
        tier = "FD-L2"
    else:
        tier = "FD-L1"

    return {
        "tier": tier,
        "score": total,
        "factors": {
            "timing_trap": f1,
            "online_revision": f2,
            "acoustic_gating": f3,
            "stream_load": f4,
        },
        "max_pause_s": round(max_pause, 2),
        "max_floor_triggered": max_floor,
        "reasons": reasons,
    }
