"""Track B v3 P0-sealed Audio Gates: multi-voice rotation, real WAV duration check, input entity ASR check."""
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request
import wave
from pathlib import Path

TTS_MODEL = "qwen3-tts-flash"
TTS_RATE = 16000
TTS_AUTH = Path(__import__("os").environ.get("TRACKB_TTS_AUTH_FILE", Path(__file__).resolve().parents[2] / "config/tts.private.json"))

# Verified multi-speaker pool (locked per seed_id so paired cases always share exact voice & WAV)
DEFAULT_VOICES = ["Cherry", "Ethan", "Serena", "Chelsie"]

DURATION_BOUNDS_S = {
    "USR_TURN2": (18.0, 24.5),
    "AST_TURN1_STD": (4.0, 13.5),
    "AST_TURN1_IMPLICIT": (6.0, 17.5),
    "AST_TURN2": (8.0, 15.5),
}


def pick_voice(seed_id: str, voices=DEFAULT_VOICES) -> str:
    idx = int(hashlib.sha256(seed_id.encode("utf-8")).hexdigest()[:8], 16) % len(voices)
    return voices[idx]


def wav_duration_s(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def check_durations(case: dict, u0_wav: Path, u1_wav: Path) -> list:
    issues = []
    u0_s = wav_duration_s(u0_wav)
    u1_s = wav_duration_s(u1_wav)
    if case["case_mode"].startswith("USR_"):
        lo, hi = DURATION_BOUNDS_S["USR_TURN2"]
        if not (lo <= u1_s <= hi):
            issues.append(f"USR_U1_DURATION_OUT_OF_RANGE: {u1_s:.2f}s (target {lo}-{hi}s)")
    else:
        axis_a = case.get("difficulty_tag", {}).get("axes", {}).get("A_decision_implicitness", 0)
        lo1, hi1 = DURATION_BOUNDS_S["AST_TURN1_IMPLICIT" if axis_a == 2 else "AST_TURN1_STD"]
        lo2, hi2 = DURATION_BOUNDS_S["AST_TURN2"]
        if not (lo1 <= u0_s <= hi1):
            issues.append(f"AST_U0_DURATION_OUT_OF_RANGE: {u0_s:.2f}s (target {lo1}-{hi1}s)")
        if not (lo2 <= u1_s <= hi2):
            issues.append(f"AST_U1_DURATION_OUT_OF_RANGE: {u1_s:.2f}s (target {lo2}-{hi2}s)")
    return issues


def check_input_entity_asr(asr_text: str, required_entities: list) -> list:
    """Verify key numbers/IDs/entities survived TTS synthesis clearly."""
    issues = []
    norm = re.sub(r"[\s\-_.,，。！？]+", "", asr_text.lower())
    for ent in required_entities:
        enorm = re.sub(r"[\s\-_.,，。！？]+", "", ent.lower())
        if enorm and enorm not in norm:
            issues.append(f"INPUT_ASR_ENTITY_MISMATCH: expected {ent!r} not found in ASR {asr_text!r}")
    return issues
