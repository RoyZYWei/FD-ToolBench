"""Regenerate the TTS-facing fields of a single-turn A1-A6 item from its `user_annotated` text.

Mirrors exactly what each environment's build script does, so a hardened item looks as if the original builder had
produced it (verified byte-for-byte against all existing A1-A6 items by `regression()`).

  in_car / smart_home / customer_service : build_<env>.py  normalize_for_v1_convert + strip_pauses_and_ssml
  phone_v3                               : build_phone_v3.py strip_pauses_and_ssml (export_tts_v1.convert + make_ssml)
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
from xml.sax.saxutils import escape

SCORER = Path(__file__).resolve().parents[1] / "scorer"
sys.path.insert(0, str(SCORER))
from export_tts_v1 import convert  # noqa: E402  (same file as pool_v1/export_tts_v1.py on the server)

PAUSE_TAG_RE = re.compile(r"\s*\[pause\s+([0-9.]+)s\]\s*")


# Verbatim copy of synthesize_qwen.make_ssml (that module imports the server-only api_client).
# `same_as_source()` checks the copy has not drifted from code/scorer/synthesize_qwen.py.
def make_ssml(text, pauses):
    chunks, cursor = [], 0
    for pause in pauses:
        at, ms = pause["after_char"], pause["ms"]
        if type(at) is not int or not cursor <= at <= len(text) or type(ms) is not int or not 50 <= ms <= 10000:
            raise ValueError("Invalid pause position/duration")
        chunks += [escape(text[cursor:at]), f'<break time="{ms}ms"/>']
        cursor = at
    chunks.append(escape(text[cursor:]))
    return "<speak>" + "".join(chunks) + "</speak>"


def same_as_source() -> bool:
    def body(src: str) -> str:
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "make_ssml")
        return ast.dump(fn)
    return body((SCORER / "synthesize_qwen.py").read_text()) == body(Path(__file__).read_text())


def _strip_pauses_and_ssml(annotated: str) -> Tuple[List[Dict[str, int]], str]:
    """Verbatim logic of build_in_car.py / build_smart_home.py / build_customer_service.py."""
    parts: List[str] = []
    pauses: List[Dict[str, int]] = []
    cursor = 0
    out_text = ""
    for m in PAUSE_TAG_RE.finditer(annotated):
        chunk = annotated[cursor:m.start()]
        out_text += chunk
        ms = int(round(float(m.group(1)) * 1000))
        if out_text and not out_text.endswith(" "):
            after_char = len(out_text)
            out_text += " "
        else:
            after_char = len(out_text)
        pauses.append({"after_char": after_char, "ms": ms})
        parts.append(escape(chunk))
        parts.append(f'<break time="{ms}ms"/> ')
        cursor = m.end()
    tail = annotated[cursor:]
    parts.append(escape(tail))
    return pauses, "<speak>" + "".join(parts) + "</speak>"


def regen(env: str, annotated: str) -> Dict[str, Any]:
    """Return user / pauses / ssml / pauses_ms exactly as the env builder would store them."""
    if env == "phone_v3":
        clean, _, raw = convert(annotated)
        ssml = make_ssml(clean, raw)
        pauses = [{"duration_s": round(p["ms"] / 1000.0, 2), "after_char": p["after_char"]} for p in raw]
        return {"user": clean, "pauses": pauses, "ssml": ssml,
                "pauses_ms": [int(round(p["duration_s"] * 1000)) for p in pauses]}
    plain, _, _ = convert(annotated)
    raw, ssml = _strip_pauses_and_ssml(annotated)
    pauses = [{"duration_s": round(p["ms"] / 1000.0, 2), "after_char": p["after_char"]} for p in raw]
    return {"user": plain, "pauses": pauses, "ssml": ssml, "pauses_ms": [p["ms"] for p in raw]}


def stored(item: Dict[str, Any]) -> Dict[str, Any]:
    xa = item["x_annotations"]
    return {"user": item["dialogue"][-1]["user"], "pauses": xa["pauses"], "ssml": xa["tts_control"]["ssml"],
            "pauses_ms": xa["tts_control"]["pauses_ms"]}


def regression(scenarios: Dict[str, Dict[str, Any]]) -> Tuple[int, List[str]]:
    """Regenerate every single-turn A1-A6 item and report the ones that differ from what is stored."""
    checked, bad = 0, []
    for sid, s in scenarios.items():
        if s["x_annotations"]["category"] in ("A7", "A8") or s["dialogue"][-1].get("segments"):
            continue
        checked += 1
        if regen(s["environment"], s["dialogue"][-1]["user_annotated"]) != stored(s):
            bad.append(sid)
    return checked, bad
