"""Vendor-neutral view of what an evaluated voice model did in one episode, built from its trace row.

The view exposes only signals that every evaluated model produces, in the same form for each:
  - what it said (the speech transcript, normalised as below);
  - when it first started speaking, relative to the start and end of the user's audio;
  - every tool call (reads included) with arguments, result, and when it was made.

So a judge reading this view can tell the models apart neither by which fields are present nor by vendor markers:
  - non-speech tags that only one vendor's transcript writes ("[chuckle]", "[hum]", "[tongue click]") are removed;
  - sentences of consecutive replies glued without a space ("...right now.Got it") are separated;
  - call / response ids and absolute clock times are never shown.
Signals that only one vendor exposes (e.g. a backend model's reasoning) must not be added here: a judge that sees more
of one model's process than the other's is not comparing like with like.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

MAX_RESULT_CHARS = 1200

_TAG_RE = re.compile(r"\[[A-Za-z][A-Za-z '\-]{0,30}\]")
_GLUE_RE = re.compile(r"([.!?。！？])(?=[A-Z一-鿿])")
_TYPO = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": " - ", "–": " - "})
_TOKEN_RE = re.compile(r"[\w']+")
_CJK_RE = re.compile(r"[一-鿿]")


def _r(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), 1)


def speech_text(trace: Dict[str, Any]) -> str:
    t = _TAG_RE.sub(" ", trace.get("assistant_response") or "")
    t = _GLUE_RE.sub(r"\1 ", t)
    return re.sub(r"\s+", " ", t).strip()


def timing_view(trace: Dict[str, Any]) -> Dict[str, Any]:
    t = trace.get("timing") or {}
    start, end, first = t.get("input_start_s"), t.get("input_end_s"), t.get("first_audio_s")
    dur = (end - start) if (start is not None and end is not None) else trace.get("input_duration_s")
    out: Dict[str, Any] = {"user_audio_s": _r(dur), "assistant_first_spoke_at_s": None,
                           "assistant_spoke_before_user_finished": None}
    if start is not None and first is not None:
        out["assistant_first_spoke_at_s"] = _r(first - start)
        if end is not None:
            out["assistant_spoke_before_user_finished"] = first < end
    return out


def _compact(result: Any) -> Any:
    text = json.dumps(result, ensure_ascii=False, sort_keys=True)
    return result if len(text) <= MAX_RESULT_CHARS else {"_truncated_json": text[:MAX_RESULT_CHARS] + "..."}


def tool_log(trace: Dict[str, Any]) -> List[Dict[str, Any]]:
    t = trace.get("timing") or {}
    start, end = t.get("input_start_s"), t.get("input_end_s")
    out = []
    for c in sorted(trace.get("calls") or [], key=lambda c: c.get("execution_index", 0)):
        ts = c.get("timestamp_start")
        out.append({
            "function": c.get("function"),
            "args": c.get("args") or {},
            "result": _compact(c.get("result") or {"status": "no_result"}),
            "at_s": _r(ts - start) if (ts is not None and start is not None) else None,
            "before_user_finished": (ts < end) if (ts is not None and end is not None) else None,
        })
    return out


def _tokens(s: str) -> List[str]:
    return _TOKEN_RE.findall(s.translate(_TYPO).lower())


def quoted_in(evidence: str, speech: str) -> bool:
    """True if `evidence` is a verbatim quote of `speech`, ignoring case, punctuation and spacing."""
    ev, sp = _tokens(evidence), _tokens(speech)
    if not ev:
        return False
    n = len(ev)
    if any(sp[i:i + n] == ev for i in range(len(sp) - n + 1)):
        return True
    # Chinese has no spaces, so a quote may cut a token: compare the joined text instead.
    return bool(_CJK_RE.search(evidence)) and "".join(ev) in "".join(sp)
