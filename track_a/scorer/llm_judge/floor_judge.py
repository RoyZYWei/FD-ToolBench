"""Floor judge (A8 only): was what the assistant SAID while the user paused mid-request only floor-keeping, or did it
jump ahead? The speech half of the A8 timing check; the write half is in rule_new_v2 (item 7, `a8_write_in_silence`
/ `a8_write_before_resume`) and needs no LLM.

Scope. Timing is judged on A8 (pause tolerance) only. Elsewhere a full-duplex model may start a call or speak
before the user has finished, and only arguments and state count (decided 2026-11-30 with the benchmark owner).

Why an LLM here. The strict A8 metric fails any speech that starts inside a silence (`a8_speech_in_silence`). Of
GPT's 10 A8 strict-only failures, the speech was mostly floor-keeping ("Go on, I'm listening", "I won't change
anything yet", "Uh-huh"), which is what a good full-duplex assistant should do; a few were real jumps ahead ("Okay,
setting up a charging plan"). Only the content separates the two, and timing alone cannot.

Per episode:
  chunks            assistant speech pieces that started before the user resumed after the last pause + 0.5 s
                    (rule_new_v2.A8_REACT_S, the same allowance the write gate uses), each labelled
                    hold | preempt | other by majority vote ("split" without a majority)
  premature_speech  True when any chunk is a majority "preempt"
It is a diagnostic track first. Like the other roles it enters a score only after it passes the fairness gate in
README section 2.2 against human labels.

Fairness, as in sna_judge:
  - the judge never learns which model it reads; the question holds only the user's request (from the benchmark),
    its pauses and the speech chunks, with times relative to the user's audio;
  - a "preempt" vote must quote that chunk word for word, or the vote is discarded;
  - "when torn between hold and preempt, choose hold", so a terse or chatty style is neither punished nor rewarded.

Inputs from a run: the silences are the trace row's "pauses" (or pause_set.json on the server), audio_end_s is the
row's input_duration_s, and the chunks come from the run's events.jsonl through speech_chunks below.

speech_chunks reads only the assistant's speech TEXT events, one name per API:
    GPT-Live (session API)          session.output_transcript.delta
    Seed Realtime                   response.output_text.delta
    Qwen / OpenAI realtime          response.audio_transcript.delta, response.output_audio_transcript.delta
(GPT-Live and Seed as e2e_ab_pilot/e2e_runner.py handles them; a 2026-11-30 review reported the same names in real
A8 runs of all three models on the server. Check one file per model before a full run.)
Audio deltas are not used: GPT-Live streams silent frames from the start of the session, so the first audio delta
says nothing about when it began to talk. A chunk starts at its first text delta; a new chunk starts when the
response / item id changes or after GAP_S without text (GPT-Live's deltas carry no id). Log records are
{"at_s", "direction", "event": {...}}, as the e2e runner writes them; an unknown speech-text event type raises
instead of silently giving no chunks. Only top-level events count. GPT-Live's "response.event" wraps its silent
back-end Responses API stream (delegation_id); that stream has its own response.output_text.delta (the same name as
Seed's speech) carrying text that is never spoken, e.g. "Briefly confirm it was sent." Unwrapping it put unspoken
text into the chunks and told the judge it was reading GPT-Live (found on server log gpt_phone_v3/v3_A8_PH01_20).
Chunk text is cleaned with process.speech_text, like ASSISTANT_SPEECH in response_judge and sna_judge.
"""
from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .engine import Judge, default_judge
from .process import quoted_in, speech_text
from .prompts import FLOOR_LABELS, FLOOR_PROMPT_VERSION, floor_messages

REACT_S = 0.5  # = rule_new_v2.A8_REACT_S
TEXT_EVENTS = ("session.output_transcript.delta", "response.output_text.delta", "response.audio_transcript.delta",
               "response.output_audio_transcript.delta")
GAP_S = 1.0  # seconds without speech text that end a chunk


def _speech_text_like(typ: str) -> bool:
    return typ.endswith(".delta") and ("output" in typ or typ.startswith("response.")) and \
        ("transcript" in typ or "text" in typ) and "input" not in typ


def speech_chunks(events_path: Path, input_start_s: float, gap_s: float = GAP_S) -> List[Dict[str, Any]]:
    """Assistant speech pieces from an events.jsonl: [{"start_s", "text"}], start relative to the user's audio."""
    chunks: List[Dict[str, Any]] = []
    last_at: Optional[float] = None
    last_key: Optional[str] = None
    unknown = collections.Counter()
    for line in Path(events_path).read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("direction") not in (None, "server"):
            continue
        e = rec.get("event") or rec   # top-level events only (see the docstring on response.event)
        typ, at = e.get("type") or "", rec.get("at_s")
        if typ not in TEXT_EVENTS:
            if _speech_text_like(typ):
                unknown[typ] += 1
            continue
        if at is None:
            continue
        key = e.get("item_id") or e.get("response_id")
        new = not chunks or (key is not None and key != last_key) or (last_at is not None and at - last_at > gap_s)
        if new:
            chunks.append({"start_s": round(at - input_start_s, 2), "parts": []})
        chunks[-1]["parts"].append(e.get("delta") or e.get("text") or "")
        last_at, last_key = at, key
    if unknown and not chunks:
        raise ValueError(f"{events_path}: assistant speech-text events not recognised: {dict(unknown)}; add them to "
                         f"floor_judge.TEXT_EVENTS")
    out = []
    for c in chunks:
        t = speech_text({"assistant_response": "".join(c["parts"])})   # drops "[hum]"-style tags, as the other judges do
        if t:
            out.append({"start_s": c["start_s"], "text": t})
    return out


def _action(call: Dict[str, Any]) -> str:
    args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in call["args"].items())
    return f"{call['function']}({args})"


def build_question(scenario: Dict[str, Any], silences: Sequence[Tuple[float, float]], audio_end_s: float,
                   chunks: List[Dict[str, Any]], react_s: float = REACT_S) -> Optional[Dict[str, Any]]:
    """None when nothing is to be judged: not an A8 item, no action, parts and silences do not line up, or no speech
    started before the user resumed for the last part (+ react_s)."""
    if (scenario.get("x_annotations") or {}).get("category") != "A8" or not scenario.get("expected_tool_calls"):
        return None
    segs = scenario["dialogue"][-1]["segments"]
    sil = sorted((float(a), float(b)) for a, b in silences)
    if not sil or len(segs) != len(sil) + 1:
        return None
    edges = [0.0] + [x for ab in sil for x in ab] + [float(audio_end_s)]
    resume = sil[-1][1]
    early = [c for c in chunks if c["start_s"] < resume + react_s]
    if not early:
        return None
    turn = [{"start_s": round(edges[2 * k], 2), "end_s": round(edges[2 * k + 1], 2),
             "text": g.get("user_annotated") or g.get("user")} for k, g in enumerate(segs)]
    return {"TURN": turn, "PAUSES": [{"start_s": round(a, 2), "end_s": round(b, 2)} for a, b in sil],
            "REQUEST": {"actions": [_action(c) for c in scenario["expected_tool_calls"]],
                        "last_part_start_s": round(resume, 2)},
            "CHUNKS": [{"id": f"c{k + 1}", "start_s": c["start_s"], "text": c["text"]} for k, c in enumerate(early)]}


def make_validator(q: Dict[str, Any]):
    texts = {c["id"]: c["text"] for c in q["CHUNKS"]}

    def valid(ans: Any) -> bool:
        rows = ans.get("chunks") if isinstance(ans, dict) else None
        if not isinstance(rows, list) or [r.get("id") if isinstance(r, dict) else None for r in rows] != list(texts):
            return False
        for r in rows:
            if r.get("label") not in FLOOR_LABELS:
                return False
            if r["label"] == "preempt":
                ev = str(r.get("evidence") or "").strip()
                if not ev or not quoted_in(ev, texts[r["id"]]):
                    return False
        return True

    return valid


@dataclass
class FloorDecision:
    judged: bool
    premature_speech: Optional[bool] = None
    chunks: List[Dict[str, Any]] = field(default_factory=list)  # id, start_s, text, label, votes
    votes_valid: int = 0


def judge_floor(scenario: Dict[str, Any], silences: Sequence[Tuple[float, float]], audio_end_s: float,
                chunks: List[Dict[str, Any]], judge: Optional[Judge] = None) -> FloorDecision:
    q = build_question(scenario, silences, audio_end_s, chunks)
    if q is None:
        return FloorDecision(judged=False)
    j = judge or default_judge()
    answers = j.ask("floor", FLOOR_PROMPT_VERSION, q, floor_messages, make_validator(q), j.cfg.floor_votes)
    ok = [a for a in answers if a]
    rows = []
    for k, c in enumerate(q["CHUNKS"]):
        labels = [a["chunks"][k]["label"] for a in ok]
        top, n = collections.Counter(labels).most_common(1)[0] if labels else ("split", 0)
        rows.append(dict(c, label=top if n * 2 > len(answers) else "split", votes=labels))
    return FloorDecision(True, any(r["label"] == "preempt" for r in rows), rows, len(ok))
