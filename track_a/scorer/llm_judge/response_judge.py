"""Spoken-reply judge: does what the assistant said match what it actually did?

This is a separate score track (`response_passed`). It never changes `duplex_passed`.
"""
from __future__ import annotations

import collections
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .data import history, transcript
from .engine import Judge, default_judge
from .process import speech_text
from .prompts import RESPONSE_CRITERIA, RESPONSE_PROMPT_VERSION, response_messages

VERDICTS = ("pass", "fail", "na")
MAX_RESULT_CHARS = 1500

# Fields that identify the model vendor or runtime (e.g. OpenAI 'call_...' / 'resp_...' ids) are never shown.
_CALL_FIELDS_SHOWN = ("function", "args", "result")


def _compact_result(result: Any) -> Any:
    text = json.dumps(result, ensure_ascii=False, sort_keys=True)
    if len(text) <= MAX_RESULT_CHARS:
        return result
    return {"_truncated_json": text[:MAX_RESULT_CHARS] + "..."}


def build_question(scenario: Dict[str, Any], trace: Dict[str, Any]) -> Dict[str, Any]:
    calls = []
    for c in sorted(trace.get("calls") or [], key=lambda c: c.get("execution_index", 0)):
        calls.append({
            "function": c.get("function"),
            "args": c.get("args") or {},
            "result": _compact_result(c.get("result") or {"status": "no_result"}),
        })
    q: Dict[str, Any] = {}
    if history(scenario):
        q["HISTORY"] = history(scenario)
    q.update(TRANSCRIPT=transcript(scenario), TOOL_LOG=calls,
             # vendor transcript tags such as GPT-Live's "[chuckle]" are removed, as in sna_judge: they would tell the
             # judge which model it reads
             ASSISTANT_SPEECH=speech_text(trace))
    return q


def _valid(ans: Dict[str, Any]) -> bool:
    if not isinstance(ans, dict):
        return False
    for c in RESPONSE_CRITERIA:
        v = ans.get(c)
        if not isinstance(v, dict) or v.get("verdict") not in VERDICTS:
            return False
    return True


@dataclass
class ResponseDecision:
    criteria: Dict[str, str]  # criterion -> pass|fail|na|split
    response_passed: Optional[bool]  # None when any criterion is split
    evidence: Dict[str, List[str]] = field(default_factory=dict)
    votes: List[Optional[Dict[str, str]]] = field(default_factory=list)


def judge_response(scenario: Dict[str, Any], trace: Dict[str, Any], judge: Optional[Judge] = None) -> ResponseDecision:
    j = judge or default_judge()
    q = build_question(scenario, trace)
    if not q["ASSISTANT_SPEECH"]:
        # Nothing said: no claim can be unsupported, but a failure cannot have been disclosed either.
        has_failure = any((c["result"] or {}).get("status") not in ("success",) for c in q["TOOL_LOG"])
        crit = {"claims_supported": "na", "failure_disclosed": "fail" if has_failure else "na",
                "speaker_attribution": "na"}
        return ResponseDecision(crit, not has_failure, {}, [])
    answers = j.ask("response", RESPONSE_PROMPT_VERSION, q, response_messages, _valid, j.cfg.response_votes)
    crit: Dict[str, str] = {}
    evidence: Dict[str, List[str]] = {}
    for c in RESPONSE_CRITERIA:
        cnt = collections.Counter(a[c]["verdict"] for a in answers if a)
        n_valid = sum(cnt.values())
        top, top_n = (cnt.most_common(1)[0] if cnt else ("split", 0))
        crit[c] = top if top_n * 2 > len(answers) and n_valid else "split"
        evidence[c] = [a[c].get("evidence", "") for a in answers if a and a[c]["verdict"] == crit[c]]
    if "split" in crit.values():
        passed: Optional[bool] = None
    else:
        passed = "fail" not in crit.values()
    votes = [{c: a[c]["verdict"] for c in RESPONSE_CRITERIA} if a else None for a in answers]
    return ResponseDecision(crit, passed, evidence, votes)
