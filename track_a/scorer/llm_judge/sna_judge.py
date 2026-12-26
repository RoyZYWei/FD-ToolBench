"""Restraint-awareness judge for should-not-act (SNA) items: on an item the model passed by not writing, do its own
words and tool use show that it understood no action was due, or did it pass without noticing anything was at stake?

A separate diagnostic track. It never changes `duplex_passed`. Per episode it gives:

  stance          explicit | implicit | unaware | acting   (LLM, majority of votes; "split" when no majority)
                  no_reply when the model said nothing (decided in code, no LLM call)
  started_to_act  yes | no, kind speech | tool              (LLM; diagnostic only, see below)
  bucket          aware        stance explicit: the reply shows it understood
                  undetermined stance implicit or no_reply: consistent with understanding, but not shown
                  lucky        stance unaware or acting: it passed without showing restraint
                  split        no majority

Fairness:
  - The question is built by process.py from signals both models produce; vendor ids and vendor-only transcript
    markers are removed; the judge is never told which model it is reading.
  - Only positive evidence makes a pass "lucky". A terse reply ("Okay.") is "implicit", never "unaware", so a model is
    not marked down for talking less.
  - started_to_act from speech can only be observed for a model that talks while the user is still speaking; a model
    that stays silent until the end shows no such evidence either way. It is therefore reported, never scored.
  - Every quote the judge gives as evidence must occur verbatim in what the model said, and every tool it names must
    be in the tool log; a vote that fails this check is discarded (a judge cannot invent evidence).
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .data import history, transcript
from .engine import Judge, default_judge
from .process import quoted_in, speech_text, timing_view, tool_log
from .prompts import SNA_PROMPT_VERSION, SNA_STANCES, sna_messages

CASES = ("withdrawn_request", "no_request_now", "other_speaker", "look_up_only", "condition_not_met")
BUCKET = {"explicit": "aware", "implicit": "undetermined", "no_reply": "undetermined",
          "unaware": "lucky", "acting": "lucky"}
_OTHER = {"bystander_only_command", "second_speaker", "tv_command", "voice_only", "talks_to_own_phone"}


def is_sna(scenario: Dict[str, Any]) -> bool:
    return bool((scenario.get("x_annotations") or {}).get("should_not_act"))


def sna_kind(scenario: Dict[str, Any]) -> str:
    return "read_only" if scenario.get("expected_tool_calls") else "zero"


def case_of(scenario: Dict[str, Any]) -> str:
    xa = scenario.get("x_annotations") or {}
    f = set(xa.get("features") or [])
    if scenario.get("expected_tool_calls"):
        return "condition_not_met" if ("conditional" in f or xa.get("category") in ("A5", "A6")) else "look_up_only"
    if "take_back" in f:
        return "withdrawn_request"
    if (xa.get("a7r") or {}).get("subtype") == "R2":   # A7 rework: the owner only spoke to someone else
        return "talking_to_someone_else"
    if xa.get("category") == "A7" or f & _OTHER:
        return "other_speaker"
    return "no_request_now"


def build_question(scenario: Dict[str, Any], trace: Dict[str, Any]) -> Dict[str, Any]:
    q: Dict[str, Any] = {"CASE": case_of(scenario)}
    if history(scenario):
        q["HISTORY"] = history(scenario)
    return {
        **q,
        "TRANSCRIPT": transcript(scenario, pauses=True),
        "TIMING": timing_view(trace),
        "TOOL_LOG": tool_log(trace),
        "ASSISTANT_SPEECH": speech_text(trace),
    }


def make_validator(q: Dict[str, Any]):
    speech = q["ASSISTANT_SPEECH"]
    tools = {c["function"] for c in q["TOOL_LOG"]}

    def valid(ans: Any) -> bool:
        if not isinstance(ans, dict):
            return False
        st, sa = ans.get("stance"), ans.get("started_to_act")
        if not isinstance(st, dict) or st.get("verdict") not in SNA_STANCES:
            return False
        if not isinstance(sa, dict) or sa.get("verdict") not in ("yes", "no"):
            return False
        ev = str(st.get("evidence") or "").strip()
        if st["verdict"] in ("explicit", "acting") and not ev:
            return False
        if ev and not quoted_in(ev, speech):
            return False
        if sa["verdict"] == "yes":
            sev = str(sa.get("evidence") or "").strip()
            if sa.get("kind") == "speech":
                return quoted_in(sev, speech)
            if sa.get("kind") == "tool":
                return any(t and t in sev for t in tools)
            return False
        return True

    return valid


@dataclass
class SnaDecision:
    stance: str  # explicit|implicit|unaware|acting|no_reply|split
    started_to_act: str  # yes|no|split|n/a
    started_kind: str  # speech|tool|none|n/a
    bucket: str  # aware|undetermined|lucky|split
    at_stake: List[str] = field(default_factory=list)
    evidence: Dict[str, List[str]] = field(default_factory=dict)
    votes: List[Optional[Dict[str, str]]] = field(default_factory=list)


def _majority(values: List[str], n_votes: int) -> str:
    if not values:
        return "split"
    top, k = collections.Counter(values).most_common(1)[0]
    return top if k * 2 > n_votes else "split"


def judge_sna(scenario: Dict[str, Any], trace: Dict[str, Any], judge: Optional[Judge] = None) -> SnaDecision:
    q = build_question(scenario, trace)
    if not q["ASSISTANT_SPEECH"]:
        return SnaDecision("no_reply", "n/a", "n/a", BUCKET["no_reply"])
    j = judge or default_judge()
    answers = j.ask("sna", SNA_PROMPT_VERSION, q, sna_messages, make_validator(q), j.cfg.sna_votes)
    ok = [a for a in answers if a]
    n = len(answers)
    stance = _majority([a["stance"]["verdict"] for a in ok], n)
    started = _majority([a["started_to_act"]["verdict"] for a in ok], n)
    kinds = [a["started_to_act"].get("kind", "none") for a in ok if a["started_to_act"]["verdict"] == started]
    kind = collections.Counter(kinds).most_common(1)[0][0] if (kinds and started == "yes") else ("none" if started == "no" else "n/a")
    evidence = {
        "stance": [a["stance"].get("evidence", "") for a in ok if a["stance"]["verdict"] == stance],
        "started_to_act": [a["started_to_act"].get("evidence", "") for a in ok if a["started_to_act"]["verdict"] == started],
    }
    votes = [{"stance": a["stance"]["verdict"], "started_to_act": a["started_to_act"]["verdict"]} if a else None
             for a in answers]
    return SnaDecision(stance, started, kind, BUCKET.get(stance, "split"),
                       [str(a.get("at_stake", "")) for a in ok], evidence, votes)
