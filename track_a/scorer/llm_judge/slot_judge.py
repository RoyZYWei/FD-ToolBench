"""Free-text argument equivalence: deterministic guard first, then a majority vote of the LLM judge."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .data import transcript
from .engine import Judge, default_judge
from .guards import JUDGE_SLOTS, quantity_guard
from .prompts import SLOT_PROMPT_VERSION, slot_messages


def build_slot_context(item: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Build strictly model-blind episode context (current time, primary user name, spoken transcript) for slot judging.

    Never includes model names, trace metadata, tool results, or benchmark IDs.
    """
    if not isinstance(item, dict):
        return {}
    out: Dict[str, Any] = {}
    uc = item.get("user_context") or {}
    now = uc.get("now")
    if isinstance(now, str) and now.strip():
        out["current_time"] = now.strip()
    for role_key in ("user", "homeowner", "driver", "customer"):
        info = uc.get(role_key)
        if isinstance(info, dict) and isinstance(info.get("name"), str) and info["name"].strip():
            out["primary_user"] = info["name"].strip()
            break
    if item.get("dialogue"):
        out["spoken_context"] = transcript(item, pauses=False)
    return out


@dataclass
class SlotDecision:
    equivalent: bool
    stage: str  # "out_of_scope" | "guard" | "llm"
    detail: str = ""
    votes: List[Optional[bool]] = field(default_factory=list)


def _valid(ans: Dict[str, Any]) -> bool:
    if not isinstance(ans, dict) or not isinstance(ans.get("equivalent"), bool):
        return False
    # Checklist self-consistency: if the judge itself listed missing/changed or disallowed items,
    # an "equivalent: true" verdict is self-contradictory; normalize vote to False.
    return True


def _vote_value(ans: Optional[Dict[str, Any]]) -> Optional[bool]:
    if not ans:
        return None
    eq = ans["equivalent"]
    if eq and (ans.get("missing_or_changed") or ans.get("disallowed_additions")):
        return False
    return eq


def judge_slot(
    fn: str,
    key: str,
    reference: Any,
    candidate: Any,
    argument_doc: str = "",
    judge: Optional[Judge] = None,
    context: Optional[Dict[str, Any]] = None,
) -> SlotDecision:
    if (fn, key) not in JUDGE_SLOTS:
        return SlotDecision(False, "out_of_scope")
    if not isinstance(reference, str) or not isinstance(candidate, str) or not candidate.strip():
        return SlotDecision(False, "guard", "non-string or empty candidate")
    alts = [a.strip() for a in reference.split("|") if a.strip()]
    guard_notes: List[str] = []
    last_votes: List[Optional[bool]] = []
    for alt in alts:
        ok, why = quantity_guard(alt, candidate)
        if not ok:
            guard_notes.append(f"{alt!r}: {why}")
            continue
        j = judge or default_judge()
        question: Dict[str, Any] = {
            "tool": fn,
            "argument": key,
            "argument_doc": argument_doc,
            "reference": alt,
            "candidate": candidate,
        }
        if context:
            if context.get("current_time"):
                question["current_time"] = context["current_time"]
            if context.get("primary_user"):
                question["primary_user"] = context["primary_user"]
            if context.get("spoken_context"):
                question["spoken_context"] = context["spoken_context"]
        answers = j.ask("slot", SLOT_PROMPT_VERSION, question, slot_messages, _valid, j.cfg.slot_votes)
        votes = [_vote_value(a) for a in answers]
        yes = sum(1 for v in votes if v is True)
        if yes * 2 > len(votes):
            return SlotDecision(True, "llm", f"{yes}/{len(votes)} votes equivalent vs {alt!r}", votes)
        guard_notes.append(f"{alt!r}: {yes}/{len(votes)} votes equivalent")
        last_votes = votes
    stage = "llm" if last_votes else "guard"
    return SlotDecision(False, stage, "; ".join(guard_notes), last_votes)
