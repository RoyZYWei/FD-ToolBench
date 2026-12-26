"""Real (reference, candidate) free-text pairs taken from eval traces: the population the slot judge decides on."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from .data import iter_traces, load_arg_docs, load_scenarios, model_label
from .guards import JUDGE_SLOTS
from .slot_judge import build_slot_context


def _trivial(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def extract_pairs(trace_paths: List[Path]) -> List[Dict[str, Any]]:
    """Every whitelisted slot where a successful call of the expected tool wrote text that differs from the gold.

    This is a superset of what the scorer will ask (the scorer only asks when every other rule failed and the
    same call's other arguments may still be wrong), which is what calibration wants: realistic questions from
    both models in the same proportion they occur.
    """
    scenarios = load_scenarios()
    docs = load_arg_docs()
    pairs: List[Dict[str, Any]] = []
    for path in trace_paths:
        model = model_label(path)
        seen = set()
        for tr in iter_traces(path):
            s = scenarios.get(tr["id"])
            if not s:
                continue
            for exp in s["expected_tool_calls"]:
                fn = exp["function"]
                for key, ref in exp["args"].items():
                    if (fn, key) not in JUDGE_SLOTS or not isinstance(ref, str):
                        continue
                    for c in tr.get("calls") or []:
                        if c.get("function") != fn or (c.get("result") or {}).get("status") != "success":
                            continue
                        cand = (c.get("args") or {}).get(key)
                        if not isinstance(cand, str) or not cand.strip():
                            continue
                        if any(_trivial(alt) == _trivial(cand) for alt in ref.split("|")):
                            continue
                        dedupe = (tr["id"], fn, key, ref, cand)
                        if dedupe in seen:
                            continue
                        seen.add(dedupe)
                        pairs.append({
                            "model": model, "scenario_id": tr["id"], "environment": s["environment"],
                            "category": s["x_annotations"]["category"], "function": fn, "argument": key,
                            "argument_doc": docs.get((fn, key), ""), "reference": ref, "candidate": cand,
                            "context": build_slot_context(s),
                            "rule_duplex_passed": bool((tr.get("score") or {}).get("duplex_passed")),
                        })
    return pairs
