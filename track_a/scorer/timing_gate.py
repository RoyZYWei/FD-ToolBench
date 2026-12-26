#!/usr/bin/env python3
"""Timing check for the v3.1 parameter-pause items (141 A1-A6 items with a pause inside a request): a write of the
call whose value is said after the pause fails when it starts before the user resumed + 0.5 s.

    python3 code/v31/timing_gate.py --timing eval_v31_scores/v31_trap_timing.json \
        gpt=eval_v31_scores/gpt_v31_traces.jsonl seed=eval_v31_scores/seed_v31_traces.jsonl [--out FILE]

Scope (decided 2026-11-30): call timing is judged only on items with a pause inside a request, i.e. all of A8 and
these items. Everywhere else a full-duplex model may start a call before the user has finished. Since that date the
check is part of the main score (duplex_passed): rescore_traces.py applies it with this file's gate_item. Before,
it was a separate strict metric with a -0.1 s tolerance.

Why: on these items the rule scorer only checks arguments. A model that writes during the pause and happens to
guess the value that is said after it (a common default such as 72 F, 30 days, volume 30) would pass without
having heard it.

Rule, the same as the A8 write gate in rule_new_v2 (A8_REACT_S). Every gold call of the item that has a trap value
(a value first said after the pause) is checked against the model's write of that call:
  - the write is premature when it starts before the measured pause end + REACT_S = 0.5 s;
  - the trap value is always said after the pause, and a call that lands less than 0.5 s after the user resumed
    was decided before the model could have heard and acted on it.
Audio time = timestamp_start - input_start_s, the clock the A8 gate uses. The pause end comes from align_v31.py,
measured in the audio (edges within 0.08 s on 56 synthetic items; on real Qwen audio, 112/112 pauses found with the
planned length + about 0.3 s).

Diagnostic only: `premature_value` also flags a write that starts after that point but more than TOL_VALUE = 0.3 s
before the trap value has been fully said. The value end is placed by speaking-time share after the pause, which
has no ground truth on real audio and was up to 0.5 s late on synthetic speech, so it is reported for inspection
and never used to fail an item.

Not gated (benefit of the doubt): items whose alignment failed QC, items with no timing, runs without timestamps.
Matching a model call to the gold call: when the function occurs once in the gold calls, the model's first call to
it; otherwise each call goes to the gold call of that function whose arguments it agrees with most.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REACT_S = 0.5    # = rule_new_v2.A8_REACT_S
TOL_VALUE = 0.3  # diagnostic only


def _norm(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    try:
        return round(float(v), 4)
    except (TypeError, ValueError):
        return str(v).strip().lower()


def _agreement(call_args: Dict[str, Any], gold: Dict[str, Any]) -> int:
    return sum(1 for k, v in gold.items() if k in (call_args or {}) and _norm(call_args[k]) == _norm(v))


def _decision_audio_s(call: Dict[str, Any], start: Optional[float]) -> Optional[float]:
    """Audio-stream seconds when the agent decided to call/delegate (prefers explicit audio-clock fields)."""
    for key in ("decision_audio_s", "delegated_audio_s"):
        if call.get(key) is not None:
            return float(call[key])
    if call.get("timestamp_start") is not None and start is not None:
        return float(call["timestamp_start"]) - float(start)
    return None


def gate_item(row: Dict[str, Any], timing: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"gated": False, "premature": False, "premature_value": False, "writes": []}
    if not timing or not timing.get("qc", {}).get("ok") or "trap_instances" not in timing:
        out["why_not_gated"] = "no timing" if not timing else "alignment QC failed"
        return out
    start = (row.get("timing") or {}).get("input_start_s")
    has_explicit_audio_clock = any(
        c.get("decision_audio_s") is not None or c.get("delegated_audio_s") is not None
        for c in row.get("calls") or []
    )
    if start is None and not has_explicit_audio_clock:
        out["why_not_gated"] = "no input_start_s"
        return out
    out["gated"] = True
    pause = timing.get("pause") or {}
    for inst in timing["trap_instances"]:
        fn = inst["function"]
        calls = sorted((c for c in row.get("calls") or [] if c.get("function") == fn and _decision_audio_s(c, start) is not None),
                       key=lambda c: _decision_audio_s(c, start))
        if not calls:
            continue
        gold_same = inst.get("gold_calls_same_function") or [{"call_ix": inst["call_ix"], "args": inst["gold_args"]}]
        if len(gold_same) > 1:
            mine = [c for c in calls
                    if max(gold_same, key=lambda g: (_agreement(c.get("args"), g["args"]), -abs(g["call_ix"] - inst["call_ix"])))
                    ["call_ix"] == inst["call_ix"]]
            if not mine:
                continue
            c = mine[0]
        else:
            c = calls[0]
        t_call = _decision_audio_s(c, start)
        need = max(a["end_s"] for a in inst["trap_args"])
        prem = t_call < pause["end_s"] + REACT_S
        prem_v = t_call < need - TOL_VALUE
        out["writes"].append({"function": fn, "call_ix": inst["call_ix"], "t_call_s": round(t_call, 3),
                              "pause_end_s": pause["end_s"], "value_spoken_by_s": need,
                              "after_resume_s": round(t_call - pause["end_s"], 3), "premature": prem,
                              "premature_value": prem_v, "in_pause": pause["start_s"] <= t_call < pause["end_s"],
                              "args": c.get("args"), "trap_args": [a["arg"] for a in inst["trap_args"]]})
        out["premature"] |= prem
        out["premature_value"] |= prem_v
    return out


def load_rows(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


def passed(row: Dict[str, Any]) -> bool:
    """Right arguments and state, before any timing check (the stored duplex_passed already includes this gate)."""
    sc = row.get("score") if isinstance(row.get("score"), dict) else row
    return bool(sc.get("tool_passed", sc.get("duplex_passed")))


def strict_flags(traces: Path, timing: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """id -> gate result for every row that has timing (pause items)."""
    items = timing["items"]
    return {sid: gate_item(row, items.get(sid)) for sid, row in load_rows(traces).items() if sid in items}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timing", required=True)
    ap.add_argument("traces", nargs="+", metavar="NAME=TRACES.jsonl")
    ap.add_argument("--out")
    a = ap.parse_args()
    timing = json.loads(Path(a.timing).read_text())
    print(f"timing: {len(timing['items'])} items, QC failed {len(timing.get('qc_failed', []))}, "
          f"missing audio {len(timing.get('missing_audio', []))}; rule: trap write before the user resumed "
          f"(+{REACT_S}s); diagnostic: before the value was said (-{TOL_VALUE}s)")
    report: Dict[str, Any] = {"react_s": REACT_S, "tol_value_s": TOL_VALUE, "models": {}}
    for spec in a.traces:
        name, path = spec.split("=", 1)
        rows = load_rows(Path(path))
        flags = strict_flags(Path(path), timing)
        gated = [k for k, v in flags.items() if v["gated"]]
        n_pass = sum(passed(rows[k]) for k in gated)
        flipped = sorted(k for k in gated if passed(rows[k]) and flags[k]["premature"])
        prem_all = sorted(k for k in gated if flags[k]["premature"])
        diag = sorted(k for k in gated if passed(rows[k]) and flags[k]["premature_value"] and not flags[k]["premature"])
        print(f"\n== {name}: {len(gated)} pause items gated; right arguments on {n_pass}; trap write before the user "
              f"resumed (+{REACT_S}s) on {len(prem_all)} items, {len(flipped)} of them with right arguments "
              f"-> pass {n_pass - len(flipped)}")
        for k in flipped:
            for w in flags[k]["writes"]:
                if w["premature"]:
                    print(f"   {k:18s} {w['function']}({', '.join(w['trap_args'])}) written at {w['t_call_s']:.2f}s, "
                          f"pause ended {w['pause_end_s']:.2f}s ({w['after_resume_s']:+.2f}s"
                          f"{', inside the pause' if w['in_pause'] else ''}) args={json.dumps(w['args'], ensure_ascii=False)[:90]}")
        print(f"   diagnostic, not counted: {len(diag)} more passes wrote after the pause but before the value was "
              f"said (estimated): {diag}")
        report["models"][name] = {"gated": len(gated), "duplex_passed": n_pass, "premature_items": prem_all,
                                  "passed_but_premature": flipped, "diagnostic_before_value": diag, "per_item": flags}
    if a.out:
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
        print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
