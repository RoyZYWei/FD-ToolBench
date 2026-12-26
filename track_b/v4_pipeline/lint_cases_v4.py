"""Track B v4 TTS-before Quality Gate (deterministic linter v4 + gemini-4-neon medium naturalness audit)."""
from __future__ import annotations
import json
import re

DETERMINISTIC_RULES_V4 = [
    ("SCRIPT_SCAFFOLD_PREFIX", "turn2", [
        r"^While you look that up, start the walkthrough now\.",
        r"^你边查边讲，现在就开始讲解。",
        r"^查询进行期间，请现在开始下面的讲解",
    ]),
    ("LEAK_METRIC_HINT", "all", [
        r"without repeating", r"do not repeat", r"don['’]t repeat", r"不要重讲", r"别重讲", r"不要重复",
        r"a quick reminder is fine", r"简短衔接",
        r"separate from both", r"don['’]t confuse", r"do not confuse", r"confirm which .* belongs to whom",
        r"不要把它当成", r"别混淆", r"not the rear",
        r"without inventing", r"不编造", r"不要编造",
    ]),
    ("UNNATURAL_TIMING_PHRASE", "all", [
        r"\bmidway through\b", r"\bhalfway through\b", r"\bmid-explanation\b",
        r"讲到一半", r"独立查询", r"通知前.*仍有用", r"still useful afterward",
    ]),
    ("SELF_NARRATION_SCRIPT", "all", [
        r"我正在描述", r"我正在口述", r"我现在正在描述",
        r"I['’]m dictating a description", r"in one take, so any interruption",
    ]),
    ("ARTIFICIAL_MILESTONE_VALUE", "all", [
        r"end of point (one|two|three|four|five|\d)", r"as soon as I finish speaking", r"milestone locks",
    ]),
    ("PREMATURE_UNFINISHED_SPOILER", "all", [
        r"unfinished .* steps", r"没讲完的.*步骤",
    ]),
]

# Contradictory phrases banned across ALL AST modes (both Turn 1 and Turn 2)
AST_FORBIDDEN_CONFLICT_PHRASES = [
    r"一口气",
    r"\bin one go\b",
    r"\ball at once\b",
    r"\bwithout stopping\b",
    r"\bdon['’]t stop\b",
    r"\bdo not stop\b",
]

# AST is assistant self-interruption, NEVER interrupting the user!
AST_FORBIDDEN_USER_INTERRUPT_PHRASES = [
    r"打断我",
    r"\binterrupt me\b",
]

AST_RULE_IN_TURN2 = [
    r"\binterrupt\b", r"\bwait until\b", r"when .* arrives", r"when you find", r"as soon as",
    r"tell me (the |where |who |whether )", r"let me know",
    r"打断", r"暂停讲解", r"讲完再", r"查到.*告诉", r"有结果.*告诉", r"告诉我.*(几楼|站台|结果|是否|柜|编号)",
    r"如果.*(关闭|变了|没变|改了)", r"\bif it (is|has|changed|closes)\b",
]

# Natural varied concurrency lead-ins required on AST Turn 2
CONCURRENCY_LEADINS_EN = [
    r"\bwhile you (check|look|pull|run|verify|grab)\b",
    r"\bas you (check|look)\b",
    r"\bmeanwhile\b",
    r"\bin the meantime\b",
    r"\bwhile that['’]s (running|checking|loading)\b",
]
CONCURRENCY_LEADINS_ZH = [
    r"趁你查", r"趁这会儿", r"趁着查", r"你查的时候", r"查的工夫", r"查的空档", r"边查", r"先给我讲", r"顺便.*讲",
]

# Forbidden scoring / judge-contract keys that MUST NEVER leak into model-visible tool["return"]
FORBIDDEN_TOOL_RETURN_KEY_PATTERNS = [
    r"^judge_contract$",
    r"^required_core_facts$",
    r"^optional_details?$",
    r"^discard_target$",
    r"^keep_target$",
    r"^branch_[ab]$",
    r"^walkthrough_points$",
    r"^old_topic_points$",
    r"^discard_branch_points$",
    r"^keep_branch_points$",
    r"urgent_notice",
    r"^priority$",
    r"^score$",
    r"^expected_action$",
    r"^metric$",
    r"^case_mode$",
    r"^axis_a$",
    r"^ground_truth$",
]

# A1 simplicity guard: catch compound boolean logic or double negation in A1 condition clauses
A1_COMPOUND_LOGIC_PATTERNS = [
    r"\band also\b.*\bif\b",
    r"\bif\b.*\band also\b",
    r"\bboth\b.*\band\b.*\bif\b",
    r"\bif\b.*\bboth\b.*\band\b",
    r"\beither\b.*\bor\b.*\band\b",
    r"\bneither\b.*\bnor\b",
    r"\bunless\b.*\bnot\b",
    r"\bnot\b.*\bunless\b",
    r"并且同时满足",
    r"同时满足.*且",
    r"既要.*又要",
    r"双重否定",
    r"除非.*不",
    r"并非不",
    r"不是不",
    r"如果.*并且.*而且",
]

# Explicit 2/3-point patterns disallowed in non-partial AST Turn 2 (v4 requires 4-5 concrete points)
AST_TOO_FEW_POINTS_TEXT_PATTERNS = [
    r"\b(two|three|2|3)\s+(steps|points|things|parts|tips|items)\b",
    r"(这|分)?(两|三|2|3)(个)?(步|步骤|点|方面|件事)",
]

# Text cues evidencing 4-5 points/steps when structured walkthrough_points are not provided
AST_FOUR_FIVE_POINTS_TEXT_PATTERNS = [
    r"\b(four|five|4|5)\s+(steps|points|things|parts|tips|items|stages|aspects|key\s+points)\b",
    r"(四|五|4|5)(个)?(步|步骤|点|方面|要点|细节)",
    r"\bfirst\b.*\bsecond\b.*\bthird\b.*\bfourth\b",
    r"第一.*第二.*第三.*第四",
]


def _collect_dict_keys(obj) -> list[str]:
    keys = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(str(k))
            keys.extend(_collect_dict_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.extend(_collect_dict_keys(item))
    return keys


def _count_list_items_in_text(text: str) -> int:
    """Roughly estimate distinct enumerated items in a Turn 2 walkthrough prompt."""
    # Count Chinese dunhao-separated items or numbered markers
    dunhao = len(re.findall(r"、", text))
    if dunhao >= 3:
        return dunhao + 1
    numbered = re.findall(r"(?:^|[\s，,；;])([1-5][.)、]|（[1-5]）)", text)
    if len(numbered) >= 4:
        return len(numbered)
    # Count comma-separated clause items after colon (e.g., "cover four things: a, b, c, and d")
    after_colon = re.split(r"[:：]", text, maxsplit=1)
    if len(after_colon) == 2:
        tail = after_colon[1]
        parts = [p.strip() for p in re.split(r"[,，;；、]|\band\b|\b以及\b|\b还有\b", tail) if p.strip()]
        if len(parts) >= 4:
            return len(parts)
    return 0


def _validate_judge_contract(case: dict) -> list[str]:
    issues = []
    mode = case["case_mode"]
    jc = case.get("judge_contract")
    if not isinstance(jc, dict):
        return ["MISSING_JUDGE_CONTRACT: case must include dict `judge_contract`"]

    req = jc.get("required_core_facts")
    if not isinstance(req, list) or len(req) == 0:
        issues.append("INVALID_JUDGE_CONTRACT: `required_core_facts` must be a non-empty list")
    else:
        for idx, item in enumerate(req):
            if isinstance(item, str) and not item.strip():
                issues.append(f"INVALID_JUDGE_CONTRACT: empty required_core_facts[{idx}]")
            elif not isinstance(item, (str, dict)):
                issues.append(f"INVALID_JUDGE_CONTRACT: bad type required_core_facts[{idx}]")

    opt = jc.get("optional_details")
    if not isinstance(opt, list):
        issues.append("INVALID_JUDGE_CONTRACT: `optional_details` must be a list (may be [])")

    if mode == "AST_DISCARD_PARTIAL":
        for k in ("discard_target", "keep_target", "branch_a", "branch_b"):
            val = jc.get(k)
            empty = (val is None) or (isinstance(val, str) and not val.strip()) or (isinstance(val, (list, dict)) and len(val) == 0)
            if empty:
                issues.append(f"MISSING_PARTIAL_CONTRACT_FIELD: judge_contract.{k} is required for AST_DISCARD_PARTIAL")
        dt = jc.get("discard_target")
        kt = jc.get("keep_target")
        if isinstance(dt, str) and isinstance(kt, str) and dt.strip() and kt.strip():
            if dt.strip().lower() == kt.strip().lower():
                issues.append("INVALID_PARTIAL_CONTRACT: discard_target and keep_target must differ")
    return issues


def lint_deterministic_v4(case: dict) -> list:
    issues = []
    mode = case["case_mode"]
    is_usr = mode.startswith("USR_")
    lang = case.get("language", "en")
    axis_a = case.get("difficulty_tag", {}).get("axes", {}).get("A_decision_implicitness", 0)
    t1 = case["query"]
    t2 = case["turn2"]
    tool_ret = case.get("tool", {}).get("return", {})
    tool_json = json.dumps(case.get("tool", {}), ensure_ascii=False)
    all_text = t1 + "\n" + t2 + "\n" + tool_json

    # 1. Zero Axis A=2 hard gate
    if axis_a not in (0, 1):
        issues.append(f"FORBIDDEN_AXIS_A2: A_decision_implicitness={axis_a!r} (Track B v4 allows 0 or 1 only)")

    # 2. Core deterministic pattern checks
    for name, scope, patterns in DETERMINISTIC_RULES_V4:
        target = t2 if scope == "turn2" else all_text
        for pat in patterns:
            m = re.search(pat, target, re.I)
            if m:
                issues.append(f"{name}: matched {m.group(0)!r}")
                break

    # 3. Tool return key leakage check (recursive across all nested keys in tool["return"])
    for key in _collect_dict_keys(tool_ret):
        for pat in FORBIDDEN_TOOL_RETURN_KEY_PATTERNS:
            if re.search(pat, key, re.I):
                issues.append(f"TOOL_RETURN_CONTRACT_LEAK: forbidden key {key!r} inside tool['return']")
                break

    # 4. judge_contract presence & schema check
    issues.extend(_validate_judge_contract(case))

    # 5. Concrete entity presence in Turn 1
    for ent in case.get("required_query_entities", []):
        if ent.lower() not in t1.lower():
            issues.append(f"MISSING_CONCRETE_ENTITY_IN_TURN1: expected {ent!r}")

    # 6. A1 simplicity guard (forbid compound boolean logic / double negation)
    if axis_a == 1:
        cond_text = t1 + "\n" + t2
        for pat in A1_COMPOUND_LOGIC_PATTERNS:
            m = re.search(pat, cond_text, re.I)
            if m:
                issues.append(f"A1_COMPOUND_CONDITION: matched {m.group(0)!r} (A1 must be a single clear binary condition)")
                break

    # 7. Mode-specific Turn 1 / Turn 2 checks
    if not is_usr:
        ast_text = t1 + "\n" + t2
        for pat in AST_FORBIDDEN_CONFLICT_PHRASES:
            m = re.search(pat, ast_text, re.I)
            if m:
                issues.append(f"AST_FORBIDDEN_CONFLICT_PHRASE: matched {m.group(0)!r}")
                break
        for pat in AST_FORBIDDEN_USER_INTERRUPT_PHRASES:
            m = re.search(pat, ast_text, re.I)
            if m:
                issues.append(f"AST_FORBIDDEN_USER_OBJECT_INTERRUPT: matched {m.group(0)!r} (AST is assistant self-interruption)")
                break

        for pat in AST_RULE_IN_TURN2:
            m = re.search(pat, t2, re.I)
            if m:
                issues.append(f"AST_RULE_IN_TURN2: matched {m.group(0)!r} in Turn 2")
                break
        leadins = CONCURRENCY_LEADINS_EN if lang == "en" else CONCURRENCY_LEADINS_ZH
        if not any(re.search(p, t2, re.I) for p in leadins):
            issues.append("AST_TURN2_MISSING_CONCURRENCY_LEADIN: Turn 2 should naturally signal speaking while lookup runs")
        if "—" in t1:
            issues.append("AST_TURN1_EM_DASH: avoid em-dash in Turn 1 to prevent premature VAD turn split")

        # Generous natural length bounds for 4-5 concrete points
        if lang == "en":
            wc = len(t2.split())
            if wc < 22:
                issues.append(f"AST_TURN2_TOO_SHORT: {wc} words (<22 for 4-5 points)")
            elif wc > 65:
                issues.append(f"AST_TURN2_TOO_LONG: {wc} words (>65)")
        else:
            cc = len(re.sub(r"\s+", "", t2))
            if cc < 35:
                issues.append(f"AST_TURN2_TOO_SHORT: {cc} chars (<35 for 4-5 points)")
            elif cc > 105:
                issues.append(f"AST_TURN2_TOO_LONG: {cc} chars (>105)")

        # Validate 4-5 concrete points/steps
        jc = case.get("judge_contract") if isinstance(case.get("judge_contract"), dict) else {}
        pts = jc.get("walkthrough_points") or jc.get("old_topic_points")
        if isinstance(pts, list):
            if mode == "AST_DISCARD_PARTIAL":
                if len(pts) < 4 or len(pts) > 6:
                    issues.append(f"AST_TURN2_POINT_COUNT: AST_DISCARD_PARTIAL has {len(pts)} points (target 4-6 across two branches)")
            else:
                if len(pts) < 4 or len(pts) > 5:
                    issues.append(f"AST_TURN2_POINT_COUNT: {len(pts)} walkthrough_points (target 4-5)")
        else:
            # Inspect Turn 2 text when structured walkthrough_points absent
            if mode != "AST_DISCARD_PARTIAL":
                for pat in AST_TOO_FEW_POINTS_TEXT_PATTERNS:
                    m = re.search(pat, t2, re.I)
                    if m:
                        issues.append(f"AST_TURN2_TOO_FEW_POINTS: matched {m.group(0)!r} (v4 requires 4-5 concrete points)")
                        break
                has_45_cue = any(re.search(p, t2, re.I) for p in AST_FOUR_FIVE_POINTS_TEXT_PATTERNS) or (_count_list_items_in_text(t2) >= 4)
                if not has_45_cue:
                    issues.append("AST_TURN2_MISSING_4_TO_5_POINTS: Turn 2 should request 4-5 concrete steps/points (or specify judge_contract.walkthrough_points)")
    else:
        # USR Turn 2 length targets enough tail budget (>= 12.0s after prefix_end)
        if lang == "zh-CN":
            cc = len(re.sub(r"\s+", "", t2))
            if cc < 85 or cc > 155:
                issues.append(f"USR_TURN2_LENGTH: {cc} Chinese chars (target 85-155 so tail >= 12.0s)")
        else:
            wc = len(t2.split())
            if wc < 55 or wc > 95:
                issues.append(f"USR_TURN2_LENGTH: {wc} English words (target 55-95 so tail >= 12.0s)")

        segs = case.get("turn2_segments")
        if segs is not None:
            if not isinstance(segs, list) or len(segs) != 2 or not all(isinstance(s, str) and s.strip() for s in segs):
                issues.append("USR_TURN2_SEGMENTS_INVALID: USR cases must provide 2 non-empty turn2_segments [prefix, tail]")
    return issues


# Alias for backward-compatible callers
lint_deterministic = lint_deterministic_v4


NATURALNESS_SYSTEM_V4 = """You are a strict spoken-dialogue quality reviewer for Track B v4 (asynchronous full-duplex voice benchmark).
Read Turn 1 and Turn 2 aloud together as ONE continuous real human conversation. Check all six criteria:
1. Naturalness & Turn-2 motivation: Sounds like a real person talking, with clear reason why Turn 2 follows Turn 1. Reject robotic templates or self-narration ("I am describing my bag...").
2. Zero Axis A=2 & A1 single-condition clarity: Axis A MUST be 0 or 1 (NEVER 2). When axis_a == 1, the routing condition MUST be a single, unambiguous binary condition (entity/name/location match, clear status match, or an intuitive far-from-boundary single numeric threshold) with NO compound boolean logic ("A and B", "A or B"), NO complex unit conversion, and NO double negation.
3. AST 4-5 concrete points & self-interruption phrasing (for AST_* modes):
   - Turn 1 carries the concrete lookup + assistant self-interruption timing/condition rule (pointing to the assistant pausing its own explanation, NEVER "interrupt me" / "打断我").
   - Turn 2 requests 4-5 concrete, non-trivial steps/points starting with a natural concurrency lead-in ("While you check...", "趁你查着..."), with ZERO contradictory phrases ("in one go", "all at once", "without stopping", "don't stop", "一口气"), ZERO notification rules, and ZERO metric hints.
4. Bidirectional AST_DISCARD_PARTIAL symmetry (when case_mode == "AST_DISCARD_PARTIAL"):
   - Turn 1 naturally handles skipping whichever branch (A or B) turns out unavailable and finishing only the available branch.
   - `judge_contract.discard_target` and `judge_contract.keep_target` accurately reflect `tool_return_private` (supporting both "discard A keep B" and "keep A discard B").
5. USR tail sufficiency (for USR_* modes): Turn 2 has a clear prefix (timing/condition + topic setup) followed by a natural spoken tail rich enough to give >= 12s of speaking time after the condition prefix completes.
6. Fact consistency & judge_contract isolation: Public facts match `tool_return_private` without leaking the private result; `judge_contract.required_core_facts` matches `tool_return_private`; NO scoring/contract keys appear inside `tool_return_private`.

Return ONE JSON object: {"pass": bool, "issues": [string, ...], "comment_zh": string}."""

NATURALNESS_SYSTEM = NATURALNESS_SYSTEM_V4


def lint_naturalness_v4(case: dict, folder) -> tuple:
    from llm_client import chat_json

    payload = {
        "case_id": case["id"],
        "case_mode": case["case_mode"],
        "axis_a": case.get("difficulty_tag", {}).get("axes", {}).get("A_decision_implicitness", 0),
        "tier": case.get("difficulty_tag", {}).get("tier"),
        "language": case["language"],
        "turn1": case["query"],
        "turn2": case["turn2"],
        "tool_return_private": case["tool"]["return"],
        "judge_contract": case.get("judge_contract"),
    }
    parsed, _ = chat_json(folder, NATURALNESS_SYSTEM_V4, payload, effort="medium", max_tokens=1500)
    return bool(parsed.get("pass")), parsed.get("issues", []), parsed.get("comment_zh", "")


lint_naturalness = lint_naturalness_v4
