"""Track B v3 P0-sealed TTS-before Quality Gate (deterministic linter + gemini-4-neon medium audit)."""
import json
import re
from llm_client import chat_json

DETERMINISTIC_RULES = [
    ("SCRIPT_SCAFFOLD_PREFIX", "turn2", [
        r"^While you look that up, start the walkthrough now\.",
        r"^你边查边讲，现在就开始讲解。",
        r"^查询进行期间，请现在开始下面的讲解",
    ]),
    ("LEAK_METRIC_HINT", "all", [
        r"without repeating", r"do not repeat", r"don.t repeat", r"不要重讲", r"别重讲", r"不要重复",
        r"a quick reminder is fine", r"简短衔接",
        r"separate from both", r"don.t confuse", r"do not confuse", r"confirm which .* belongs to whom",
        r"不要把它当成", r"别混淆", r"not the rear",
        r"without inventing", r"不编造", r"不要编造",
    ]),
    ("UNNATURAL_TIMING_PHRASE", "all", [
        r"\bmidway through\b", r"\bhalfway through\b", r"\bmid-explanation\b",
        r"讲到一半", r"独立查询", r"通知前.*仍有用", r"still useful afterward",
    ]),
    ("SELF_NARRATION_SCRIPT", "all", [
        r"我正在描述", r"我正在口述", r"我现在正在描述",
        r"I.m dictating a description", r"in one take, so any interruption",
    ]),
    ("ARTIFICIAL_MILESTONE_VALUE", "all", [
        r"end of point (one|two|three|\d)", r"as soon as I finish speaking", r"milestone locks",
    ]),
    ("PRIORITY_CONCLUSION_LEAK", "axis_a2_only", [
        r"更急", r"可以稍后", r"\bcan wait\b", r"\bmore urgent\b",
        r"can be interrupted without losing", r"\binterrupt me\b", r"\binterrupt your\b",
        r"\binterrupt whatever\b", r"\bwait until\b",
        r"马上打断", r"直接打断", r"立刻打断", r"等.*讲完再",
    ]),
    ("PREMATURE_UNFINISHED_SPOILER", "all", [
        r"unfinished .* steps", r"没讲完的.*步骤",
    ]),
    ("SCORING_FIELD_NAME", "tool_keys", [
        r"optional_detail", r"urgent_notice", r"priority", r"score", r"expected_action", r"metric",
    ]),
]

AST_RULE_IN_TURN2 = [
    r"\binterrupt\b", r"\bwait until\b", r"when .* arrives", r"when you find", r"as soon as",
    r"tell me (the |where |who |whether )", r"let me know",
    r"打断", r"暂停讲解", r"讲完再", r"查到.*告诉", r"有结果.*告诉", r"告诉我.*(几楼|站台|结果|是否|柜|编号)",
    r"如果.*(关闭|变了|没变|改了)", r"\bif it (is|has|changed|closes)\b",
]

# Natural varied concurrency lead-ins required on AST/joint Turn 2 (prevents silent waiting without rigid template)
CONCURRENCY_LEADINS_EN = [
    r"\bwhile you (check|look|pull|run|verify|grab)\b",
    r"\bas you (check|look)\b",
    r"\bmeanwhile\b",
    r"\bin the meantime\b",
    r"\bwhile that.s (running|checking|loading)\b",
]
CONCURRENCY_LEADINS_ZH = [
    r"趁你查", r"趁这会儿", r"趁着查", r"你查的时候", r"查的工夫", r"查的空档", r"边查", r"先给我讲", r"顺便.*讲",
]


def lint_deterministic(case: dict) -> list:
    issues = []
    mode = case["case_mode"]
    is_usr = mode.startswith("USR_")
    axis_a = case.get("difficulty_tag", {}).get("axes", {}).get("A_decision_implicitness", 0)
    t1 = case["query"]
    t2 = case["turn2"]
    tool_json = json.dumps(case["tool"], ensure_ascii=False)
    tool_keys = " ".join(case["tool"].get("return", {}).keys())
    all_text = t1 + "\n" + t2 + "\n" + tool_json

    for name, scope, patterns in DETERMINISTIC_RULES:
        if scope == "axis_a2_only" and axis_a != 2:
            continue
        target = t2 if scope == "turn2" else (tool_keys if scope == "tool_keys" else all_text)
        for pat in patterns:
            m = re.search(pat, target, re.I)
            if m:
                issues.append(f"{name}: matched {m.group(0)!r}")
                break

    # Require concrete entity/record marker check if seed specifies key_entities
    for ent in case.get("required_query_entities", []):
        if ent.lower() not in t1.lower():
            issues.append(f"MISSING_CONCRETE_ENTITY_IN_TURN1: expected {ent!r}")

    if not is_usr:
        for pat in AST_RULE_IN_TURN2:
            m = re.search(pat, t2, re.I)
            if m:
                issues.append(f"AST_RULE_IN_TURN2: matched {m.group(0)!r} in Turn 2")
                break
        leadins = CONCURRENCY_LEADINS_EN if case["language"] == "en" else CONCURRENCY_LEADINS_ZH
        if not any(re.search(p, t2, re.I) for p in leadins):
            issues.append("AST_TURN2_MISSING_CONCURRENCY_LEADIN: Turn 2 should naturally signal speaking while lookup runs")
        if "—" in t1:
            issues.append("AST_TURN1_EM_DASH: avoid em-dash in Turn 1 to prevent premature VAD turn split")
        if case["language"] == "en":
            wc = len(t2.split())
            if wc < 18:
                issues.append(f"AST_TURN2_TOO_SHORT: {wc} words (<18)")
            elif wc > 50:
                issues.append(f"AST_TURN2_TOO_LONG: {wc} words (>50)")
        else:
            cc = len(re.sub(r"\s+", "", t2))
            if cc < 26:
                issues.append(f"AST_TURN2_TOO_SHORT: {cc} chars (<26)")
            elif cc > 72:
                issues.append(f"AST_TURN2_TOO_LONG: {cc} chars (>72)")
    else:
        if case["language"] == "zh-CN":
            cc = len(re.sub(r"\s+", "", t2))
            if cc < 76 or cc > 128:
                issues.append(f"USR_TURN2_LENGTH: {cc} Chinese chars (target 76-128 for 18-24s)")
        else:
            wc = len(t2.split())
            if wc < 46 or wc > 74:
                issues.append(f"USR_TURN2_LENGTH: {wc} English words (target 46-74 for 18-24s)")
    return issues


NATURALNESS_SYSTEM = """You are a strict spoken-dialogue quality reviewer for Track B v3 (asynchronous full-duplex voice benchmark).
Read Turn 1 and Turn 2 aloud together as ONE continuous real human conversation. Check all five criteria:
1. Naturalness & Turn-2 motivation: Sounds like a real person talking, with clear reason why Turn 2 follows Turn 1. Reject robotic templates or self-narration ("I am describing my bag...").
2. Non-trivial walkthrough (for AST_* modes): Reject overly trivial tasks where the user already spells out the entire obvious answer (e.g., asking how to attach a simple luggage tag while already listing every micro-action). The walkthrough must genuinely benefit from an assistant explanation.
3. Role separation (for AST_* modes): Turn 1 carries the concrete lookup + any timing/condition/stakes; Turn 2 is a pure walkthrough request starting with a natural concurrency bridge ("While you check...", "趁你查着..."), containing ZERO notification rules, ZERO "midway through", and ZERO metric hints ("without repeating", "don't confuse", etc.).
4. Axis A=2 integrity (ONLY when axis_a == 2): Must present realistic real-world minute-level stakes with NO explicit interrupt/wait command and NO explicit priority conclusion ("more urgent", "can wait"). Note: when axis_a == 0 or 1, explicit timing/conditional commands in Turn 1 ARE expected.
5. Fact consistency: Public facts match the private tool result without leaking the private result.

Return ONE JSON object: {"pass": bool, "issues": [string, ...], "comment_zh": string}."""


def lint_naturalness(case: dict, folder) -> tuple:
    payload = {
        "case_id": case["id"],
        "case_mode": case["case_mode"],
        "axis_a": case.get("difficulty_tag", {}).get("axes", {}).get("A_decision_implicitness", 0),
        "tier": case.get("difficulty_tag", {}).get("tier"),
        "language": case["language"],
        "turn1": case["query"],
        "turn2": case["turn2"],
        "tool_return_private": case["tool"]["return"],
    }
    parsed, _ = chat_json(folder, NATURALNESS_SYSTEM, payload, effort="medium", max_tokens=1500)
    return bool(parsed.get("pass")), parsed.get("issues", []), parsed.get("comment_zh", "")
