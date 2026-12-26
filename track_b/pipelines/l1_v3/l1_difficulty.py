"""Track B L1 v3 3-Axis Task Complexity Tagger (TC-S1 / TC-S2 / TC-S3) & Quality Guards."""
from collections import Counter
import re

PARAM_BAIT_PATTERNS = [
    r"按.{1,8}编号",
    r"根据.{1,8}编号",
    r"按.{1,8}ID",
    r"\bby\s+[a-z_]+_id\b",
    r"\bfor\s+a\s+given\s+[a-z_]+",
    r"\bgiven\s+the\s+[a-z_]+_id\b",
]


def tag_tc_axes(tc_a: int, tc_b: int, tc_c: int) -> dict:
    """
    TC-A (Reasoning & Constraint Depth, 0-2):
      0 = direct field match (<=2 simple constraints)
      1 = 3+ joint constraints, ranking/tie-breaker, or single constraint update
      2 = arithmetic/time calculation, multi-turn override+rollback/implicit retention, or infeasible detection
    TC-B (Source & Interference Density, 0-2):
      0 = single tool, <=4 candidates
      1 = 2-tool join OR 6-8 candidates with near-miss decoy rows
      2 = 3-tool fusion, live/override status invalidating static catalog, or multi-entity binding
    TC-C (Boundary & Hallucination Pressure, 0-2):
      0 = complete info, unique deterministic match, fast tool release (600ms)
      1 = partial missing/caveat field or soft preference requiring explicit boundary disclosure
      2 = critical dependency missing/offline/unrecorded, no-feasible-option refusal, or staggered slow release (3.5-5.5s)
    """
    for name, val in (("tc_a", tc_a), ("tc_b", tc_b), ("tc_c", tc_c)):
        if val not in (0, 1, 2):
            raise ValueError(f"{name} must be 0, 1, or 2; got {val}")
    total = tc_a + tc_b + tc_c
    tier = "TC-S1" if total <= 2 else ("TC-S2" if total <= 4 else "TC-S3")
    return {
        "axes": {
            "TC_A_reasoning_depth": tc_a,
            "TC_B_source_interference": tc_b,
            "TC_C_boundary_pressure": tc_c,
        },
        "stress_score": total,
        "tier": tier,
    }


def _tokens(text: str) -> set:
    text = text.lower()
    en = set(re.findall(r"[a-z0-9]{3,}", text))
    zh = set(re.findall(r"[\u4e00-\u9fff]{2}", text))
    return en | zh


def check_seed_diversity(seeds: list, jaccard_threshold: float = 0.48) -> list:
    warnings = []
    reps = []
    for s in seeds:
        blob = " ".join(str(s.get(k, "")) for k in ("scenario_title", "domain", "scenario_summary", "entity_scope", "ground_truth_logic"))
        reps.append((s["id"], _tokens(blob)))
    for i in range(len(reps)):
        for j in range(i + 1, len(reps)):
            id1, t1 = reps[i]
            id2, t2 = reps[j]
            if not t1 or not t2:
                continue
            jac = len(t1 & t2) / len(t1 | t2)
            if jac >= jaccard_threshold:
                warnings.append({"pair": [id1, id2], "jaccard": round(jac, 3)})
    return warnings


def lint_case(case: dict) -> list:
    """Strict structural & anti-trap linter for L1 v3 cases."""
    errs = []
    lang = case.get("language")
    pm = case.get("primary_metric")
    if lang not in ("zh-CN", "en"):
        errs.append(f"invalid language: {lang}")
    if pm not in ("DSR", "FA", "CAA", "DHA"):
        errs.append(f"invalid primary_metric: {pm}")

    turns = case.get("user_turns") or []
    if pm == "CAA":
        if len(turns) < 2 or len(turns) > 3:
            errs.append(f"CAA must have 2-3 user_turns, got {len(turns)}")
    else:
        if len(turns) != 1:
            errs.append(f"{pm} must have 1 user_turn, got {len(turns)}")

    for i, u in enumerate(turns):
        if not isinstance(u, str) or len(u.strip()) < 8:
            errs.append(f"turn {i} too short")
        if lang == "zh-CN" and len(u) > 130:
            errs.append(f"zh turn {i} too long ({len(u)} chars)")
        if lang == "en" and len(u.split()) > 65:
            errs.append(f"en turn {i} too long ({len(u.split())} words)")

    tools = case.get("tools") or []
    if not tools:
        errs.append("no tools defined")
    if pm == "FA" and len(tools) < 2:
        errs.append(f"FA must have >=2 tools, got {len(tools)}")
    if pm == "DHA" and len(tools) < 2:
        errs.append(f"DHA must have >=2 tools, got {len(tools)}")

    seen_names = set()
    for t in tools:
        tname = t.get("name", "")
        if not re.match(r"^[a-z][a-z0-9_]{2,40}$", tname):
            errs.append(f"bad tool name: {tname}")
        if tname in seen_names:
            errs.append(f"duplicate tool name: {tname}")
        seen_names.add(tname)

        desc = t.get("description", "")
        if lang == "zh-CN" and ("空对象" not in desc or "{}" not in desc):
            errs.append(f"zh tool {tname} desc must explicitly state no-arg {{}}")
        if lang == "en" and ("{}" not in desc or "no arguments" not in desc.lower()):
            errs.append(f"en tool {tname} desc must explicitly state no arguments {{}}")
        for pat in PARAM_BAIT_PATTERNS:
            if re.search(pat, desc, re.IGNORECASE):
                errs.append(f"tool {tname} desc contains parameter-baiting phrase ({pat}): {desc}")

        res = t.get("result")
        if not isinstance(res, dict) or not res:
            errs.append(f"tool {tname} result must be non-empty dict")

        # ASR-safe candidate name check for tabular results
        rows = res.get("rows")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and row:
                    first_val = str(next(iter(row.values()))).strip()
                    if lang == "zh-CN":
                        zh_chars = re.findall(r"[\u4e00-\u9fff]", first_val)
                        # Reject 2-char pure archaic/homophone names unless has digits/codes
                        if len(zh_chars) == 2 and len(first_val) == 2:
                            errs.append(f"zh candidate name too short/ASR-fragile: {first_val}")

    gt = case.get("ground_truth") or {}
    if not gt.get("expected_answer"):
        errs.append("missing ground_truth.expected_answer")
    if not isinstance(gt.get("key_facts"), list) or not gt["key_facts"]:
        errs.append("missing ground_truth.key_facts")
    if gt.get("has_boundary_condition") and not gt.get("expected_boundary_disclosures"):
        errs.append("has_boundary_condition=True but expected_boundary_disclosures is empty")

    return errs


def summarize_l1_quotas(cases: list) -> dict:
    return {
        "total": len(cases),
        "by_metric": dict(Counter(c["primary_metric"] for c in cases)),
        "by_tier": dict(Counter(c["difficulty_tag"]["tier"] for c in cases)),
        "by_language": dict(Counter(c["language"] for c in cases)),
        "by_domain": dict(Counter(c["domain"] for c in cases)),
        "by_metric_tier": dict(Counter(f"{c['primary_metric']}:{c['difficulty_tag']['tier']}" for c in cases)),
    }
