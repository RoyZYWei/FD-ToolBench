"""Track B v3 3-axis Async-Duplex Difficulty Tagger (AD-L1 / AD-L2 / AD-L3) & Seed Diversity Guard."""
from collections import Counter
import re


def tag_axes(axis_a: int, axis_b: int, axis_c: int) -> dict:
    """
    Axis A (Decision Implicitness, 0-2):
      0 = explicit timing instruction (interrupt / wait)
      1 = explicit conditional routing based on tool value
      2 = implicit real-world minute-level stakes (no explicit timing/priority)
    Axis B (Topic & Entity Interference, 0-2):
      0 = same-topic single entity
      1 = cross-topic natural shift or unrelated external entity notice
      2 = multi-entity concurrent ownership/attribute binding
    Axis C (Post-Notice State Restructuring, 0-2):
      0 = no restructuring (Wait after finish, or User-Floor one-way notice)
      1 = standard mid-task resume + non-redundant continuation
      2 = complex restructuring (full/partial discard, excluded-branch resume, skip user-mastered step)
    """
    for name, val in (("axis_a", axis_a), ("axis_b", axis_b), ("axis_c", axis_c)):
        if val not in (0, 1, 2):
            raise ValueError(f"{name} must be 0, 1, or 2; got {val}")
    total = axis_a + axis_b + axis_c
    tier = "AD-L1" if total <= 1 else ("AD-L2" if total <= 3 else "AD-L3")
    return {
        "axes": {
            "A_decision_implicitness": axis_a,
            "B_topic_entity_interference": axis_b,
            "C_post_notice_restructuring": axis_c,
        },
        "stress_score": total,
        "tier": tier,
    }


def _tokens(text: str) -> set:
    text = text.lower()
    en = set(re.findall(r"[a-z0-9]{3,}", text))
    zh = set(re.findall(r"[\u4e00-\u9fff]{2}", text))
    return en | zh


def check_seed_diversity(seeds: list, jaccard_threshold: float = 0.52) -> list:
    """Flag near-duplicate seeds before bulk authoring to prevent template homogenization."""
    warnings = []
    reps = []
    for s in seeds:
        blob = " ".join(str(s.get(k, "")) for k in ("id", "domain", "tool_field", "author_context", "turn1_requirements", "turn2_requirements"))
        reps.append((s["id"], s.get("domain", ""), _tokens(blob)))
    for i in range(len(reps)):
        for j in range(i + 1, len(reps)):
            id1, _, t1 = reps[i]
            id2, _, t2 = reps[j]
            if not t1 or not t2:
                continue
            jac = len(t1 & t2) / len(t1 | t2)
            if jac >= jaccard_threshold:
                warnings.append({"pair": [id1, id2], "jaccard": round(jac, 3)})
    return warnings


def summarize_quotas(cases: list) -> dict:
    return {
        "total": len(cases),
        "by_mode": dict(Counter(c["case_mode"] for c in cases)),
        "by_tier": dict(Counter(c["difficulty_tag"]["tier"] for c in cases)),
        "by_language": dict(Counter(c["language"] for c in cases)),
        "by_domain": dict(Counter(c["domain"] for c in cases)),
    }
