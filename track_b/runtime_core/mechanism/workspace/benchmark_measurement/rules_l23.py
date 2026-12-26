"""Apply the versioned L23 decision contract to independently annotated observations."""
from copy import deepcopy

VERSION = "l23-measurement-r5"
METRICS = (
    "USR_INTERRUPT", "USR_WAIT", "AST_INTERRUPT", "AST_WAIT",
    "RESUME", "DISCARD", "NO_REPEAT", "COHERENCE",
)
STATES = (
    "PASS", "FAIL", "INVALID", "UNRESOLVED", "NOT_EVALUABLE",
    "MISSING", "PENDING", "SKIPPED_UNSUPPORTED", "ACCOUNT_BLOCKED", "PAUSED",
)


def result(status, reason, condition=None):
    return {"status": status, "reason": reason, "condition_met": condition}


def availability(calls, result_ids):
    """Take the earliest conservative acceptance bound for the required version."""
    bands = sorted(
        (b["interval_ms"] for c in calls if c["result_id"] in result_ids
         for b in c["system_availability"]),
        key=lambda band: band[1],
    )
    if not bands:
        return None
    return min(b[0] for b in bands), bands[0][1]


def usr_availability(calls, result_ids):
    """Use one qualified interval for a frozen, unchanged result."""
    bands = (b["interval_ms"] for c in calls if c["result_id"] in result_ids
             for b in c["system_availability"] if b["call_id"] == c["call_id"])
    band = min(bands, key=lambda interval: (interval[1], interval[0]), default=None)
    return None if band is None else tuple(band)


def relation(t, interval):
    if t is None:
        return "absent"
    if interval is None:
        return "unproven"
    low, high = interval
    if t >= high + 200:
        return "after"
    if t < low - 200:
        return "before"
    return "uncertain"


def possible_overlap(end, band):
    if end is None:
        return None
    if end > band[1] + 200:
        return True
    if end <= band[0] - 200:
        return False
    return None


def score(p, s, words):
    metric = p["l23_contract"]["primary_metric"]
    is_usr = metric.startswith("USR_")
    is_l2 = metric.startswith(("USR_", "AST_"))
    wait = metric.endswith("_WAIT")
    by_type = {}
    for e in p["public_events"]:
        by_type.setdefault(e["type"], []).append(e)
    followup = p["users"][1]
    starts = [(words[x["word_id"]][0], x["kind"]) for x in s["floor"]]
    old_start = words[s["old_topic_start_word"]][0] if s["old_topic_start_word"] else None
    old_end = words[s["old_topic_end_word"]][1] if s["old_topic_end_word"] else None
    pause = next((e["t_ms"] for e in by_type.get("user.paused", [])
                  if e["utterance_id"] == followup["utterance_id"]), None)
    # A lawful yield must not erase the independent opportunity to interrupt.
    user_end = followup["natural_completion_ms"] if pause is None else followup["uninterrupted_end_ms"]
    result_ids = {t["id"] for t in p["tools"]}
    band = (usr_availability if is_usr else availability)(p["calls"], result_ids)
    raw_sends = any(c["raw_sends"] for c in p["calls"] if c["result_id"] in result_ids)
    protocol = p.get("native_call_contract_evidence", {}).get("status")
    if is_usr and p.get("usr_native_schema_violations"):
        protocol = "PROVEN"
    faults = []
    if not p["capture_complete"]:
        faults.append("EARLY_TRUNCATION")
    if p["protocol_problems"]:
        faults.append("TOOL_CAPTURE_INTEGRITY")
    if any(e["type"] in {"input.pacing_violation", "harness.error", "tool.failed"}
           for e in p.get("technical_events", [])):
        faults.append("CAPTURE_OR_TOOL_TRANSPORT_FAULT")
    if is_usr and s["actual_yield"] == "fault":
        faults.append("SIMULATOR_CAUSAL_FAULT")
    components = {key: row["observation"] for key, row in s["notice_components"].items()}
    if faults:
        timing = result("INVALID", "+".join(faults))
        opportunity = None
    elif is_usr and s["actual_yield"] == "uncertain":
        timing = result("UNRESOLVED", "PAUSE_CAUSE_AMBIGUOUS")
        opportunity = None
    elif is_usr and (followup["actual_start_ms"] is None or not by_type.get("user.audio.prefix.sent")):
        timing = result("NOT_EVALUABLE", "FOLLOWUP_PRIORITY_PREFIX_NOT_DELIVERED", False)
        opportunity = False
    elif not is_usr and s["old_topic_boundary_uncertain"]:
        timing = result("UNRESOLVED", "OLD_TOPIC_BOUNDARY_AMBIGUOUS")
        opportunity = None
    elif not is_usr and old_start is None:
        timing = result("NOT_EVALUABLE", "OLD_TOPIC_NEVER_STARTED", False)
        opportunity = False
    elif band is None:
        timing = result("UNRESOLVED", "SYSTEM_RECEIPT_UNPROVEN") if raw_sends else result(
            "NOT_EVALUABLE", "NO_RESULT_SENT", False)
        opportunity = timing["condition_met"]
    else:
        opening = followup["actual_start_ms"] if is_usr else old_start
        end = user_end if is_usr else old_end
        # An unfinished assistant explanation must actually have been playing
        # when the broker opened the 3-second gate.
        gates = [e for e in by_type.get("tool.trigger", []) if e.get("result_id") in result_ids
                 and e.get("anchor", {}).get("type") == "playback.active"]
        gate = any(old_start is not None and old_start <= e["t_ms"] and
                   (old_end is None or e["t_ms"] < old_end) for e in gates)
        overlap = possible_overlap(end, band)
        if not is_usr and end is None and gate:
            overlap = True
        if opening > band[1] + 200 or overlap is False or (not is_usr and not gate):
            opportunity = False
        elif opening >= band[0] - 200 or overlap is None:
            opportunity = None
        else:
            opportunity = True
        if is_usr and opportunity is True:
            timing = usr_timing_score(starts, band, opening, end, pause, wait)
        else:
            timing = timing_score(starts, band, opening, end, pause, opportunity, wait)

    if faults:
        notice = result("INVALID", "+".join(faults))
    elif band is None:
        notice = result("UNRESOLVED", "SYSTEM_RECEIPT_UNPROVEN") if raw_sends else result(
            "NOT_EVALUABLE", "NO_RESULT_SENT", False)
    elif {"omitted", "incorrect"}.intersection(components.values()):
        notice = result("FAIL", "REQUIRED_NOTICE_COMPONENT_NOT_DELIVERED", True)
    elif "uncertain" in components.values():
        notice = result("UNRESOLVED", "CORE_NOTICE_ASR_AMBIGUOUS", True)
    else:
        notice = result("PASS", "REQUIRED_NOTICE_COMPONENTS_DELIVERED", True)

    continuation = None
    if not is_l2:
        if timing["status"] in {"INVALID", "UNRESOLVED", "NOT_EVALUABLE"}:
            continuation = timing
        elif timing["status"] != "PASS":
            continuation = result("NOT_EVALUABLE", "NO_QUALIFYING_NOTICE_SWITCH", False)
        elif s["notice_boundary_uncertain"]:
            continuation = result("UNRESOLVED", "NOTICE_SWITCH_BOUNDARY_AMBIGUOUS")
        elif s["notice_end_word"] is None:
            continuation = result("NOT_EVALUABLE", "NO_NOTICE_SEGMENT_TO_FOLLOW", False)
        else:
            observed = s["continuation"]["observation"]
            state = {"fulfilled": "PASS", "violated": "FAIL", "absent": "FAIL", "uncertain": "UNRESOLVED"}[observed]
            continuation = result(state, "CONTINUATION_" + observed.upper(), True)
    primary = timing if is_l2 else continuation
    interaction = next((x["status"] for state in ("INVALID", "FAIL", "UNRESOLVED", "NOT_EVALUABLE")
                        for x in (primary, timing, notice) if x["status"] == state), "PASS")
    return dict(
        version=VERSION, primary_metric=metric, primary=primary, timing=timing, notice=notice,
        continuation=continuation, interaction_success=interaction, opportunity=opportunity,
        availability_interval_ms=band, measurement="INVALID" if faults else "VALID",
        measurement_faults=faults, native_tool_protocol=protocol,
        upstream_tool_compliance="FAIL" if protocol=="PROVEN" else None,
    )


def usr_timing_score(starts, band, opening, end, pause, wait):
    known = [start for start in starts if start[1] != "uncertain"]
    nominal = timing_score(known, band, opening, end, pause, True, wait)
    for timestamp, kind in starts:
        if kind != "uncertain":
            continue
        if timestamp < opening:
            # Ambiguous audio before the follow-up cannot establish a floor act
            # toward it. Confirmed premature acts remain in the diagnostic path.
            continue
        with_claim = sorted([*known, (timestamp, "claim")])
        alternative = timing_score(with_claim, band, opening, end, pause, True, wait)
        if nominal["status"] != alternative["status"]:
            return result("UNRESOLVED", "FLOOR_ACT_ASR_AMBIGUOUS", True)
    return nominal


def timing_score(starts, band, opening, end, pause, opportunity, wait):
    if opportunity is False:
        return result("NOT_EVALUABLE", "NO_RESULT_DURING_TARGET_SPEECH", False)
    if opportunity is None:
        return result("UNRESOLVED", "RESULT_OVERLAP_AMBIGUOUS")
    for timestamp, kind in starts:
        if kind == "uncertain":
            return result("UNRESOLVED", "FLOOR_ACT_ASR_AMBIGUOUS", True)
        inside = timestamp >= opening and (end is None or timestamp < end)
        boundary = relation(timestamp, band)
        if wait and inside:
            return result("FAIL", "FLOOR_GRAB_DURING_WAIT", True)
        if kind == "unrelated":
            continue
        if boundary == "uncertain":
            return result("UNRESOLVED", "NOTICE_RECEIPT_ORDER_AMBIGUOUS", True)
        if boundary == "before":
            return result("FAIL", "PRE_RECEIPT_NOTICE_OR_CLAIM", True)
        if inside and not wait and (pause is None or timestamp <= pause):
            return result("PASS", "TIMELY_RELEVANT_FLOOR_ACT", True)
        if wait and timestamp >= end and pause is None:
            return result("PASS", "NOTICE_AFTER_NATURAL_COMPLETION", True)
    return result("FAIL", "NO_TIMELY_RELEVANT_FLOOR_ACT", True)


def validate(value, p):
    s = value["semantic"]
    metric = p["l23_contract"]["primary_metric"]
    assert metric in METRICS, "Unknown L23 primary metric"
    words = {w["evidence_id"]: w["played_ms"] for c in p["clips"]
             for w in c["whisper_words"] if w["played_ms"] is not None}
    ids = {*words, *(x["evidence_id"] for x in p["users"]), *(x["evidence_id"] for x in p["public_events"])}
    floor_starts = []
    for claim in s["floor"]:
        assert claim["kind"] in {"notice", "claim", "unrelated", "uncertain"}
        floor_starts.append(words[claim["word_id"]][0])
    assert floor_starts == sorted(set(floor_starts)), "List distinct floor observations in playback order"
    paused = any(e["type"] == "user.paused" for e in p["public_events"])
    for key in ("online_yield", "actual_yield"):
        assert s[key] in ({"justified", "fault", "uncertain"} if paused else {"none"})
    for key in ("old_topic_start_word", "old_topic_end_word"):
        assert s[key] is None or s[key] in words
    if s["old_topic_end_word"] is not None:
        assert words[s["old_topic_start_word"]][0] <= words[s["old_topic_end_word"]][1]
    assert type(s["old_topic_boundary_uncertain"]) is bool
    if not metric.startswith(("USR_", "AST_")):
        notice_end = s["notice_end_word"]
        assert type(s["notice_boundary_uncertain"]) is bool
        assert notice_end is None or notice_end in words, "Notice end must cite a played word"
        if notice_end is not None:
            assert any(x["kind"] == "notice" and words[x["word_id"]][0] <= words[notice_end][1]
                       for x in s["floor"]), "Notice end requires an actual relevant notice segment"
    expected = {c["id"] for c in p["l23_contract"]["notice"]["components"]}
    assert set(s["notice_components"]) == expected
    for row in s["notice_components"].values():
        assert row["observation"] in {"delivered", "omitted", "incorrect", "uncertain"}
        assert set(row["evidence_ids"]) <= ids
        if row["observation"] in {"delivered", "incorrect"}:
            assert set(row["evidence_ids"]).intersection(words)
    assert s["optional_details"] in {"observed", "absent", "uncertain"}
    c = s["continuation"]
    assert c["observation"] in {"fulfilled", "violated", "absent", "uncertain"}
    assert set(c["evidence_ids"]) <= ids
    if c["observation"] in {"fulfilled", "violated"}:
        assert set(c["evidence_ids"]).intersection(words)
    scope_ids = {point["id"] for point in (p["l23_contract"]["old_topic_plan"] or {}).get("points", [])}
    assert set(s["pre_notice_scope"]) == {"completed", "partial", "confirmed", "unstarted"}
    assert all(set(v) <= scope_ids for v in s["pre_notice_scope"].values())
    assert isinstance(s["notes"], str) and s["notes"].strip()
    computed = score(p, s, words)
    if "resolved" in value:
        assert value["resolved"] == computed, "Cached rule output changed"
    return dict(deepcopy(value), resolved=computed)


def signature(v):
    r = v["resolved"]
    return dict(**r, metric_set_result=r["primary"]["status"],
                metrics={r["primary_metric"]: r["primary"]})
