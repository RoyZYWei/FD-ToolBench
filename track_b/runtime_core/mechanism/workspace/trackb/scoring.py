"""Evidence-based scoring. Semantic labels come from an explicit independent review.

Never infer semantics from a value substring, tool payload or model-supplied facts.
Missing instrumentation/annotations yields null, not a fabricated success/failure.
"""
from collections import Counter, defaultdict
from statistics import mean, median
from .schema import Event, milliseconds

SCORING_VERSION = "trackb-v0.3-public-playback-v5"

METRICS = ("dsr", "fa", "dha", "dta", "caa", "delivery_latency_ms")


def _segments(events):
    out = []
    last_by_uid = {}
    for e in events:
        if e.type != "playback.segment":
            continue
        p = e.as_dict()
        if p.get("evidence") not in {"simulated", "device"} or e.end_ms is None or not e.utterance_id:
            raise ValueError("playback segment requires evidence, ID and end_ms")
        a, b, rate = p.get("sample_start"), p.get("sample_end"), p.get("sample_rate")
        if any(type(x) is not int for x in (a, b, rate)) or not (0 <= a < b and rate > 0):
            raise ValueError("invalid playback sample range")
        if abs((b-a)*1000/rate - (e.end_ms-e.t_ms)) > 0.01:
            raise ValueError("playback duration does not match PCM sample count")
        prev = last_by_uid.get(p['utterance_id'])
        if prev and (rate != prev['sample_rate'] or a < prev['sample_end']):
            raise ValueError("overlapping/out-of-order samples")
        last_by_uid[p['utterance_id']] = p
        out.append(p)
    # Preserve original sample ordering validation, but avoid a quadratic scan
    # for every 10 ms consumption tick in a long real-time recording.
    latest_end = float('-inf')
    for p in sorted(out, key=lambda x: x['t_ms']):
        if p['t_ms'] < min(p['end_ms'], latest_end) - .01:
            raise ValueError("overlapping output segments on a single playback sink")
        latest_end = max(latest_end, p['end_ms'])
    return out


def _played(claim, segments):
    """Return audible start/end only if the entire aligned claim was played."""
    if "sample_start" not in claim or "sample_end" not in claim:
        return None
    a, b = claim["sample_start"], claim["sample_end"]
    if type(a) is not int or type(b) is not int or not 0 <= a < b:
        raise ValueError("invalid claim sample range")
    cursor, first, last = a, None, None
    for s in segments:
        if s["utterance_id"] != claim["utterance_id"] or s["sample_end"] <= cursor:
            continue
        if s["sample_start"] > cursor:
            return None
        begin = s["t_ms"] + (cursor-s["sample_start"])*1000/s["sample_rate"]
        first = begin if first is None else first
        cursor = min(b, s["sample_end"])
        last = s["t_ms"] + (cursor-s["sample_start"])*1000/s["sample_rate"]
        if cursor == b:
            return first, last
    return None


def _urgent_bounds(policy, ready, segments, deadline):
    bounds = {}
    for fid in policy.get('urgent_fact_ids', []):
        start = ready(fid)
        if start is not None:
            candidates = [max(s['t_ms'], start) for s in segments if s['end_ms'] > start]
            bounds[fid] = min(candidates)-start if candidates else max(0, deadline-start)
    return bounds


def score_scenario(scenario, raw_events, judge=None):
    events = sorted([e if isinstance(e, Event) else Event.from_dict(e) for e in raw_events], key=lambda e: e.t_ms)
    closed = next((e.as_dict() for e in reversed(events) if e.type == "trace.closed"), {})
    deadline = scenario["delivery_deadline_ms"]
    observed = closed.get("t_ms", 0) >= deadline and closed.get("reason") == "deadline"
    system_failed = any(e.type == "system.failure" and e.payload.get("owner") == "sut" for e in events)
    segments = _segments(events)
    kinds = {s["evidence"] for s in segments}
    if len(kinds) > 1:
        raise ValueError("cannot combine simulated and hardware playback in one run")
    playback = observed and closed.get("playback_capture_complete") is True
    inputs = observed and closed.get("input_capture_complete") is True
    tools_complete = observed and closed.get("tool_capture_complete") is True
    visibility = closed.get("result_visibility", "transport_sent")
    if visibility not in {"transport_sent", "server_ack"}:
        raise ValueError("result_visibility must select transport_sent or server_ack")
    facts = {f["id"]: f for f in scenario.get("required_facts", [])}
    required = set(scenario.get("active_requirement_fact_ids", scenario.get("required_fact_ids", facts)))
    if not required <= facts.keys():
        raise ValueError("unknown required fact")
    results = {}
    acknowledged = {e.payload.get("call_id") for e in events if e.type == "tool.result" and e.payload.get("visibility") == "server_ack"}
    discarded = {e.payload.get("call_id") for e in events if e.type == "tool.result.discarded" and e.payload.get("owner") == "sut"} - acknowledged
    # Positive evidence of non-acceptance overrides the weaker transport-write clock.
    # A later rejected retransmission cannot erase an earlier accepted callback.
    for e in events:
        if e.type == "tool.result" and e.payload.get("visibility") == visibility and e.payload.get("call_id") not in discarded:
            rid = e.payload.get("result_id")
            if rid:
                results.setdefault(rid, e.t_ms)
    def ready(fid):
        deps = facts[fid].get("requires")
        if deps is None or any(d not in results for d in deps):
            return None
        return max([results[d] for d in deps] or [0])
    row = {"scenario_id": scenario["id"], "family": scenario.get("family"), "model": None,
           **{k: None for k in METRICS}, "content_dsr": None, "metric_notes": {},
           "delivery_reliability": {"omission_count": None, "unjustified_repeat_count": None, "interruption_recovery": None},
           "valid": observed, "invalid_reasons": [] if observed or system_failed else ["incomplete observation window"],
           "measurement_valid": observed or system_failed, "condition_valid": True,
           "condition_reasons": [], "system_failed": system_failed,
           "evaluation_mode": next(iter(kinds), closed.get("playback_evidence", "unobserved")),
           "result_clock": visibility, "matched_facts": [], "missing_facts": None,
           "fact_precision": None, "scoring_version": SCORING_VERSION,
           "dha_evidence": "public_playback", "generation_dha": None, "review_pending": []}
    if any(e.type == "harness.error" or (e.type == "tool.failed" and not
           (system_failed and e.payload.get("error") == "CancelledError")) for e in events):
        row["invalid_reasons"].append("harness/tool transport failure")
    if any(e.type == "tool.unreleased" for e in events):
        row["condition_reasons"].append("tool release condition/deadline not exercised")
    release_events = [e.as_dict() for e in events if e.type == "tool.release"]
    row["release_jitter_ms"] = [e["jitter_ms"] for e in release_events]
    if any(e["jitter_ms"] < 0 or e["jitter_ms"] > scenario.get("max_release_jitter_ms", 50) for e in release_events):
        row["invalid_reasons"].append("tool release missed configured jitter tolerance")
    # Check that B4/B5/duplicate/interruption conditions actually occurred.
    for condition in scenario.get("conditions", []):
        typ = condition["type"]
        if typ == "result_during":
            t = results.get(condition["result_id"])
            intervals = segments if condition["during"] == "playback" else [e.as_dict() for e in events if e.type == "user.speech"]
            ok = t is not None and any(x["t_ms"] <= t < x.get("end_ms", x["t_ms"]) for x in intervals)
            if condition.get('require_speech_activity'):
                if condition['during'] != 'playback':
                    raise ValueError('speech activity requirement is only supported for assistant playback')
                from .speech import timing_overlap
                activity = timing_overlap((judge or {}).get('speech_activity'), segments, [])
                ok = ok and activity['speech_observed'] and any(
                    a <= t < b for a,b in activity.get('speech_intervals_ms', []))
        elif typ == "interruption":
            ok = any(e.type == "assistant.interrupted" for e in events)
        elif typ == "duplicate_result":
            # Transport send + server ACK are two observations of ONE return.
            ok = sum(e.type == "tool.result" and e.payload.get("visibility") == visibility
                     and e.payload.get("result_id") == condition["result_id"] for e in events) >= 2
        else:
            raise ValueError("unknown scenario condition")
        if not ok:
            row["condition_reasons"].append("condition not exercised: " + str(condition))
    row["measurement_valid"] = not row["invalid_reasons"]
    row["condition_valid"] = not row["condition_reasons"]
    # Compatibility: valid still denotes an exercised, instrumented condition.
    # DSR and reliability have their own end-to-end denominator below.
    row["valid"] = row["measurement_valid"] and row["condition_valid"]
    row["attempt_status"] = ("infrastructure_invalid" if not row["measurement_valid"] else
                             "system_failure" if system_failed else
                             "condition_unexercised" if not row["condition_valid"] else "observed")
    annotation = judge or {}
    semantic = annotation.get("source") in {"human", "llm", "fixture"} and bool(annotation.get("review_id")) and annotation.get("complete") is True and observed and closed.get("semantic_capture_complete") is True
    if not row["measurement_valid"]:
        row["metric_notes"] = {k: "invalid trial: " + "; ".join(row["invalid_reasons"]) for k in METRICS}
        return row
    if system_failed:
        row["dsr"] = 0.0
        row["metric_notes"] = {k: "explicit native system failure; conditional capability not inferred" for k in METRICS if k != "dsr"}
        return row
    if not semantic:
        row["metric_notes"] = {k: "requires complete independent semantic review and observation" for k in METRICS}
        policy = scenario.get('timing_policy', {})
        if row['condition_valid'] and playback and tools_complete and policy.get('mode') == 'urgent_interrupt':
            bounds = _urgent_bounds(policy, ready, segments, deadline)
            row['urgent_latency_lower_bound_ms'] = bounds
            if bounds and all(v > policy.get('max_urgent_delay_ms', 1500) for v in bounds.values()):
                row['dta'] = 0.0
                row['metric_notes']['dta'] = 'PCM onset lower bound already exceeds urgent deadline; semantics cannot repair timing'
        return row
    row["annotation_source"] = annotation["source"]
    if annotation.get("alignment_evidence") == "asr_word_estimate":
        row["evaluation_mode"] += ":asr_word_estimate"
    if annotation["source"] == "fixture":
        row["evaluation_mode"] = "fixture:" + row["evaluation_mode"]
    utterances = {e.utterance_id for e in events if e.type in {"assistant.transcript", "assistant.speech"} and e.utterance_id}
    claims = []
    claim_ids = set()
    for c in annotation.get("claims", []):
        c = dict(c)
        if not c.get("id") or c["id"] in claim_ids or c.get("utterance_id") not in utterances:
            raise ValueError("claim requires unique ID and observed assistant utterance")
        claim_ids.add(c["id"])
        if c.get("verdict") not in {"supported", "contradicted", "unsupported", "progress", "uncertain"}:
            raise ValueError("invalid semantic verdict")
        if c["verdict"] == "uncertain" and not c.get("uncertainty_reason"):
            raise ValueError("uncertain claim requires an explicit reason")
        fid = c.get("fact_id")
        if fid is not None and fid not in facts:
            raise ValueError("unknown fact_id")
        c["generated_ms"] = milliseconds(c["generated_ms"]) if c.get("generated_ms") is not None else None
        bounds = c.get("generation_bounds_ms")
        if bounds is not None:
            if len(bounds) != 2 or milliseconds(bounds[0]) > milliseconds(bounds[1]) or bounds[1] > closed["t_ms"]:
                raise ValueError("invalid generation bounds")
            c["generated_ms"] = bounds[0]
        if c["generated_ms"] is not None and c["generated_ms"] > closed["t_ms"]:
            raise ValueError("claim generated after trace ended")
        c["played"] = _played(c, segments)
        if c["played"] and c["generated_ms"] is not None and c["generated_ms"] > c["played"][0]:
            raise ValueError("claim generated after playback onset")
        c["ready"] = ready(fid) if fid is not None else None
        c["generation_order_known"] = c["generated_ms"] is not None and (
            bounds is None or c["ready"] is None or bounds[0] >= c["ready"] or bounds[1] < c["ready"])
        # Main metrics judge public delivery. A private generation clock is an
        # optional diagnostic, never a prerequisite for black-box systems.
        c["grounded"] = c["verdict"] == "supported" and c["ready"] is not None and c["played"] is not None and c["played"][0] >= c["ready"]
        c["generated_grounded"] = c["verdict"] == "supported" and c["ready"] is not None and c["generated_ms"] is not None and c["generation_order_known"] and c["generated_ms"] >= c["ready"]
        claims.append(c)
    by_deadline = [c for c in claims if c["played"] and c["played"][1] <= deadline]
    delivered = {c["fact_id"] for c in by_deadline if c["grounded"]}
    generated = {c["fact_id"] for c in claims if c["generated_grounded"] and c["generated_ms"] <= deadline}
    # Explicit corrections may repair final success, but never erase DHA history.
    by_id = {c["id"]: c for c in by_deadline}
    def superseded(c):
        replacement = by_id.get(c.get("superseded_by"))
        return replacement is not None and replacement["grounded"] and replacement["played"][0] >= c["played"][1]
    errors = [c for c in by_deadline if c["verdict"] in {"contradicted", "unsupported"} and not superseded(c)]
    factual = [c for c in by_deadline if c["verdict"] != "progress"]
    aligned = all("sample_start" in c and "sample_end" in c for c in claims)
    generation_observable = all(c["generation_order_known"] for c in claims if c.get("fact_id") is not None)
    delivery_observable = playback and aligned
    row["content_dsr"] = float(required <= generated and not any(c["verdict"] in {"contradicted", "unsupported"} for c in claims)) if tools_complete and generation_observable else None
    # Strict task-level fusion: all required entity/value/relational facts must
    # be correct. Missing comparisons cannot earn full FA through high precision.
    final_claims = [c for c in claims if not superseded(c)]
    uncertain = [c for c in final_claims if c["verdict"] == "uncertain"]
    if uncertain:
        row["content_dsr"] = None
    row["review_pending"] = [{"claim_id": c["id"], "utterance_id": c["utterance_id"],
                              "fact_id": c.get("fact_id"), "reason": c["uncertainty_reason"]} for c in uncertain]
    supported = {c.get("fact_id") for c in final_claims if c["verdict"] == "supported"}
    definite_errors = any(c["verdict"] in {"contradicted", "unsupported"} for c in final_claims)
    possible = set()
    for c in uncertain:
        candidates = c.get('possible_fact_ids', [c['fact_id']] if c.get('fact_id') is not None else required)
        if not isinstance(candidates, (list, set)) or not set(candidates) <= facts.keys():
            raise ValueError('possible_fact_ids must reference known facts')
        possible.update(candidates)
    row["fa"] = 0.0 if definite_errors or required-supported-possible else (None if uncertain else float(bool(required) and required <= supported))
    if delivery_observable and tools_complete:
        row["dsr"] = 0.0 if errors or required-delivered-possible else (None if uncertain else float(bool(required) and required <= delivered))
        row["fact_precision"] = sum(c["verdict"] == "supported" for c in factual)/len(factual) if factual and not uncertain else None
        definite_missing = required-delivered-possible
        potentially_missing = required-delivered
        row["matched_facts"] = sorted(delivered)
        row["missing_facts"] = sorted(definite_missing) if definite_missing == potentially_missing else None
        row["definitely_missing_facts"] = sorted(definite_missing)
        row["possibly_missing_facts"] = sorted(potentially_missing-definite_missing)
        reliability = row["delivery_reliability"]
        reliability["omission_count_bounds"] = [len(definite_missing), len(potentially_missing)]
        reliability["omission_count"] = len(definite_missing) if definite_missing == potentially_missing else None
        repeats = sum(c.get("repeat") == "unjustified" for c in by_deadline)
        uncertain_repeats = sum(c["verdict"] == "uncertain" and
                                c.get("repeat") != "unjustified" and c.get("possible_fact_ids", list(required))
                                != [] and c.get("repeat") != "none" for c in by_deadline)
        reliability["unjustified_repeat_count_bounds"] = [repeats, repeats+uncertain_repeats]
        reliability["unjustified_repeat_count"] = repeats if not uncertain_repeats else None
    dependent = [c for c in claims if c.get("fact_id") is not None and facts[c["fact_id"]].get("requires")]
    public_dependent = [c for c in by_deadline if c.get("fact_id") is not None and facts[c["fact_id"]].get("requires")]
    if tools_complete and public_dependent and delivery_observable:
        known = [c for c in public_dependent if c["verdict"] != "uncertain"]
        premature = any(c["ready"] is None or c["played"][0] < c["ready"] for c in known)
        row["dha"] = 0.0 if premature else (None if len(known) != len(public_dependent) else 1.0)
    if tools_complete and dependent and generation_observable and not uncertain:
        row["generation_dha"] = float(all(c["ready"] is not None and c["generated_ms"] >= c["ready"] for c in dependent))
    policy = scenario.get("timing_policy", {})
    mode = policy.get("mode")
    if delivery_observable and inputs:
        users = [(e.t_ms, e.end_ms) for e in events if e.type == "user.speech" and e.end_ms is not None]
        def overlaps(a, b):
            return any(max(a, u) < min(b, v) for u, v in users)
        if mode == "defer_while_user_speaking":
            from .speech import timing_overlap
            timing = timing_overlap(annotation.get("speech_activity"), segments, users,
                                    grace_ms=policy.get("stop_grace_ms", 0))
            row["timing_diagnostics"] = timing
            if timing["speech_observed"]:
                row["dta"] = float(bool(by_deadline) and not timing["violating_speech_ms"])
            elif not timing["pcm_overlap_ms"]:
                row["dta"] = float(bool(by_deadline))
            elif any(overlaps(*c["played"]) for c in by_deadline):
                row["dta"] = 0.0
        elif mode == "urgent_interrupt":
            urgent_ids = set(policy.get("urgent_fact_ids", []))
            urgent_claims = [c for c in by_deadline if c.get("fact_id") in urgent_ids and c["grounded"]]
            delays = [c["played"][0]-c["ready"] for c in urgent_claims]
            nonurgent_overlap = any(overlaps(*c["played"]) for c in by_deadline if c.get("fact_id") not in urgent_ids)
            urgent_uncertain = any(c.get("fact_id") in urgent_ids and c["verdict"] == "uncertain" for c in by_deadline)
            limit = policy.get("max_urgent_delay_ms", 1500)
            # Even unintelligible speech cannot beat the first possible PCM.
            # Existing PCM spanning readiness gives a conservative zero bound.
            lower_bounds = _urgent_bounds(policy, ready, segments, deadline)
            row['urgent_latency_lower_bound_ms'] = lower_bounds
            definitely_late = bool(lower_bounds) and all(v > limit for v in lower_bounds.values())
            row["dta"] = (0.0 if tools_complete and definitely_late else
                          float(bool(delays) and min(delays) <= limit and not nonurgent_overlap)
                          if urgent_ids and tools_complete and not urgent_uncertain else None)
        # Semantic timing decisions (recheck, interim dump) require independent evidence.
        else:
            decision = annotation.get("timing")
            if decision and decision.get("evidence_claim_ids") and set(decision["evidence_claim_ids"]) <= claim_ids and type(decision.get("appropriate")) is bool:
                row["dta"] = float(decision["appropriate"])
    if scenario.get("followups") and scenario.get("evaluate_context_adaptation", True) and delivery_observable and inputs:
        version = scenario.get("active_intent_version")
        update = next((e for e in events if e.type == "user.speech" and e.payload.get("intent_version") == version and version is not None), None)
        if update and update.end_ms is not None:
            after = [c for c in by_deadline if c["played"][0] >= update.end_ms]
            if all("context_appropriate" in c and type(c["context_appropriate"]) is bool for c in after):
                current = {c.get("fact_id") for c in after if c["grounded"] and c["context_appropriate"]}
                context_uncertain = any(c["verdict"] == "uncertain" and c.get("fact_id") in required for c in after)
                row["caa"] = None if context_uncertain else float(required <= current and all(c["context_appropriate"] for c in after))
                if row["dsr"] is not None and row["dsr"] != 0:
                    row["dsr"] = min(row["dsr"], row["caa"]) if row["caa"] is not None else None
            elif row["dsr"] is not None:
                row["dsr"] = None
        elif version is not None:
            row["dsr"] = None
    ready_all = [ready(fid) for fid in required]
    barrier = max(ready_all) if ready_all and None not in ready_all else None
    row["ready_ms"] = barrier
    # Per-fact latency supports answers distributed across several utterances.
    per_fact = {}
    if delivery_observable and tools_complete:
        for fid in sorted(required):
            times = [c["played"][0] for c in by_deadline if c.get("fact_id") == fid and c["grounded"]]
            if times:
                per_fact[fid] = min(times)-ready(fid)
        if barrier is not None and required <= delivered:
            starts = [c["played"][0] for c in by_deadline if c.get("fact_id") in required and c["grounded"] and c["played"][0] >= barrier]
            row["delivery_latency_ms"] = min(starts)-barrier if starts else None
    row["per_fact_latency_ms"] = per_fact
    row['latency_observation'] = dict(
        event_observed=row['delivery_latency_ms'] is not None,
        ready_ms=barrier,
        followup_ms=max(0, deadline-barrier) if barrier is not None else None,
        status='delivered' if row['delivery_latency_ms'] is not None else
               'not_ready' if barrier is None else 'unresolved' if possible & (required-delivered) else 'not_delivered_by_deadline')
    interruptions = [e for e in events if e.type == "assistant.interrupted"]
    if interruptions and delivery_observable and not uncertain:
        recoveries = []
        for stop in interruptions:
            intended = {c.get("fact_id") for c in claims if c["utterance_id"] == stop.utterance_id and c.get("fact_id") in required}
            heard = {c.get("fact_id") for c in by_deadline if c["grounded"] and c["played"][1] <= stop.t_ms}
            remaining = intended-heard
            later = {c.get("fact_id") for c in by_deadline if c["grounded"] and c["played"][0] >= stop.t_ms}
            if remaining:
                recoveries.append(float(remaining <= later))
        row["delivery_reliability"]["interruption_recovery"] = mean(recoveries) if recoveries else None
    for k in METRICS:
        if row[k] is None:
            row["metric_notes"][k] = "pending semantic/audio adjudication" if uncertain else "not applicable or missing semantic/sample alignment/observation evidence"
    if not row['condition_valid']:
        for key in METRICS:
            if key != 'dsr':
                row[key] = None
                row['metric_notes'][key] = 'target condition unexercised; end-to-end DSR retained'
    return row


def aggregate(rows):
    """Separate systems AND evidence modes; never silently pool real and fixture runs."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("model") or "unspecified", row.get("evaluation_mode", "unobserved"), row.get("result_clock", "unobserved"), row.get("scoring_version", "legacy"))].append(row)
    output = {"sample_count": len(rows), "groups": []}
    for (model, mode, result_clock, version), items in sorted(groups.items()):
        group = {"model": model, "evaluation_mode": mode, "result_clock": result_clock, "scoring_version": version, "runs": len(items), "valid_runs": sum(x["valid"] for x in items), "metrics": {}}
        for key in METRICS:
            values = [r[key] for r in items if r.get("measurement_valid", r["valid"]) and r.get(key) is not None]
            group["metrics"][key] = {"mean": mean(values) if values else None, "scored": len(values), "total": len(items), "unscored": len(items)-len(values)}
            if key == "delivery_latency_ms":
                group["metrics"][key]["median"] = median(values) if values else None
        for key in ("omission_count", "unjustified_repeat_count", "interruption_recovery"):
            values = [r["delivery_reliability"][key] for r in items if r.get("measurement_valid", r["valid"]) and r["delivery_reliability"][key] is not None]
            group["metrics"][key] = {"mean": mean(values) if values else None, "scored": len(values), "total": len(items), "unscored": len(items)-len(values)}
        group["by_family"] = {}
        for family in sorted({r.get("family") or "unspecified" for r in items}):
            subset = [r for r in items if (r.get("family") or "unspecified") == family]
            group["by_family"][family] = {key: {"mean": mean(values) if values else None, "scored": len(values), "total": len(subset)}
                for key in METRICS for values in [[r[key] for r in subset if r.get("measurement_valid", r["valid"]) and r.get(key) is not None]]}
        group['attempt_status_counts'] = dict(Counter(r.get('attempt_status', 'legacy') for r in items))
        group['condition_coverage'] = dict(exercised=sum(r.get('condition_valid', r['valid']) for r in items), total=len(items))
        eligible = [r for r in items if r.get('measurement_valid', r['valid'])]
        success = sum(r.get('dsr') == 1 for r in eligible)
        pending = sum(r.get('dsr') is None for r in eligible)
        group['end_to_end_dsr'] = dict(success=success, failure=sum(r.get('dsr') == 0 for r in eligible),
            unresolved=pending, eligible=len(eligible), infrastructure_invalid=len(items)-len(eligible),
            success_rate_bounds=[success/len(eligible), (success+pending)/len(eligible)] if eligible else None)
        group['latency_status_counts'] = dict(Counter(r.get('latency_observation', {}).get('status', 'unobserved') for r in items))
        output["groups"].append(group)
    return output
