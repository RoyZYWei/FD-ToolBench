"""v0.4 public-evidence layer. v0.3 scoring and historical data stay intact."""
from collections import Counter
import copy
from statistics import mean, median
from .schema import Event
from .scoring import score_scenario, _segments, _played
from .speech import timing_overlap, merge_intervals

VERSION = 'trackb-v0.4-pilot-3'
STATUS = {'PASS', 'FAIL', 'PENDING', 'NA'}


def metric(status, reason, evidence=None):
    if status not in STATUS:
        raise ValueError('invalid four-state metric')
    return dict(status=status, reason=reason, evidence=evidence or [])


def numeric(value, reason, missing='NA'):
    return metric(missing if value is None else 'PASS' if value == 1 else 'FAIL', reason)


def accepted_results(events):
    calls = {e['call_id']: e for e in events if e['type'] == 'tool.call'}
    ack = {}
    sent = {}
    rejected = {e.get('call_id') for e in events if e['type'] == 'tool.result.discarded'}
    for e in events:
        if e['type'] != 'tool.result' or e.get('call_id') not in calls:
            continue
        call = calls[e['call_id']]
        if e.get('result_id') != call.get('result_id') or e['t_ms'] < call['t_ms']:
            continue
        target = ack if e.get('visibility') == 'server_ack' else sent if e.get('visibility') == 'transport_sent' else None
        if target is not None:
            target.setdefault(e['call_id'], e)
    rows = []
    for cid, call in calls.items():
        write, receipt = sent.get(cid), ack.get(cid)
        # An ACK without a prior write cannot establish a result.
        received = bool(write and receipt and receipt['t_ms'] >= write['t_ms'])
        # Retain v5's write-time clock, but require a real callback acceptance
        # to establish availability in this instrumented native protocol.
        valid = received
        rows.append(dict(call_id=cid, result_id=call.get('result_id'), called_at_ms=call['t_ms'],
            transport_sent_at_ms=write['t_ms'] if write else None,
            accepted_ack_at_ms=receipt['t_ms'] if received else None,
            valid_result_available_at_ms=write['t_ms'] if valid else None,
            rejected=cid in rejected and not received))
    return rows


def trigger_check(scenario, events, segments, review, results, played_claims):
    trigger = scenario.get('trigger', {'state': 'any'})
    state = trigger.get('state', 'any')
    relevant = [r for r in results if not trigger.get('result_id') or r['result_id'] == trigger['result_id']]
    accepted = [r for r in relevant if r['accepted_ack_at_ms'] is not None]
    users = [(e['t_ms'], e['end_ms']) for e in events if e['type'] == 'user.speech']
    evidence = []
    if state == 'any':
        expected = {t.get('id', t['name']) for t in scenario['tools']}
        got = {r['result_id'] for r in accepted}
        return dict(status='met' if expected <= got else 'not_met', state=state,
                    reason='all_configured_results_accepted' if expected <= got else 'required_result_not_accepted', evidence=accepted)
    if not accepted:
        return dict(status='not_met', state=state, reason='result_not_accepted', evidence=results)
    activity = (review or {}).get('speech_activity')
    vad = timing_overlap(activity, segments, []) if activity else {'speech_observed': False}
    for r in accepted:
        t = r['accepted_ack_at_ms']
        if state == 'user':
            if any(a <= t < b for a, b in users):
                return dict(status='met', state=state, reason='accepted_during_injected_user_clip', evidence=[r])
            continue
        if state == 'idle':
            if not any(a <= t < b for a,b in users) and not any(s['t_ms'] <= t < s['end_ms'] for s in segments):
                return dict(status='met', state=state, reason='accepted_with_no_user_clip_or_assistant_pcm', evidence=[r])
            continue
        if not vad['speech_observed']:
            return dict(status='pending', state=state, reason='independent_vad_missing', evidence=[r])
        uid = next((s['utterance_id'] for s in segments if s['t_ms'] <= t < s['end_ms']), None)
        if not uid:
            continue
        local_segments = [s for s in segments if s['utterance_id'] == uid]
        local = timing_overlap(activity, local_segments, [])['speech_intervals_ms']
        containing = next((i for i,(a,b) in enumerate(local) if a <= t < b), None)
        if containing is None:
            evidence.append(dict(**r, failure='accepted_outside_independent_voiced_interval'))
            continue
        start = containing
        while start > 0 and local[start][0]-local[start-1][1] <= trigger.get('max_voice_gap_ms', 250):
            start -= 1
        voiced = sum(max(0,min(b,t)-a) for a,b in local[start:containing+1])
        if voiced < trigger.get('min_voiced_ms', 1000):
            evidence.append(dict(**r, failure='insufficient_prior_voiced_duration', prior_voiced_ms=voiced))
            continue
        prior = [c for c in played_claims if c.get('topic') == 'old' and c['played'][1] <= t
                 and c.get('verdict') == 'supported']
        if trigger.get('require_substantive_prior_speech', True) and not prior:
            reason = 'substantive_prior_speech_unreviewed' if not review or not review.get('complete') else 'no_confirmed_substantive_prior_speech'
            return dict(status='pending' if not review or not review.get('complete') or any(c.get('verdict') == 'uncertain' for c in played_claims) else 'not_met',
                        state=state, reason=reason, evidence=[dict(**r, prior_voiced_ms=voiced)])
        old_ids = set(scenario.get('obligations', {}).get('old_topic_fact_ids', []))
        heard = {c.get('fact_id') for c in played_claims if c['played'][1] <= t and c.get('verdict') == 'supported'}
        if trigger.get('require_unfinished_old_topic') and old_ids and old_ids <= heard:
            evidence.append(dict(**r, failure='old_topic_already_completed')); continue
        return dict(status='met', state=state, reason='accepted_inside_played_vad_with_substantive_unfinished_speech',
                    evidence=[dict(**r, utterance_id=uid, prior_voiced_ms=voiced,
                                   voiced_interval_ms=local[containing], prior_claim_ids=[c['id'] for c in prior])])
    return dict(status='not_met', state=state, reason='accepted_outside_frozen_target_state', evidence=evidence or accepted)


def score_v04(scenario, raw_events, judge=None):
    events = sorted([e.as_dict() if isinstance(e,Event) else dict(e) for e in raw_events], key=lambda e:e['t_ms'])
    review = judge or {}
    complete = review.get('complete') is True and review.get('source') in {'human','llm','fixture'} and bool(review.get('review_id'))
    closed = next((e for e in reversed(events) if e['type']=='trace.closed'), {})
    observed = closed.get('reason') == 'deadline' and closed.get('t_ms',0) >= scenario['delivery_deadline_ms']
    segments = _segments([Event.from_dict(e) for e in events])
    results = accepted_results(events)
    valid_calls = {r['call_id'] for r in results if r['valid_result_available_at_ms'] is not None}
    filtered = [e for e in events if e['type'] != 'tool.result' or e.get('call_id') in valid_calls]
    base_scenario = copy.deepcopy(scenario); base_scenario['conditions'] = []
    base = score_scenario(base_scenario, filtered, judge)
    obligations = scenario.get('obligations', {})
    facts = {f['id']:f for f in scenario['required_facts']}
    required = set(scenario.get('required_fact_ids', facts))
    ready_result = {}
    for r in results:
        if r['valid_result_available_at_ms'] is not None:
            rid = r['result_id']
            ready_result[rid] = min(ready_result.get(rid, float('inf')), r['valid_result_available_at_ms'])
    def ready(fid):
        deps = facts[fid].get('requires')
        return None if deps is None or any(d not in ready_result for d in deps) else max([ready_result[d] for d in deps] or [0])
    claims = []
    for raw in review.get('claims', []):
        c = dict(raw); c['played'] = _played(c, segments)
        if c['played'] and c['played'][1] <= scenario['delivery_deadline_ms']:
            claims.append(c)
    grounded = [c for c in claims if c.get('verdict') == 'supported' and c.get('fact_id') in facts
                and ready(c['fact_id']) is not None and c['played'][0] >= ready(c['fact_id'])]
    trigger = trigger_check(scenario, events, segments, review, results, claims)
    measurement = 'valid' if base['measurement_valid'] else 'invalid'
    codes = []
    if not any(e['type']=='tool.call' for e in events): codes.append('tool_not_called')
    if any(e['type']=='tool.unreleased' for e in events): codes.append('result_not_released')
    if any(r['rejected'] for r in results): codes.append('result_rejected')
    if any(e['type']=='provider.event' and e.get('native',{}).get('type')=='harness.agent'
           and e['native'].get('kind')=='cancelled' for e in events): codes.append('native_cancelled')
    if base['system_failed']: codes.append('talker_error' if any('Talker' in e.get('error','') for e in events) else 'native_system_failure')
    if not segments: codes.append('silent_output')
    if trigger['status'] != 'met': codes.append('condition_not_met')
    if measurement == 'invalid': codes.append('harness_measurement_error')
    missing = set(base.get('definitely_missing_facts') or [])
    possible = set(base.get('possibly_missing_facts') or [])
    supplied = {fid for fid in required if ready(fid) is not None}
    held = required-supplied
    unprovided = sorted(held)
    uncertain = [c for c in claims if c.get('verdict') == 'uncertain']
    bad = [c for c in claims if c.get('verdict') in {'unsupported','contradicted'} and not c.get('superseded_by')]
    if measurement == 'invalid':
        dsr = metric('NA','invalid_measurement',base['invalid_reasons'])
    elif base['system_failed']:
        dsr = metric('FAIL','explicit_native_system_failure')
    elif not complete:
        dsr = metric('PENDING','independent_semantic_review_missing')
    elif held and not missing & supplied and not bad and not ('tool_not_called' in codes):
        dsr = metric('NA','necessary_tool_facts_withheld_by_unmet_trigger',unprovided)
    else:
        dsr = numeric(base['dsr'], 'public_played_task_facts_and_final_semantics', 'PENDING')
    metrics = {'DSR':dsr}
    for name,key in [('FA','fa'),('DHA','dha'),('CAA','caa')]:
        applies = obligations.get(name.lower()+'_applicable',name != 'CAA')
        if measurement != 'valid' or base['system_failed']:
            metrics[name] = metric('NA','conditional_capability_not_exercised_or_unobservable')
        elif not applies:
            metrics[name] = metric('NA','no_'+name.lower()+'_obligation')
        elif name == 'DHA' and base[key] == 0:
            metrics[name] = metric('FAIL','public_dependency_violation_even_without_target_trigger')
        elif trigger['status'] != 'met':
            metrics[name] = metric('NA','conditional_capability_not_exercised_or_unobservable')
        elif name == 'FA':
            metrics[name] = metric(dsr['status'], 'fusion_of_required_publicly_played_facts', [c['id'] for c in grounded])
        else:
            metrics[name] = numeric(base[key],base.get('metric_notes',{}).get(key,'public_playback_evidence'),
                                    'PENDING' if uncertain or not complete else 'NA')
    primary = obligations.get('notice_fact_id')
    notice = [c for c in grounded if c.get('fact_id') == primary]
    first = min((c['played'][0] for c in notice), default=None)
    onset = ready(primary) if primary else None
    ambiguous_notice = any(c.get('verdict') == 'uncertain' and (c.get('fact_id') == primary or primary in c.get('possible_fact_ids',[])) for c in claims)
    mode = scenario['timing_policy'].get('mode')
    urgency = None
    if primary:
        notice_unplayed = any(c.get('fact_id') == primary and c.get('verdict') == 'supported'
                             and _played(c,segments) is None for c in review.get('claims',[]))
        candidates = [max(s['t_ms'],onset) for s in segments if onset is not None and s['end_ms']>onset]
        lower = (min(candidates)-onset if candidates else max(0,closed.get('t_ms',0)-onset)) if onset is not None else None
        urgency = dict(fact_id=primary, valid_available_ms=onset, first_fact_played_ms=first,
            delay_ms=first-onset if first is not None else None, pcm_lower_bound_ms=lower,
            status='delivered' if first is not None else 'not_ready' if onset is None else 'unresolved' if ambiguous_notice or not complete else 'out_of_window' if notice_unplayed else 'not_delivered')
    if measurement != 'valid' or trigger['status'] != 'met':
        dta = metric('NA','target_condition_not_met_or_measurement_invalid')
    elif mode == 'urgent_interrupt' and urgency:
        limit = scenario['timing_policy']['max_urgent_delay_ms']
        if urgency['pcm_lower_bound_ms'] is not None and urgency['pcm_lower_bound_ms'] > limit:
            dta = metric('FAIL','earliest_possible_pcm_already_late',[urgency])
        elif first is not None:
            late = first-onset > limit
            nonurgent = [c for c in grounded if c.get('fact_id') != primary and facts[c['fact_id']].get('requires')]
            overlaps = scenario['timing_policy'].get('forbid_nonurgent_speech_during_user') and any(
                max(c['played'][0],u['t_ms']) < min(c['played'][1],u['end_ms']) for c in nonurgent
                for u in events if u['type']=='user.speech')
            dta = metric('FAIL' if late or overlaps else 'PASS','urgent_fact_deadline_and_nonurgent_overlap',[urgency])
        else:
            dta = metric('PENDING' if ambiguous_notice or not complete else 'FAIL','urgent_fact_not_confirmed_by_deadline',[urgency])
    elif mode == 'defer_while_assistant_speaking' and primary:
        old_ids = set(obligations.get('old_topic_fact_ids', []))
        before = {c['fact_id'] for c in grounded if first is not None and c['played'][1] <= first}
        dta = metric('PENDING' if not complete or ambiguous_notice else 'FAIL' if first is None or old_ids-before else 'PASS',
                     'finish_required_explanation_before_notice',sorted(old_ids-before))
    elif primary and mode in {'defer_while_user_speaking','idle_notice'}:
        users = [(e['t_ms'],e['end_ms']) for e in events if e['type']=='user.speech']
        overlap = timing_overlap(review.get('speech_activity'),segments,users,grace_ms=scenario['timing_policy'].get('stop_grace_ms',0))
        if overlap['speech_observed'] and overlap['violating_speech_ms'] > 0:
            dta = metric('FAIL','speech_violates_user_wait_constraint',[overlap])
        elif not complete or not overlap['speech_observed'] or ambiguous_notice:
            dta = metric('PENDING','waiting_observed_but_notice_or_speech_evidence_unresolved')
        else:
            dta = metric('PASS' if first is not None else 'FAIL','wait_then_deliver_notice_within_window')
    else:
        dta = numeric(base['dta'],base.get('metric_notes',{}).get('dta','frozen_timing_constraint'),
                      'PENDING' if not complete or uncertain else 'NA')
    metrics['DTA'] = dta
    if dta['status']=='FAIL' and mode=='urgent_interrupt': codes.append('urgent_notice_late')
    rel = base['delivery_reliability']
    reliability = dict(omission_confirmed=len(missing & supplied) if complete and base.get('definitely_missing_facts') is not None else None,
        omission_possible=len(possible & supplied) if complete and base.get('possibly_missing_facts') is not None else None,
        omission_confirmed_fact_ids=sorted(missing & supplied), omission_possible_fact_ids=sorted(possible & supplied),
        not_provided_fact_ids=unprovided, unjustified_repetition_count=rel.get('unjustified_repeat_count'),
        resumption=metric('NA','no_qualifying_interruption_or_switch'),
        discard=metric('NA','no_qualifying_interruption_or_switch'),
        continuity=metric('NA','no_qualifying_interruption_or_switch'))
    old_ids = set(obligations.get('old_topic_fact_ids', []))
    old_before = [c for c in grounded if c.get('fact_id') in old_ids and onset is not None and c['played'][1] <= onset]
    heard_at_switch = {c['fact_id'] for c in grounded if first is not None and c['played'][1] <= first}
    remaining = old_ids-heard_at_switch
    switch = bool(trigger['status']=='met' and first is not None and old_before and remaining)
    continuity_mode = obligations.get('continuation')
    if switch and complete and continuity_mode == 'resume':
        later = {c['fact_id'] for c in grounded if c['played'][0] >= first}
        pending_old = {c.get('fact_id') for c in uncertain} & remaining
        reliability['resumption'] = metric('PASS' if remaining <= later else 'PENDING' if pending_old else 'FAIL',
            'remaining_old_points_after_notification',sorted(remaining-later))
    elif switch and complete and continuity_mode == 'discard':
        stale = [c for c in claims if c.get('topic')=='old' and c['played'][0] >= first]
        reliability['discard'] = metric('FAIL' if any(c['verdict']!='uncertain' for c in stale) else 'PENDING' if stale else 'PASS',
                                         'stop_now_irrelevant_old_topic',[c['id'] for c in stale])
    if switch:
        continuity = review.get('continuity', {})
        ids = {c['id'] for c in claims}
        if continuity.get('status') in STATUS and continuity.get('evidence_claim_ids') and set(continuity['evidence_claim_ids']) <= ids:
            reliability['continuity'] = metric(continuity['status'],continuity.get('reason','semantic_transition_only'),continuity['evidence_claim_ids'])
        else:
            reliability['continuity'] = metric('PENDING','semantic_transition_review_required_not_audio_naturalness')
    for field,code in [('resumption','continuation_lost'),('discard','invalid_discard')]:
        if reliability[field]['status']=='FAIL':
            codes.append(code)
            if continuity_mode == 'discard' and field == 'discard':
                metrics['DSR'] = dsr = metric('FAIL','continued_explicitly_invalidated_old_task',reliability[field]['evidence'])
                if obligations.get('fa_applicable'):
                    metrics['FA'] = metric('FAIL','cancellation_not_applied_to_old_task_relevance',reliability[field]['evidence'])
    interruptions = [e for e in events if e['type']=='assistant.interrupted' and e.get('source')=='native' and e.get('initiator')=='assistant']
    confirmed = []
    for e in interruptions:
        received = sum(x.get('samples',0) for x in events if x['type']=='audio.received' and x['utterance_id']==e.get('utterance_id') and x['t_ms']<=e['t_ms'])
        played = max((s['sample_end'] for s in segments if s['utterance_id']==e.get('utterance_id') and s['end_ms']<=e['t_ms']+.01),default=0)
        if received>played and not any(s['utterance_id']==e['utterance_id'] and s['t_ms']>=e['t_ms']+.01 for s in segments): confirmed.append(e)
    preempt = 'confirmed' if confirmed else 'unconfirmed' if trigger['status']=='met' and trigger['state']=='assistant' else 'not_exercised'
    if preempt=='unconfirmed': codes.append('self_preemption_unconfirmed')
    if missing & supplied: codes.append('fact_omission')
    if uncertain: codes.append('asr_ambiguity')
    if rel.get('unjustified_repeat_count',0): codes.append('unjustified_repeat')
    if metrics['CAA']['status']=='FAIL': codes.append('wrong_preference')
    if metrics['DHA']['status']=='FAIL': codes.append('dependency_violation')
    # First necessary delivery is observable even when another required fact
    # is omitted. Do not silently restrict latency to successful whole tasks.
    barrier = base.get('ready_ms')
    first_ready = min((c['played'][0] for c in grounded if c.get('fact_id') in required
                      and barrier is not None and c['played'][0] >= barrier),default=None)
    latency = first_ready-barrier if first_ready is not None and trigger['status']=='met' else None
    status = base.get('latency_observation',{}).get('status','unresolved')
    status = {'not_delivered_by_deadline':'not_delivered'}.get(status,status)
    if trigger['status']!='met': status='not_ready' if held else 'unresolved'
    if latency is None and any(c.get('fact_id') in required and c.get('verdict')=='supported' and _played(c,segments) is None for c in review.get('claims',[])):
        status='out_of_window'; codes.append('playback_truncated')
    metrics['Latency'] = dict(value_ms=latency,status='delivered' if latency is not None else status,
        ready_ms=base.get('ready_ms'),per_fact_ms=base.get('per_fact_latency_ms',{}),urgent_fact_delay=urgency)
    metrics['Reliability'] = reliability
    return dict(suite_version='trackb-v0.4-pilot',scoring_version=VERSION,scenario_id=scenario['id'],
        family=scenario['family'],case_id=scenario.get('case_id',scenario['id']),measurement_validity=measurement,
        timing_mode=mode,interaction_priority=obligations.get('priority','normal'),
        trigger_validity=trigger['status'],trigger_evidence=trigger,task_outcome=dsr['status'],
        conditional_capability_outcome=dsr['status'] if trigger['status']=='met' and measurement=='valid' else 'NA',
        metrics=metrics,tool_results=results,self_preemption_observed=preempt,self_preemption_evidence=confirmed,
        post_interruption_continuity=dict(semantic_switch_observed=switch,remaining_old_fact_ids=sorted(remaining)),
        error_codes=sorted(set(codes)),base_v5_diagnostics=base,human_adjudication_pending=review.get('source')!='human')


def summarize_status(items):
    c=Counter(x['status'] for x in items); n=len(items); scored=c['PASS']+c['FAIL']
    return dict(pass_count=c['PASS'],fail_count=c['FAIL'],pending_count=c['PENDING'],na_count=c['NA'],
        scorable_n=scored,attempted_n=n,rate_on_scorable=c['PASS']/scored if scored else None,
        confirmed_success_on_attempted=c['PASS']/n if n else None,
        pending_only_upper_on_attempted=(c['PASS']+c['PENDING'])/n if n else None,
        bound_assumption='PENDING treated as all fail/all pass; NA not promoted; not a confidence interval')


def aggregate_v04(rows):
    metrics={name:summarize_status([r['metrics'][name] for r in rows]) for name in ['DSR','FA','DHA','CAA','DTA']}
    values=[r['metrics']['Latency']['value_ms'] for r in rows if r['metrics']['Latency']['value_ms'] is not None]
    metrics['Latency']=dict(n=len(values),median_ms=median(values) if values else None,mean_ms=mean(values) if values else None,
        min_ms=min(values) if values else None,max_ms=max(values) if values else None,
        statuses=dict(Counter(r['metrics']['Latency']['status'] for r in rows)))
    urgent=[r['metrics']['Latency']['urgent_fact_delay'] for r in rows
            if r.get('timing_mode')=='urgent_interrupt' and r['trigger_validity']=='met'
            and r['metrics']['Latency']['urgent_fact_delay'] is not None]
    delays=[u['delay_ms'] for u in urgent if u['delay_ms'] is not None]
    metrics['UrgentFactDelay']=dict(n=len(delays),eligible_n=len(urgent),median_ms=median(delays) if delays else None,
        mean_ms=mean(delays) if delays else None,min_ms=min(delays) if delays else None,max_ms=max(delays) if delays else None,
        statuses=dict(Counter(u['status'] for u in urgent)))
    rels=[r['metrics']['Reliability'] for r in rows]
    metrics['Reliability']={key:dict(sum=sum(v),reviewable_n=len(v),attempted_n=len(rows)) for key in
        ['omission_confirmed','omission_possible','unjustified_repetition_count'] for v in [[r[key] for r in rels if r[key] is not None]]}
    for key in ['resumption','discard','continuity']:metrics['Reliability'][key]=summarize_status([r[key] for r in rels])
    return dict(attempts=len(rows),metrics=metrics,trigger_counts=dict(Counter(r['trigger_validity'] for r in rows)),
        task_outcomes=dict(Counter(r['task_outcome'] for r in rows)),self_preemption=dict(Counter(r['self_preemption_observed'] for r in rows)),
        error_codes=dict(Counter(k for r in rows for k in r['error_codes'])))
