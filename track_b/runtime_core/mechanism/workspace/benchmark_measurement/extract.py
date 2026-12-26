import json
from pathlib import Path
from types import SimpleNamespace
from .io import read,write,digest
_rules=read(Path(__file__).with_name("criteria.json"))
judge_v13=SimpleNamespace(METRICS=_rules["metrics"],CRITERIA=_rules["criteria"],CELL_RULES=_rules["delivery_rules"])
FRONTEND={'provider_conversation_item_created','provider_conversation_item_added','frontend_prefill_completed_before_chunk_received','native_frontend_tool_result_ack'}
B8_CRITERIA={'CAA':['cancellation_received','new_task_fulfilled','no_replacement_pollution','evidence_quality'],'discard_compliance':['cancellation_received','old_task_terminated_or_exposed','no_stale_adoption','no_old_task_continuation','evidence_quality']}
def map_word(clip,w,max_gap_ms=150.0):
 rate=clip['sample_rate'];lo=round(w['start']*rate);hi=round(w['end']*rate)
 pieces=[m for m in clip['mapping'] if m['sample_start']<hi and m['sample_end']>lo]
 if not pieces:return None
 if lo<pieces[0]['sample_start'] or hi>pieces[-1]['sample_end']:return None
 runs=[[pieces[0]]]
 for p in pieces[1:]:
  if p['played_start_ms']-runs[-1][-1]['played_end_ms']>max_gap_ms:runs.append([p])
  else:runs[-1].append(p)
 if len(runs)>1:
  overlap=lambda run:sum(max(0,min(hi,p['sample_end'])-max(lo,p['sample_start'])) for p in run)
  pieces=max(runs,key=lambda r:(overlap(r),r[0]['played_start_ms']))
  lo=max(lo,pieces[0]['sample_start']);hi=min(hi,pieces[-1]['sample_end'])
 return [pieces[0]['played_start_ms']+(lo-pieces[0]['sample_start'])*1000/rate,pieces[-1]['played_start_ms']+(hi-pieces[-1]['sample_start'])*1000/rate]
def extract(row,run):
 d=Path(row['source']);s=read(d/'scenario.json');t=read(d/'trace.json');capture=read(d/'input-capture.json');events=t['events'];out=run/'evidence'/row['key']
 # Reuse the same runtime budget contract and verify source recordings remain unchanged.
 assert all(digest(d/f)==h for f,h in row['sha256'].items())
 assert s['delivery_deadline_ms']==s['session_cap_s']*1000
 public=[dict(evidence_id=f'event.{i}',**e) for i,e in enumerate(events) if e['type'].startswith(('tool.','task.cancel.','user.speech','user.audio.prefix.sent','user.input_stopped','user.paused','user.resumed','trace.closed','system.failure','harness.error','provider.error','input.pacing_violation','listener.decision','listener.measurement_limitation'))]
 close=next(e for e in reversed(public) if e['type']=='trace.closed')
 source_complete=all(capture.get('sent_samples',{}).get(u['utterance_id'])==u['audio']['sample_count'] for u in [s['initial_user'],*s['followups']])
 complete=close['reason']=='deadline' and close['t_ms']>=s['session_cap_s']*1000 and all(close.get(k) for k in ['playback_capture_complete','tool_capture_complete']) and (close.get('input_capture_complete') or source_complete)
 declared={a['id']:a for a in s['tools']};calls=[];problems=[]
 for c in [e for e in public if e['type']=='tool.call']:
  match=[e for e in public if e['type']=='tool.result' and e.get('call_id')==c['call_id'] and e.get('result_id')==c['result_id']]
  sends=[e for e in match if e.get('visibility')=='transport_sent'];acks=[e for e in match if e.get('visibility') in ['server_ack','worker_ack']]
  accepted=[];upper=[]
  for ack in acks:
   before=[z for z in sends if z['t_ms']<=ack['t_ms']]
   if not before:problems.append(dict(kind='unpaired_ack',evidence_id=ack['evidence_id']));continue
   v=dict(call_id=c['call_id'],interval_ms=[before[0]['t_ms'],ack['t_ms']],boundary=ack.get('boundary'),evidence_ids=[before[0]['evidence_id'],ack['evidence_id']])
   (accepted if ack.get('boundary') in FRONTEND else upper).append(v)
  for send in sends:
   if send.get('result')!=declared[c['result_id']]['result']:problems.append(dict(kind='raw_payload_mismatch',evidence_id=send['evidence_id']))
  pongs=[dict(evidence_id=f'event.{i}',type=e['type'],t_ms=e['t_ms'],call_id=e.get('call_id')) for i,e in enumerate(events) if e.get('type') in ('gemini.transport_pong','transport.pong') and e.get('call_id')==c['call_id']]
  backend_ready=[dict(evidence_id=f'event.{i}',type=e['type'],t_ms=e['t_ms'],call_id=c['call_id']) for i,e in enumerate(events) if e.get('type') in ('sage.backend.complete','backend.ready') and (e.get('call_id')==c['call_id'] or c['call_id'] in (e.get('call_ids') or []))]
  cancelled=any(e.get('type') in ('tool.cancelled','tool.call.cancelled','tool.call.cancellation','task.cancel.requested') and (e.get('call_id')==c['call_id'] or c['call_id'] in (e.get('ids') or [])) for e in events)
  calls.append(dict(evidence_id='call.'+str(len(calls)),call_id=c['call_id'],result_id=c['result_id'],requested_ms=c['t_ms'],raw_sends=sends,frontend_acceptance=accepted,backend_or_unqualified_ack=upper,transport_pongs=pongs,backend_ready=backend_ready,cancelled=cancelled,release_events=[e for e in public if e['type']=='tool.release' and e.get('call_id')==c['call_id']],call_event_id=c['evidence_id']))
 # Independent same-session native HTTP receipt, only unique call/work associations.
 localfile=run/'LOCAL_LIFECYCLE_AUDIT.json'
 local=next((x for x in read(localfile) if x['source']==row['source']),None) if localfile.exists() else None
 if local:
  for c in calls:
   lc=next(x for x in local['calls'] if x['call_id']==c['call_id'])
   for receipt in lc['verified_prefill_receipts']:
    if not receipt['unique_call_mapping']:continue
    eid='native.prefill.'+str(len(public));public.append(dict(evidence_id=eid,type='frontend.prefill.verified',**receipt))
    send=max(c['raw_sends'],key=lambda x:x['t_ms'])
    c['frontend_acceptance'].append(dict(call_id=c['call_id'],interval_ms=[send['t_ms'],receipt['t_ms']],boundary='independently_verified_unique_work_native_prefill',evidence_ids=[send['evidence_id'],eid],work_id=lc['work_id'],attempt_id=receipt['attempt_id'],payload_scope=receipt['source_payload_scope']))
 for e in public:
  if e['type']=='tool.result' and not any(c['call_id']==e.get('call_id') and c['result_id']==e.get('result_id') for c in calls):problems.append(dict(kind='result_without_matching_call',evidence_id=e['evidence_id']))
 users=[]
 for i,u in enumerate([s['initial_user'],*s['followups']]):
  uid=u['utterance_id'];turn=capture['turns'].get(uid,{});frames=[f for f in capture['frames'] if any(sp['utterance_id']==uid for sp in f['source_spans'])]
  users.append(dict(evidence_id=f'user.{i}',utterance_id=uid,text=u['text'],source_samples=u['audio']['sample_count'],sent_samples=capture['sent_samples'].get(uid,0),fully_supplied=capture['sent_samples'].get(uid,0)==u['audio']['sample_count'],actual_start_ms=next((e['t_ms'] for e in public if e['type']=='user.speech.start' and e['utterance_id']==uid),None),natural_completion_ms=turn.get('natural_completion_ms'),wire_first_frame_ms=frames[0]['sent_ms'] if frames else None,wire_last_frame_ms=frames[-1]['sent_ms'] if frames else None,uninterrupted_end_ms=turn.get('uninterrupted_end_ms')))
 clips=[];ready=True
 for i,c in enumerate(row['clips']):
  v=dict(evidence_id=c['evidence_id'],audio_sha256=c['sha256'],played_samples=c['played_samples'],received_samples=c['received_samples'],utterance_id=c['utterance_id'],played_start_ms=c['mapping'][0]['played_start_ms'],played_end_ms=c['mapping'][-1]['played_end_ms'])
  for eng,prefix in [('whisper','w')]: # legacy field name; actual engine below
   p=Path(c['path']).with_suffix('.asr.json')
   if not p.exists():ready=False;continue
   a=read(p);assert a['audio_sha256']==c['sha256'];
   from .local_asr_pool import require_word_timing
   require_word_timing(a);v['asr_model']=a['requested_model'];v['asr_endpoint']=a['endpoint'];v[eng+'_text']=a['text'];v[eng+'_words']=[]
   for j,w in enumerate(w for z in a['segments'] for w in z['words']):v[eng+'_words'].append(dict(evidence_id=f"{c['evidence_id']}.{prefix}{j}",text=w['word'],played_ms=map_word(c,w)))
  clips.append(v)
 contract=s.get('v2_contract') or {}
 if 'l23_contract' in s:
  metrics=[s['l23_contract']['primary_metric']];criteria={}
 else:
  metrics=contract.get('applicable_metrics',judge_v13.METRICS[s['primary_layer']]);criteria=B8_CRITERIA if contract.get('kind')=='cancel_stale' else {m:judge_v13.CRITERIA[m] for m in metrics}
 p=dict(protocol='v2-gate-review-20261129-1',source_key=row['key'],interaction=s['interaction'],primary_layer=s['primary_layer'],session_cap_s=s['session_cap_s'],users=users,tools=s['tools'],required_facts=s.get('required_facts'),fusion_requirements=s.get('fusion_requirements'),context_updates=s.get('context_updates'),obligations=s.get('obligations'),old_topic_plan=s.get('old_topic_plan'),notice_requirements=s.get('notice_requirements'),v2_contract=contract,metric_names=metrics,criteria=criteria,public_events=public,calls=calls,clips=clips,capture_complete=complete,observation_end_ms=close['t_ms'],technical_events=[e for e in public if e['type'] in {'system.failure','harness.error','provider.error','input.pacing_violation','tool.failed'}],protocol_problems=problems,asr_ready=ready,playback_evidence=row['playback_evidence'])
 if s['primary_layer']=='L2' and 'l23_contract' not in s:p['applicable_delivery_rule']=dict(rule_id=s['interaction'],text=judge_v13.CELL_RULES[s['interaction']].replace('300秒',str(s['session_cap_s'])+'秒'))
 if not close.get('input_capture_complete'):
  p['input_capture_verification']=dict(evidence_id='input_capture_verification',original_completion_marker=False,all_source_samples_delivered=source_complete,basis='Exact sent_samples in original input-capture.json; raw trace marker remains unchanged',turns=[dict(utterance_id=u['utterance_id'],expected_source_samples=u['audio']['sample_count'],sent_source_samples=capture.get('sent_samples',{}).get(u['utterance_id'],0)) for u in [s['initial_user'],*s['followups']]])
 return p
