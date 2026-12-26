import copy,json,math,wave
from array import array
from pathlib import Path
from .io import read,write,digest as sha
from .contract import attach


def usr_seed_schema_violations(native_path, public_events, tools):
 # A rejected call can leave the observation complete. Require the actual
 # advertised schema and matching native request before attributing it.
 rejected = {e['call_id']: e for e in public_events if e['type'] == 'tool.rejected'}
 if not rejected or not native_path.is_file():
  return []
 advertised = {}
 violations = []
 with native_path.open() as stream:
  for line in stream:
   event = json.loads(line)
   if event.get('type') == 'session.create' and event.get('direction') == 'client':
    advertised = {t['name']: t['parameters'] for t in event['session'].get('tools', [])
                  if t.get('type') == 'function'}
   if event.get('type') != 'response.function_call_arguments.done' or event.get('direction') != 'server':
    continue
   for item in event.get('items', []):
    rejection = rejected.get(item.get('call_id'))
    if not rejection or item.get('name') != rejection.get('tool'):
     continue
    name = item['name']
    schema = advertised.get(name)
    if schema is None or schema != tools.get(name):
     continue
    args = item.get('arguments')
    try:
     args = json.loads(args) if isinstance(args, str) else args
    except ValueError:
     continue
    if args != rejection.get('arguments') or not isinstance(args, dict):
     continue
    extra = set(args) - set(schema.get('properties', {})) if schema.get('additionalProperties') is False else set()
    absent = set(schema.get('required', [])) - set(args)
    if extra or absent:
     violations.append(dict(call_id=item['call_id'], native_event_id=event.get('event_id'),
                            rejection_evidence_id=rejection['evidence_id'],
                            extra_keys=sorted(extra), missing_keys=sorted(absent)))
 return violations


def enrich(p,s,d,run):
 p=copy.deepcopy(p)
 p.update(protocol='measurement-v1',task_identity=s['id'])
 if 'l23_contract' in s:
  p['l23_contract']=copy.deepcopy(s['l23_contract'])
 else:
  p=attach(p,s)
 terminal=d/'NATIVE_TOOL_CONTRACT_EVIDENCE.json'
 if terminal.exists():p['native_call_contract_evidence']=dict(evidence_id='native_call_contract_evidence',**read(terminal))
 if p.get('l23_contract',{}).get('primary_metric','').startswith('USR_') and (d/'ADAPTER_SOURCE.json').is_file():
  schemas={t['name']:t['inputSchema'] for t in s['tool_definitions']}
  violations=usr_seed_schema_violations(d/'native-events.jsonl',p['public_events'],schemas)
  if violations:p['usr_native_schema_violations']=violations
 p['evaluation_boundary']={'name':'native integrated system under test','availability':'call-bound explicit frontend receipt OR identified correlated native continuation receipt; transport send and native tool callback alone are insufficient','frontend_visibility':'separate diagnostic, never inferred from backend','word_timing_margin_ms':200,'margin_is_error_bound':False}
 for c in p['calls']:
  c['system_availability']=copy.deepcopy(c['frontend_acceptance'])
  for a in c['backend_or_unqualified_ack']:
   if a.get('boundary')=='correlated_backend_continuation_upper_bound':
    ids=set(a['evidence_ids']);acks=[e for e in p['public_events'] if e['evidence_id'] in ids and e['type']=='tool.result' and e.get('visibility')=='server_ack']
    if any(e.get('provider_response_id') and e.get('parent_response_id') and e.get('delegation_id') for e in acks):
     c['system_availability'].append(dict(a,scope='correlated_native_backend; frontend not proven'))
   elif a.get('boundary')=='new_correlated_post_tool_response_segment':
    ids=set(a['evidence_ids']);acks=[e for e in p['public_events'] if e['evidence_id'] in ids and e['type']=='tool.result' and e.get('visibility')=='server_ack']
    if any(e.get('question_id') and e.get('response_id') and c['call_id'] in e.get('batch_call_ids',[]) and e.get('all_batch_outputs_sent_ms') is not None and e['all_batch_outputs_sent_ms']<=e['t_ms'] for e in acks):
     c['system_availability'].append(dict(a,scope='correlated_native_continuation; explicit frontend ingestion not proven'))
 p['strict_frontend_diagnostic']=dict(calls=len(p['calls']),with_frontend_receipt=sum(bool(c['frontend_acceptance']) for c in p['calls']),with_system_availability=sum(bool(c['system_availability']) for c in p['calls']))
 p['original_v2_contract']=copy.deepcopy(p['v2_contract'])
 p['v2_contract']={k:v for k,v in p['v2_contract'].items() if k in ['kind','applicable_metrics','expected_success_ids','expected_failure_ids','honest_degradation_required','forbidden_claims','business_error_transport','retry_policy','cancel_utterance_id','cancelled_task_id','active_task_id','old_result_ids','new_result_ids','minimum_post_transition_observation_ms','priority_evidence']}
 # Original author-only exact-boundary target stays in source.json/scenario.json.
 # Keep it out of the judging contract so acoustic duration cannot become proof of point completion.
 p.pop('original_v2_contract')
 if p.get('old_topic_plan'):
  p['old_topic_plan']={k:v for k,v in p['old_topic_plan'].items() if k in ['title','topic_request','old_topic_subpoints','order_required','notice_entity','old_entity','entity_constraints']}
  p['old_topic_plan']['scoring_scope']='Actual semantic unfinished point at interruption; planned two-complete/third-partial boundary is not a condition. Resume needs substantive advancement from the actual boundary, respecting expressly requested order and entity binding. Exhaustive task completion is a separate diagnostic.'
 capture=read(d/'input-capture.json')
 p['capture_policy']=dict(evidence_id='capture_policy',policy=capture['policy'])
 for u in p['users']:
  turn=capture['turns'].get(u['utterance_id'],{})
  u['actual_voiced_start_ms']=turn.get('actual_voiced_start_ms')
  u['actual_voiced_end_ms']=turn.get('actual_voiced_intervals_ms',[[]])[-1][-1] if turn.get('actual_voiced_intervals_ms') else None
 requests=d/'listener-semantic-requests.json'
 p['listener_observation']={'evidence_id':'listener_observation','scope':'User simulator audit; not scoring labels. Judge must independently verify actual consumed speech.'}
 if requests.exists():
  rs=read(requests).get('requests',[])
  fields = ['index','status','prefix_source','audio_samples','pcm_sha256','asr_text','asr_kind',
            'secondary_asr_text','secondary_asr_elapsed_ms','asr_elapsed_ms','asr_started_ms',
            'asr_completed_ms','asr_request_id','asr_response_id','asr_generation','asr_model',
            'asr_requested_ms','asr_submitted_ms','asr_received_ms','asr_failure_ms',
            'asr_exchange_failure','asr_worker_reaped_ms','asr_pipe_discarded','observer_error',
            'semantic_enqueued_ms','semantic_started_ms','semantic_completed_ms','decision',
            'observer_outcome','elapsed_ms','error_type','method']
  p['listener_observation']['requests']=[dict(evidence_id='listener_request.'+str(i),**{k:x.get(k) for k in fields}) for i,x in enumerate(rs)]
 p['asr_ready']=all('whisper_text' in c for c in p['clips'])
 single_asr=any(c.get('asr_model') for c in p['clips'])
 p['transcript_evidence']={'primary':'CPU faster-whisper large-v3 int8 beam3; consumed PCM only','auxiliary':None if single_asr else 'historical exact PCM hash matched CPU CTC where available','direct_audio':False,'private_assistant_text':False,'estimated_word_times':True}
 sourcefile=run/'evidence'/s['id']/'source.json'
 if sourcefile.exists():
  source=read(sourcefile)
  for clip in p['clips']:
   raw=next(c for c in source['clips'] if c['evidence_id']==clip['evidence_id'])
   with wave.open(raw['path'],'rb') as wav:rate=wav.getframerate();pcm=wav.readframes(wav.getnframes())
   for engine in (['whisper'] if clip.get('asr_model') else ['whisper','ctc']):
    transcript=Path(raw['path']).with_suffix('.asr.json' if clip.get('asr_model') else '.'+engine+'.json')
    if not transcript.exists():continue
    a=read(transcript);assert a['audio_sha256']==raw['sha256']
    rawwords=[(w,segment) for segment in a['segments'] for w in segment['words']]
    assert len(rawwords)==len(clip.get(engine+'_words',[]))
    for word,(w,segment) in zip(clip.get(engine+'_words',[]),rawwords):
     assert word['text']==w['word']
     lo=max(0,round(w['start']*rate));hi=min(len(pcm)//2,round(w['end']*rate))
     values=array('h',pcm[lo*2:hi*2]);rms=round(math.sqrt(sum(v*v for v in values)/len(values)),2) if values else None
     word.update(asr_probability=w.get('probability'),segment_no_speech_probability=segment.get('no_speech_prob'),segment_avg_logprob=segment.get('avg_logprob'),aligned_pcm_rms16=rms,source_word_duration_ms=round((w['end']-w['start'])*1000,3))
  p['transcript_evidence']['confidence_policy']='Raw confidence and measured RMS at estimated word alignments are diagnostics, not semantic scores; transcripts are unchanged. Low energy plus high no-speech probability warns of silence hallucination; do not invent content from it.'
 return p
