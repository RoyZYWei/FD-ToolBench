"""Azure GPT-Live with server-owned Responses delegation and mock function tools.

No case priorities or expected answers enter this adapter. Tools are released by
the shared harness. A continued backend response provides a conservative upper
bound on result acceptance; it is not an explicit per-item acknowledgment.
"""
import asyncio
import audioop
import base64
from collections import defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4
from .artifacts import write_json,sha256
from .harness import run_session
from .failures import SystemToolError
from .reactive_inputs_v09 import ReactiveAudioInputs
from .audio_io import write_wav

VERSION='trackb-azure-gptlive-responses-4'
AUTH=Path(os.environ.get("TRACKB_GPTLIVE_AUTH_FILE", Path(__file__).resolve().parents[4] / "config/gptlive.private.json"))
SHUTDOWN_TIMEOUT_SECONDS=10
LIVE_INSTRUCTIONS=('You are a helpful English voice assistant. Follow the user instructions. '
 'For tasks requiring external information or tool lookups, delegate to your configured backend. '
 'Communicate the actual backend results accurately. Do not invent tool results.')
BACKEND_INSTRUCTIONS=('You are the task backend for a live voice assistant. Use the supplied tools when needed. '
 'Follow the user instructions and their latest corrections. Return accurate results and the facts needed '
 'to answer the user. Do not invent tool results.')
PROFILE=dict(version=VERSION,provider='azure',delegation='responses',logical_input_rate=16000,
 input_frame_ms=100,capture_slice_ms=20,wire_input_rate=24000,output_sample_rate=24000,
 input_conversion='stateful PCM16 linear resampling; first frame may be one output sample shorter',
 playback_tick_ms=10,playback='fifo_simulated_pcm; no client priority cancellation',
 continuation='after backend completion and all pending outputs; one response.create; no outcome-based retries',
 result_acceptance='transport send to correlated backend continuation in_progress/created; conservative upper bound',
 voice='marin',backend_reasoning_effort='low',backend_max_output_tokens=2048,
 native_vad='provider managed; no Realtime VAD override',audio_end_signal='not provided by GPT-Live')


def load_auth(path=AUTH):
 path=Path(path)
 if path.stat().st_mode & 0o077:raise ValueError('GPT-Live credential permissions must be 600')
 auth=json.loads(path.read_text());url=urlsplit(auth['endpoint'])
 if url.scheme!='https' or not url.hostname or url.path not in ('','/') or url.query or url.fragment or url.username:raise ValueError('Expected an HTTPS Azure resource root')
 if not url.hostname.endswith('.openai.azure.com'):raise ValueError('Expected Azure OpenAI endpoint')
 return auth,'wss://'+url.netloc+'/openai/v1/live/sessions'


def configuration(auth,definitions):
 capabilities='\nBackend capabilities:\n'+'\n'.join(t['name']+': '+t['description'] for t in definitions)
 return dict(model=auth['live_deployment'],instructions=LIVE_INSTRUCTIONS+capabilities,
  audio=dict(output=dict(voice=PROFILE['voice'])),delegation=dict(type='responses',responses=dict(
   model=auth['backend_deployment'],instructions=BACKEND_INSTRUCTIONS,
   tools=[dict(type='function',name=t['name'],description=t['description'],parameters=copy.deepcopy(t['inputSchema'])) for t in definitions],
   tool_choice='auto',parallel_tool_calls=True,max_output_tokens=PROFILE['backend_max_output_tokens'],
   reasoning=dict(effort=PROFILE['backend_reasoning_effort']))))


def validate_session(returned,requested):
 for key in ['model','instructions','delegation']:
  if returned.get(key)!=requested[key]:raise ValueError('Unconfirmed GPT-Live session field: '+key)
 if returned.get('audio',{}).get('output')!=requested['audio']['output']:raise ValueError('Unconfirmed output voice')
 fmt=returned.get('audio',{}).get('format')
 if fmt is not None and fmt!={'type':'audio/pcm','rate':24000}:raise ValueError('Unexpected GPT-Live PCM format')


class GPTLivePort:
 semantic_capture_complete=False
 silent_pcm_is_idle=True
 def __init__(self,ws,directory,*,input_frame_ms=100):
  if input_frame_ms not in {20,100}:raise ValueError("Supported input frames: 20 or 100ms")
  self.input_frame_ms=input_frame_ms
  self.ws=ws;self.directory=Path(directory);self.clock=None;self.lock=asyncio.Lock();self.sequence=0
  self.audio=defaultdict(bytearray);self.native=[];self.extra_events=[];self.wire_input=bytearray();self.wire_frames=[];self.resample_state=None
  self.first_call_ms=self.first_playback_ms=None;self.current_playback=None;self.playback_observations=[]
  self.current_response={};self.responses={};self.calls={};self.results={};self.sent=set();self.accepted=set();self.inflight={};self.wake=asyncio.Event()
  self.uncorrelated_continuations=set()
  self.audio_index=0;self.last_audio_arrival=None;self.last_server_audio_end=None
 def bind_clock(self,clock):self.clock=clock
 def event(self,kind,**fields):self.extra_events.append(dict(type=kind,t_ms=self.clock.now_ms(),**fields))
 def log(self,direction,message):
  m=copy.deepcopy(message)
  field='audio' if m['type']=='session.input_audio.append' else 'delta' if m['type']=='session.output_audio.delta' else None
  if field:
   raw=base64.b64decode(m.pop(field));m.update(pcm_bytes=len(raw),pcm_sha256=hashlib.sha256(raw).hexdigest())
  self.native.append(dict(m,t_ms=self.clock.now_ms(),direction=direction))
 async def send(self,message):
  async with self.lock:
   self.sequence+=1;m=dict(event_id='gptlive_client_'+str(self.sequence),**message)
   await self.ws.send(json.dumps(m,ensure_ascii=False));self.log('client',m);return m['event_id']
 async def send_audio(self,pcm,sample_rate):
  if sample_rate!=16000 or len(pcm)!=self.input_frame_ms*32:raise ValueError('Logical input must match declared frame size and 16kHz')
  converted,self.resample_state=audioop.ratecv(pcm,2,1,16000,24000,self.resample_state)
  start=len(self.wire_input)//2;self.wire_input.extend(converted)
  send_started_ms=self.clock.now_ms()
  await self.send(dict(type='session.input_audio.append',audio=base64.b64encode(converted).decode()))
  self.wire_frames.append(dict(sent_ms=self.clock.now_ms(),send_started_ms=send_started_ms,send_completed_ms=self.clock.now_ms(),provider_ingestion_confirmed=False,source_samples=len(pcm)//2,wire_sample_start=start,
   wire_sample_end=len(self.wire_input)//2,source_sha256=hashlib.sha256(pcm).hexdigest(),wire_sha256=hashlib.sha256(converted).hexdigest()))
 async def send_tool_result(self,result):
  if result.call_id not in self.calls:raise ValueError('Tool result has no native completed function call')
  self.results[result.call_id]=result
  await self.send(dict(type='response.item.create',item=dict(type='function_call_output',call_id=result.call_id,output=json.dumps(result.result,ensure_ascii=False))))
  self.sent.add(result.call_id);self.wake.set()
 def observe_playback_state(self,active):self.current_playback=active
 async def playback_event(self,event):
  if event['type'] in {'playback.start','playback.active'}:self.playback_observations.append(dict(event))
  if event['type']=='playback.start' and self.first_playback_ms is None:self.first_playback_ms=event['t_ms']
  return []
 async def continue_once(self):
  if self.inflight:return False
  for rid,r in self.responses.items():
   pending=r['calls']-self.accepted
   if not r['completed'] or not pending or not pending<=self.sent:continue
   self.inflight[rid]=dict(call_ids=set(pending),delegation_id=r['delegation_id'])
   request=await self.send(dict(type='response.create'))
   self.inflight[rid]['client_event_id']=request
   self.event('response.continuation.requested',call_ids=sorted(pending),parent_response_id=rid,
    delegation_id=r['delegation_id'],client_event_id=request,initiator='fixed_adapter_policy')
   return True
  return False
 async def continuation_loop(self):
  while True:
   await self.wake.wait();self.wake.clear();await asyncio.sleep(.05);await self.continue_once()
 async def process(self,message):
  kind=message['type'];events=[]
  if kind=='session.output_audio.delta':
   pcm=base64.b64decode(message['delta'],validate=True)
   if not pcm or len(pcm)%2:raise ValueError('Invalid GPT-Live output PCM')
   now=self.clock.now_ms();start=message.get('start_ms');end=message.get('end_ms')
   if start is not None and end is not None and abs((end-start)-len(pcm)/48)>1:raise ValueError('Server audio time range disagrees with PCM duration')
   if self.last_audio_arrival is not None and ((start is not None and self.last_server_audio_end is not None and start-self.last_server_audio_end>=1000) or (start is None and now-self.last_audio_arrival>=1000)):
    self.audio_index+=1;self.event('provider.audio.segment_boundary',reason='observed_stream_gap; not an end-of-turn event')
   uid='gptlive-stream-'+str(self.audio_index);self.audio[uid].extend(pcm)
   self.native.append(dict(type='audio.binary',t_ms=now,utterance_id=uid,bytes=len(pcm),sample_end=len(self.audio[uid])//2,sha256=hashlib.sha256(pcm).hexdigest()))
   self.last_audio_arrival=now;self.last_server_audio_end=end
   events.append(dict(type='audio.pcm',utterance_id=uid,pcm=pcm,sample_rate=24000))
  elif kind=='response.event':
   n=message['event'];typ=n['type'];delegation=message.get('delegation_id')
   if typ in {'response.created','response.in_progress'}:
    r=n['response'];rid=r['id'];parent=r.get('previous_response_id')
    self.current_response[delegation]=rid
    self.responses.setdefault(rid,dict(calls=set(),completed=False,delegation_id=delegation))
    pending=self.inflight.get(parent)
    if parent is None and rid not in self.uncorrelated_continuations:
     candidates={p:x for p,x in self.inflight.items() if x['delegation_id']==delegation and p!=rid}
     if candidates:
      self.uncorrelated_continuations.add(rid)
      self.event('provider.result_acceptance_uncertain',response_id=rid,delegation_id=delegation,
       provider_previous_response_id=None,pending_parent_response_ids=sorted(candidates),
       pending_call_ids=sorted({c for x in candidates.values() for c in x['call_ids']}),
       reason='same_delegation_response_missing_explicit_parent',
       evidence_scope='Native response metadata cannot prove tool output receipt; no synthetic server_ack')
    if pending and delegation==pending['delegation_id']:
     for call_id in sorted(pending['call_ids']):
      if call_id in self.accepted:continue
      result=self.results[call_id];self.accepted.add(call_id)
      events.append(dict(type='tool.result',call_id=call_id,result_id=result.result_id,tool=result.tool,
       visibility='server_ack',boundary='correlated_backend_continuation_upper_bound',explicit_item_ack=False,
       provider_response_id=rid,parent_response_id=parent,delegation_id=delegation,
       evidence='backend accepted continuation requiring all previous function outputs; not frontend consumption'))
     self.event('response.continuation.started',response_id=rid,parent_response_id=parent,
      covered_call_ids=sorted(pending['call_ids']),delegation_id=delegation,
      acceptance_scope='backend continuation upper bound; not exact receipt or spoken delivery')
     del self.inflight[parent];self.wake.set()
   elif typ=='response.output_item.done' and n.get('item',{}).get('type')=='function_call':
    call=n['item'];cid=call['call_id']
    if cid in self.calls:self.event('provider.duplicate_tool_call',call_id=cid);return events
    try:args=json.loads(call['arguments'])
    except (ValueError,TypeError):
     self.event('tool.rejected',call_id=cid,tool=call['name'],raw_arguments=call['arguments'],
                reason='malformed_provider_function_arguments')
     raise SystemToolError('GPT-Live function arguments are not JSON') from None
    if not isinstance(args,dict):
     self.event('tool.rejected',call_id=cid,tool=call['name'],arguments=args,
                reason='nonobject_provider_function_arguments')
     raise SystemToolError('GPT-Live function arguments must be an object')
    rid=self.current_response.get(delegation)
    if not rid:raise ValueError('Function call has no correlated backend response')
    self.calls[cid]=dict(response_id=rid,delegation_id=delegation,name=call['name']);self.responses[rid]['calls'].add(cid)
    if self.first_call_ms is None:self.first_call_ms=self.clock.now_ms()
    events.append(dict(type='tool.call',call_id=cid,tool=call['name'],arguments=args,backend_response_id=rid,delegation_id=delegation))
   elif typ in {'response.completed','response.failed','response.incomplete','response.cancelled'}:
    r=n['response'];rid=r['id'];self.responses.setdefault(rid,dict(calls=set(),delegation_id=delegation))['completed']=True
    self.event('response.completed',response_id=rid,status=r.get('status'),status_details=r.get('incomplete_details') or r.get('error'),usage=r.get('usage'),scope='backend_only; no live audio end signal')
    if typ!='response.completed':self.event('provider.error',provider='gptlive',error=dict(type=typ,details=r.get('error') or r.get('incomplete_details')))
    self.wake.set()
   # Backend text stays in native diagnostics, never used as spoken scoring evidence.
  elif kind in {'session.input_transcript.delta','session.output_transcript.delta'}:
   events.append(dict(type='provider.transcript',speaker='user' if '.input_' in kind else 'assistant',text=message.get('delta',''),server_start_ms=message.get('start_ms'),server_end_ms=message.get('end_ms'),timing_evidence='provider_transcript_not_scoring_evidence'))
  elif kind=='error':self.event('provider.error',provider='gptlive',error=message.get('error',{}))
  elif kind=='session.delegation.created':self.event('provider.delegation',delegation=message['delegation'],server_offset_ms=message.get('offset_ms'))
  else:events.append(dict(type='provider.event',native=message))
  return events
 async def receive(self):
  scheduler=asyncio.create_task(self.continuation_loop())
  try:
   async for raw in self.ws:
    message=json.loads(raw);self.log('server',message)
    for e in await self.process(message):yield e
  finally:scheduler.cancel();await asyncio.gather(scheduler,return_exceptions=True)
 def save(self):
  (self.directory/'native-events.jsonl').write_text(''.join(json.dumps(e,ensure_ascii=False)+'\n' for e in self.native))
  clips=[]
  for uid,pcm in self.audio.items():
   path=self.directory/f'output-{len(clips):03d}.wav';write_wav(path,bytes(pcm),24000)
   clips.append(dict(utterance_id=uid,path=str(path.resolve()),samples=len(pcm)//2,sample_rate=24000,sha256=sha256(path)))
  write_json(self.directory/'audio.json',clips);write_wav(self.directory/'wire-input.wav',bytes(self.wire_input),24000)
  write_json(self.directory/'wire-input-frames.json',self.wire_frames)


async def record(scenario,root,auth_file=AUTH,*,run_id=None,listener=None,prompt=None,run_session_fn=None,input_cls=None):
 from websockets.asyncio.client import connect
 class NoRedirect(connect):
  def process_redirect(self,exc):return exc
 auth,url=load_auth(auth_file);config=configuration(auth,scenario['tool_definitions'])
 if prompt is not None:
  config['instructions']=prompt['frontend_prompt']
  config['delegation']['responses']['instructions']=prompt['backend_prompt']
 frame_ms=scenario.get('input_capture',{}).get('native_frame_ms',100)
 directory=Path(root)/(run_id or 'gptlive-'+scenario['id']+'-'+uuid4().hex[:8]);directory.mkdir(parents=True,exist_ok=False)
 write_json(directory/'scenario.json',scenario);write_json(directory/'profile.json',dict(PROFILE,input_frame_ms=frame_ms,endpoint=url,live_deployment=auth['live_deployment'],backend_deployment=auth['backend_deployment']))
 async with NoRedirect(url,additional_headers={'api-key':auth['api_key']},proxy=None,open_timeout=25,close_timeout=5,max_size=16*1024*1024) as ws:
  write_json(directory/'NATIVE_OPEN.json',dict(provider='gptlive',transport_connected=True))
  await ws.send(json.dumps(dict(type='session.start',event_id='trackb_start',session=config)))
  ready=json.loads(await asyncio.wait_for(ws.recv(),25));write_json(directory/'ready.json',dict(request=config,response=ready))
  if ready.get('type')!='session.started':raise RuntimeError('GPT-Live session startup failed; inspect ready.json')
  validate_session(ready['session'],config);port=GPTLivePort(ws,directory,input_frame_ms=frame_ms)
  input_version=scenario.get('input_capture',{}).get('version')
  if input_version=='measurement-v1-causal-whisper-progress-20261202':
   from .v2_gate_inputs import GateAudioInputs
   inputs=(input_cls or GateAudioInputs)(port,scenario,listener)
  elif input_version=='reactive-user-8-sol-prefix-yield':
   from .reactive_inputs_v18 import ReactiveAudioInputsV18
   if scenario.get('user_reaction',{}).get('reactive_utterance_ids') and listener is None:raise ValueError('Semantic yield requires listener')
   inputs=ReactiveAudioInputsV18(port,scenario,listener)
  elif input_version=='reactive-user-7-sol-dual-asr-yield':
   from .reactive_inputs_v16 import ReactiveAudioInputsV16
   if scenario.get('user_reaction',{}).get('reactive_utterance_ids') and listener is None:raise ValueError('Semantic yield requires listener')
   inputs=ReactiveAudioInputsV16(port,scenario,listener)
  elif input_version=='reactive-user-6-sol-stream-yield':
   from .reactive_inputs_sol_live import ReactiveAudioInputsSolLive
   if scenario.get('user_reaction',{}).get('reactive_utterance_ids') and listener is None:raise ValueError('Sol user yield requires a causal listener')
   inputs=ReactiveAudioInputsSolLive(port,scenario,listener)
  elif input_version=='reactive-user-5-semantic-yield':
   from .reactive_inputs_v15 import ReactiveAudioInputsV15
   if scenario.get('user_reaction',{}).get('reactive_utterance_ids') and listener is None:raise ValueError('Semantic user yield requires a causal listener')
   inputs=ReactiveAudioInputsV15(port,scenario,listener)
  elif input_version=='reactive-user-4-audible-yield':
   from .reactive_inputs_v14 import ReactiveAudioInputsV14
   inputs=ReactiveAudioInputsV14(port,scenario)
  elif input_version in {'reactive-user-2','reactive-user-3'}:
   from .reactive_inputs_v12 import ReactiveAudioInputsV12
   if input_version=='reactive-user-3':
    from .reactive_inputs_v13 import ReactiveAudioInputsV13
    input_class=ReactiveAudioInputsV13
   else:input_class=ReactiveAudioInputsV12
   if scenario.get('user_reaction',{}).get('reactive_utterance_ids') and listener is None:raise ValueError('v12 reactive input requires the independent causal listener')
   inputs=input_class(port,scenario,listener)
  else:inputs=ReactiveAudioInputs(port,scenario)
  try:
   session_runner=run_session_fn or run_session
   events=await session_runner(port,scenario,input_frames=inputs,playback_tick_ms=10)
   # Observation may end early on a provider/transport failure. Persist that
   # evidence before best-effort shutdown, preserving its original close reason.
   trace=dict(run_id=directory.name,scenario_id=scenario['id'],model=auth['live_deployment'],provider='gptlive',
    backend=dict(provider='azure_responses',model=auth['backend_deployment'],adapter=VERSION),
    session_id=ready['session']['id'],events=sorted(events+port.extra_events,key=lambda e:e['t_ms']))
   write_json(directory/'trace.json',trace)
   write_json(directory/'capabilities.json',dict(system='Azure GPT-Live + Azure Responses backend',
    public_result_acceptance='correlated_backend_continuation_upper_bound',explicit_item_ack=False,
    acceptance_clock='transport_send_to_correlated_response_started; not exact receipt or Live context ingestion',
    input_frame_ms=frame_ms,logical_input_sample_rate=16000,wire_input_sample_rate=24000,
    input_pacing='send_after_capture_complete',physical_loopback=False,playback='simulated_pcm_fifo',
    playback_ack='not_available',native_audio_done='not_available',private_text_used_for_main_scoring=False,client_priority_cancel=False))
   close_phase='send'
   try:
    async with asyncio.timeout(SHUTDOWN_TIMEOUT_SECONDS):
     await port.send(dict(type='session.close'))
     close_phase='receive'
     while True:
      close=json.loads(await ws.recv());port.log('server',close)
      if close['type']=='session.closed':write_json(directory/'session-close.json',close);break
   except Exception as exc:
    observed_close=next((e for e in reversed(events) if e['type']=='trace.closed'),{})
    write_json(directory/'close-warning.json',dict(type=type(exc).__name__,phase=close_phase,
     scope='best_effort_shutdown_after_observation; does not replace recorded failure',
     observation_close_reason=observed_close.get('reason'),
     websocket_close_code=getattr(ws,'close_code',None),websocket_close_reason=getattr(ws,'close_reason',None)))
   return trace
  finally:
   try:
    if hasattr(inputs,'close'):await inputs.close()
   finally:await asyncio.to_thread(port.save)
