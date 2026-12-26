"""Causal user audio that yields to audible assistant playback.

Capture is assembled in 20 ms slices; the declared native frame size controls
transport writes (some native duplex agents default to one second). Detection uses consumed samples.
playback sink. It does not read ASR, native text, tool facts, or future PCM.
"""
import math,wave
from array import array
from pathlib import Path
from .audio_io import AudioInputs, save_json

POLICY=dict(version='reactive-user-1',capture_slice_ms=20,energy_window_ms=20,
            rms_threshold_pcm16=200,minimum_audible_ms=40,resume_silence_ms=1000,
            resume=False,reactive_utterance_ids=['user-1'],native_frame_ms=1000)

class PlayedVoiceDetector:
 def __init__(self,threshold=200,min_ms=40):
  self.threshold=threshold;self.min_ms=min_ms;self.uid=None;self.buffer=array('h');self.run_ms=0
  self.last_sample_end_ms=None;self.last_voice_end_ms=None;self.voice_start_ms=None;self.confirmed_at_ms=None;self.confirmed_uid=None;self.confirmed_start_ms=None
 def consume(self,uid,pcm,rate,start_ms):
  if uid!=self.uid or self.last_sample_end_ms is not None and abs(start_ms-self.last_sample_end_ms)>1:
   self.buffer=array('h');self.run_ms=0;self.voice_start_ms=None
  self.uid=uid;self.buffer.extend(array('h',pcm));self.last_sample_end_ms=start_ms+len(pcm)/2*1000/rate
  step=rate//50
  while len(self.buffer)>=step:
   end_ms=self.last_sample_end_ms-(len(self.buffer)-step)*1000/rate
   chunk=self.buffer[:step];del self.buffer[:step]
   if math.sqrt(sum(x*x for x in chunk)/len(chunk))>=self.threshold:
    if self.run_ms==0:self.voice_start_ms=end_ms-20
    self.run_ms+=20;self.last_voice_end_ms=end_ms
    if self.run_ms>=self.min_ms:
     self.confirmed_at_ms=end_ms;self.confirmed_uid=uid;self.confirmed_start_ms=self.voice_start_ms
   else:self.run_ms=0;self.voice_start_ms=None
 def audible(self,now):
  return self.confirmed_at_ms is not None and now-self.confirmed_at_ms<=80

class ReactiveAudioInputs(AudioInputs):
 def __init__(self,port,scenario):
  super().__init__(port,scenario)
  self.policy={**POLICY,**scenario.get('input_capture',{}),**scenario.get('user_reaction',{})};self.detector=PlayedVoiceDetector(self.policy['rms_threshold_pcm16'],self.policy['minimum_audible_ms'])
  self.frame_ms=self.policy['native_frame_ms']
  if type(self.frame_ms) is not int or self.frame_ms<20 or self.frame_ms%20:raise ValueError('native_frame_ms must be a positive multiple of 20')
  self.clock=None;self.publish=None;self.captured=bytearray();self.frames=[];self.turn_records={};self.transitions=[];self.sent_samples={}
 def bind_clock(self,clock):self.clock=clock
 def bind_publisher(self,publish):self.publish=publish
 def record_sent(self,frame,sent_ms):
  self.captured.extend(frame['pcm']);self.frames.append(dict(capture_start_ms=frame['capture_start_ms'],capture_end_ms=frame['capture_end_ms'],sent_ms=sent_ms,source_spans=frame['source_spans']))
  for span in frame['source_spans']:
   uid=span['utterance_id']
   assert self.sent_samples.get(uid,0)==span['source_sample_start'], 'Input source discontinuity'
   self.sent_samples[uid]=span['source_sample_end']
   if self.sent_samples[uid]==self.turn_records[uid]['source_samples']:self.completed.add(uid)
 def observe(self,event):
  if event['type']!='playback.segment':return
  uid=event['utterance_id'];pcm=bytes(self.port.audio[uid][2*event['sample_start']:2*event['sample_end']])
  self.detector.consume(uid,pcm,event['sample_rate'],event['t_ms'])
 async def emit(self,event):
  self.transitions.append(dict(event));await self.publish(event)
 async def __aiter__(self):
  if self.clock is None or self.publish is None:raise RuntimeError('Reactive inputs require clock and public event publisher')
  pending=list(self.turns);active=None;opened=None;span_source_start=0;paused=False;pause_id=0
  async def close_span(now,reason):
   nonlocal opened
   if opened is None:return
   uid=active['utterance_id'];offset=active['offset']//2
   await self.emit(dict(type='user.speech.end',t_ms=now,utterance_id=uid,intent_version=active.get('intent_version'),reason=reason))
   await self.emit(dict(type='user.speech',t_ms=opened,end_ms=now,utterance_id=uid,intent_version=active.get('intent_version'),source_sample_start=span_source_start,source_sample_end=offset,evidence='reactive_causal_capture'))
   opened=None
  for frame_index in range(math.ceil(self.scenario['delivery_deadline_ms']/self.frame_ms)):
   start=frame_index*self.frame_ms
   if start+self.frame_ms>=self.scenario['delivery_deadline_ms']:break
   await self.clock.sleep_until(start)
   if active is None and pending:
    when=self.followup_start(pending[0],start)
    if when is not None and start>=when:
     active=pending.pop(0);active['offset']=0;paused=False
     uid=active['utterance_id'];self.turn_records[uid]=dict(source_samples=len(active['pcm'])//2,captured_samples=0,planned_start_ms=start,uninterrupted_end_ms=start+len(active['pcm'])/32,natural_completion_ms=None)
     await self.emit(dict(type='user.turn.planned',t_ms=self.clock.now_ms(),utterance_id=uid,**self.turn_records[uid]))
   pcm=bytearray();spans=[];frame_uid=None
   for sub in range(0,self.frame_ms,20):
    await self.clock.sleep_until(start+sub);now=self.clock.now_ms()
    if active:
     uid=active['utterance_id'];reactive=uid in self.policy['reactive_utterance_ids']
     if reactive and not paused and self.detector.audible(now):
      await close_span(now,'yield_to_assistant');paused=True;pause_id+=1
      await self.emit(dict(type='user.paused',t_ms=now,utterance_id=uid,pause_id=pause_id,reason='audible_assistant_pcm',assistant_utterance_id=self.detector.confirmed_uid,assistant_voice_start_ms=self.detector.confirmed_start_ms,detected_at_ms=self.detector.confirmed_at_ms,source_sample_offset=active['offset']//2,remaining_samples=(len(active['pcm'])-active['offset'])//2,planned_uninterrupted_end_ms=self.turn_records[uid]['uninterrupted_end_ms'],detector='played_PCM_RMS_20ms_windows',threshold_pcm16=self.policy['rms_threshold_pcm16'],minimum_audible_ms=self.policy['minimum_audible_ms']))
     if paused and self.policy['resume'] and self.port.current_playback is None and self.detector.last_voice_end_ms is not None and now-self.detector.last_voice_end_ms>=self.policy['resume_silence_ms']:
      paused=False
      await self.emit(dict(type='user.resumed',t_ms=now,utterance_id=uid,pause_id=pause_id,source_sample_offset=active['offset']//2,quiet_ms=now-self.detector.last_voice_end_ms))
     if not paused:
      if opened is None:
       opened=now;span_source_start=active['offset']//2
       await self.emit(dict(type='user.speech.start',t_ms=now,utterance_id=uid,intent_version=active.get('intent_version'),source_sample_offset=span_source_start,evidence='reactive_causal_capture'))
      before=active['offset'];part=active['pcm'][before:before+640];active['offset']+=len(part);pcm.extend(part.ljust(640,b'\0'));frame_uid=uid
      spans.append(dict(utterance_id=uid,frame_sample_start=sub*16,source_sample_start=before//2,source_sample_end=active['offset']//2,capture_start_ms=start+sub,capture_end_ms=start+sub+len(part)/32))
      self.turn_records[uid]['captured_samples']=active['offset']//2
      if active['offset']==len(active['pcm']):
       end=start+sub+len(part)/32;await self.clock.sleep_until(end);await close_span(self.clock.now_ms(),'natural_completion')
       self.turn_records[uid]['natural_completion_ms']=self.clock.now_ms()
       await self.emit(dict(type='user.turn.completed',t_ms=self.clock.now_ms(),utterance_id=uid,source_samples=active['offset']//2))
       active=None
      continue
    pcm.extend(bytes(640))
   await self.clock.sleep_until(start+self.frame_ms)
   assert len(pcm)==self.frame_ms*32
   yield dict(t_ms=start+self.frame_ms,sample_rate=16000,pcm=bytes(pcm),utterance_id=frame_uid,capture_managed=True,capture_start_ms=start,capture_end_ms=start+self.frame_ms,source_spans=spans)
  if active and opened is not None:await close_span(self.clock.now_ms(),'observation_end')
 def diagnostics(self,now):
  directory=Path(self.port.directory)
  with wave.open(str(directory/'input-sent.wav'),'wb') as out:
   out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(bytes(self.captured))
  save_json(directory/'input-capture.json',dict(policy=self.policy,turns=self.turn_records,frames=self.frames,sent_samples=self.sent_samples,completed=sorted(self.completed),note=f'Native frames are {self.frame_ms}ms; capture slices and pauses are measured at20ms. Input-sent WAV contains actual transmitted PCM including replacement silence.'))
  return [dict(type='user.reaction.summary',t_ms=now,policy=self.policy,turns=self.turn_records,sent_samples=self.sent_samples,completed=sorted(self.completed),input_wav='input-sent.wav')]
