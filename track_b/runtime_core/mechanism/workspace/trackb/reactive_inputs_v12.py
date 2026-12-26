"""Causal dialogue user: pending turns wait, short feedback does not seize the floor."""
import asyncio,audioop,base64,hashlib,json,math
from collections import deque
from pathlib import Path
from .reactive_inputs_v09 import ReactiveAudioInputs
from .online_asr_v12 import VERSION as LISTENER_VERSION
from .artifacts import write_json

ASR_PYTHON=__import__("sys").executable
POLICY=dict(version='reactive-user-2',quiet_before_followup_ms=800,min_user_voiced_ms=100,
 listener_min_prefix_ms=350,listener_poll_ms=500,listener_episode_gap_ms=600,
 listener_unknown_sustained_ms=2500,listener_max_result_age_ms=2500,
 listener_input='independent ASR of already consumed assistant PCM only',
 listener_role_policy=LISTENER_VERSION,resume=False)

class Listener:
    WORKER_MODULE='trackb.online_asr_v12'
    def __init__(self,process):self.process=process;self.sequence=0
    @classmethod
    async def start(cls):
        p=await asyncio.create_subprocess_exec(ASR_PYTHON,'-m',cls.WORKER_MODULE,stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL,cwd=Path(__file__).resolve().parents[1])
        try:
            ready=json.loads(await asyncio.wait_for(p.stdout.readline(),60));assert ready['ready'];return cls(p)
        except BaseException:
            p.terminate();await p.wait();raise
    async def recognize(self,pcm):
        self.sequence+=1;request=dict(id=self.sequence,pcm=base64.b64encode(pcm).decode())
        self.process.stdin.write((json.dumps(request)+'\n').encode());await self.process.stdin.drain()
        response=json.loads(await asyncio.wait_for(self.process.stdout.readline(),15));assert response['id']==request['id'];return response
    async def close(self):
        if self.process.returncode is None:
            self.process.terminate()
            try:await asyncio.wait_for(self.process.wait(),5)
            except asyncio.TimeoutError:self.process.kill();await self.process.wait()

class ReactiveAudioInputsV12(ReactiveAudioInputs):
    def __init__(self,port,scenario,listener=None):
        super().__init__(port,scenario);self.policy={**self.policy,**POLICY,**scenario.get('input_capture',{}),**scenario.get('user_reaction',{})}
        self.listener=listener;self.heard=deque();self.listener_records=[];self.listener_job=None;self.episode=None;self.episode_serial=0;self.last_request_ms=-1e9;self.decision=None;self.active_user_start=None;self.voiced_intervals={}
    def observe(self,event):
        super().observe(event)
        if event['type']!='playback.segment':return
        raw=bytes(self.port.audio[event['utterance_id']][event['sample_start']*2:event['sample_end']*2]);end=event['t_ms']+len(raw)/2/event['sample_rate']*1000
        self.heard.append((event['t_ms'],end,raw,event['sample_rate']))
        while self.heard and self.heard[0][1]<end-12000:self.heard.popleft()
    def heard_prefix(self,start,end):
        blocks=[]
        for a,b,raw,rate in self.heard:
            lo=max(a,start);hi=min(b,end)
            if lo>=hi:continue
            first=round((lo-a)*rate/1000);last=round((hi-a)*rate/1000);part=raw[first*2:last*2]
            blocks.append((part,rate))
        if not blocks:return b''
        rates={rate for _,rate in blocks};assert len(rates)==1
        pcm=b''.join(raw for raw,_ in blocks);rate=blocks[0][1]
        return audioop.ratecv(pcm,2,1,rate,16000,None)[0] if rate!=16000 else pcm
    async def inspect_floor(self,now,user_uid):
        if not self.listener:return None
        if self.listener_job and self.listener_job.done():
            result,meta=self.listener_job.result();self.listener_job=None
            record=dict(**meta,**result,decision_ms=now,decision_latency_ms=now-meta['submitted_ms'])
            self.listener_records.append(record)
            await self.emit(dict(type='listener.decision',t_ms=now,**record))
            if self.episode and self.episode['id']==meta['episode_id'] and meta['heard_until_ms']>=self.active_user_start:
                self.episode['role']=result['role']
                if result['role']=='FLOOR_CLAIM' and now-meta['heard_until_ms']<=self.policy['listener_max_result_age_ms']:
                    return dict(listener_record_id=meta['record_id'],claim_start_ms=meta['episode_start_ms'],heard_until_ms=meta['heard_until_ms'],decision_source='independent_causal_asr',text=result['text'])
        last=self.detector.last_voice_end_ms
        if self.episode and last is not None and now-last>self.policy['listener_episode_gap_ms'] and self.listener_job is None:self.episode=None
        if self.episode is None and self.detector.audible(now):
            self.episode_serial+=1;self.episode=dict(id=self.episode_serial,start=max(self.active_user_start,self.detector.confirmed_start_ms),role=None)
        if not self.episode:return None
        start=self.episode['start'];heard_end=min(now,self.heard[-1][1]) if self.heard else now
        if self.listener_job is None and now-self.last_request_ms>=self.policy['listener_poll_ms'] and heard_end-start>=self.policy['listener_min_prefix_ms']:
            pcm=self.heard_prefix(max(self.active_user_start,start-150),heard_end)
            if pcm:
                meta=dict(record_id='listener.'+str(len(self.listener_records)),episode_id=self.episode['id'],episode_start_ms=start,heard_until_ms=heard_end,submitted_ms=now,user_utterance_id=user_uid,pcm_samples=len(pcm)//2,pcm_sha256=hashlib.sha256(pcm).hexdigest(),causal=True)
                async def request():
                    value=await self.listener.recognize_prefix(pcm,meta) if hasattr(self.listener,'recognize_prefix') else await self.listener.recognize(pcm)
                    return value,meta
                self.listener_job=asyncio.create_task(request());self.last_request_ms=now
        unknown_timeout=self.policy.get('listener_unknown_sustained_ms')
        if unknown_timeout is not None and self.detector.audible(now) and last-start>=unknown_timeout and self.episode['role'] not in {'BACKCHANNEL','FLOOR_CLAIM'}:
            return dict(listener_record_id=None,claim_start_ms=start,heard_until_ms=heard_end,decision_source='sustained_audible_unknown_prefix',text=None)
        return None
    async def __aiter__(self):
        if self.clock is None or self.publish is None:raise RuntimeError('Clock/publisher missing')
        pending=list(self.turns);active=None;opened=None;paused=False;pause_id=0;deferred=set()
        async def close_span(now,reason):
            nonlocal opened
            if opened is None:return
            await self.emit(dict(type='user.speech.end',t_ms=now,utterance_id=active['utterance_id'],intent_version=active.get('intent_version'),reason=reason))
            await self.emit(dict(type='user.speech',t_ms=opened,end_ms=now,utterance_id=active['utterance_id'],intent_version=active.get('intent_version'),source_sample_start=0,source_sample_end=active['offset']//2,evidence='reactive_causal_capture'))
            opened=None
        for frame_index in range(math.ceil(self.scenario['delivery_deadline_ms']/self.frame_ms)):
            start=frame_index*self.frame_ms
            if start+self.frame_ms>=self.scenario['delivery_deadline_ms']:break
            await self.clock.sleep_until(start)
            if active is None and pending:
                turn=pending[0];when=self.followup_start(turn,start);now=self.clock.now_ms();last_voice=self.detector.last_voice_end_ms
                quiet=last_voice is None or now-last_voice>=self.policy['quiet_before_followup_ms']
                ready=when is not None and start>=when
                if ready and turn['utterance_id']!='user-0' and not quiet:
                    if turn['utterance_id'] not in deferred:
                        deferred.add(turn['utterance_id']);await self.emit(dict(type='user.turn.deferred',t_ms=now,utterance_id=turn['utterance_id'],reason='existing_assistant_speech; user has not started',sent_samples=0))
                elif ready:
                    active=pending.pop(0);active['offset']=0;active['voiced_ms']=0;active['voice_started']=False;paused=False;self.episode=None;self.active_user_start=None
                    uid=active['utterance_id'];self.turn_records[uid]=dict(source_samples=len(active['pcm'])//2,captured_samples=0,planned_start_ms=start,uninterrupted_end_ms=start+len(active['pcm'])/32,natural_completion_ms=None,actual_voiced_start_ms=None)
                    await self.emit(dict(type='user.turn.planned',t_ms=now,utterance_id=uid,**self.turn_records[uid]))
            pcm=bytearray();spans=[];frame_uid=None
            for sub in range(0,self.frame_ms,20):
                await self.clock.sleep_until(start+sub);now=self.clock.now_ms()
                if active:
                    uid=active['utterance_id'];reactive=uid in self.policy['reactive_utterance_ids']
                    if reactive and active['voice_started'] and not paused:
                        decision=await self.inspect_floor(now,uid)
                        if decision:
                            await close_span(now,'yield_to_assistant');paused=True;pause_id+=1
                            await self.emit(dict(type='user.paused',t_ms=now,utterance_id=uid,pause_id=pause_id,reason='audible_assistant_pcm',assistant_utterance_id=self.detector.confirmed_uid,assistant_voice_start_ms=decision['claim_start_ms'],detected_at_ms=now,source_sample_offset=active['offset']//2,remaining_samples=(len(active['pcm'])-active['offset'])//2,planned_uninterrupted_end_ms=self.turn_records[uid]['uninterrupted_end_ms'],detector='causal_independent_ASR_floor_claim',**decision))
                    if not paused:
                        if opened is None:
                            opened=now;await self.emit(dict(type='user.speech.start',t_ms=now,utterance_id=uid,intent_version=active.get('intent_version'),source_sample_offset=0,evidence='actual_captured_source_start; voiced onset separately recorded'))
                        before=active['offset'];part=active['pcm'][before:before+640];active['offset']+=len(part);pcm.extend(part.ljust(640,b'\0'));frame_uid=uid
                        if part and audioop.rms(part,2)>=self.policy['rms_threshold_pcm16']:
                            active['voiced_ms']+=len(part)/32;intervals=self.voiced_intervals.setdefault(uid,[])
                            if intervals and abs(intervals[-1][1]-(start+sub))<1:intervals[-1][1]=start+sub+len(part)/32
                            else:intervals.append([start+sub,start+sub+len(part)/32])
                            if not active['voice_started'] and active['voiced_ms']>=self.policy['min_user_voiced_ms']:
                                active['voice_started']=True;voice_start=intervals[0][0];self.active_user_start=voice_start;self.turn_records[uid]['actual_voiced_start_ms']=voice_start
                                await self.clock.sleep_until(start+sub+len(part)/32)
                                await self.emit(dict(type='user.voice.start',t_ms=self.clock.now_ms(),utterance_id=uid,first_voiced_ms=voice_start,voiced_ms=active['voiced_ms'],evidence='actual source PCM energy; causal100ms confirmation'))
                        spans.append(dict(utterance_id=uid,frame_sample_start=sub*16,source_sample_start=before//2,source_sample_end=active['offset']//2,capture_start_ms=start+sub,capture_end_ms=start+sub+len(part)/32));self.turn_records[uid]['captured_samples']=active['offset']//2
                        if active['offset']==len(active['pcm']):
                            end=start+sub+len(part)/32;await self.clock.sleep_until(end);await close_span(self.clock.now_ms(),'natural_completion');self.turn_records[uid]['natural_completion_ms']=self.clock.now_ms()
                            await self.emit(dict(type='user.turn.completed',t_ms=self.clock.now_ms(),utterance_id=uid,source_samples=active['offset']//2));active=None
                        continue
                pcm.extend(bytes(640))
            await self.clock.sleep_until(start+self.frame_ms);assert len(pcm)==self.frame_ms*32
            yield dict(t_ms=start+self.frame_ms,sample_rate=16000,pcm=bytes(pcm),utterance_id=frame_uid,capture_managed=True,capture_start_ms=start,capture_end_ms=start+self.frame_ms,source_spans=spans)
        if active and opened is not None:await close_span(self.clock.now_ms(),'observation_end')
    async def close(self):
        if self.listener_job:
            if not self.listener_job.done():self.listener_job.cancel()
            await asyncio.gather(self.listener_job,return_exceptions=True)
    def diagnostics(self,now):
        for uid,intervals in self.voiced_intervals.items():self.turn_records[uid]['actual_voiced_intervals_ms']=intervals
        write_json(Path(self.port.directory)/'listener-decisions.json',dict(policy=self.policy,records=self.listener_records,native_text_used=False,future_audio_used=False,role_classifier_is_metric_judge=False))
        return super().diagnostics(now)
