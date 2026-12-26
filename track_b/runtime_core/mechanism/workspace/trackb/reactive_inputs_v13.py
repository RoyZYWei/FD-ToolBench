"""User follow-ups can follow their own completed speech, without hidden tool gates."""
import asyncio,hashlib,time,threading
from collections import deque
from pathlib import Path
from .reactive_inputs_v12 import ReactiveAudioInputsV12, Listener
from .listener_semantics_v13 import VERSION as LISTENER_VERSION, MODEL, classify
from .artifacts import write_json
from .schema import milliseconds


class ListenerV13(Listener):
    WORKER_MODULE='trackb.online_asr_v13'

    def __init__(self,process):
        super().__init__(process);self.role_requests=[];self.artifact_directory=None;self.role_save_lock=threading.RLock()
        self.role_classifier=classify;self.role_version=LISTENER_VERSION;self.role_model=MODEL;self.role_backend='flash';self.asr_unavailable=False;self.prefix_context=None

    @classmethod
    async def start(cls,backend='flash'):
        if backend not in {'flash','local'}:raise ValueError('Unknown semantic listener backend')
        if backend=='local':
            from . import local_listener_v13 as local
            await asyncio.to_thread(local.prepare)
        listener=await super().start()
        if backend=='local':
            listener.role_classifier=local.classify;listener.role_version=local.VERSION;listener.role_model=local.MODEL;listener.role_backend='local'
        return listener

    def save_roles(self):
        if self.artifact_directory:
            # A timed-out classifier thread may finish during a newer request.
            # Serializing and replacing under one lock prevents stale overwrites.
            with self.role_save_lock:
                write_json(self.artifact_directory/'listener-semantic-requests.json',dict(protocol=self.role_version,backend=self.role_backend,model=self.role_model,scope='Causal user simulation only; no metric scores, no case metadata, no truth or provider text.',requests=self.role_requests))

    async def recognize_prefix(self,pcm,context):
        self.prefix_context=dict(context)
        try:return await self.recognize(pcm)
        finally:self.prefix_context=None

    async def recognize(self,pcm):
        started=time.monotonic();asr=None
        record=dict(index=len(self.role_requests),audio_samples=len(pcm)//2,pcm_sha256=hashlib.sha256(pcm).hexdigest(),prefix_source=dict(self.prefix_context or {}),status='transcribing')
        self.role_requests.append(record);self.save_roles()
        try:
            async with asyncio.timeout(12):
                if self.asr_unavailable:raise RuntimeError('ASR worker unavailable after an incomplete request')
                asr=await super().recognize(pcm)
                record.update(asr_id=asr['id'],asr_text=asr['text'],audio_samples=asr['audio_samples'])
                decision=await asyncio.to_thread(self.role_classifier,asr['text'],record=record,save=self.save_roles,timeout=8)
                record['observer_outcome']=dict(role=decision['role'],role_error=decision.get('role_error'),classifier_result_used_for_observer_return=True,elapsed_ms=(time.monotonic()-started)*1000);self.save_roles()
                return dict(asr,asr_role_diagnostic_only=asr['role'],**decision,version=self.role_version,role_backend=self.role_backend,
                            role_request_index=record['index'],role_elapsed_ms=record['elapsed_ms'],role_input_sha256=record['input_sha256'])
        except Exception as exc:
            if asr is None:self.asr_unavailable=True
            if asr is None:record.update(status='observer_error',elapsed_ms=(time.monotonic()-started)*1000)
            record['observer_error']=type(exc).__name__
            record['observer_outcome']=dict(role='UNCERTAIN',role_error=type(exc).__name__,classifier_result_used_for_observer_return=False,elapsed_ms=(time.monotonic()-started)*1000);self.save_roles()
            return dict(id=asr['id'] if asr else self.sequence,text=asr['text'] if asr else '',audio_samples=len(pcm)//2,
                        role='UNCERTAIN',role_error=type(exc).__name__,role_reason_zh='监听器未在总时限内完成；用户继续，保留测量限制。',
                        version=self.role_version,role_backend=self.role_backend,role_request_index=record['index'],
                        role_elapsed_ms=(time.monotonic()-started)*1000,role_input_sha256=hashlib.sha256((asr['text'] if asr else '').encode()).hexdigest())


class ReactiveAudioInputsV13(ReactiveAudioInputsV12):
    def __init__(self, port, scenario, listener=None):
        super().__init__(port, scenario, listener)
        self.floor_episodes=deque();self.floor_context=None;self.floor_serial=0
        if isinstance(listener,ListenerV13):listener.artifact_directory=Path(port.directory)
        preceding = set()
        for turn in self.turns:
            if turn.get('after') == 'user.turn.completed':
                if turn.get('after_utterance_id') not in preceding:
                    raise ValueError('Follow-up must name a preceding user turn')
                milliseconds(turn.get('delay_ms', 0))
            preceding.add(turn['utterance_id'])
        self.policy.update(version='reactive-user-3',listener_role_policy=getattr(listener,'role_version',LISTENER_VERSION),listener_role_model=getattr(listener,'role_model',MODEL),listener_backend=getattr(listener,'role_backend',scenario.get('input_capture',{}).get('listener_backend','flash')),
                           listener_unknown_sustained_ms=None,listener_max_result_age_ms=12000,listener_total_deadline_ms=12000,listener_role_request_timeout_ms=8000,
                           listener_input_window_ms=12000,listener_min_prefix_ms=1000,listener_closed_episode_min_prefix_ms=350,
                           listener_episode_policy='heard-tail-before-close-1',listener_result_age_anchor='last actual voiced sample in submitted prefix',
                           followup_trigger_scope='Follow each turn\'s declared after event; user.turn.completed is natural dialogue, tool.call and explicit event prerequisites remain required; wait for audible assistant quiet.',
                           followup_triggers=[{key:turn[key] for key in ('utterance_id','after','after_utterance_id','delay_ms') if key in turn} for turn in self.turns[1:]])

    def sync_floor_context(self):
        if self.floor_context!=self.active_user_start:
            self.floor_context=self.active_user_start;self.floor_episodes.clear()

    def observe(self,event):
        if event['type']!='playback.segment':return super().observe(event)
        # A scheduler event can contain hundreds of milliseconds, including
        # several voice/silence episodes. Observe every actual detector window.
        rate=event['sample_rate'];first=event['sample_start'];stop=event['sample_end']
        for offset in range(first,stop,rate//50):
            part=dict(event,t_ms=event['t_ms']+(offset-first)/rate*1000,sample_start=offset,sample_end=min(stop,offset+rate//50))
            previous_voice=self.detector.last_voice_end_ms;super().observe(part)
            if self.active_user_start is None:continue
            self.sync_floor_context();last=self.detector.last_voice_end_ms
            if last is None or last==previous_voice or last<=self.active_user_start:continue
            # Keep completed episodes while a slow role request is in flight.
            # A later episode never becomes part of the preceding one's prefix.
            if self.floor_episodes and last-self.floor_episodes[-1]['voice_end_ms']<=self.policy['listener_episode_gap_ms']:
                self.floor_episodes[-1]['voice_end_ms']=last
                if event['utterance_id'] not in self.floor_episodes[-1]['assistant_utterance_ids']:self.floor_episodes[-1]['assistant_utterance_ids'].append(event['utterance_id'])
            else:
                self.floor_serial+=1
                self.floor_episodes.append(dict(id=self.floor_serial,start=max(self.active_user_start,last-20),voice_end_ms=last,submitted_until_ms=None,role=None,assistant_utterance_ids=[event['utterance_id']],source_spans=[]))
            spans=self.floor_episodes[-1]['source_spans'];voice_start=max(self.active_user_start,last-20)
            if spans and spans[-1]['utterance_id']==event['utterance_id'] and abs(spans[-1]['end_ms']-voice_start)<0.001:spans[-1]['end_ms']=last
            else:spans.append(dict(utterance_id=event['utterance_id'],start_ms=voice_start,end_ms=last))

    async def emit(self,event):
        if event['type']=='user.paused' and event.get('claim_assistant_utterance_ids'):
            ids=event['claim_assistant_utterance_ids']
            event=dict(event,assistant_currently_voiced_utterance_id=event.get('assistant_utterance_id'),assistant_utterance_id=ids[0] if len(ids)==1 else None,assistant_utterance_evidence='causal classified prefix; multiple source utterances remain explicit')
        return await super().emit(event)

    async def inspect_floor(self,now,user_uid):
        if not self.listener:return None
        self.sync_floor_context()
        if self.listener_job and self.listener_job.done():
            result,meta=self.listener_job.result();self.listener_job=None
            record=dict(**meta,**result,decision_ms=now,decision_latency_ms=now-meta['submitted_ms'])
            self.listener_records.append(record)
            await self.emit(dict(type='listener.decision',t_ms=now,**record))
            episode=next((e for e in self.floor_episodes if e['id']==meta['episode_id']),None)
            if episode and meta['user_utterance_id']==user_uid and meta['heard_until_ms']>=self.active_user_start:
                episode['role']=result['role']
                if result['role']=='FLOOR_CLAIM':
                    age=now-meta['last_voice_end_ms']
                    if age<=self.policy['listener_max_result_age_ms']:
                        return dict(listener_record_id=meta['record_id'],claim_start_ms=meta['episode_start_ms'],heard_until_ms=meta['heard_until_ms'],claim_assistant_utterance_ids=meta['assistant_utterance_ids'],decision_source='independent_causal_asr',text=result['text'])
                    await self.emit(dict(type='listener.measurement_limitation',t_ms=now,reason='floor_claim_result_expired',listener_record_id=meta['record_id'],episode_id=episode['id'],user_utterance_id=user_uid,last_voice_end_ms=meta['last_voice_end_ms'],age_ms=age))
        if self.listener_job:return None
        while self.floor_episodes:
            episode=self.floor_episodes[0];start=episode['start']
            last=min(now,episode['voice_end_ms'],self.heard[-1][1]) if self.heard else min(now,episode['voice_end_ms'])
            closed=len(self.floor_episodes)>1 or now-last>self.policy['listener_episode_gap_ms']
            tail_ready=now-last>=self.policy.get('listener_tail_flush_ms',self.policy['listener_episode_gap_ms'])
            previous=episode['submitted_until_ms']
            if previous is not None and last<=previous+0.001:
                if closed:self.floor_episodes.popleft();continue
                return None
            age=now-last
            if age>self.policy['listener_max_result_age_ms']:
                await self.emit(dict(type='listener.measurement_limitation',t_ms=now,reason='unclassified_heard_tail_expired',episode_id=episode['id'],user_utterance_id=user_uid,episode_start_ms=start,last_voice_end_ms=last,previous_heard_until_ms=previous,age_ms=age))
                self.floor_episodes.popleft();continue
            minimum=self.policy.get('listener_closed_episode_min_prefix_ms',350) if closed or tail_ready else self.policy['listener_min_prefix_ms']
            if last-start<minimum:
                if closed:
                    await self.emit(dict(type='listener.measurement_limitation',t_ms=now,reason='voice_episode_below_minimum_prefix',episode_id=episode['id'],user_utterance_id=user_uid,episode_start_ms=start,last_voice_end_ms=last))
                    self.floor_episodes.popleft();continue
                return None
            if now-self.last_request_ms<self.policy['listener_poll_ms']:return None
            # For a completed episode, even a short new voiced tail is examined
            # once. Silence alone never causes repeated classifications.
            if not closed and not tail_ready and previous is not None and last-previous<self.policy['listener_min_prefix_ms']:return None
            heard_end=last
            desired_start=max(self.active_user_start,start-150)
            prefix_start=max(desired_start,heard_end-self.policy.get('listener_input_window_ms',12000),self.heard[0][0]) if self.heard else desired_start
            pcm=self.heard_prefix(prefix_start,heard_end)
            assert heard_end <= now, 'Listener cannot receive future playback'
            if not pcm:
                await self.emit(dict(type='listener.measurement_limitation',t_ms=now,reason='heard_tail_pcm_unavailable',episode_id=episode['id'],user_utterance_id=user_uid,last_voice_end_ms=last))
                self.floor_episodes.popleft();continue
            source_spans=[dict(utterance_id=s['utterance_id'],start_ms=max(prefix_start,s['start_ms']),end_ms=min(heard_end,s['end_ms'])) for s in episode['source_spans'] if s['end_ms']>prefix_start and s['start_ms']<heard_end]
            source_ids=list(dict.fromkeys(s['utterance_id'] for s in source_spans))
            meta=dict(record_id='listener.'+str(len(self.listener_records)),episode_id=episode['id'],episode_start_ms=start,heard_until_ms=heard_end,last_voice_end_ms=min(last,heard_end),submitted_ms=now,user_utterance_id=user_uid,assistant_utterance_ids=source_ids,assistant_voiced_source_spans=source_spans,pcm_samples=len(pcm)//2,pcm_sha256=hashlib.sha256(pcm).hexdigest(),causal=True,finalized_episode=closed,tail_flush=tail_ready,previous_heard_until_ms=previous,prefix_start_ms=prefix_start,prefix_truncated=prefix_start>desired_start+1)
            async def request(pcm=pcm,meta=meta):
                value=await self.listener.recognize_prefix(pcm,meta) if hasattr(self.listener,'recognize_prefix') else await self.listener.recognize(pcm)
                return value,meta
            self.listener_job=asyncio.create_task(request());self.last_request_ms=now;episode['submitted_until_ms']=heard_end
            return None
        return None

    def followup_start(self, turn, target):
        if turn.get('after') != 'user.turn.completed':
            return super().followup_start(turn, target)
        previous = self.turn_records.get(turn['after_utterance_id'], {})
        completed = previous.get('natural_completion_ms')
        return None if completed is None else completed + turn.get('delay_ms', 0)
