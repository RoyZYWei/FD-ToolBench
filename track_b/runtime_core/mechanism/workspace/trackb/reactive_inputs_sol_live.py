"""Causal incremental ASR with deduplicated LLM-only substantive-onset decisions."""
import asyncio,hashlib,re,time
from .reactive_inputs_v12 import Listener
from .reactive_inputs_v13 import ListenerV13,ReactiveAudioInputsV13
from .listener_semantics_sol_live import classify,VERSION,MODEL

class ListenerSolLive(ListenerV13):
    WORKER_MODULE='trackb.online_ctc_v15'

    def __init__(self,process):
        super().__init__(process)
        self.role_classifier=classify;self.role_version=VERSION;self.role_model=MODEL;self.role_backend='sol'
        self.last_key=None;self.last_decision=None
        self.semantic_jobs=set();self.semantic_ready=[];self.semantic_pending=None

    @classmethod
    async def start(cls,backend='sol'):
        if backend!='sol':raise ValueError('This isolated pilot requires Azure Sol')
        return await Listener.start.__func__(cls)

    def submit_semantics(self,asr,record,context):
        # Keep at most two HTTP requests in flight. Retain only the latest
        # unsubmitted prefix: an old backlog would delay the user's reaction.
        if len(self.semantic_jobs)>=2:
            if self.semantic_pending:
                self.semantic_pending[1].update(status='superseded_before_request')
            self.semantic_pending=(asr,record,context)
            record.update(status='waiting_latest_prefix');self.save_roles();return
        async def one():
            result=await asyncio.to_thread(classify,asr['text'],record=record,save=self.save_roles,timeout=8)
            record['observer_outcome']=dict(**result,classifier_result_used_for_observer_return=True)
            self.semantic_ready.append((dict(asr,**result,version=VERSION,role_backend='sol',
                role_request_index=record['index'],role_elapsed_ms=record.get('elapsed_ms',0)),context))
            self.save_roles()
        job=asyncio.create_task(one());self.semantic_jobs.add(job)
        def finished(task):
            self.semantic_jobs.discard(task)
            if self.semantic_pending:
                pending=self.semantic_pending;self.semantic_pending=None
                self.submit_semantics(*pending)
        job.add_done_callback(finished)

    async def close(self):
        self.semantic_pending=None
        for job in list(self.semantic_jobs):job.cancel()
        await asyncio.gather(*self.semantic_jobs,return_exceptions=True)
        await super().close()

    async def recognize(self,pcm):
        started=time.monotonic();asr=None;context=dict(self.prefix_context or {})
        record=dict(index=len(self.role_requests),audio_samples=len(pcm)//2,
            pcm_sha256=hashlib.sha256(pcm).hexdigest(),prefix_source=context,status='transcribing')
        self.role_requests.append(record);self.save_roles()
        try:
            async with asyncio.timeout(8):
                if self.asr_unavailable:raise RuntimeError('ASR worker unavailable')
                asr=await Listener.recognize(self,pcm)
                record.update(asr_id=asr['id'],asr_text=asr['text'],asr_elapsed_ms=asr['asr_elapsed_ms'],
                    asr_segments=asr['segments'],audio_samples=asr['audio_samples'])
                # Lexical normalization only suppresses duplicate requests; it never
                # classifies words as filler, an answer, or an interruption.
                words=tuple(re.findall(r"[\w]+(?:['’][\w]+)?",asr['text'].casefold()))
                key=(context.get('user_utterance_id'),context.get('episode_id'),words)
                if not words:
                    decision=dict(role='UNCERTAIN',role_reason_zh='ASR 无新增可读词。',role_error=None)
                    record.update(status='no_lexical_content',model=None,request=None,elapsed_ms=0)
                elif key==self.last_key:
                    decision=dict(role='UNCERTAIN',role_reason_zh='转录未新增内容，不重复请求 LLM。',role_error=None)
                    record.update(status='unchanged_transcript',model=None,request=None,elapsed_ms=0)
                else:
                    self.last_key=key
                    self.submit_semantics(asr,record,context)
                    decision=dict(role='UNCERTAIN',role_reason_zh='新 ASR 前缀已进入异步 LLM 判断，持续转写。',role_error=None)
                record['observer_outcome']=dict(**decision,classifier_result_used_for_observer_return=True,
                    elapsed_ms=(time.monotonic()-started)*1000)
                self.save_roles()
                return dict(asr,**decision,version=VERSION,role_backend='sol',
                    role_request_index=record['index'],role_elapsed_ms=record.get('elapsed_ms',0),
                    role_input_sha256=hashlib.sha256(asr['text'].encode()).hexdigest())
        except Exception as exc:
            if asr is None:self.asr_unavailable=True
            record.update(status='observer_error',observer_error=type(exc).__name__)
            record['observer_outcome']=dict(role='UNCERTAIN',role_error=type(exc).__name__,
                classifier_result_used_for_observer_return=False,elapsed_ms=(time.monotonic()-started)*1000)
            self.save_roles()
            return dict(id=self.sequence,text=asr['text'] if asr else '',audio_samples=len(pcm)//2,
                role='UNCERTAIN',role_error=type(exc).__name__,version=VERSION,role_backend='sol',role_request_index=record['index'])

class ReactiveAudioInputsSolLive(ReactiveAudioInputsV13):
    def __init__(self,port,scenario,listener=None):
        super().__init__(port,scenario,listener)
        self.policy.update(version='reactive-user-6-sol-stream-yield',listener_role_policy=VERSION,
            listener_role_model=MODEL,listener_backend='sol',listener_min_prefix_ms=400,
            listener_closed_episode_min_prefix_ms=160,listener_poll_ms=250,
            listener_input_window_ms=8000,listener_max_result_age_ms=8000,
            listener_total_deadline_ms=8000,listener_role_request_timeout_ms=8000,
            listener_unknown_sustained_ms=None,listener_deduplication='unchanged lexical prefix within episode',
            listener_decision_policy='LLM only on new lexical ASR content; no semantic fast path',resume=False)

    async def inspect_floor(self,now,user_uid):
        self.sync_floor_context()
        if self.listener:
            while self.listener.semantic_ready:
                result,meta=self.listener.semantic_ready.pop(0)
                record={**meta,**result,'record_id':'semantic.'+str(result['role_request_index']),
                    'decision_ms':now,'decision_latency_ms':now-meta['submitted_ms']}
                self.listener_records.append(record)
                await self.emit(dict(type='listener.decision',t_ms=now,**record))
                if meta['user_utterance_id']!=user_uid or meta['heard_until_ms']<self.active_user_start:continue
                if result['role']=='FLOOR_CLAIM':
                    age=now-meta['last_voice_end_ms']
                    if age<=self.policy['listener_max_result_age_ms']:
                        return dict(listener_record_id=record['record_id'],claim_start_ms=meta['episode_start_ms'],
                            heard_until_ms=meta['heard_until_ms'],claim_assistant_utterance_ids=meta['assistant_utterance_ids'],
                            decision_source='causal_incremental_ASR_Azure_Sol',text=result['text'],
                            **{key:result[key] for key in ('asr_request_id','asr_generation','asr_submitted_ms',
                                 'asr_received_ms','semantic_completed_ms') if key in result})
                    await self.emit(dict(type='listener.measurement_limitation',t_ms=now,
                        reason='semantic_result_expired',age_ms=age,listener_record_id=record['record_id']))
        return await super().inspect_floor(now,user_uid)
