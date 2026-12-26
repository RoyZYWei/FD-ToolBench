"""DeepSeek floor detection with a causal asynchronous second ASR on non-yielding prefixes."""
import asyncio,concurrent.futures,functools,hashlib,json,os,re,threading,time
from pathlib import Path
from .prefix_process import PrefixProcess
from .reactive_inputs_sol_live import ListenerSolLive,ReactiveAudioInputsSolLive
from .listener_semantics_v18 import classify,VERSION,MODEL


def lexical(text):
    return tuple(re.findall(r"[\w]+(?:['’][\w]+)?",text.casefold()))


class ListenerV18Base(ListenerSolLive):
    # Use the stronger transcript first; a garbled CTC prefix must not add a
    # full semantic round trip before the meaningful words can be considered.
    def __init__(self,prefix_process,secondary=None):
        super().__init__(None)
        self.prefix_process=prefix_process
        self.role_classifier=classify;self.role_version=VERSION;self.role_model=MODEL;self.role_backend='deepseek'
        self.secondary=secondary;self.secondary_job=None;self.secondary_unavailable=False
        self.snapshots={};self.secondary_enabled=set();self.secondary_seen=set();self.semantic_pairs=set()
        self.accepted_users=set();self.closing=False
        self.semantic_pool=concurrent.futures.ThreadPoolExecutor(max_workers=2,thread_name_prefix="deepseek-listener")
        self.startup_health=[]
        self.artifact_writer=None
        self.clock=None
        self.pending_episodes={}

    def stamp(self):
        return self.clock.now_ms() if self.clock is not None else None

    def save_roles(self):
        if self.artifact_directory:
            from .listener_artifacts_v16 import SnapshotWriter
            # Classifier workers and the event loop only serialize a snapshot;
            # the dedicated writer owns disk/fsync/replace outside this lock.
            with self.role_save_lock:
                if self.artifact_writer is None:
                    self.artifact_writer=SnapshotWriter(self.artifact_directory/'listener-semantic-requests.json')
                self.artifact_writer.submit(dict(protocol=self.role_version,backend=self.role_backend,
                    model=self.role_model,scope='Causal user simulation only; no task, truth, provider text or future audio.',
                    asr_lifecycle=self.prefix_process.lifecycle,requests=self.role_requests))

    @classmethod
    async def start(cls,backend='deepseek',*,language=None):
        if backend!='deepseek':raise ValueError('v16 requires the selected official DeepSeek listener')
        language=language or os.environ.get('TRACKB_LISTENER_LANGUAGE','en') or 'zh'
        primary=cls(PrefixProcess(language))
        try:
            await primary.prefix_process.start()
            if language=='zh':
                await primary.prefix_process.prime_spare()
            await primary.warm_connections()
            return primary
        except BaseException:
            await primary.close();raise

    async def warm_connections(self):
        # Fixed context-free readiness probes run before the SUT connection and
        # session clock. Dedicated workers retain their own HTTPS connections.
        barrier=threading.Barrier(2)
        def worker(slot):
            barrier.wait(timeout=10)
            history=[]
            for attempt in range(1,4):
                record={};result=classify('Okay',record=record,timeout=8,force_remote=True)
                history.append(dict(attempt=attempt,status=record.get('status'),
                    role=result['role'],error=result.get('role_error'),elapsed_ms=record.get('elapsed_ms'),
                    connection_reused=record.get('stream',{}).get('connection_reused')))
                if record.get('status')=='completed' and result.get('role_error') is None:break
                if attempt<3:time.sleep(1)
            return dict(worker=slot,ready=history[-1]['status']=='completed',probes=history)
        loop=asyncio.get_running_loop()
        self.startup_health=await asyncio.gather(*(loop.run_in_executor(self.semantic_pool,worker,i) for i in range(2)))
        target=os.environ.get('TRACKB_LISTENER_STARTUP_AUDIT')
        if target:
            from .artifacts import write_json
            write_json(Path(target),dict(policy='Fixed Okay probes before SUT session; no case information; both dedicated HTTP workers ready before input',workers=self.startup_health))
        if not all(x['ready'] for x in self.startup_health):raise RuntimeError('DeepSeek listener connectivity unavailable before SUT session')

    async def classify_prefix(self,prefix,**kwargs):
        return await asyncio.get_running_loop().run_in_executor(self.semantic_pool,functools.partial(classify,prefix,**kwargs))

    def submit_semantics(self,asr,record,context):
        record.setdefault('semantic_enqueued_ms',self.stamp())
        if self.closing or context['user_utterance_id'] in self.accepted_users:
            record.update(status='not_requested_after_yield_or_close');self.save_roles();return
        key=(context['user_utterance_id'],context['episode_id'])
        # Coalesce only within an acoustic episode. A fragment from a NEW
        # episode must not erase an unheard decision about the previous tail.
        previous=self.pending_episodes.get(key)
        if previous:
            _,old,meta=previous
            rank=lambda rec,ctx:(ctx['heard_until_ms'],rec.get('asr_kind')=='secondary_crosscheck')
            if rank(record,context)<rank(old,meta):
                record.update(status='superseded_within_episode');self.save_roles();return
            old.update(status='superseded_within_episode')
        self.pending_episodes[key]=(asr,record,context)
        record.update(status='waiting_episode_prefix')
        if len(self.pending_episodes)>4:
            oldest=min(self.pending_episodes,key=lambda k:self.pending_episodes[k][2]['heard_until_ms'])
            _,dropped,_=self.pending_episodes.pop(oldest)
            dropped.update(status='dropped_pending_capacity')
        self.dispatch_pending()
        self.save_roles()

    def dispatch_pending(self):
        # Age and user identity bound queue growth; expired candidates remain
        # explicit evidence, never silently interpreted as BACKCHANNEL.
        now=self.stamp()
        for key,(_,record,meta) in list(self.pending_episodes.items()):
            if self.closing or key[0] in self.accepted_users:
                record.update(status='not_requested_after_yield_or_close')
                del self.pending_episodes[key]
            elif now is not None and now-meta['last_voice_end_ms']>8000:
                record.update(status='expired_before_request')
                del self.pending_episodes[key]
        while len(self.semantic_jobs)<2 and self.pending_episodes:
            # Oldest still-relevant episode first; its newest prefix is used.
            key=min(self.pending_episodes,key=lambda k:self.pending_episodes[k][2]['episode_start_ms'])
            asr,record,context=self.pending_episodes.pop(key)
            async def one(asr=asr,record=record,context=context):
                record['semantic_started_ms']=self.stamp()
                result=await self.classify_prefix(asr.get('semantic_prefix',asr['text']),record=record,save=self.save_roles,timeout=8)
                record['semantic_completed_ms']=self.stamp()
                record['observer_outcome']=dict(**result,classifier_result_used_for_observer_return=True)
                if not self.closing and context['user_utterance_id'] not in self.accepted_users:
                    self.semantic_ready.append((dict(asr,**result,version=VERSION,role_backend='deepseek',
                        role_request_index=record['index'],role_elapsed_ms=record.get('elapsed_ms',0),
                        asr_request_id=record['asr_request_id'],asr_generation=record['asr_generation'],
                        asr_submitted_ms=record['asr_submitted_ms'],asr_received_ms=record['asr_received_ms'],
                        semantic_completed_ms=record['semantic_completed_ms']),context))
                    if len(self.semantic_ready)>4:
                        del self.semantic_ready[0]
                if result['role']!='FLOOR_CLAIM':
                    self.secondary_enabled.add((context['user_utterance_id'],context['episode_id']))
                    self.maybe_secondary()
                self.save_roles()
            job=asyncio.create_task(one());self.semantic_jobs.add(job)
            def finished(task):
                self.semantic_jobs.discard(task)
                self.dispatch_pending()
                self.save_roles()
            job.add_done_callback(finished)

    def maybe_secondary(self):
        # Explicit single-ASR policy: no CTC process, fallback or second request.
        return

    async def recognize(self,pcm):
        started=time.monotonic();asr=None;context=dict(self.prefix_context or {})
        record=dict(index=len(self.role_requests),asr_kind='primary_whisper',audio_samples=len(pcm)//2,
            pcm_sha256=hashlib.sha256(pcm).hexdigest(),prefix_source=context,status='transcribing')
        self.role_requests.append(record);self.save_roles()
        try:
            async with asyncio.timeout(8):
                now=self.stamp()
                budget=6 if now is None else min(6,(8000-now+context['heard_until_ms'])/1000)
                if budget<=0:raise TimeoutError('Audio prefix has already expired')
                record['asr_started_ms']=self.stamp()
                asr=await self.prefix_process.recognize(pcm,timeout=budget,audit=record,stamp=self.stamp)
                record['asr_completed_ms']=self.stamp()
                if asr.get('asr_error'):
                    record.update(status='observer_error',observer_error=asr['asr_error'],
                                  asr_http_status=asr.get('asr_http_status'))
                    self.save_roles()
                    return dict(asr,role_error=asr['asr_error'],role_request_index=record['index'],
                                version=VERSION,role_backend='deepseek')
                record.update(asr_id=asr['id'],asr_text=asr['text'],asr_elapsed_ms=asr['asr_elapsed_ms'],
                    asr_slot_wait_ms=asr.get('slot_wait_ms'),asr_inference_ms=asr.get('inference_ms'),
                    asr_segments=asr['segments'],audio_samples=asr['audio_samples'],
                    asr_discarded_reason=asr.get('discarded_reason'))
                record['asr_routing'] = asr.get('routing')
                episode=(context['user_utterance_id'],context['episode_id'])
                self.snapshots[episode]=dict(pcm=bytes(pcm),meta=dict(context),asr=dict(asr),observed_monotonic=time.monotonic())
                # Cross-check already heard PCM concurrently with semantics,
                # rather than serializing it behind a negative role response.
                self.secondary_enabled.add(episode)
                self.maybe_secondary()
                words=lexical(asr['text']);key=(*episode,words)
                if (self.prefix_process.language == 'zh' and re.search(r'[A-Za-z]',asr['text'])
                    and not re.search(r'[\u3400-\u9fff]',asr['text'])
                    and (asr.get('routing') or {}).get('mode') != 'acoustic_english'):
                    # Do not update last_key. A later causal prefix is decoded
                    # and considered again, including identical words with
                    # improved acoustic support.
                    decision=dict(role='UNCERTAIN',role_reason_zh='仅有拉丁字母转写，音频暂未支持英文解码，后续实播前缀独立复检。',role_error=None)
                    record.update(status='deferred_latin_without_acoustic_support',
                                  model=None,request=None,elapsed_ms=0)
                elif not words:
                    decision=dict(role='UNCERTAIN',role_reason_zh='ASR 无新增可读词。',role_error=None)
                    record.update(status='no_lexical_content',model=None,request=None,elapsed_ms=0)
                    if context.get('finalized_episode'):self.secondary_enabled.add(episode)
                elif key==self.last_key:
                    decision=dict(role='UNCERTAIN',role_reason_zh='转录未新增内容，不重复请求 LLM。',role_error=None)
                    record.update(status='unchanged_transcript',model=None,request=None,elapsed_ms=0)
                else:
                    self.last_key=key;self.submit_semantics(asr,record,context)
                    decision=dict(role='UNCERTAIN',role_reason_zh='新 ASR 前缀已进入异步 DeepSeek 判断，持续转写。',role_error=None)
                self.maybe_secondary()
                record['observer_outcome']=dict(**decision,classifier_result_used_for_observer_return=True,
                    elapsed_ms=(time.monotonic()-started)*1000)
                self.save_roles()
                return dict(asr,**decision,version=VERSION,role_backend='deepseek',
                    role_request_index=record['index'],role_elapsed_ms=record.get('elapsed_ms',0),
                    role_input_sha256=hashlib.sha256(asr['text'].encode()).hexdigest())
        except Exception as exc:
            record.update(status='observer_error',observer_error=type(exc).__name__)
            record['observer_outcome']=dict(role='UNCERTAIN',role_error=type(exc).__name__,
                classifier_result_used_for_observer_return=False,elapsed_ms=(time.monotonic()-started)*1000)
            self.save_roles()
            return dict(id=record.get('asr_request_id'),text=asr['text'] if asr else '',audio_samples=len(pcm)//2,
                role='UNCERTAIN',role_error=type(exc).__name__,version=VERSION,role_backend='deepseek',role_request_index=record['index'])

    async def close(self):
        self.closing=True
        self.dispatch_pending()
        if self.secondary_job:
            self.secondary_job.cancel();await asyncio.gather(self.secondary_job,return_exceptions=True)
        if self.secondary:await self.secondary.close()
        jobs=list(self.semantic_jobs)
        for job in jobs:job.cancel()
        await asyncio.gather(*jobs,return_exceptions=True)
        await self.prefix_process.close()
        await asyncio.to_thread(self.semantic_pool.shutdown,wait=True,cancel_futures=True)
        if self.artifact_writer:
            self.save_roles()
            io=await asyncio.to_thread(self.artifact_writer.close)
            from .artifacts import write_json
            await asyncio.to_thread(write_json,self.artifact_directory/'listener-artifact-io.json',io)


class ReactiveAudioInputsV18Base(ReactiveAudioInputsSolLive):
    def __init__(self,port,scenario,listener=None):
        super().__init__(port,scenario,listener)
        self.max_capture_lateness_ms=1000
        self.yield_events=[]
        self.last_source_send={}
        self.stop_receipts={}
        self.policy.update(version='l23-r3-causal-prefix',listener_role_policy=VERSION,
            listener_tail_flush_ms=160,listener_backend='deepseek',listener_role_model=MODEL,listener_provider='official DeepSeek',
            max_capture_lateness_ms=self.max_capture_lateness_ms,
            input_pacing_failure_policy='Abort a technically contaminated observation; never rapidly catch up delayed source speech or assign a model score automatically',
            listener_evidence_persistence='Dedicated background atomic snapshot writer; final flush after observation; no filesystem wait on capture',
            listener_primary_asr='isolated GPU-1 Whisper small.en for English and multilingual small for Chinese, shared flock',
            listener_min_prefix_ms=700,listener_closed_episode_min_prefix_ms=350,
            listener_secondary_asr=None,
            listener_secondary_trigger='disabled by user',
            listener_secondary_deadline_ms=5000,
            listener_connection_policy='One request in flight per ASR process, 6s exchange cap; recycle pipe on timeout or mismatched ID',
            listener_pending_policy='At most four pending semantic episodes and two classifiers; 8s maximum evidence age',
            listener_decision_policy='Classify the heard PCM transcript with the explicit act guard or DeepSeek; no acoustic fallback')
        if listener and listener.prefix_process.language=='zh':
            self.policy.update(listener_min_prefix_ms=700,listener_closed_episode_min_prefix_ms=350)

    async def inspect_floor(self,now,user_uid):
        value=await super().inspect_floor(now,user_uid)
        if value:
            self.listener.accepted_users.add(user_uid)
            value['decision_source']='causal_single_local_Whisper_DeepSeek'
        return value

    def bind_clock(self,clock):
        super().bind_clock(clock)
        if self.listener:self.listener.clock=clock

    async def emit(self,event):
        if event['type']=='user.paused':
            event=dict(event,reason='semantic_floor_claim',detector='independent_causal_ASR_DeepSeek',
                capture_stopped_ms=event['t_ms'],
                last_source_send_before_decision_ms=self.last_source_send.get(event['utterance_id']),
                provider_ingestion_confirmed=False)
            self.yield_events.append(dict(event))
        return await super().emit(event)

    def record_sent(self,frame,sent_ms):
        super().record_sent(frame,sent_ms)
        completed=frame.get('send_completed_ms',sent_ms)
        for span in frame['source_spans']:
            self.last_source_send[span['utterance_id']]=completed
        for event in self.yield_events:
            uid=event['utterance_id']
            if uid in self.stop_receipts:continue
            if any(s['utterance_id']==uid for s in frame['source_spans']):continue
            # This is a transport-send return, not a server consumption ACK.
            receipt=dict(type='user.input_stopped',t_ms=completed,utterance_id=uid,
                detected_at_ms=event['detected_at_ms'],capture_stopped_ms=event['capture_stopped_ms'],
                last_source_send_completed_ms=self.last_source_send.get(uid),
                first_replacement_silence_send_completed_ms=completed,
                decision_to_silence_send_ms=completed-event['detected_at_ms'],
                replacement_pcm_all_zero=not any(frame['pcm']),
                provider_ingestion_confirmed=False,
                **{key:event[key] for key in ('listener_record_id','asr_request_id','asr_generation')
                   if key in event})
            self.stop_receipts[uid]=receipt
            self.transitions.append(receipt)
            self.port.extra_events.append(receipt)

    def diagnostics(self,now):
        # A decision arriving after natural user completion is still evidence of
        # a slow controller. Never manufacture a pause after the user finished.
        if self.listener:
            while self.listener.semantic_ready:
                result,meta=self.listener.semantic_ready.pop(0)
                self.listener_records.append(dict(**meta,**result,
                    decision_ms=None,observed_at_diagnostics_ms=now,
                    applied=False,not_applied_reason='user_no_longer_active_or_observation_ended'))
        return super().diagnostics(now)


# Default to v19 causal listener (set TRACKB_LISTENER_VERSION=v18 to revert to legacy v18)
if os.environ.get("TRACKB_LISTENER_VERSION", "v19").strip().lower() == "v18":
    ListenerV18 = ListenerV18Base
    ReactiveAudioInputsV18 = ReactiveAudioInputsV18Base
else:
    from .reactive_inputs_v19 import ListenerV19 as ListenerV18, ReactiveAudioInputsV19 as ReactiveAudioInputsV18
