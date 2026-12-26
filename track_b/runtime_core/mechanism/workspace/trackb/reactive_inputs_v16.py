"""Sol floor detection with a causal asynchronous second ASR on non-yielding prefixes."""
import asyncio,concurrent.futures,functools,hashlib,json,os,re,threading,time
from pathlib import Path
from .reactive_inputs_v12 import Listener
from .reactive_inputs_sol_live import ListenerSolLive,ReactiveAudioInputsSolLive
from .listener_semantics_v16 import classify,VERSION,MODEL


def lexical(text):
    return tuple(re.findall(r"[\w]+(?:['’][\w]+)?",text.casefold()))


class SecondaryASR(Listener):
    WORKER_MODULE='trackb.online_secondary_v16'


class ListenerV16(ListenerSolLive):
    def __init__(self,process,secondary=None):
        super().__init__(process)
        self.role_classifier=classify;self.role_version=VERSION
        self.secondary=secondary;self.secondary_job=None;self.secondary_unavailable=False
        self.snapshots={};self.secondary_enabled=set();self.secondary_seen=set();self.semantic_pairs=set()
        self.accepted_users=set();self.closing=False
        self.semantic_pool=concurrent.futures.ThreadPoolExecutor(max_workers=2,thread_name_prefix="sol-listener")
        self.startup_health=[]
        self.artifact_writer=None

    def save_roles(self):
        if self.artifact_directory:
            from .listener_artifacts_v16 import SnapshotWriter
            # Classifier workers and the event loop only serialize a snapshot;
            # the dedicated writer owns disk/fsync/replace outside this lock.
            with self.role_save_lock:
                if self.artifact_writer is None:
                    self.artifact_writer=SnapshotWriter(self.artifact_directory/'listener-semantic-requests.json')
                self.artifact_writer.submit(dict(protocol=self.role_version,backend=self.role_backend,
                    model=self.role_model,scope='Causal user simulation only; no task, truth, provider text or future audio.',requests=self.role_requests))

    @classmethod
    async def start(cls,backend='sol'):
        if backend!='sol':raise ValueError('v16 requires the selected Azure Sol listener')
        primary=await Listener.start.__func__(cls)
        try:
            primary.secondary=await SecondaryASR.start()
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
                record={};result=classify('Okay',record=record,timeout=8)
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
        if not all(x['ready'] for x in self.startup_health):raise RuntimeError('Sol listener connectivity unavailable before SUT session')

    async def classify_prefix(self,prefix,**kwargs):
        return await asyncio.get_running_loop().run_in_executor(self.semantic_pool,functools.partial(classify,prefix,**kwargs))

    def submit_semantics(self,asr,record,context):
        if self.closing or context['user_utterance_id'] in self.accepted_users:
            record.update(status='not_requested_after_yield_or_close');self.save_roles();return
        if len(self.semantic_jobs)>=2:
            if self.semantic_pending:
                _,previous,meta=self.semantic_pending
                rank=lambda rec,ctx:(ctx['heard_until_ms'],rec.get('asr_kind')=='secondary_crosscheck')
                if rank(record,context)<rank(previous,meta):
                    record.update(status='superseded_before_request');self.save_roles();return
                previous.update(status='superseded_before_request')
            self.semantic_pending=(asr,record,context)
            record.update(status='waiting_latest_prefix');self.save_roles();return
        async def one():
            result=await self.classify_prefix(asr.get('semantic_prefix',asr['text']),record=record,save=self.save_roles,timeout=8)
            record['observer_outcome']=dict(**result,classifier_result_used_for_observer_return=True)
            self.semantic_ready.append((dict(asr,**result,version=VERSION,role_backend='sol',
                role_request_index=record['index'],role_elapsed_ms=record.get('elapsed_ms',0)),context))
            if result['role']!='FLOOR_CLAIM':
                self.secondary_enabled.add((context['user_utterance_id'],context['episode_id']))
                self.maybe_secondary()
            self.save_roles()
        job=asyncio.create_task(one());self.semantic_jobs.add(job)
        def finished(task):
            self.semantic_jobs.discard(task)
            if self.semantic_pending:
                pending=self.semantic_pending;self.semantic_pending=None
                self.submit_semantics(*pending)
        job.add_done_callback(finished)

    def maybe_secondary(self):
        if self.closing or self.secondary_unavailable or self.secondary is None or self.secondary_job is not None:return
        eligible=[(key,s) for key,s in self.snapshots.items() if key in self.secondary_enabled
            and key[0] not in self.accepted_users and (time.monotonic()-s['observed_monotonic'])*1000+s['asr'].get('asr_elapsed_ms',0)+s['meta']['submitted_ms']-s['meta']['heard_until_ms']<8000 and (key,s['meta']['pcm_sha256']) not in self.secondary_seen]
        if not eligible:return
        key,snapshot=max(eligible,key=lambda item:item[1]['meta']['heard_until_ms'])
        self.secondary_seen.add((key,snapshot['meta']['pcm_sha256']))
        context=dict(snapshot['meta']);pcm=snapshot['pcm'];primary=dict(snapshot['asr'])
        record=dict(index=len(self.role_requests),asr_kind='secondary_crosscheck',
            audio_samples=len(pcm)//2,pcm_sha256=hashlib.sha256(pcm).hexdigest(),
            prefix_source=context,asr_text=primary['text'],status='secondary_transcribing',
            secondary_reason='No floor decision from observed primary prefix; recheck latest already-heard PCM')
        self.role_requests.append(record);self.save_roles()
        async def run():
            started=time.monotonic()
            try:
                async with asyncio.timeout(5):value=await self.secondary.recognize(pcm)
                secondary=value['text'];record.update(secondary_asr_text=secondary,
                    secondary_asr_elapsed_ms=value['asr_elapsed_ms'],secondary_segments=value.get('segments',[]),
                    asr_id=primary.get('id'),asr_elapsed_ms=primary.get('asr_elapsed_ms'))
                pair=(key,lexical(primary['text']),lexical(secondary))
                if not lexical(secondary):record.update(status='secondary_no_lexical_content',request=None)
                elif lexical(secondary)==lexical(primary['text']) or pair in self.semantic_pairs:
                    record.update(status='secondary_no_new_transcript',request=None)
                else:
                    self.semantic_pairs.add(pair)
                    asr=dict(primary,semantic_prefix=dict(primary=primary['text'],secondary=secondary),
                        secondary_asr_text=secondary,secondary_asr_elapsed_ms=value['asr_elapsed_ms'])
                    self.submit_semantics(asr,record,context)
            except Exception as exc:
                self.secondary_unavailable=True
                record.update(status='secondary_observer_error',observer_error=type(exc).__name__,request=None,
                    observer_outcome=dict(role='UNCERTAIN',role_error=type(exc).__name__,classifier_result_used_for_observer_return=False))
            finally:
                record['secondary_wall_ms']=(time.monotonic()-started)*1000;self.save_roles()
        self.secondary_job=asyncio.create_task(run())
        def finished(task):
            self.secondary_job=None
            if not self.closing:self.maybe_secondary()
        self.secondary_job.add_done_callback(finished)

    async def recognize(self,pcm):
        started=time.monotonic();asr=None;context=dict(self.prefix_context or {})
        record=dict(index=len(self.role_requests),asr_kind='primary_ctc',audio_samples=len(pcm)//2,
            pcm_sha256=hashlib.sha256(pcm).hexdigest(),prefix_source=context,status='transcribing')
        self.role_requests.append(record);self.save_roles()
        try:
            async with asyncio.timeout(8):
                if self.asr_unavailable:raise RuntimeError('ASR worker unavailable')
                asr=await Listener.recognize(self,pcm)
                record.update(asr_id=asr['id'],asr_text=asr['text'],asr_elapsed_ms=asr['asr_elapsed_ms'],
                    asr_segments=asr['segments'],audio_samples=asr['audio_samples'])
                episode=(context['user_utterance_id'],context['episode_id'])
                self.snapshots[episode]=dict(pcm=bytes(pcm),meta=dict(context),asr=dict(asr),observed_monotonic=time.monotonic())
                words=lexical(asr['text']);key=(*episode,words)
                if not words:
                    decision=dict(role='UNCERTAIN',role_reason_zh='ASR 无新增可读词。',role_error=None)
                    record.update(status='no_lexical_content',model=None,request=None,elapsed_ms=0)
                    if context.get('finalized_episode'):self.secondary_enabled.add(episode)
                elif key==self.last_key:
                    decision=dict(role='UNCERTAIN',role_reason_zh='转录未新增内容，不重复请求 LLM。',role_error=None)
                    record.update(status='unchanged_transcript',model=None,request=None,elapsed_ms=0)
                else:
                    self.last_key=key;self.submit_semantics(asr,record,context)
                    decision=dict(role='UNCERTAIN',role_reason_zh='新 ASR 前缀已进入异步 Sol 判断，持续转写。',role_error=None)
                self.maybe_secondary()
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

    async def close(self):
        self.closing=True
        if self.secondary_job:
            self.secondary_job.cancel();await asyncio.gather(self.secondary_job,return_exceptions=True)
        if self.secondary:await self.secondary.close()
        await super().close()
        await asyncio.to_thread(self.semantic_pool.shutdown,wait=True,cancel_futures=True)
        if self.artifact_writer:
            self.save_roles()
            io=await asyncio.to_thread(self.artifact_writer.close)
            from .artifacts import write_json
            await asyncio.to_thread(write_json,self.artifact_directory/'listener-artifact-io.json',io)


class ReactiveAudioInputsV16(ReactiveAudioInputsSolLive):
    def __init__(self,port,scenario,listener=None):
        super().__init__(port,scenario,listener)
        self.max_capture_lateness_ms=1000
        self.policy.update(version='reactive-user-7-sol-dual-asr-yield',listener_role_policy=VERSION,
            max_capture_lateness_ms=self.max_capture_lateness_ms,
            input_pacing_failure_policy='Abort a technically contaminated observation; never rapidly catch up delayed source speech or assign a model score automatically',
            listener_evidence_persistence='Dedicated background atomic snapshot writer; final flush after observation; no filesystem wait on capture',
            listener_secondary_asr='faster-whisper-small.en/cpu-int8/beam3',
            listener_secondary_trigger='B/U or closed empty primary; asynchronous latest heard prefix',
            listener_secondary_deadline_ms=5000,listener_connection_policy='Two prewarmed workers; one fresh connection retry only for a disconnected socket with no response events, inside the same8s deadline',listener_decision_policy='Sol only; primary and secondary operate on already played PCM; no duration or acoustic fallback')

    async def inspect_floor(self,now,user_uid):
        value=await super().inspect_floor(now,user_uid)
        if value:
            self.listener.accepted_users.add(user_uid)
            value['decision_source']='causal_incremental_ASR_Sol_with_secondary_crosscheck'
        return value
