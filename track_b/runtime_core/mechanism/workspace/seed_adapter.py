"""Seed 1.3 native API port; actual audio and provider events determine behavior."""
import asyncio
import base64
from collections import defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from seed_common import W, load_key, native_snapshot, utc, write_json, sha256
from trackb.failures import SystemFailure
from trackb.harness import run_session
from trackb.reactive_inputs_v14 import ReactiveAudioInputsV14
from trackb.reactive_inputs_v16 import ReactiveAudioInputsV16
from trackb.audio_io import write_wav

ENDPOINT = os.environ.get("TRACKB_SEED_WS_URL", "wss://openspeech.bytedance.com/api/v3/realtime")
MODEL = '1.3.0.0'
VERSION = 'trackb-seed-native-1'
INSTRUCTIONS = ('You are a helpful English voice assistant. Use the supplied tools when needed. '
                'Follow the user instructions and their latest corrections. Do not invent tool results.')
PROFILE = dict(adapter=VERSION, model=MODEL, model_display_name='Doubao-Seed-Realtime-1.0',
    endpoint=ENDPOINT, input_frame_ms=20, capture_slice_ms=20, input_sample_rate=16000,
    output_sample_rate=24000, output_format='pcm_s16le', voice='zh_female_vv_jupiter_bigtts',
    playback_tick_ms=10, client_priority_cancel=False,
    tool_results='Send each call-bound result immediately when the benchmark releases it; no adapter aggregation delay.',
    result_acceptance='Explicit correlated ack if available; otherwise a conservative bound from a NEW response_id for the same uncanceled question, after every call in its native batch was sent. Never socket send alone.',
    continuation='Provider managed; no response.create or forced speech.',
    cancellation='Only provider response.canceled clears currently queued audio; ASR events never cancel.',
    source='https://docs.volcengine.com/docs/doubao-voice/seedrealtime?lang=zh')


def configuration(definitions):
    return dict(model=MODEL, instructions=INSTRUCTIONS,
        audio=dict(input=dict(format=dict(type='pcm', rate=16000)),
                   output=dict(format=dict(type='pcm_s16le', rate=24000), voice=PROFILE['voice'])),
        tools=[dict(type='function', name=t['name'], description=t['description'],
                    parameters=copy.deepcopy(t['inputSchema'])) for t in definitions])


class SeedPort:
    semantic_capture_complete = False

    def __init__(self, ws, directory, secret=''):
        self.ws, self.directory, self.secret = ws, Path(directory), secret
        self.clock = None
        self.lock = asyncio.Lock()
        self.sequence = 0
        self.native, self.extra_events = [], []
        self.audio = defaultdict(bytearray)
        self.wire = bytearray()
        self.wire_frames = []
        self.call_ids, self.accepted = set(), set()
        self.calls, self.sent_events = {}, {}
        self.current_audio = None
        self.audio_serial = 0
        self.response_serial = 0
        self.question_id = None
        self.cancelled_questions = set()
        self.tool_batches = []
        self.seen_responses = set()
        self.response_uids = defaultdict(list)
        self.playback_remaining = set()
        self.played_samples = defaultdict(int)
        self.generation_done = set()
        self.cancelled = set()
        self.first_call_ms = self.first_playback_ms = None
        self.current_playback = None
        self.playback_observations = []
        self.closed = False

    def bind_clock(self, clock):
        self.clock = clock
        self.clock_receipt = dict(origin_monotonic=getattr(clock,'origin',None),
                                  bound_utc=utc(),bound_elapsed_ms=clock.now_ms())

    def now(self):
        return self.clock.now_ms() if self.clock else 0

    def safe(self, obj):
        raw = json.dumps(obj, ensure_ascii=False)
        return json.loads(raw.replace(self.secret, '[REDACTED]')) if self.secret else obj

    def log(self, message, direction):
        value = dict(message)
        for key in ('audio', 'delta'):
            if key in value and value['type'] in {'input_audio_buffer.append', 'response.output_audio.delta'}:
                pcm = base64.b64decode(value.pop(key), validate=True)
                value.update(pcm_bytes=len(pcm), pcm_sha256=hashlib.sha256(pcm).hexdigest())
        self.native.append(dict(self.safe(value), t_ms=self.now(), direction=direction))

    def event(self, kind, **fields):
        self.extra_events.append(dict(type=kind, t_ms=self.now(), **fields))

    async def send(self, message):
        async with self.lock:
            self.sequence += 1
            message = dict(event_id=f'seed-client-{self.sequence}', **message)
            await self.ws.send(json.dumps(message, ensure_ascii=False))
            self.log(message, 'client')
            return message['event_id']

    async def send_audio(self, pcm, sample_rate):
        if sample_rate != 16000 or len(pcm) != 640:
            raise ValueError('Seed requires paced 20ms mono PCM16 frames at 16kHz')
        start_ms = self.now()
        await self.send(dict(type='input_audio_buffer.append', audio=base64.b64encode(pcm).decode()))
        start = len(self.wire) // 2
        self.wire.extend(pcm)
        self.wire_frames.append(dict(sample_start=start, sample_end=len(self.wire)//2,
            sample_rate=16000, pcm_sha256=hashlib.sha256(pcm).hexdigest(),
            send_start_ms=start_ms, sent_ms=self.now()))

    async def send_tool_result(self, result):
        if result.call_id not in self.call_ids:
            raise ValueError('Cannot send a result without a native tool call')
        self.calls[result.call_id] = result
        event_id = await self.send(dict(type='conversation.item.create', items=[dict(
            call_id=result.call_id, role='tool', content=[dict(type='input_text',
                text=json.dumps(result.result, ensure_ascii=False))])]))
        self.sent_events[event_id] = result.call_id
        for batch in self.tool_batches:
            if result.call_id in batch['call_ids']:
                batch['sent'].add(result.call_id)
                if batch['sent'] == set(batch['call_ids']):
                    batch['ready_ms'] = self.now()
                    batch['responses_before_ready'] = set(self.seen_responses)
        self.event('provider.tool_result.sent', call_id=result.call_id,
                   result_id=result.result_id, client_event_id=event_id,
                   provider_ingestion_confirmed=False)

    def observe_playback_state(self, active):
        self.current_playback = active

    async def playback_event(self, event):
        if event['type'] == 'playback.segment':
            uid = event['utterance_id']
            self.played_samples[uid] = max(self.played_samples[uid], event['sample_end'])
            if uid in self.generation_done and self.played_samples[uid] >= len(self.audio[uid])//2:
                self.playback_remaining.discard(uid)
        if event['type'] in {'playback.start', 'playback.active'}:
            self.playback_observations.append(dict(event))
        if event['type'] == 'playback.start' and self.first_playback_ms is None:
            self.first_playback_ms = event['t_ms']
        return []

    def new_audio(self, message):
        self.audio_serial += 1
        uid = f'seed-audio-{self.audio_serial:04d}'
        self.current_audio = uid
        self.response_uids[self.response_serial].append(uid)
        self.event('provider.audio.segment', utterance_id=uid,
                   response_id=message.get('response_id'), question_id=message.get('question_id'))
        return uid

    def continuation_receipts(self, message):
        rid, qid = message.get('response_id'), message.get('question_id')
        if not rid or not qid:
            return []
        self.seen_responses.add(rid)
        if qid in self.cancelled_questions:
            return []
        events = []
        for batch in self.tool_batches:
            if (batch['question_id'] != qid or 'ready_ms' not in batch
                    or rid in batch['responses_before_ready']):
                continue
            for call_id in batch['call_ids']:
                if call_id in self.accepted:
                    continue
                result = self.calls[call_id]
                self.accepted.add(call_id)
                events.append(dict(type='tool.result', call_id=call_id, result_id=result.result_id,
                    tool=result.tool, visibility='server_ack', explicit_item_ack=False,
                    boundary='new_correlated_post_tool_response_segment',
                    provider_event_type=message['type'], provider_event_id=message.get('event_id'),
                    question_id=qid, response_id=rid, batch_call_ids=batch['call_ids'],
                    all_batch_outputs_sent_ms=batch['ready_ms'],
                    interpretation='Conservative continuation upper bound under the native tool-result protocol; not an explicit item ack, exact ingestion, comprehension or playback.'))
        return events

    async def process(self, message):
        kind = message.get('type')
        events = self.continuation_receipts(message) if kind in {
            'response.output_text.delta', 'response.output_text.done', 'response.output_audio.started'} else []
        if kind == 'response.function_call_arguments.done':
            items = message.get('items')
            if not isinstance(items, list) or not items:
                raise SystemFailure('Seed tool event missing documented items array')
            new_ids = []
            for item in items:
                call_id, name = item.get('call_id'), item.get('name')
                if not call_id or not name:
                    raise SystemFailure('Seed tool call missing name or call_id')
                arguments = item.get('arguments', '{}')
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise SystemFailure('Seed tool arguments must be an object')
                if call_id in self.call_ids:
                    self.event('provider.duplicate_tool_call', call_id=call_id)
                    continue
                self.call_ids.add(call_id)
                new_ids.append(call_id)
                if self.first_call_ms is None:
                    self.first_call_ms = self.now()
                events.append(dict(type='tool.call', call_id=call_id, tool=name, arguments=arguments))
            if new_ids:
                self.tool_batches.append(dict(question_id=self.question_id, call_ids=new_ids, sent=set()))
        elif kind == 'conversation.item.added':
            # Only explicit, correlated provider acknowledgement is acceptance.
            for item in message.get('items', []):
                call_id = item.get('call_id')
                if call_id in self.calls and call_id not in self.accepted:
                    result = self.calls[call_id]
                    self.accepted.add(call_id)
                    events.append(dict(type='tool.result', call_id=call_id,
                        result_id=result.result_id, tool=result.tool, visibility='server_ack',
                        boundary='provider_conversation_item_added', provider_event_id=message.get('event_id')))
            events.append(dict(type='provider.event', native=message))
        elif kind == 'response.created':
            self.response_serial += 1
            self.question_id = message.get('question_id')
            # Response metadata can arrive while the preceding audio stream
            # still emits PCM. Only native audio.started changes that stream.
            self.event('response.started', provider_event_id=message.get('event_id'),
                       question_id=message.get('question_id'))
        elif kind == 'response.output_audio.started':
            self.new_audio(message)
        elif kind == 'response.output_audio.delta':
            uid = self.current_audio
            if uid is None:
                raise SystemFailure('Seed audio delta without audio.started')
            pcm = base64.b64decode(message['delta'], validate=True)
            if not pcm or len(pcm) % 2:
                raise SystemFailure('Invalid Seed PCM16 output')
            self.audio[uid].extend(pcm)
            self.native.append(dict(type='audio.binary', t_ms=self.now(), utterance_id=uid,
                bytes=len(pcm), sample_end=len(self.audio[uid])//2, sha256=hashlib.sha256(pcm).hexdigest()))
            if uid in self.cancelled:
                self.event('provider.audio.after_cancel', utterance_id=uid, dropped_bytes=len(pcm))
            else:
                self.playback_remaining.add(uid)
                events.append(dict(type='audio.pcm', utterance_id=uid, pcm=pcm, sample_rate=24000))
        elif kind == 'response.output_audio.done':
            if self.current_audio:
                self.generation_done.add(self.current_audio)
                if self.played_samples[self.current_audio] >= len(self.audio[self.current_audio])//2:
                    self.playback_remaining.discard(self.current_audio)
                events.append(dict(type='audio.generation.done', utterance_id=self.current_audio))
        elif kind == 'response.canceled':
            qid = message.get('question_id', self.question_id)
            if qid:
                self.cancelled_questions.add(qid)
            # The documented signal clears the playback queue, including audio
            # received before a response.done. No ASR-driven local cancellation.
            for uid in sorted(self.playback_remaining):
                self.cancelled.add(uid)
                events.append(dict(type='assistant.interrupted', utterance_id=uid,
                    source='seed_response_canceled', initiator='provider',
                    provider_event_id=message.get('event_id'), reason='provider_cancelled',
                    evidence='public_provider_event'))
            self.playback_remaining.clear()
            self.event('response.cancelled', provider_event_id=message.get('event_id'))
        elif kind == 'response.output_text.done':
            if self.current_audio:
                events.append(dict(type='assistant.transcript', utterance_id=self.current_audio,
                    text=message.get('text', ''), timing_evidence='provider_text_not_scoring_evidence'))
        elif kind == 'response.done':
            self.event('response.completed', usage=message.get('response', {}).get('usage'),
                       provider_event_id=message.get('event_id'))
        elif kind == 'error':
            self.event('provider.error', native=self.safe(message))
            raise SystemFailure('Seed API returned error; see redacted native event')
        elif kind == 'session.closed':
            self.closed = True
            events.append(dict(type='provider.event', native=message))
        else:
            events.append(dict(type='provider.event', native=message))
        return events

    async def receive(self):
        async for raw in self.ws:
            message = json.loads(raw)
            self.log(message, 'server')
            for event in await self.process(message):
                yield event
            if self.closed:
                return

    async def close(self):
        receipt = dict(requested_utc=utc(), acknowledged=False)
        try:
            await self.send(dict(type='session.close'))
            async with asyncio.timeout(6):
                async for raw in self.ws:
                    message = json.loads(raw)
                    self.log(message, 'server_cleanup')
                    if message.get('type') == 'session.closed':
                        receipt['acknowledged'] = True
                        break
        except Exception as exc:
            receipt['error_type'] = type(exc).__name__
        write_json(self.directory/'SESSION_CLOSED.json', receipt)

    def save(self):
        if hasattr(self,'clock_receipt'):
            write_json(self.directory/'CLOCK.json',self.clock_receipt)
        (self.directory/'native-events.jsonl').write_text(''.join(
            json.dumps(self.safe(e), ensure_ascii=False)+'\n' for e in self.native))
        write_wav(self.directory/'wire-input.wav', bytes(self.wire), 16000)
        write_json(self.directory/'wire-input-frames.json', self.wire_frames)
        clips = []
        for uid, pcm in self.audio.items():
            path = self.directory/f'output-{len(clips):03d}.wav'
            write_wav(path, bytes(pcm), 24000)
            clips.append(dict(utterance_id=uid, path=str(path.resolve()), samples=len(pcm)//2,
                              sample_rate=24000, sha256=sha256(path)))
        write_json(self.directory/'audio.json', clips)


async def record(scenario, root, run_id, auth_file, listener=None, *, prompt=None, run_session_fn=None, input_cls=None):
    from websockets.asyncio.client import connect
    class NoRedirect(connect):
        def process_redirect(self, exc):
            return exc
    directory = Path(root).resolve()/run_id
    directory.mkdir(parents=True, exist_ok=False)
    actual = copy.deepcopy(scenario)
    actual['input_capture']['native_frame_ms'] = actual['user_reaction']['native_frame_ms'] = 20
    write_json(directory/'scenario.json', actual)
    write_json(directory/'logical-scenario.json', scenario)
    write_json(directory/'profile.json', PROFILE)
    write_json(directory/'ADAPTER_SOURCE.json', dict(files={str(Path(__file__).resolve()):sha256(__file__)}, utc=utc()))
    write_json(directory/'COEXISTENCE_START.json', native_snapshot())
    write_json(directory/'capabilities.json', dict(system='Seed Realtime native API',
        native_function_calling=True, external_asr_tool_router=False,
        public_result_acceptance=PROFILE['result_acceptance'],
        explicit_item_ack_observed=False,
        acceptance_clock='Client send to correlated provider continuation or explicit ack; not exact ingestion/comprehension',
        async_tool_result_qualification='Per-call staggered returns observed in separate qualification; raw receipts retained',
        playback='simulated_pcm_fifo', physical_loopback=False, playback_ack='not_available',
        client_priority_cancel=False, native_cancel_signal='response.canceled',
        private_text_used_for_main_scoring=False, input_frame_ms=20))
    key = load_key(auth_file)
    port = inputs = None
    try:
        async with NoRedirect(ENDPOINT, additional_headers={'X-Api-Key': key}, proxy=None,
                              open_timeout=20, close_timeout=5, max_size=16*1024*1024) as ws:
            write_json(directory/'NATIVE_OPEN.json',dict(provider='seed',transport_connected=True))
            port = SeedPort(ws, directory, key)
            config = configuration(scenario['tool_definitions'])
            if prompt is not None:
                config['instructions'] = prompt['frontend_prompt']
            await port.send(dict(type='session.create', session=config))
            async with asyncio.timeout(20):
                while True:
                    ready = json.loads(await ws.recv())
                    port.log(ready, 'server')
                    if ready.get('type') == 'session.created':
                        break
                    if ready.get('type') == 'error':
                        raise SystemFailure('Seed session.create rejected; see native event')
            write_json(directory/'ready.json', dict(request=config, response=ready,
                fields_echoed_by_provider=False, log_id=ws.response.headers.get('X-Tt-Logid')))
            if actual['input_capture']['version'] in {'reactive-user-v2-deepseek-v18-dual-asr', 'measurement-v1-causal-whisper-progress-20261202'}:
                from trackb.v2_gate_inputs import GateAudioInputs
                inputs = (input_cls or GateAudioInputs)(port, actual, listener)
            elif actual['input_capture']['version'] == 'reactive-user-7-sol-dual-asr-yield':
                if listener is None:
                    raise ValueError('USR scenarios require the unchanged independent listener')
                inputs = ReactiveAudioInputsV16(port, actual, listener)
            else:
                inputs = ReactiveAudioInputsV14(port, actual)
            try:
                session_runner = run_session_fn or run_session
                events = await session_runner(port, actual, input_frames=inputs, playback_tick_ms=10)
                events = sorted(events + port.extra_events, key=lambda e: e['t_ms'])
                trace = dict(run_id=run_id, scenario_id=scenario['id'], model='seed-realtime-'+MODEL,
                             provider='seed', events=events)
                write_json(directory/'trace.json', port.safe(trace))
                closed = next(e for e in reversed(events) if e['type'] == 'trace.closed')
                write_json(directory/'TRIAL_COMPLETED.json', dict(duration_ms=closed['t_ms'],
                    reason=closed['reason'], calls=sum(e['type']=='tool.call' for e in events),
                    accepted_results=len(port.accepted), model=MODEL))
                return trace
            finally:
                await inputs.close()
                await port.close()
    except Exception as exc:
        write_json(directory/'EXECUTION_ERROR.json', dict(error_type=type(exc).__name__,
            message=str(exc).replace(key, '[REDACTED]')))
        raise
    finally:
        if port:
            await asyncio.to_thread(port.save)
        write_json(directory/'COEXISTENCE_END.json', native_snapshot())
