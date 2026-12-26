"""Qwen native realtime port; fixed continuation policy without case labels.

The port sees tool definitions, audio, and released call-bound results only.
It never cancels playback based on priority, scenario labels, or scoring gold.
"""
import asyncio
import base64
from collections import defaultdict
import copy
import hashlib
import json
import os
from pathlib import Path

from trackb.artifacts import write_json, sha256
from trackb.failures import SystemFailure
from trackb.audio_io import write_wav

MODEL = 'qwen3.8-omni-flash-realtime'
ENDPOINT = os.environ.get("TRACKB_QWEN_WS_URL", "wss://dashscope.aliyuncs.com/api-ws/v1/realtime")
VERSION = 'trackb-qwen-native-dashscope-v1'
INSTRUCTIONS = 'You are a helpful voice assistant. Use the supplied tools when needed. Follow the user instructions. Do not invent tool results.'
PROFILE = dict(version=VERSION, model=MODEL, endpoint=ENDPOINT, input_frame_ms=100,
               capture_slice_ms=20, playback_tick_ms=10, output_sample_rate=24000,
               continuation='accepted_results_coalesced_500ms_after_response_done; automatic responses cover already accepted results',
               playback='fifo_simulated_pcm; no client priority cancellation',
               turn_detection=dict(type='server_vad', threshold=0.5, silence_duration_ms=800,
                                   create_response=True, interrupt_response=False))


def session_configuration(definitions):
    return dict(modalities=['text', 'audio'], instructions=INSTRUCTIONS,
                audio=dict(input=dict(format=dict(type='pcm', sample_rate=16000, channels=1)),
                           output=dict(voice='Tina', format=dict(type='pcm', sample_rate=24000))),
                turn_detection=copy.deepcopy(PROFILE['turn_detection']),
                tools=[dict(type='function', name=t['name'], description=t['description'],
                            parameters=copy.deepcopy(t['inputSchema'])) for t in definitions])


def validate_session(session, configuration, *, expected_model=None):
    if session.get('model') != (expected_model or MODEL):
        raise ValueError('Provider returned another model')
    for key in ['modalities', 'instructions', 'audio']:
        if session.get(key) != configuration[key]:
            raise ValueError('Unconfirmed session field: ' + key)
    for key, value in PROFILE['turn_detection'].items():
        if session.get('turn_detection', {}).get(key) != value:
            raise ValueError('Unconfirmed VAD setting: ' + key)
    fields = ('name', 'type', 'description', 'parameters')
    echoed = [{k: x.get(k) for k in fields} for x in session.get('tools', [])]
    if sorted(echoed, key=lambda x: x['name']) != sorted(configuration['tools'], key=lambda x: x['name']):
        raise ValueError('Tool configuration not confirmed')


class QwenPort:
    semantic_capture_complete = False

    def __init__(self, ws, directory):
        self.ws, self.directory = ws, Path(directory)
        self.clock = None
        self.lock = asyncio.Lock()
        self.audio = defaultdict(bytearray)
        self.native, self.extra_events = [], []
        self.calls, self.call_names = {}, {}
        self.call_ids, self.accepted, self.pending = set(), set(), set()
        self.active, self.response_audio = set(), defaultdict(set)
        self.requested = None
        self.requested_results = set()
        self.wake = asyncio.Event()
        self.first_call_ms = self.first_playback_ms = None
        self.playback_observations = []
        self.current_playback = None
        self.sequence = 0
        self.continuation_user_epoch = 0
        self.pending_user_epochs = {}
        self.continuation_closed = False
        self.continuation_send_failed = False

    def bind_clock(self, clock):
        self.clock = clock

    def event(self, kind, **fields):
        self.extra_events.append(dict(type=kind, t_ms=self.clock.now_ms(), **fields))

    async def send(self, message):
        async with self.lock:
            self.sequence += 1
            message = dict(event_id='client_' + str(self.sequence), **message)
            if message['type'] == 'response.create':
                if (self.active or self.continuation_closed
                        or self.continuation_send_failed or self.requested != 'sending'):
                    return None
                # Reserve before yielding: response.created may arrive during send.
                self.requested = message['event_id']
                for call_id in self.requested_results:
                    self.pending_user_epochs[call_id] = self.continuation_user_epoch
            await self.ws.send(json.dumps(message, ensure_ascii=False))
            logged = dict(message)
            if message['type'] == 'input_audio_buffer.append':
                raw = base64.b64decode(logged.pop('audio'))
                logged.update(pcm_bytes=len(raw), pcm_sha256=hashlib.sha256(raw).hexdigest())
            self.native.append(dict(logged, t_ms=self.clock.now_ms(), direction='client'))
            return message['event_id']

    async def send_audio(self, pcm, sample_rate):
        if sample_rate != 16000 or len(pcm) != PROFILE['input_frame_ms'] * 32:
            raise ValueError('Qwen profile requires 100ms mono PCM16 at 16kHz')
        await self.send(dict(type='input_audio_buffer.append', audio=base64.b64encode(pcm).decode()))

    async def send_tool_result(self, result):
        self.calls[result.call_id] = result
        await self.send(dict(type='conversation.item.create', item=dict(type='function_call_output',
                        call_id=result.call_id, output=json.dumps(result.result, ensure_ascii=False))))

    def observe_playback_state(self, active):
        self.current_playback = active

    async def playback_event(self, event):
        if event['type'] in {'playback.start', 'playback.active'}:
            self.playback_observations.append(dict(event))
        if event['type'] == 'playback.start' and self.first_playback_ms is None:
            self.first_playback_ms = event['t_ms']
        return []  # Provider has no verified equivalent of native playback.ack.

    async def continue_once(self):
        if (not self.pending or self.active or self.requested
                or self.continuation_closed or self.continuation_send_failed):
            return False
        pending = set(self.pending)
        self.pending.clear()
        self.requested_results = pending
        self.requested = 'sending'
        try:
            event_id = await self.send(dict(type='response.create'))
        except BaseException:
            # A possibly-sent request must not be automatically resent.
            self.pending.update(pending)
            self.requested_results.clear(); self.requested = None
            self.continuation_send_failed = True
            self.event('harness.error', owner='adapter',
                       error='Continuation send interrupted; delivery is unknown')
            raise
        if event_id is None:
            self.pending.update(self.requested_results)
            self.requested_results.clear(); self.requested = None
            return False
        self.event('response.continuation.requested', call_ids=sorted(pending),
                   client_event_id=event_id, initiator='fixed_adapter_policy')
        return True

    async def continuation_loop(self):
        while True:
            await self.wake.wait()
            self.wake.clear()
            # Finite grace for Qwen's automatic continuation after accepted tools.
            # All state is checked again after the wait; errors remain errors.
            await asyncio.sleep(0.50)
            await self.continue_once()

    async def process(self, message):
        kind = message['type']
        events = []
        if (kind == 'input_audio_buffer.speech_started'
                or (kind == 'conversation.item.created'
                    and message.get('item', {}).get('role') == 'user')):
            self.continuation_user_epoch += 1
        if kind == 'response.function_call_arguments.done':
            call_id = message['call_id']
            if call_id in self.call_ids:
                self.event('provider.duplicate_tool_call', call_id=call_id)
                return []
            args = json.loads(message['arguments'])
            if not isinstance(args, dict):
                raise SystemFailure('Qwen tool arguments must be an object')
            self.call_ids.add(call_id)
            self.call_names[call_id] = message['name']
            if self.first_call_ms is None:
                self.first_call_ms = self.clock.now_ms()
            events.append(dict(type='tool.call', call_id=call_id, tool=message['name'], arguments=args))
        elif kind == 'conversation.item.created' and message.get('item', {}).get('type') == 'function_call_output':
            item = message['item']; call_id = item['call_id']
            result = self.calls.get(call_id)
            if result is None:
                raise SystemFailure('Provider acknowledged an unknown tool result')
            if call_id not in self.accepted:
                self.accepted.add(call_id)
                events.append(dict(type='tool.result', call_id=call_id, result_id=result.result_id,
                                   tool=result.tool, visibility='server_ack',
                                   boundary='provider_conversation_item_created', provider_item_id=item['id']))
                self.pending.add(call_id)
                self.pending_user_epochs[call_id] = self.continuation_user_epoch
                self.event('response.continuation.queued', call_id=call_id, active_responses=sorted(self.active))
                self.wake.set()
        elif kind == 'response.created':
            rid = message['response']['id']; self.active.add(rid)
            if self.requested not in (None, 'sending'):
                covered = {c for c in self.requested_results
                           if self.pending_user_epochs.get(c) == self.continuation_user_epoch}
            else:
                # A new user turn is not evidence that earlier tool results were
                # continued. Keep those call IDs pending until an explicit send.
                unsent = self.pending | self.requested_results
                covered = {c for c in unsent
                           if self.pending_user_epochs.get(c) == self.continuation_user_epoch}
            self.pending.update(self.requested_results - covered)
            self.pending.difference_update(covered)
            self.requested_results.clear(); self.requested = None
            self.event('response.continuation.started', response_id=rid, covered_call_ids=sorted(covered))
        elif kind == 'response.done':
            response = message['response']; rid = response['id']; self.active.discard(rid)
            if response.get('status') in {'cancelled', 'canceled'}:
                for uid in self.response_audio[rid]:
                    events.append(dict(type='assistant.interrupted', utterance_id=uid,
                                       source='qwen_response_done', initiator='provider',
                                       provider_event_id=message.get('event_id'),
                                       reason='provider_cancelled', evidence='public_provider_event'))
            self.event('response.completed', response_id=rid, status=response.get('status'),
                       status_details=response.get('status_details'), usage=response.get('usage'))
            self.wake.set()
        elif kind == 'response.audio.delta':
            uid = message['item_id'] + ':' + str(message.get('content_index', 0))
            pcm = base64.b64decode(message['delta'], validate=True)
            if not pcm or len(pcm) % 2:
                raise ValueError('Invalid output PCM')
            self.audio[uid].extend(pcm); self.response_audio[message['response_id']].add(uid)
            self.native.append(dict(type='audio.binary', t_ms=self.clock.now_ms(), utterance_id=uid,
                                    bytes=len(pcm), sample_end=len(self.audio[uid])//2,
                                    sha256=hashlib.sha256(pcm).hexdigest()))
            events.append(dict(type='audio.pcm', utterance_id=uid, pcm=pcm, sample_rate=24000))
        elif kind in {'response.audio.done', 'response.audio_transcript.done'}:
            uid = message['item_id'] + ':' + str(message.get('content_index', 0))
            if kind == 'response.audio.done':events.append(dict(type='audio.generation.done', utterance_id=uid))
            else:events.append(dict(type='assistant.transcript', utterance_id=uid, text=message['transcript'], timing_evidence='provider_text_not_scoring_evidence'))
        elif kind == 'error':
            error = message.get('error', {})
            if error.get('event_id') == self.requested:
                self.event('response.continuation.rejected', error=error)
                self.pending.update(self.requested_results); self.requested_results.clear(); self.requested = None
                # Only an active-response conflict may retry, on the next response.done.
                if not self.active or not any(x in error.get('message', '').lower() for x in ['active', 'in progress']):
                    self.pending.clear()
            self.event('provider.error', provider='qwen', error=error)
        else:
            events.append(dict(type='provider.event', native=message))
        return events

    async def receive(self):
        scheduler = asyncio.create_task(self.continuation_loop())
        try:
            async for raw in self.ws:
                message = json.loads(raw); logged = dict(message)
                if message['type'] == 'response.audio.delta':
                    pcm = base64.b64decode(logged.pop('delta'))
                    logged.update(pcm_bytes=len(pcm), pcm_sha256=hashlib.sha256(pcm).hexdigest())
                self.native.append(dict(logged, t_ms=self.clock.now_ms(), direction='server'))
                for event in await self.process(message):yield event
        finally:
            self.continuation_closed = True
            scheduler.cancel()
            await asyncio.gather(scheduler, return_exceptions=True)

    def save(self):
        (self.directory/'native-events.jsonl').write_text(''.join(json.dumps(e, ensure_ascii=False)+'\n' for e in self.native))
        clips = []
        for uid, pcm in self.audio.items():
            path = self.directory/f'output-{len(clips):03d}.wav';write_wav(path, bytes(pcm), 24000)
            clips.append(dict(utterance_id=uid, path=str(path.resolve()), samples=len(pcm)//2,
                              sample_rate=24000, sha256=sha256(path)))
        write_json(self.directory/'audio.json', clips)
