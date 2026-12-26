"""DashScope entry for the fixed FA/CAA native Qwen campaign."""
import asyncio
import json
import os
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode

from websockets.asyncio.client import connect
from trackb.artifacts import assert_writable, write_json
from trackb.harness import run_session
from trackb.v2_gate_inputs import GateAudioInputs
from qwen_live_v09 import ENDPOINT, MODEL, PROFILE as NATIVE_PROFILE, QwenPort, session_configuration, validate_session

VERSION = 'trackb-qwen-native-causal-user-dashscope-v1'
AUTH = Path(os.environ.get("TRACKB_QWEN_AUTH_FILE", Path(__file__).resolve().parents[2] / "config/qwen.private.json"))
FRAME_MS = NATIVE_PROFILE['input_frame_ms']
CAPTURE_VERSION = 'measurement-v1-causal-whisper-progress-20261202'
PROFILE = dict(NATIVE_PROFILE, version=VERSION, user_policy='shared R6 causal input and playback gates',
               queue_observation='received PCM minus consumed PCM',
               qualification_scope='see frozen L2/L3 provider matrix')


class NoRedirect(connect):
    def process_redirect(self, exc):
        return exc


class QwenV13Port(QwenPort):
    """Add auditable queue measurements without changing model scheduling."""
    def __init__(self, ws, directory):
        super().__init__(ws, directory)
        self.played_samples = defaultdict(int)
        self.discarded = set()

    def queue_snapshot(self):
        return [dict(utterance_id=uid, received_samples=len(pcm)//2,
                     played_samples=self.played_samples[uid],
                     queued_samples=max(0, len(pcm)//2-self.played_samples[uid]))
                for uid, pcm in self.audio.items() if uid not in self.discarded]

    async def playback_event(self, event):
        if event['type'] == 'playback.segment':
            self.played_samples[event['utterance_id']] = max(
                self.played_samples[event['utterance_id']], event['sample_end'])
        return await super().playback_event(event)

    async def playback_cancelled(self, receipt):
        self.played_samples[receipt['utterance_id']] = receipt['played_samples']
        self.discarded.add(receipt['utterance_id'])

    async def process(self, message):
        events = await super().process(message)
        kind = message['type']
        boundary = None
        if kind == 'response.done':boundary = 'generation_done'
        elif kind == 'response.created':boundary = 'generation_started'
        elif kind == 'conversation.item.created' and message.get('item', {}).get('type') == 'function_call_output':
            boundary = 'tool_result_accepted'
        if boundary:
            snapshot = self.queue_snapshot()
            self.event('audio.queue.observation', boundary=boundary,
                       response_id=message.get('response', {}).get('id'),
                       call_id=message.get('item', {}).get('call_id'),
                       queued_audio_ms=sum(x['queued_samples'] for x in snapshot)/24,
                       items=snapshot, evidence='received PCM minus actual simulated playback samples',
                       scheduling_effect='none')
        return events


def read_key():
    if AUTH.stat().st_mode & 0o777 != 0o600:
        raise ValueError('Qwen credentials must be private (600)')
    auth = json.loads(AUTH.read_text())
    if (auth.get('provider'), auth.get('model'), auth.get('websocket_url')) != ('dashscope', MODEL, ENDPOINT):
        raise ValueError('Unexpected Qwen endpoint/model')
    if not isinstance(auth.get('api_key'), str) or not auth['api_key'].strip():
        raise ValueError('Missing DashScope API key')
    return auth['api_key']


async def record(scenario, root, *, run_id, prompt, listener=None, run_session_fn=None, model=None, api_key=None, input_cls=None):
    active_model = model or MODEL
    active_profile = dict(PROFILE, model=active_model)
    capture = scenario['input_capture']
    if capture['version'] != CAPTURE_VERSION or (capture['reactive_utterance_ids'] and listener is None):
        raise ValueError('Unsupported Qwen input capture')
    configuration = session_configuration(scenario['tool_definitions'])
    configuration['instructions'] = prompt['frontend_prompt']
    directory = assert_writable(Path(root) / run_id)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'scenario.json', scenario)
    write_json(directory / 'profile.json', active_profile)
    key_val = api_key if api_key is not None else read_key()
    async with NoRedirect(ENDPOINT + '?' + urlencode({'model': active_model}),
                          additional_headers={'Authorization': 'Bearer ' + key_val},
                          proxy=None, open_timeout=25, close_timeout=5, max_size=16*1024*1024) as ws:
        write_json(directory / 'NATIVE_OPEN.json', dict(endpoint=ENDPOINT, model=active_model))
        created = json.loads(await asyncio.wait_for(ws.recv(), 25))
        if created.get('type') != 'session.created' or created.get('session', {}).get('model') != active_model:
            raise ValueError('Requested Qwen model session was not created')
        request = dict(event_id='client_session_update', type='session.update', session=configuration)
        await ws.send(json.dumps(request, ensure_ascii=False))
        ready = json.loads(await asyncio.wait_for(ws.recv(), 25))
        write_json(directory / 'ready.json', dict(created=created, update_request=configuration, response=ready))
        if ready.get('type') != 'session.updated':
            raise ValueError('Qwen configuration rejected')
        validate_session(ready['session'], configuration, expected_model=active_model)
        if ready['session']['id'] != created['session']['id']:
            raise ValueError('Qwen session identity changed')
        port = QwenV13Port(ws, directory)
        inputs = (input_cls or GateAudioInputs)(port, scenario, listener)
        try:
            session_runner = run_session_fn or run_session
            events = await session_runner(port, scenario, input_frames=inputs, playback_tick_ms=10)
            trace = dict(run_id=directory.name, scenario_id=scenario['id'], model=active_model, provider='qwen',
                         backend=dict(provider='qwen_native', model=active_model, adapter=VERSION),
                         session_id=ready['session']['id'],
                         events=sorted(events + port.extra_events, key=lambda e: e['t_ms']))
            write_json(directory / 'trace.json', trace)
            write_json(directory / 'capabilities.json', dict(
                public_result_acceptance='provider_conversation_item_created_when_observed',
                acceptance_clock='client_send_to_call_id_correlated_ack_interval',
                input_frame_ms=FRAME_MS, wire_input_sample_rate=16000, playback='simulated_pcm_fifo',
                playback_ack='not_verified', client_priority_cancel=False,
                private_text_used_for_main_scoring=False, user_policy_version=CAPTURE_VERSION))
            return trace
        finally:
            try:
                await inputs.close()
            finally:
                await asyncio.to_thread(port.save)
