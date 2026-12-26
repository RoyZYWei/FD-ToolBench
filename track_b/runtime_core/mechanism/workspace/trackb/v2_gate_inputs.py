"""Execution-only adapter for the frozen v2 catalogue."""
from copy import deepcopy

from .reactive_inputs_v18 import ListenerV18, ReactiveAudioInputsV18

VERSION = 'measurement-v1-causal-whisper-progress-20261202'


def runtime_scenario(frozen, native_frame_ms):
    """Keep the frozen catalogue intact and derive the runtime capture settings."""
    duration_ms = frozen['session_cap_s'] * 1000
    if native_frame_ms < 20 or native_frame_ms % 20 or duration_ms % native_frame_ms:
        raise ValueError('Native capture frame must tile the observation window')
    scenario = deepcopy(frozen)
    scenario['delivery_deadline_ms'] = duration_ms
    for key in ('input_capture', 'user_reaction'):
        scenario[key].update(
            version=VERSION,
            native_frame_ms=native_frame_ms,
            listener_backend='deepseek',
            resume=False,
        )
    for tool in scenario['tools']:
        gate=tool.get('release',{}).get('not_before_user_audio')
        if gate:
            tool['release']['after']={'type':'user.audio.prefix.sent','match':{'utterance_id':gate['utterance_id'],'source_sample_end':gate['source_sample_end']}}
    return scenario


async def start_listener(scenario):
    if scenario['input_capture']['version'] != VERSION:
        raise ValueError('Unknown v2 capture policy')
    if scenario['input_capture']['reactive_utterance_ids']:
        lang = 'en' if scenario.get('language') == 'en' else 'zh'
        return await ListenerV18.start(backend='deepseek', language=lang)
    return None


class GateAudioInputs(ReactiveAudioInputsV18):
    """Bind scheduled followups to their declared events on the capture clock."""

    def __init__(self, port, scenario, listener=None):
        super().__init__(port, scenario, listener)
        self.followup_events = []
        self.prefix_gates=[t['release']['not_before_user_audio'] for t in scenario['tools'] if t.get('release',{}).get('not_before_user_audio')]
        self.prefix_sent=set()
        self.prefix_events=[]
        self.declared_calls = [(tool['name'], tool['arguments']) for tool in scenario['tools']]
        self.policy['followup_trigger_scope'] = 'First matching tool call or completed speech; wait for audible assistant quiet'
        self.policy['followup_triggers'] = [
            {key: turn[key] for key in ('utterance_id', 'after', 'after_utterance_id', 'match', 'delay_ms') if key in turn}
            for turn in self.turns[1:]
        ]

    def observe(self, event):
        kind = event['type']
        if kind == 'tool.call' and (event['tool'], event['arguments']) in self.declared_calls:
            self.followup_events.append(dict(event, tool_name=event['tool']))
        if kind == 'user.speech.end' and event.get('reason') == 'natural_completion':
            self.followup_events.append(event)
        super().observe(event)

    def followup_start(self, turn, target):
        trigger = turn.get('after')
        if trigger not in ('tool.call', 'user.speech.end'):
            return super().followup_start(turn, target)
        match = turn.get('match', {})
        for event in self.followup_events:
            if event['type'] == trigger and all(event.get(key) == value for key, value in match.items()):
                return event['t_ms'] + turn.get('delay_ms', 0)
        return None

    def record_sent(self,frame,sent_ms):
        super().record_sent(frame,sent_ms)
        for gate in self.prefix_gates:
            key=(gate['utterance_id'],gate['source_sample_end'])
            if key in self.prefix_sent:continue
            if any(s['utterance_id']==key[0] and s['source_sample_end']>=key[1] for s in frame['source_spans']):
                self.prefix_sent.add(key)
                self.prefix_events.append(dict(type='user.audio.prefix.sent',t_ms=frame.get('send_completed_ms',sent_ms),utterance_id=key[0],source_sample_end=key[1],sample_rate=gate['sample_rate'],provider_ingestion_confirmed=False,basis='Actual source PCM prefix transport completion; not frontend receipt'))
