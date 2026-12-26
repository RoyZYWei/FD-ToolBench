"""Prompt, content-blind yielding to already played assistant audio."""
from .reactive_inputs_v13 import ReactiveAudioInputsV13
from .reactive_inputs_v12 import ReactiveAudioInputsV12

VERSION='reactive-user-4-audible-yield'

class ReactiveAudioInputsV14(ReactiveAudioInputsV13):
    def __init__(self,port,scenario,listener=None):
        if listener is not None:raise ValueError('v14 yielding must not wait for an ASR/semantic listener')
        super().__init__(port,scenario,None)
        self.pending_audible=None
        self.policy.update(version=VERSION,listener_backend='none',listener_role_model=None,
            listener_role_policy='audible-only; no semantic classification',listener_min_voiced_ms=160,
            listener_reaction_ms=80,listener_episode_gap_ms=160,
            listener_input='already consumed assistant PCM only',resume=False)

    def sync_floor_context(self):
        if self.floor_context!=self.active_user_start:self.pending_audible=None
        return super().sync_floor_context()

    async def emit(self,event):
        if event['type']=='user.paused':
            event=dict(event,detector='played_PCM_voiced_160ms_then_reaction_80ms',
                assistant_utterance_evidence='actual already-played voiced samples; no transcript or urgency used')
        return await ReactiveAudioInputsV12.emit(self,event)

    async def inspect_floor(self,now,user_uid):
        previous=self.floor_context
        self.sync_floor_context()
        if previous!=self.floor_context:self.pending_audible=None
        if self.pending_audible is None:
            for episode in self.floor_episodes:
                spans=[dict(utterance_id=s['utterance_id'],start_ms=max(s['start_ms'],self.active_user_start),end_ms=min(s['end_ms'],now))
                       for s in episode['source_spans'] if s['start_ms']<now and s['end_ms']>self.active_user_start]
                voiced=sum(max(0,s['end_ms']-s['start_ms']) for s in spans)
                if voiced<self.policy['listener_min_voiced_ms']:continue
                accumulated=0;confirmation=None
                for span in spans:
                    duration=max(0,span['end_ms']-span['start_ms'])
                    if accumulated+duration>=self.policy['listener_min_voiced_ms']:
                        confirmation=span['start_ms']+self.policy['listener_min_voiced_ms']-accumulated;break
                    accumulated+=duration
                self.pending_audible=dict(episode_id=episode['id'],user_utterance_id=user_uid,
                    claim_start_ms=spans[0]['start_ms'],confirmed_at_ms=confirmation,
                    reaction_due_ms=confirmation+self.policy['listener_reaction_ms'],
                    heard_until_ms=min(now,episode['voice_end_ms']),voiced_ms=voiced,
                    assistant_utterance_ids=list(dict.fromkeys(s['utterance_id'] for s in spans)),
                    assistant_voiced_source_spans=spans)
                break
        pending=self.pending_audible
        if pending is None or now<pending['reaction_due_ms']:return None
        if pending['user_utterance_id']!=user_uid:raise ValueError('Cross-turn yielding evidence')
        record_id='listener.'+str(len(self.listener_records))
        record=dict(pending,record_id=record_id,decision_ms=now,decision_latency_ms=now-pending['confirmed_at_ms'],
                    role='AUDIBLE_SPEECH',role_error=None,text=None,causal=True,model=None,
                    native_text_used=False,future_audio_used=False,semantic_classification=False)
        self.listener_records.append(record)
        await self.emit(dict(type='listener.decision',t_ms=now,**record))
        return dict(listener_record_id=record_id,claim_start_ms=pending['claim_start_ms'],
                    heard_until_ms=pending['heard_until_ms'],claim_assistant_utterance_ids=pending['assistant_utterance_ids'],
                    decision_source='already_played_PCM_audible_yield',text=None)
