"""External observation gates only. Never instruct or cancel native speech."""


class RuntimeState:
    def __init__(self, gap_ms=250, silent_pcm_is_idle=False, cumulative_voice=False):
        self.users = set()
        self.gap_ms = gap_ms
        self.last_t = None
        self.last_active = None
        self.uid = None
        self.voiced_ms = 0.0
        self.last_voiced = None
        self.idle_since = None
        self.current = None
        self.silent_pcm_is_idle = silent_pcm_is_idle
        self.cumulative_voice = cumulative_voice

    def audible_active(self, active):
        return bool(active) and (not self.silent_pcm_is_idle or bool(active.get('non_silent')))

    def observe(self, event):
        if event['type'] == 'user.speech.start':
            self.users.add(event['utterance_id'])
            self.idle_since = None
        elif event['type'] == 'user.speech.end':
            self.users.discard(event['utterance_id'])
            # A post-input playback prerequisite cannot reuse sound heard
            # while that input was still being supplied. Start a fresh voiced
            # candidate, including when the same audio stream spans the boundary.
            self.voiced_ms = 0.0
            self.last_t = None
            self.last_active = None
            self.last_voiced = None
            if self.current is not None:
                self.current = dict(self.current, voiced_played_ms=0.0)

    def tick(self, now, active):
        # This is an energy-based scheduling candidate, not a speech judgement.
        uid = active.get('utterance_id') if active else None
        # A short PCM delivery gap is not a new utterance. Exclude its time
        # from voiced duration, but retain the preceding speech candidate.
        if active and uid != self.uid:
            self.uid, self.voiced_ms, self.last_voiced = uid, self.voiced_ms if self.cumulative_voice else 0.0, None
        if self.last_t is not None and active and self.last_active:
            delta = now - self.last_t
            if (0 <= delta <= 50 and self.last_active['utterance_id'] == uid
                    and self.last_active.get('non_silent')):
                self.voiced_ms += delta
        if active and active.get('non_silent'):
            if not self.cumulative_voice and self.last_voiced is not None and now-self.last_voiced > self.gap_ms:
                self.voiced_ms = 0.0
            self.last_voiced = now
        elif not self.cumulative_voice and self.last_voiced is not None and now-self.last_voiced > self.gap_ms:
            self.voiced_ms = 0.0
        self.current = dict(active, voiced_played_ms=self.voiced_ms,
                            max_energy_gap_ms=self.gap_ms,
                            voice_accumulation='post_user_cumulative' if self.cumulative_voice else 'gap_bounded') if active else None
        self.last_t, self.last_active = now, active
        if not self.users and not self.audible_active(active):
            self.idle_since = now if self.idle_since is None else self.idle_since
            return dict(type='interaction.idle', t_ms=now, idle_since_ms=self.idle_since,
                        idle_duration_ms=now-self.idle_since, evidence='client_input_and_pcm_playback')
        self.idle_since = None
        return None

    def playback(self, now, sink):
        active = sink.active_window(now)
        if active:
            active['voiced_played_ms'] = (self.voiced_ms if self.current and
                active['utterance_id'] == self.current['utterance_id'] else 0.0)
        return active

    def state(self, now, sink):
        active = sink.active_window(now)
        return dict(idle=not self.users and not self.audible_active(active),
                    idle_duration_ms=now-self.idle_since if self.idle_since is not None else 0)
