"""PCM sink simulator: sample-count playback, explicitly NOT a hardware receipt."""
from collections import defaultdict
from array import array
import math
from .schema import milliseconds


class PCMPlayback:
    def __init__(self):
        self.queue = []
        self.events = []
        self.offsets = defaultdict(int)
        self.rates = {}
        self.cancelled = set()
        self.now = 0.0
        self.tail = 0.0
        self.started = set()

    def enqueue(self, utterance_id, pcm: bytes, sample_rate: int, t_ms: float):
        self.advance(t_ms)
        if not utterance_id or type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("utterance ID and positive integer sample rate required")
        if len(pcm) % 2:
            raise ValueError("expected mono PCM16, whole samples")
        if utterance_id in self.cancelled:
            self.events.append(dict(type="audio.dropped", t_ms=t_ms, utterance_id=utterance_id, reason="cancelled"))
            return
        if self.rates.get(utterance_id, sample_rate) != sample_rate:
            raise ValueError("sample rate changed within utterance")
        self.rates[utterance_id] = sample_rate
        frames = len(pcm) // 2
        if not frames:
            return
        start = max(t_ms, self.tail)
        samples = array('h', pcm)
        energy_step = max(1, sample_rate//50)  # 20 ms local windows, no ASR/gold input.
        active_energy = []
        for offset in range(0, frames, energy_step):
            window = samples[offset:offset+energy_step]
            active_energy.append(math.sqrt(sum(x*x for x in window)/len(window)) >= 200)
        self.queue.append(dict(uid=utterance_id, start=start, frames=frames, played=0,
                               offset=self.offsets[utterance_id], rate=sample_rate,
                               energy_step=energy_step, active_energy=active_energy))
        self.offsets[utterance_id] += frames
        self.tail = start + frames * 1000 / sample_rate
        self.events.append(dict(type="audio.received", t_ms=t_ms, utterance_id=utterance_id,
                                samples=frames, sample_rate=sample_rate, scheduled_start_ms=start))

    def active_window(self, t_ms):
        """Buffered playback available now; a forecast, NOT a played receipt.

        Non-silence is a LOCAL 20 ms PCM energy gate (RMS >= 200/32768), not VAD.
        A speech-bearing chunk's initial silence cannot satisfy this gate.
        Cancellation/underruns are rechecked at the actual release time.
        """
        for index, chunk in enumerate(self.queue):
            end = chunk['start'] + chunk['frames']*1000/chunk['rate']
            if not chunk['start'] <= t_ms < end:
                continue
            cursor = min(chunk['frames']-1, int((t_ms-chunk['start'])*chunk['rate']/1000))
            non_silent = chunk['active_energy'][cursor//chunk['energy_step']]
            for following in self.queue[index+1:]:
                if (following['uid'] != chunk['uid'] or
                    abs(following['start']-end) > 0.01):
                    break
                end += following['frames']*1000/following['rate']
            return dict(type='playback.active', t_ms=t_ms, utterance_id=chunk['uid'],
                        buffered_until_ms=end, non_silent=non_silent,
                        energy_window_ms=20, energy_threshold_pcm16=200,
                        evidence='simulated_buffer_forecast')
        return None

    def advance(self, t_ms):
        t_ms = milliseconds(t_ms)
        if t_ms < self.now:
            raise ValueError("playback clock moved backwards")
        self.now = t_ms
        for chunk in self.queue:
            rate, start = chunk["rate"], chunk["start"]
            played = min(chunk["frames"], max(0, int((t_ms - start) * rate / 1000 + 1e-7)))
            old = chunk["played"]
            if played <= old:
                continue
            uid = chunk["uid"]
            if uid not in self.started:
                self.started.add(uid)
                self.events.append(dict(type="playback.start", t_ms=start, utterance_id=uid, evidence="simulated"))
            self.events.append(dict(type="playback.segment", t_ms=start + old * 1000 / rate,
                                    end_ms=start + played * 1000 / rate, utterance_id=uid,
                                    sample_start=chunk["offset"] + old, sample_end=chunk["offset"] + played,
                                    sample_rate=rate, evidence="simulated"))
            chunk["played"] = played
        self.queue = [c for c in self.queue if c["played"] < c["frames"]]

    def cancel(self, utterance_id, t_ms):
        self.advance(t_ms)
        self.cancelled.add(utterance_id)
        self.queue = [c for c in self.queue if c["uid"] != utterance_id]
        # Close the removed gap; preserve all other queued utterances.
        tail = t_ms
        for c in self.queue:
            if c["start"] >= t_ms:
                c["start"] = tail
            tail = c["start"] + c["frames"] * 1000 / c["rate"]
        self.tail = tail
        played = max((e["sample_end"] for e in self.events if e["type"] == "playback.segment" and e["utterance_id"] == utterance_id), default=0)
        event = dict(type="assistant.interrupted", t_ms=t_ms, utterance_id=utterance_id,
                     played_samples=played, audio_end_ms=played * 1000 / self.rates.get(utterance_id, 1), evidence="simulated")
        self.events.append(event)
        return event
