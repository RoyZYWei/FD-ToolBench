"""Provider-agnostic audio I/O and paced input stream helpers for Track B."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import wave


def save_json(path, value):
    from .artifacts import write_json
    write_json(path, value)


def read_pcm(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, 16000):
            raise ValueError("input must be mono PCM16 at 16 kHz")
        return f.readframes(f.getnframes())


def write_wav(path, pcm, rate):
    from .artifacts import assert_writable
    assert_writable(path)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm)


class AudioInputs:
    """Paced 1 s input frames, including silence needed by full-duplex models.

    Follow-up onset depends on real call/playback observations, never gold output.
    The agent decides whether input speech interrupts its current generation.
    """

    def __init__(self, port, scenario):
        self.port, self.scenario = port, scenario
        for turn in [scenario["initial_user"], *scenario.get("followups", [])]:
            audio = turn["audio"]
            if hashlib.sha256(Path(audio["path"]).read_bytes()).hexdigest() != audio["sha256"]:
                raise ValueError("input audio changed after scenario preparation")
        self.turns = [
            dict(turn, pcm=read_pcm(turn["audio"]["path"]))
            for turn in [scenario["initial_user"], *scenario.get("followups", [])]
        ]
        self.completed = set()

    def followup_start(self, turn, target):
        after = turn.get("after")
        if not after:
            return turn.get("start_ms", 1000)
        if after == "tool.call":
            anchor = self.port.first_call_ms
        else:
            trigger = {"type": "playback.start", "not_before_call": True} if after == "playback" else after
            if not isinstance(trigger, dict) or trigger.get("type") not in {"playback.start", "playback.active"}:
                raise ValueError("unknown followup trigger")
            anchor = None
            for event in reversed(self.port.playback_observations):
                if event["type"] != trigger["type"] or not all(
                    event.get(k) == v for k, v in trigger.get("match", {}).items()
                ):
                    continue
                if trigger.get("not_before_call") and (
                    self.port.first_call_ms is None or event["t_ms"] < self.port.first_call_ms
                ):
                    continue
                candidate = event["t_ms"] + turn.get("delay_ms", 0)
                if event["type"] == "playback.active" and event["buffered_until_ms"] <= max(target, candidate):
                    continue
                if event["type"] == "playback.active":
                    current = self.port.current_playback
                    if not current or current["utterance_id"] != event["utterance_id"] or current["buffered_until_ms"] <= target:
                        continue
                if candidate <= target:
                    anchor = event["t_ms"]
                    break
        return None if anchor is None else anchor + turn.get("delay_ms", 0)

    async def __aiter__(self):
        pending = list(self.turns)
        active = None
        for second in range(math.ceil(self.scenario["delivery_deadline_ms"] / 1000)):
            target = second * 1000
            await self.port.clock.sleep_until(target)
            if active is None and pending:
                turn = pending[0]
                start = self.followup_start(turn, target)
                if start is not None and target >= start:
                    active = pending.pop(0)
                    active["offset"] = 0
            frame = {"t_ms": target, "sample_rate": 16000, "pcm": bytes(32000)}
            if active:
                part = active["pcm"][active["offset"]:active["offset"] + 32000]
                active["offset"] += len(part)
                last = active["offset"] == len(active["pcm"])
                frame.update(
                    pcm=part.ljust(32000, b"\0"),
                    utterance_id=active["utterance_id"],
                    intent_version=active.get("intent_version", 1),
                    last=last,
                    speech_end_offset_ms=len(part) / 32,
                )
                if last:
                    self.completed.add(active["utterance_id"])
                    active = None
            yield frame
