"""Call-bound external result broker. No model decisions or speech policy here."""
from __future__ import annotations

import asyncio
import copy
import time
from dataclasses import dataclass
from typing import Callable
from .schema import milliseconds
from .failures import SystemToolError


EMPTY_TOOL_SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}


def argumentless_tools(scenario):
    fixtures = {}
    for tool in scenario.get("tools", ()):
        fixtures.setdefault(tool["name"], []).append(tool.get("arguments", {}))
    return frozenset(
        tool["name"] for tool in scenario.get("tool_definitions", ())
        if tool.get("inputSchema") == EMPTY_TOOL_SCHEMA and fixtures.get(tool["name"]) == [{}]
    )


class MonotonicClock:
    def __init__(self):
        self.origin = time.monotonic()

    def now_ms(self):
        return (time.monotonic() - self.origin) * 1000

    async def sleep_until(self, target_ms):
        await asyncio.sleep(max(0, target_ms - self.now_ms()) / 1000)


class ManualClock:
    """Explicitly advanced test clock; never reports wall-clock measurements."""
    def __init__(self):
        self.now = 0.0
        self.waiters = []

    def now_ms(self):
        return self.now

    async def sleep_until(self, target_ms):
        if target_ms <= self.now:
            return
        future = asyncio.get_running_loop().create_future()
        self.waiters.append((target_ms, future))
        await future

    def advance(self, now_ms):
        now_ms = milliseconds(now_ms)
        if now_ms < self.now:
            raise ValueError("clock cannot go backwards")
        self.now = now_ms
        for target, future in self.waiters:
            if target <= now_ms and not future.done():
                future.set_result(None)
        self.waiters = [(t, f) for t, f in self.waiters if not f.done()]


@dataclass(frozen=True)
class MockResult:
    result_id: str
    call_id: str
    tool: str
    result: dict
    target_ms: float
    released_ms: float


class MockToolController:
    """Deterministic result specs, matched by name AND exact arguments.

    Each execute coroutine waits independently. The receive loop must spawn
    execute tasks, not await them inline. Timeout is a test-invalid condition.
    Dependencies constrain result release only, never tool invocation order.
    Distinct call IDs may query the same fact repeatedly. This is different
    from retransmitting a result on an already completed call ID.
    """
    def __init__(self, scenario: dict, *, clock=None, timeout_s=10.0, playback_status=None, state_status=None):
        self.clock = clock or MonotonicClock()
        self.timeout_s = timeout_s
        self.playback_status = playback_status
        self.state_status = state_status
        self.argumentless_tools = argumentless_tools(scenario)
        self.retain_native_argument_rejection = scenario.get('measurement', {}).get('retain_native_argument_rejection', False)
        self.specs = {}
        for raw in scenario.get("tools", []):
            s = copy.deepcopy(raw)
            rid = s.get("id", s["name"])
            if rid in self.specs:
                raise ValueError("duplicate result ID")
            s["id"] = rid
            s.setdefault("arguments", {})
            if not isinstance(s["arguments"], dict):
                raise ValueError("tool arguments must be an object")
            milliseconds(s.get("available_ms", 0))
            for key in ("delay_ms", "at_ms"):
                milliseconds(s.get("release", {}).get(key, 0))
            rule = s.get("release", {})
            milliseconds(rule.get("playback_margin_ms", 20))
            milliseconds(rule.get('min_voiced_played_ms', 0))
            milliseconds(rule.get('min_idle_ms', 0))
            if rule.get('require_idle') and state_status is None:
                raise ValueError('idle release requires a live interaction observer')
            if rule.get("require_active_playback") and (playback_status is None or rule.get("after", {}).get("type") != "playback.active"):
                raise ValueError("active playback release requires playback.active and a live sink observer")
            for delay in s.get("retransmit_after_ms", []):
                milliseconds(delay)
            self.specs[rid] = s
        seen = set()
        def visit(rid, visiting):
            if rid in visiting:
                raise ValueError("cyclic result dependency")
            if rid not in self.specs:
                raise ValueError("unknown result dependency")
            if rid in seen:
                return
            for dep in self.specs[rid].get("depends_on", []):
                visit(dep, visiting | {rid})
            seen.add(rid)
        for rid in self.specs:
            visit(rid, set())
        self.done = {rid: asyncio.Event() for rid in self.specs}
        self.signal = asyncio.Condition()
        self.observations = []
        self.calls = set()
        self.results = {}
        self.events = []

    async def observe(self, event: dict):
        # Observation timestamps belong to the shared client clock.
        if milliseconds(event["t_ms"]) > self.clock.now_ms():
            raise ValueError("future observation")
        async with self.signal:
            self.observations.append(copy.deepcopy(event))
            self.signal.notify_all()

    def _trigger(self, spec, called=0, after_ms=-1):
        trigger = spec.get("release", {}).get("after")
        if not trigger:
            return None
        prerequisite = spec.get("release", {}).get("not_before_event")
        if prerequisite:
            anchors = [e['t_ms'] for e in self.observations
                       if e['type'] == prerequisite['type'] and
                       all(e.get(k) == v for k, v in prerequisite.get('match', {}).items())]
            if not anchors:
                return None
            after_ms = max(after_ms, min(anchors))
        for event in reversed(self.observations):
            if event["t_ms"] <= after_ms:
                continue
            if trigger.get("not_before_call") and event["t_ms"] < called:
                continue
            if event["type"] == trigger["type"] and all(event.get(k) == v for k, v in trigger.get("match", {}).items()):
                rule = spec.get("release", {})
                if rule.get('require_idle') and event.get('idle_duration_ms', 0) < rule.get('min_idle_ms', 0):
                    continue
                if rule.get("require_active_playback"):
                    target = max(called, self.clock.now_ms(), rule.get("at_ms", 0), event["t_ms"]+rule.get("delay_ms", 0))
                    # Legacy profiles required future audio to be buffered already.
                    # Streaming v0.6 schedules against current playback and rechecks
                    # the actual sink at release; small chunks need no future oracle.
                    horizon = target if rule.get('require_buffered_until_release', True) else self.clock.now_ms()
                    if event.get("buffered_until_ms", 0) <= horizon+rule.get("playback_margin_ms", 20):
                        continue
                    if rule.get("require_non_silent") and not event.get("non_silent"):
                        continue
                    if event.get('voiced_played_ms', 0) < rule.get('min_voiced_played_ms', 0):
                        continue
                return event
        return None

    def effective_arguments(self, name, arguments):
        return {} if name in self.argumentless_tools else arguments

    async def execute(self, call_id: str, name: str, arguments, send_result: Callable):
        if not call_id or call_id in self.calls:
            raise ValueError("missing/duplicate call_id")
        raw_arguments = arguments
        arguments = self.effective_arguments(name, arguments)
        matches = [s for s in self.specs.values() if s["name"] == name and s["arguments"] == arguments]
        if len(matches) != 1:
            specs = [s for s in self.specs.values() if s['name'] == name]
            recoverable = (self.retain_native_argument_rejection and isinstance(arguments,dict)
                           and bool(arguments) and len(specs)==1 and specs[0]['arguments']=={})
            self.events.append(dict(type="tool.rejected", t_ms=self.clock.now_ms(),
                                    call_id=call_id, tool=name, arguments=copy.deepcopy(arguments),
                                    reason="no_unique_name_arguments_match", matching_result_ids=[s["id"] for s in matches],
                                    observation_continued=recoverable, tool_output_sent=False))
            if recoverable:
                self.calls.add(call_id)
                return None
            raise SystemToolError("unknown or ambiguous tool call; define unique name+arguments")
        spec = matches[0]
        rid = spec["id"]
        self.calls.add(call_id)
        called = self.clock.now_ms()
        event = dict(type="tool.call", t_ms=called, call_id=call_id, tool=name,
                     result_id=rid, arguments=copy.deepcopy(arguments))
        if raw_arguments != arguments:
            event.update(raw_arguments=copy.deepcopy(raw_arguments), arguments_normalized=True)
        self.events.append(event)
        phase = "waiting_release"

        async def release():
            nonlocal phase
            for dep in spec.get("depends_on", []):
                await self.done[dep].wait()
            rule = spec.get("release", {})
            after_ms = -1
            while True:
                trigger = None
                if rule.get("after"):
                    async with self.signal:
                        await self.signal.wait_for(lambda: self._trigger(spec, called, after_ms) is not None)
                    trigger = self._trigger(spec, called, after_ms)
                    anchor = trigger["t_ms"]
                else:
                    anchor = called
                target = max(called, rule.get("at_ms", spec.get("available_ms", 0)), anchor + rule.get("delay_ms", 0))
                if spec.get("depends_on"):
                    target = max(target, *(self.results[d].released_ms for d in spec["depends_on"]))
                await self.clock.sleep_until(target)
                if rule.get("require_active_playback"):
                    current = self.playback_status(self.clock.now_ms())
                    if (not current or current['utterance_id'] != trigger['utterance_id'] or
                        current['buffered_until_ms'] <= self.clock.now_ms()+rule.get('playback_margin_ms', 20) or
                        current.get('voiced_played_ms', 0) < rule.get('min_voiced_played_ms', 0) or
                        (rule.get('require_non_silent') and not current.get('non_silent'))):
                        after_ms = self.clock.now_ms()
                        self.events.append(dict(type='tool.trigger.missed', t_ms=after_ms, result_id=rid,
                                                reason='playback ended/cancelled before release'))
                        continue
                if rule.get('require_idle'):
                    current = self.state_status(self.clock.now_ms())
                    if not current.get('idle') or current.get('idle_duration_ms', 0) < rule.get('min_idle_ms', 0):
                        after_ms = self.clock.now_ms()
                        self.events.append(dict(type='tool.trigger.missed', t_ms=after_ms,
                                                result_id=rid, reason='idle condition ended before release'))
                        continue
                if trigger:
                    self.events.append(dict(type='tool.trigger', t_ms=self.clock.now_ms(), result_id=rid,
                                            anchor=copy.deepcopy(trigger), target_ms=target))
                break
            released = self.clock.now_ms()
            result = MockResult(rid, call_id, name, copy.deepcopy(spec.get("result", {})), target, released)
            self.events.append(dict(type="tool.release", t_ms=released, result_id=rid, call_id=call_id, target_ms=target, jitter_ms=released-target))
            # Callback must return only after transport accepted the write (or
            # stronger server acknowledgement). This is distinct from release.
            phase = "transport"
            await send_result(result)
            sent = self.clock.now_ms()
            self.events.append(dict(type="tool.result", t_ms=sent, result_id=rid, call_id=call_id, tool=name,
                                    result=copy.deepcopy(result.result), visibility="transport_sent"))
            delivered = MockResult(rid, call_id, name, result.result, target, sent)
            # A repeated query cannot move the fact's first availability later.
            # Return this invocation's result so correlation never leaks to
            # another concurrent invocation of the same deterministic tool.
            self.results.setdefault(rid, delivered)
            self.done[rid].set()
            phase = "retransmission"
            for delay in sorted(spec.get("retransmit_after_ms", [])):
                await self.clock.sleep_until(sent + delay)
                await send_result(result)
                self.events.append(dict(type="tool.result", t_ms=self.clock.now_ms(), result_id=rid,
                                        call_id=call_id, tool=name, result=copy.deepcopy(result.result),
                                        visibility="transport_sent", retransmission=True))
            return delivered
        try:
            return await asyncio.wait_for(release(), self.timeout_s)
        except BaseException as exc:
            expected_pending = isinstance(exc, (asyncio.CancelledError, asyncio.TimeoutError)) and phase == "waiting_release"
            self.events.append(dict(type="tool.unreleased" if expected_pending else "tool.failed",
                                    t_ms=self.clock.now_ms(), result_id=rid, call_id=call_id,
                                    error=type(exc).__name__, phase=phase,
                                    reason="release condition/deadline not reached" if expected_pending else "execution/transport error"))
            raise
