"""Transport-independent concurrent runner with a simulated PCM client sink.

A port implements receive() async iterator, send_audio(pcm, rate), and
send_tool_result(MockResult). It owns native provider/session policy. No sockets
or model processes are opened by this module. Live adapters require conformance.
"""
import asyncio
from .mock_tools import MockToolController, MonotonicClock
from .playback import PCMPlayback
from .failures import SystemFailure


async def run_session(port, scenario, *, input_frames=(), timeout_s=None, playback_tick_ms=10, tool_controller_cls=MockToolController):
    if playback_tick_ms <= 0:
        raise ValueError("playback tick must be positive")
    clock = MonotonicClock()
    if hasattr(port, "bind_clock"):
        port.bind_clock(clock)
    soft_deadline = float(scenario["delivery_deadline_ms"])
    grace = scenario.get("grace_extension") or None
    grace_step_ms = float(grace.get("step_ms", 5000)) if isinstance(grace, dict) else 0.0
    grace_silence_ms = float(grace.get("silence_ms", 2500)) if isinstance(grace, dict) else 0.0
    max_deadline = max(soft_deadline, float(grace.get("max_deadline_ms", 160000))) if isinstance(grace, dict) else soft_deadline
    deadline = soft_deadline
    if isinstance(grace, dict) and hasattr(input_frames, "scenario") and isinstance(input_frames.scenario, dict):
        if float(input_frames.scenario.get("delivery_deadline_ms", 0)) < max_deadline:
            input_frames.scenario = dict(input_frames.scenario, delivery_deadline_ms=int(max_deadline))
    sink = PCMPlayback()
    from .runtime_state import RuntimeState
    state = RuntimeState(gap_ms=scenario.get('measurement',{}).get('voice_gap_ms',250), silent_pcm_is_idle=getattr(port,'silent_pcm_is_idle',False), cumulative_voice=scenario.get('measurement',{}).get('voice_accumulation_mode')=='post_user_cumulative') if scenario.get('input_capture',{}).get('version') in {'reactive-user-4-audible-yield','reactive-user-5-semantic-yield','measurement-v1-causal-whisper-progress-20261202'} or scenario.get('suite_version') in {'trackb-v0.4-pilot','trackb-v0.5-expanded','trackb-v0.6-standard','trackb-v0.7-delivery','trackb-v0.8-layers','trackb-v11-diverse'} else None
    if hasattr(input_frames, 'bind_clock'):
        input_frames.bind_clock(clock)
    broker = tool_controller_cls(scenario, clock=clock, timeout_s=timeout_s or max_deadline/1000+1,
                                playback_status=(lambda t: state.playback(t, sink)) if state else sink.active_window,
                                state_status=(lambda t: state.state(t, sink)) if state else None)
    events, tasks, tool_tasks = [], [], []
    playback_cursor = 0
    input_complete = not input_frames
    receiver_ended = False
    last_non_silent_ms = -1e9

    async def publish(event):
        nonlocal last_non_silent_ms
        if event.get("type") == "playback.active" and event.get("non_silent") is True:
            t_ev = float(event.get("t_ms", 0.0))
            if t_ev > last_non_silent_ms:
                last_non_silent_ms = t_ev
        if state:
            state.observe(event)
        events.append(event)
        if hasattr(input_frames, 'observe'):
            input_frames.observe(dict(event))
        await broker.observe(event)

    if hasattr(input_frames, 'bind_publisher'):
        input_frames.bind_publisher(publish)

    async def flush_playback():
        nonlocal playback_cursor
        while playback_cursor < len(sink.events):
            event = sink.events[playback_cursor]
            playback_cursor += 1
            await publish(event)
            if hasattr(port, "playback_event"):
                events.extend(await port.playback_event(event))

    async def receive():
        nonlocal receiver_ended
        async for message in port.receive():
            event = dict(message)
            event["t_ms"] = clock.now_ms()
            if event["type"] == "tool.call":
                arguments = event["arguments"]
                event["arguments"] = broker.effective_arguments(event["tool"], arguments)
                if hasattr(input_frames, 'observe'):
                    input_frames.observe(dict(event))
                await broker.observe(event)
                task = asyncio.create_task(broker.execute(event["call_id"], event["tool"], arguments, port.send_tool_result))
                tool_tasks.append(task)
            elif event["type"] == "audio.pcm":
                sink.enqueue(event["utterance_id"], event.pop("pcm"), event["sample_rate"], event["t_ms"])
                await flush_playback()
            elif event["type"] == "assistant.interrupted":
                receipt = sink.cancel(event["utterance_id"], event["t_ms"])
                # Preserve origin separately from the sink's consumption receipt.
                # Clearing a queue is not proof that the model chose to interrupt.
                receipt.update({k: event[k] for k in ('source', 'initiator', 'provider_event_id', 'reason') if k in event})
                receipt['cancel_signal_evidence'] = event.get('evidence', 'unspecified')
                await flush_playback()
                if hasattr(port, "playback_cancelled"):
                    await port.playback_cancelled(receipt)
            else:
                await publish(event)
        receiver_ended = True

    async def play():
        while True:
            now = clock.now_ms()
            sink.advance(now)
            await flush_playback()
            active = sink.active_window(now)
            if state:
                idle = state.tick(now, active)
                active = state.current
                if idle:
                    await publish(idle)
            if hasattr(port, 'observe_playback_state'):
                port.observe_playback_state(active)
            if active:
                await publish(active)
                if hasattr(port, "playback_event"):
                    events.extend(await port.playback_event(active))
            await asyncio.sleep(playback_tick_ms/1000)

    async def send_inputs():
        nonlocal input_complete
        opened = {}
        capture_ends = []
        async def end_capture(uid, at, intent):
            await clock.sleep_until(at)
            ended=clock.now_ms()
            await publish(dict(type='user.speech.end',t_ms=ended,utterance_id=uid,intent_version=intent))
            await publish(dict(type='user.speech',t_ms=opened.pop(uid),end_ms=ended,
                               utterance_id=uid,intent_version=intent,evidence='client_causal_capture'))
        async def frames():
            if hasattr(input_frames, "__aiter__"):
                async for frame in input_frames:
                    yield frame
            else:
                for frame in input_frames:
                    yield frame
        async for frame in frames():
            await clock.sleep_until(frame["t_ms"])
            uid = frame.get("utterance_id")
            managed = frame.get('capture_managed', False)
            if uid and uid not in opened and not managed:
                opened[uid] = clock.now_ms()
                await publish(dict(type="user.speech.start", t_ms=opened[uid], utterance_id=uid,
                                   intent_version=frame.get("intent_version"), evidence="client_injection"))
            if len(frame["pcm"]) % 2 or frame["sample_rate"] <= 0:
                raise ValueError("input must be mono PCM16")
            delay=frame.get('send_delay_ms',0)
            if delay<0:raise ValueError('negative input send delay')
            if delay and uid and frame.get('last'):
                end=frame['t_ms']+frame.get('speech_end_offset_ms',len(frame['pcm'])/2*1000/frame['sample_rate'])
                closer=asyncio.create_task(end_capture(uid,end,frame.get('intent_version')))
                capture_ends.append(closer);tasks.append(closer)
            if delay:await clock.sleep_until(frame['t_ms']+delay)
            sent = clock.now_ms()
            limit=getattr(input_frames,'max_capture_lateness_ms',None)
            guarded=limit is not None and managed  # Silence shares the same real-time transport budget.
            if guarded and sent-frame['capture_end_ms']>limit:
                events.append(dict(type='input.pacing_violation',t_ms=sent,kind='late_source_capture',
                    capture_end_ms=frame['capture_end_ms'],send_call_start_ms=sent,
                    lateness_ms=sent-frame['capture_end_ms'],limit_ms=limit,source_spans=frame['source_spans']))
                raise RuntimeError('Input pacing violation: source capture no longer follows its declared real-time clock')
            try:
                if guarded:
                    await asyncio.wait_for(port.send_audio(frame['pcm'],frame['sample_rate']),limit/1000)
                else:await port.send_audio(frame['pcm'],frame['sample_rate'])
            except asyncio.TimeoutError:
                if not guarded:raise
                events.append(dict(type='input.pacing_violation',t_ms=clock.now_ms(),kind='source_send_timeout',
                    send_call_start_ms=sent,limit_ms=limit,source_spans=frame.get('source_spans',[]),
                    provider_ingestion_confirmed=False))
                raise RuntimeError('Input pacing violation: source audio send did not finish within the declared transport budget') from None
            send_completed_ms=clock.now_ms()
            if hasattr(input_frames, 'record_sent'):
                input_frames.record_sent(dict(frame,send_completed_ms=send_completed_ms),sent)
                while getattr(input_frames,'prefix_events',[]):
                    await publish(input_frames.prefix_events.pop(0))
            events.append(dict(type="input.frame.sent", t_ms=sent, send_completed_ms=send_completed_ms, provider_ingestion_confirmed=False, utterance_id=uid,
                               target_ms=frame["t_ms"]+delay, jitter_ms=sent-frame["t_ms"]-delay,
                               **(dict(capture_start_ms=frame['t_ms'],capture_end_ms=frame['t_ms']+delay,
                                       causal_frame=True) if delay else {}),
                               **(dict(capture_managed=True,capture_start_ms=frame['capture_start_ms'],
                                       capture_end_ms=frame['capture_end_ms'],source_spans=frame['source_spans']) if managed else {})))
            if guarded and clock.now_ms()-sent>limit:
                events.append(dict(type='input.pacing_violation',t_ms=clock.now_ms(),kind='source_send_late_return',
                    send_call_start_ms=sent,limit_ms=limit,source_spans=frame['source_spans'],send_returned=True,
                    provider_ingestion_confirmed=False))
                raise RuntimeError('Input pacing violation: source audio send returned after its transport budget')
            if uid and frame.get("last") and not delay and not managed:
                await clock.sleep_until(sent+frame.get("speech_end_offset_ms", len(frame["pcm"])/2*1000/frame["sample_rate"]))
                ended = clock.now_ms()
                await publish(dict(type="user.speech.end", t_ms=ended, utterance_id=uid, intent_version=frame.get("intent_version")))
                await publish(dict(type="user.speech", t_ms=opened.pop(uid), end_ms=ended,
                                   utterance_id=uid, intent_version=frame.get("intent_version"), evidence="client_injection"))
        if capture_ends:await asyncio.gather(*capture_ends)
        if opened:
            raise ValueError("input utterance missing final frame")
        input_complete = True

    tasks = [asyncio.create_task(receive()), asyncio.create_task(play()), asyncio.create_task(send_inputs())]
    reason = "deadline"
    try:
        while True:
            while clock.now_ms() < deadline:
                for task in tasks+tool_tasks:
                    if task.done() and not task.cancelled() and task.exception():
                        raise task.exception()
                if receiver_ended:
                    if isinstance(grace, dict) and clock.now_ms() >= soft_deadline:
                        break
                    raise RuntimeError("transport closed before observation deadline")
                await asyncio.sleep(min(playback_tick_ms, max(1.0, deadline-clock.now_ms()))/1000)
            now_ms = clock.now_ms()
            sink.advance(now_ms)
            await flush_playback()
            if receiver_ended and isinstance(grace, dict) and now_ms >= soft_deadline:
                break
            if isinstance(grace, dict) and deadline < max_deadline:
                cur_active = sink.active_window(now_ms)
                if cur_active and cur_active.get("non_silent") is True:
                    last_non_silent_ms = max(last_non_silent_ms, now_ms)
                silence_ms = now_ms - last_non_silent_ms
                if silence_ms < grace_silence_ms:
                    new_deadline = min(max_deadline, deadline + grace_step_ms)
                    events.append(dict(
                        type="deadline.extended",
                        t_ms=now_ms,
                        soft_deadline_ms=soft_deadline,
                        prev_deadline_ms=deadline,
                        new_deadline_ms=new_deadline,
                        silence_ms=round(silence_ms, 1),
                        max_deadline_ms=max_deadline,
                    ))
                    deadline = new_deadline
                    continue
            break
    except Exception as exc:
        reason = "system_failure" if isinstance(exc, SystemFailure) else "harness_error"
        events.append(dict(type="system.failure" if isinstance(exc, SystemFailure) else "harness.error",
                           owner="sut" if isinstance(exc, SystemFailure) else "infrastructure",
                           t_ms=clock.now_ms(), error=f"{type(exc).__name__}: {exc}"))
        sink.advance(clock.now_ms())
        # Preserve the last actually played samples on an early native failure.
        events.extend(sink.events[playback_cursor:])
        playback_cursor = len(sink.events)
    finally:
        # Join/cancel every tool task; never leave background writes after a run.
        pending_tools = any(not t.done() for t in tool_tasks)
        for task in tasks+tool_tasks:
            if not task.done():
                task.cancel()
        outcomes = await asyncio.gather(*tasks, *tool_tasks, return_exceptions=True)
        # A background task can fail between the last poll and the deadline.
        # Do not let return_exceptions=True silently convert that into success.
        late_errors = [x for x in outcomes if isinstance(x, BaseException) and not isinstance(x, asyncio.CancelledError)]
        if late_errors and reason == "deadline":
            system = isinstance(late_errors[0], SystemFailure)
            reason = "system_failure" if system else "harness_error"
            events.append(dict(type="system.failure" if system else "harness.error",
                               owner="sut" if system else "infrastructure", t_ms=clock.now_ms(),
                               error=f"{type(late_errors[0]).__name__}: {late_errors[0]}"))
    events += broker.events
    if hasattr(input_frames, 'diagnostics'):
        events += input_frames.diagnostics(clock.now_ms())
    grace_input_ok = bool(isinstance(grace, dict) and reason == "deadline" and clock.now_ms() >= soft_deadline)
    events.append(dict(type="trace.closed", t_ms=clock.now_ms(), reason=reason,
                       playback_capture_complete=reason == "deadline",
                       input_capture_complete=input_complete or grace_input_ok,
                       tool_capture_complete=reason == "deadline",
                       soft_deadline_ms=soft_deadline,
                       effective_deadline_ms=deadline,
                       grace_extended_ms=round(max(0.0, deadline - soft_deadline), 1),
                       pending_tool_calls_at_close=pending_tools,
                       semantic_capture_complete=getattr(port, "semantic_capture_complete", False),
                       playback_evidence="simulated"))
    return sorted(events, key=lambda e:e["t_ms"])
