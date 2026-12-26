"""v19 isolated listener: decoupled 300ms step, 16s window, sync fast-path, 4 semantic workers, 2.5s timeout."""
import asyncio
import concurrent.futures
import functools
import hashlib
import os
import re
import time
from pathlib import Path

from . import reactive_inputs_v18 as v18
from . import listener_semantics_v19 as sem19


class ListenerV19(v18.ListenerV18Base):
    def __init__(self, prefix_process, secondary=None):
        super().__init__(prefix_process, secondary)
        self.role_classifier = sem19.classify
        self.role_version = sem19.VERSION
        self.role_model = sem19.MODEL
        self.role_backend = "deepseek-v19"
        # Shut down inherited 2-worker pool and replace with 4-worker pool to avoid HoL blocking under 300ms stepping
        self.semantic_pool.shutdown(wait=False)
        self.semantic_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="deepseek-listener-v19"
        )

    async def warm_connections(self):
        # Warm 2 HTTPS connections quickly before SUT starts
        def worker(slot):
            history = []
            for attempt in range(1, 3):
                record = {}
                result = sem19.classify("Okay", record=record, timeout=4.0, force_remote=True)
                history.append(dict(
                    attempt=attempt, status=record.get("status"),
                    role=result["role"], error=result.get("role_error"),
                    elapsed_ms=record.get("elapsed_ms"),
                ))
                if record.get("status") == "completed" and result.get("role_error") is None:
                    break
                time.sleep(0.5)
            return dict(worker=slot, ready=history[-1]["status"] == "completed", probes=history)

        loop = asyncio.get_running_loop()
        self.startup_health = await asyncio.gather(
            *(loop.run_in_executor(self.semantic_pool, worker, i) for i in range(2))
        )
        if not all(x["ready"] for x in self.startup_health):
            raise RuntimeError("DeepSeek v19 listener connectivity unavailable before SUT session")

    async def classify_prefix(self, prefix, **kwargs):
        kwargs.setdefault("timeout", 2.5)
        return await asyncio.get_running_loop().run_in_executor(
            self.semantic_pool, functools.partial(sem19.classify, prefix, **kwargs)
        )

    def dispatch_pending(self):
        now = self.stamp()
        for key, (_, record, meta) in list(self.pending_episodes.items()):
            if self.closing or key[0] in self.accepted_users:
                record.update(status="not_requested_after_yield_or_close")
                del self.pending_episodes[key]
            elif now is not None and now - meta["last_voice_end_ms"] > 8000:
                record.update(status="expired_before_request")
                del self.pending_episodes[key]
        while len(self.semantic_jobs) < 4 and self.pending_episodes:
            key = min(self.pending_episodes, key=lambda k: self.pending_episodes[k][2]["episode_start_ms"])
            asr, record, context = self.pending_episodes.pop(key)

            async def one(asr=asr, record=record, context=context):
                record["semantic_started_ms"] = self.stamp()
                result = await self.classify_prefix(
                    asr.get("semantic_prefix", asr["text"]),
                    record=record, save=self.save_roles, timeout=2.5,
                )
                record["semantic_completed_ms"] = self.stamp()
                record["observer_outcome"] = dict(**result, classifier_result_used_for_observer_return=True)
                if not self.closing and context["user_utterance_id"] not in self.accepted_users:
                    self.semantic_ready.append((dict(
                        asr, **result, version=sem19.VERSION, role_backend="deepseek-v19",
                        role_request_index=record["index"], role_elapsed_ms=record.get("elapsed_ms", 0),
                        asr_request_id=record["asr_request_id"], asr_generation=record["asr_generation"],
                        asr_submitted_ms=record["asr_submitted_ms"], asr_received_ms=record["asr_received_ms"],
                        semantic_completed_ms=record["semantic_completed_ms"],
                    ), context))
                    if len(self.semantic_ready) > 6:
                        del self.semantic_ready[0]
                self.save_roles()

            job = asyncio.create_task(one())
            self.semantic_jobs.add(job)

            def finished(task):
                self.semantic_jobs.discard(task)
                self.dispatch_pending()
                self.save_roles()

            job.add_done_callback(finished)

    def submit_semantics(self, asr, record, context):
        # Synchronous 0ms fast-path check before touching thread pool!
        text = asr.get("semantic_prefix", asr["text"])
        fixed = sem19.explicit_role(text)
        if fixed is not None:
            now = self.stamp()
            record.update(
                semantic_enqueued_ms=now, semantic_started_ms=now, semantic_completed_ms=now,
                protocol=sem19.VERSION, status="completed", decision=dict(role=fixed),
                elapsed_ms=0.0, method="sync_prefix_act_guard_v19", input_prefix=text,
            )
            res = dict(role=fixed, role_reason_zh="v19 同步快路径守卫", role_error=None)
            record["observer_outcome"] = dict(**res, classifier_result_used_for_observer_return=True)
            if not self.closing and context["user_utterance_id"] not in self.accepted_users:
                self.semantic_ready.append((dict(
                    asr, **res, version=sem19.VERSION, role_backend="deepseek-v19",
                    role_request_index=record["index"], role_elapsed_ms=0.0,
                    asr_request_id=record["asr_request_id"], asr_generation=record["asr_generation"],
                    asr_submitted_ms=record["asr_submitted_ms"], asr_received_ms=record["asr_received_ms"],
                    semantic_completed_ms=now,
                ), context))
            self.save_roles()
            return
        return super().submit_semantics(asr, record, context)


class ReactiveAudioInputsV19(v18.ReactiveAudioInputsV18Base):
    def __init__(self, port, scenario, listener=None):
        super().__init__(port, scenario, listener)
        self.policy.update(
            version="l23-v19-pilot-causal-prefix",
            listener_role_policy=sem19.VERSION,
            listener_backend="deepseek-v19",
            listener_min_prefix_ms=450,
            listener_step_ms=300,
            listener_closed_episode_min_prefix_ms=300,
            listener_poll_ms=150,
            listener_tail_flush_ms=150,
            listener_input_window_ms=16000,
            listener_role_request_timeout_ms=2500,
        )

    async def inspect_floor(self, now, user_uid):
        # First drain semantic_ready (exact same logic as ReactiveAudioInputsSolLive)
        self.sync_floor_context()
        if self.listener:
            while self.listener.semantic_ready:
                result, meta = self.listener.semantic_ready.pop(0)
                record = {
                    **meta, **result,
                    "record_id": "semantic." + str(result["role_request_index"]),
                    "decision_ms": now,
                    "decision_latency_ms": now - meta["submitted_ms"],
                }
                self.listener_records.append(record)
                await self.emit(dict(type="listener.decision", t_ms=now, **record))
                if meta["user_utterance_id"] != user_uid or meta["heard_until_ms"] < self.active_user_start:
                    continue
                if result["role"] == "FLOOR_CLAIM":
                    age = now - meta["last_voice_end_ms"]
                    if age <= self.policy["listener_max_result_age_ms"]:
                        self.listener.accepted_users.add(user_uid)
                        return dict(
                            listener_record_id=record["record_id"],
                            claim_start_ms=meta["episode_start_ms"],
                            heard_until_ms=meta["heard_until_ms"],
                            claim_assistant_utterance_ids=meta["assistant_utterance_ids"],
                            decision_source="causal_v19_local_Whisper_DeepSeek",
                            text=result["text"],
                            **{k: result[k] for k in (
                                "asr_request_id", "asr_generation", "asr_submitted_ms",
                                "asr_received_ms", "semantic_completed_ms"
                            ) if k in result},
                        )
                    await self.emit(dict(
                        type="listener.measurement_limitation", t_ms=now,
                        reason="semantic_result_expired", age_ms=age,
                        listener_record_id=record["record_id"],
                    ))

        # Now handle ASR job completion & decoupled 300ms incremental submission
        if self.listener_job and self.listener_job.done():
            result, meta = self.listener_job.result()
            self.listener_job = None
            record = {**meta, **result, "decision_ms": now, "decision_latency_ms": now - meta["submitted_ms"]}
            self.listener_records.append(record)
            await self.emit(dict(type="listener.decision", t_ms=now, **record))
            # Immediately drain again in case sync fast-path pushed a FLOOR_CLAIM!
            if self.listener and self.listener.semantic_ready:
                return await self.inspect_floor(now, user_uid)
        if self.listener_job:
            return None

        while self.floor_episodes:
            episode = self.floor_episodes[0]
            start = episode["start"]
            last = min(now, episode["voice_end_ms"], self.heard[-1][1]) if self.heard else min(now, episode["voice_end_ms"])
            closed = len(self.floor_episodes) > 1 or now - last > self.policy["listener_episode_gap_ms"]
            tail_ready = now - last >= self.policy.get("listener_tail_flush_ms", self.policy["listener_episode_gap_ms"])
            previous = episode["submitted_until_ms"]
            if previous is not None and last <= previous + 0.001:
                if closed:
                    self.floor_episodes.popleft()
                    continue
                return None
            age = now - last
            if age > self.policy["listener_max_result_age_ms"]:
                await self.emit(dict(
                    type="listener.measurement_limitation", t_ms=now,
                    reason="unclassified_heard_tail_expired", episode_id=episode["id"],
                    user_utterance_id=user_uid, episode_start_ms=start,
                    last_voice_end_ms=last, previous_heard_until_ms=previous, age_ms=age,
                ))
                self.floor_episodes.popleft()
                continue
            minimum = (
                self.policy.get("listener_closed_episode_min_prefix_ms", 300)
                if (closed or tail_ready)
                else self.policy["listener_min_prefix_ms"]
            )
            if last - start < minimum:
                if closed:
                    await self.emit(dict(
                        type="listener.measurement_limitation", t_ms=now,
                        reason="voice_episode_below_minimum_prefix", episode_id=episode["id"],
                        user_utterance_id=user_uid, episode_start_ms=start, last_voice_end_ms=last,
                    ))
                    self.floor_episodes.popleft()
                    continue
                return None
            if now - self.last_request_ms < self.policy["listener_poll_ms"]:
                return None
            # DECOUPLED STEP SIZE: listener_step_ms (300ms) instead of listener_min_prefix_ms (700ms)!
            step_ms = self.policy.get("listener_step_ms", self.policy["listener_min_prefix_ms"])
            if not closed and not tail_ready and previous is not None and last - previous < step_ms:
                return None

            heard_end = last
            desired_start = max(self.active_user_start, start - 150)
            prefix_start = (
                max(desired_start, heard_end - self.policy.get("listener_input_window_ms", 16000), self.heard[0][0])
                if self.heard
                else desired_start
            )
            pcm = self.heard_prefix(prefix_start, heard_end)
            assert heard_end <= now, "Listener cannot receive future playback"
            if not pcm:
                await self.emit(dict(
                    type="listener.measurement_limitation", t_ms=now,
                    reason="heard_tail_pcm_unavailable", episode_id=episode["id"],
                    user_utterance_id=user_uid, last_voice_end_ms=last,
                ))
                self.floor_episodes.popleft()
                continue
            source_spans = [
                dict(utterance_id=s["utterance_id"], start_ms=max(prefix_start, s["start_ms"]), end_ms=min(heard_end, s["end_ms"]))
                for s in episode["source_spans"]
                if s["end_ms"] > prefix_start and s["start_ms"] < heard_end
            ]
            source_ids = list(dict.fromkeys(s["utterance_id"] for s in source_spans))
            meta = dict(
                record_id="listener." + str(len(self.listener_records)),
                episode_id=episode["id"],
                episode_start_ms=start,
                heard_until_ms=heard_end,
                last_voice_end_ms=min(last, heard_end),
                submitted_ms=now,
                user_utterance_id=user_uid,
                assistant_utterance_ids=source_ids,
                assistant_voiced_source_spans=source_spans,
                pcm_samples=len(pcm) // 2,
                pcm_sha256=hashlib.sha256(pcm).hexdigest(),
                causal=True,
                finalized_episode=closed,
                tail_flush=tail_ready,
                previous_heard_until_ms=previous,
                prefix_start_ms=prefix_start,
                prefix_truncated=prefix_start > desired_start + 1,
            )

            async def request(pcm=pcm, meta=meta):
                value = await self.listener.recognize_prefix(pcm, meta)
                return value, meta

            self.listener_job = asyncio.create_task(request())
            self.last_request_ms = now
            episode["submitted_until_ms"] = heard_end
            return None
        return None
