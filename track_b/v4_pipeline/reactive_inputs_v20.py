"""Track B v4.0 Unified Turn-0->Turn-1 Natural Handoff + v20 Dynamic Floor Listener.

Exact finalized v4.0 / v20 parameters (Section 4 of TRACKB_V4_UPGRADE_PLAN.zh-CN.md):
- min_gap_ms = 1200
- silent_wait_cap_ms = 5000
- quiet_after_ack_ms = 800
- max_handoff_cap_ms = 9000
- listener_tail_flush_ms = 300
- listener_episode_gap_ms = 1000
- quiet_before_followup_ms = 800

Key upgrades over v19:
1. Unified Turn-0 -> Turn-1 Natural Handoff for BOTH USR and AST (based strictly on audible playback).
2. Forced handoff at 9.0s emits `user.turn.forced_handoff` and isolates active Turn-0 assistant
   utterance IDs (`turn0_isolated_assistant_uids`) so Turn-0 tail bleed never triggers false Turn-1 yield.
3. Same-turn read-only `prior_assistant_text` context passing across episodes within `user-1`
   (capped to last 3 episodes / ~240 chars) + `tail_flush` propagation into `listener_semantics_v20`.
4. Relative net observation window deadline helper (`compute_net_deadline_ms`) anchored to `u1_end_ms`.
"""
from __future__ import annotations

import asyncio
import audioop
import concurrent.futures
import functools
import hashlib
import math
import sys
import time
from pathlib import Path

MECH_WORKSPACE = Path(
    __import__("os").environ.get("TRACKB_MECH_WORKSPACE", str(Path(__file__).resolve().parents[1] / "runtime_core/mechanism/workspace"))
)
V19_LISTENER_DIR = Path(
    __import__("os").environ.get("TRACKB_V19_LISTENER_DIR", str(Path(__file__).resolve().parents[1] / "runtime_core/mechanism/workspace/trackb"))
)
if MECH_WORKSPACE.exists():
    _mech_str = str(MECH_WORKSPACE)
    if _mech_str in sys.path:
        sys.path.remove(_mech_str)
    sys.path.insert(0, _mech_str)
    _existing_trackb = sys.modules.get("trackb")
    if _existing_trackb is not None:
        _mech_pkg = str(MECH_WORKSPACE / "trackb")
        _pkg_path = getattr(_existing_trackb, "__path__", None)
        if _pkg_path is not None and _mech_pkg not in _pkg_path:
            _pkg_path.insert(0, _mech_pkg)
if V19_LISTENER_DIR.exists() and str(V19_LISTENER_DIR) not in sys.path:
    sys.path.insert(0, str(V19_LISTENER_DIR))

from trackb.reactive_inputs_v09 import ReactiveAudioInputs
from trackb import reactive_inputs_v18 as v18
from trackb import reactive_inputs_v19 as v19

try:
    from . import listener_semantics_v20 as sem20
    from .r11_http import AuthCircuitBreaker, AuthCircuitOpenError
except ImportError:
    import listener_semantics_v20 as sem20
    from r11_http import AuthCircuitBreaker, AuthCircuitOpenError

# Exact finalized Track B v4.0 / v20 parameters (no alternatives)
MIN_GAP_MS = 1200
SILENT_WAIT_CAP_MS = 5000
QUIET_AFTER_ACK_MS = 800
MAX_HANDOFF_CAP_MS = 9000
LISTENER_TAIL_FLUSH_MS = 300
LISTENER_EPISODE_GAP_MS = 1000
QUIET_BEFORE_FOLLOWUP_MS = 800

PRIOR_EPISODE_MAX_ITEMS = 3
PRIOR_EPISODE_MAX_CHARS = 240
TURN0_OVERLAP_MARGIN_MS = 200

DEFAULT_NET_BUDGET_MS = {
    "USR": 55000.0,
    "AST": 55000.0,
    "AST_EXTENDED": 85000.0,
}
DEFAULT_MAX_DEADLINE_MS = 160000.0
DEFAULT_SPEECH_RENEWAL_STEP_MS = 5000.0

V20_FINAL_PARAMS = {
    "min_gap_ms": MIN_GAP_MS,
    "silent_wait_cap_ms": SILENT_WAIT_CAP_MS,
    "quiet_after_ack_ms": QUIET_AFTER_ACK_MS,
    "max_handoff_cap_ms": MAX_HANDOFF_CAP_MS,
    "listener_tail_flush_ms": LISTENER_TAIL_FLUSH_MS,
    "listener_episode_gap_ms": LISTENER_EPISODE_GAP_MS,
    "quiet_before_followup_ms": QUIET_BEFORE_FOLLOWUP_MS,
}


def compute_handoff_decision(
    now_ms: float,
    u0_end_ms: float,
    assistant_spoke_in_t0: bool,
    last_voice_end_ms: float | None,
    *,
    min_gap_ms: float = MIN_GAP_MS,
    silent_wait_cap_ms: float = SILENT_WAIT_CAP_MS,
    quiet_after_ack_ms: float = QUIET_AFTER_ACK_MS,
    max_handoff_cap_ms: float = MAX_HANDOFF_CAP_MS,
) -> tuple[bool, str]:
    """Pure Turn-0 -> Turn-1 unified natural handoff decision function.

    Returns `(should_start_user1, reason)`:
    - `(False, "waiting_min_gap")` while `now_ms < u0_end_ms + min_gap_ms`.
    - If assistant has NOT spoken in Turn-0 window:
      - `(True, "silent_wait_cap")` once `now_ms >= u0_end_ms + silent_wait_cap_ms`.
      - `(False, "waiting_for_ack_or_silent_cap")` before `silent_wait_cap_ms`.
    - If assistant HAS spoken in Turn-0 window:
      - `(True, "quiet_after_ack")` once `last_voice_end_ms is not None` and
        `now_ms - last_voice_end_ms >= quiet_after_ack_ms` (and `now_ms >= u0_end_ms + min_gap_ms`).
      - `(True, "forced_handoff_cap")` if still not quiet at `now_ms >= u0_end_ms + max_handoff_cap_ms`.
      - `(False, "waiting_quiet_after_ack")` otherwise.
    """
    elapsed = float(now_ms) - float(u0_end_ms)
    if elapsed < min_gap_ms:
        return False, "waiting_min_gap"

    if not assistant_spoke_in_t0:
        if elapsed >= silent_wait_cap_ms:
            return True, "silent_wait_cap"
        if elapsed >= max_handoff_cap_ms:
            return True, "forced_handoff_cap"
        return False, "waiting_for_ack_or_silent_cap"

    quiet = (
        last_voice_end_ms is not None
        and (float(now_ms) - float(last_voice_end_ms)) >= quiet_after_ack_ms
    )
    if quiet:
        return True, "quiet_after_ack"
    if elapsed >= max_handoff_cap_ms:
        return True, "forced_handoff_cap"
    return False, "waiting_quiet_after_ack"


def compute_net_deadline_ms(
    u1_end_ms: float,
    case_mode: str,
    base_net_ms: float | None = None,
    *,
    speech_renewals: int = 0,
    renewal_step_ms: float = DEFAULT_SPEECH_RENEWAL_STEP_MS,
    max_deadline_ms: float = DEFAULT_MAX_DEADLINE_MS,
) -> float:
    """Compute effective observation deadline relative to `user-1` completion (`u1_end_ms`).

    Supports AST/USR net budgets (e.g., 55000ms / 85000ms) plus `+5000ms` active-speech renewals,
    hard-capped at `max_deadline_ms` (default 160000ms).
    """
    if base_net_ms is None:
        if (case_mode or "").startswith("USR_"):
            net_ms = DEFAULT_NET_BUDGET_MS["USR"]
        else:
            net_ms = DEFAULT_NET_BUDGET_MS["AST"]
    else:
        net_ms = float(base_net_ms)
    renewals = max(0, int(speech_renewals))
    return min(float(max_deadline_ms), float(u1_end_ms) + net_ms + renewals * float(renewal_step_ms))


class ListenerV20(v19.ListenerV19):
    """Track B v4.0 causal listener passing `prior_assistant_text` & `tail_flush` into `listener_semantics_v20`."""

    def __init__(self, prefix_process, secondary=None, *, breaker: AuthCircuitBreaker | None = None):
        super().__init__(prefix_process, secondary)
        self.role_classifier = sem20.classify
        self.role_version = sem20.VERSION
        self.role_model = sem20.MODEL
        self.role_backend = "deepseek-v20"
        self.auth_breaker = breaker if breaker is not None else sem20.AUTH_BREAKER
        self.semantic_pool.shutdown(wait=False)
        self.semantic_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="deepseek-listener-v20"
        )

    async def warm_connections(self):
        """Preflight DeepSeek v20 connectivity & credentials before starting SUT."""
        def worker(slot):
            history = []
            for attempt in range(1, 3):
                record = {}
                result = sem20.classify(
                    "Okay",
                    prior_assistant_text="",
                    tail_flush=False,
                    record=record,
                    timeout=4.0,
                    force_remote=True,
                    breaker=self.auth_breaker,
                )
                history.append(dict(
                    attempt=attempt,
                    status=record.get("status"),
                    role=result["role"],
                    error=result.get("role_error"),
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
            raise RuntimeError("DeepSeek v20 listener connectivity unavailable before SUT session")

    async def classify_prefix(self, prefix, **kwargs):
        kwargs.setdefault("timeout", 2.5)
        kwargs.setdefault("breaker", self.auth_breaker)
        return await asyncio.get_running_loop().run_in_executor(
            self.semantic_pool, functools.partial(sem20.classify, prefix, **kwargs)
        )

    async def recognize(self, pcm):
        """Override v18 dedup key to allow a single tail_flush=True re-evaluation on paused utterances."""
        import re as _re

        started = time.monotonic()
        asr = None
        context = dict(self.prefix_context or {})
        prior_text = context.get("prior_assistant_text") or ""
        tail_flush = bool(context.get("tail_flush", False))
        # Enforce prefix_process.py's 8.0s (256,000-byte) hard PCM ceiling by keeping the
        # latest 8s sliding tail if an unbroken >8s episode ever overflows the buffer.
        max_pcm_bytes = 8 * 16000 * 2
        if len(pcm) > max_pcm_bytes:
            pcm = pcm[-max_pcm_bytes:]
            if len(pcm) % 2:
                pcm = pcm[1:]
        record = dict(
            index=len(self.role_requests),
            asr_kind="primary_whisper",
            audio_samples=len(pcm) // 2,
            pcm_sha256=hashlib.sha256(pcm).hexdigest(),
            prefix_source=context,
            prior_assistant_text=prior_text,
            tail_flush=tail_flush,
            status="transcribing",
        )
        self.role_requests.append(record)
        self.save_roles()
        try:
            async with asyncio.timeout(8):
                now = self.stamp()
                budget = 6 if now is None else min(6, (8000 - now + context["heard_until_ms"]) / 1000)
                if budget <= 0:
                    raise TimeoutError("Audio prefix has already expired")
                record["asr_started_ms"] = self.stamp()
                asr = await self.prefix_process.recognize(pcm, timeout=budget, audit=record, stamp=self.stamp)
                record["asr_completed_ms"] = self.stamp()
                if asr.get("asr_error"):
                    record.update(
                        status="observer_error",
                        observer_error=asr["asr_error"],
                        asr_http_status=asr.get("asr_http_status"),
                    )
                    self.save_roles()
                    return dict(
                        asr,
                        role_error=asr["asr_error"],
                        role_request_index=record["index"],
                        version=sem20.VERSION,
                        role_backend=self.role_backend,
                        prior_assistant_text=prior_text,
                        tail_flush=tail_flush,
                    )
                record.update(
                    asr_id=asr["id"],
                    asr_text=asr["text"],
                    asr_elapsed_ms=asr["asr_elapsed_ms"],
                    asr_slot_wait_ms=asr.get("slot_wait_ms"),
                    asr_inference_ms=asr.get("inference_ms"),
                    asr_segments=asr["segments"],
                    audio_samples=asr["audio_samples"],
                    asr_discarded_reason=asr.get("discarded_reason"),
                    asr_routing=asr.get("routing"),
                )
                episode = (context["user_utterance_id"], context["episode_id"])
                self.snapshots[episode] = dict(
                    pcm=bytes(pcm),
                    meta=dict(context),
                    asr=dict(asr),
                    observed_monotonic=time.monotonic(),
                )
                words = v18.lexical(asr["text"])
                key = (*episode, words, tail_flush)
                if (
                    self.prefix_process.language == "zh"
                    and _re.search(r"[A-Za-z]", asr["text"])
                    and not _re.search(r"[\u3400-\u9fff]", asr["text"])
                    and (asr.get("routing") or {}).get("mode") != "acoustic_english"
                ):
                    decision = dict(
                        role="UNCERTAIN",
                        role_reason_zh="仅有拉丁字母转写，音频暂未支持英文解码，后续实播前缀独立复检。",
                        role_error=None,
                    )
                    record.update(
                        status="deferred_latin_without_acoustic_support",
                        model=None,
                        request=None,
                        elapsed_ms=0,
                    )
                elif not words:
                    decision = dict(role="UNCERTAIN", role_reason_zh="ASR 无新增可读词。", role_error=None)
                    record.update(status="no_lexical_content", model=None, request=None, elapsed_ms=0)
                elif key == self.last_key:
                    decision = dict(role="UNCERTAIN", role_reason_zh="转录未新增内容，不重复请求 LLM。", role_error=None)
                    record.update(status="unchanged_transcript", model=None, request=None, elapsed_ms=0)
                else:
                    self.last_key = key
                    self.submit_semantics(asr, record, context)
                    decision = dict(
                        role="UNCERTAIN",
                        role_reason_zh="新 ASR 前缀已进入异步 DeepSeek v20 判断，持续转写。",
                        role_error=None,
                    )
                record["observer_outcome"] = dict(
                    **decision,
                    classifier_result_used_for_observer_return=True,
                    elapsed_ms=(time.monotonic() - started) * 1000,
                )
                self.save_roles()
                return dict(
                    asr,
                    **decision,
                    version=sem20.VERSION,
                    role_backend=self.role_backend,
                    role_request_index=record["index"],
                    role_elapsed_ms=record.get("elapsed_ms", 0),
                    role_input_sha256=hashlib.sha256(asr["text"].encode()).hexdigest(),
                    prior_assistant_text=prior_text,
                    tail_flush=tail_flush,
                )
        except AuthCircuitOpenError:
            raise
        except Exception as exc:
            record.update(status="observer_error", observer_error=type(exc).__name__)
            record["observer_outcome"] = dict(
                role="UNCERTAIN",
                role_error=type(exc).__name__,
                classifier_result_used_for_observer_return=False,
                elapsed_ms=(time.monotonic() - started) * 1000,
            )
            self.save_roles()
            return dict(
                id=record.get("asr_request_id"),
                text=asr["text"] if asr else "",
                audio_samples=len(pcm) // 2,
                role="UNCERTAIN",
                role_error=type(exc).__name__,
                version=sem20.VERSION,
                role_backend=self.role_backend,
                role_request_index=record["index"],
                prior_assistant_text=prior_text,
                tail_flush=tail_flush,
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
                prior_text = context.get("prior_assistant_text") or ""
                tail_flush = bool(context.get("tail_flush", False))
                record["semantic_started_ms"] = self.stamp()
                record["prior_assistant_text"] = prior_text
                record["tail_flush"] = tail_flush
                result = await self.classify_prefix(
                    asr.get("semantic_prefix", asr["text"]),
                    prior_assistant_text=prior_text,
                    tail_flush=tail_flush,
                    record=record,
                    save=self.save_roles,
                    timeout=2.5,
                    breaker=self.auth_breaker,
                )
                record["semantic_completed_ms"] = self.stamp()
                record["observer_outcome"] = dict(**result, classifier_result_used_for_observer_return=True)
                if not self.closing and context["user_utterance_id"] not in self.accepted_users:
                    self.semantic_ready.append((
                        dict(
                            asr,
                            **result,
                            version=sem20.VERSION,
                            role_backend=self.role_backend,
                            role_request_index=record["index"],
                            role_elapsed_ms=record.get("elapsed_ms", 0),
                            asr_request_id=record.get("asr_request_id"),
                            asr_generation=record.get("asr_generation"),
                            asr_submitted_ms=record.get("asr_submitted_ms"),
                            asr_received_ms=record.get("asr_received_ms"),
                            semantic_completed_ms=record["semantic_completed_ms"],
                            prior_assistant_text=prior_text,
                            tail_flush=tail_flush,
                        ),
                        context,
                    ))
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
        text = asr.get("semantic_prefix", asr["text"])
        prior_text = context.get("prior_assistant_text") or ""
        tail_flush = bool(context.get("tail_flush", False))
        record["prior_assistant_text"] = prior_text
        record["tail_flush"] = tail_flush

        fixed = sem20.explicit_role(
            text,
            prior_assistant_text=prior_text,
            tail_flush=tail_flush,
        )
        if fixed is not None:
            now = self.stamp()
            record.update(
                semantic_enqueued_ms=now,
                semantic_started_ms=now,
                semantic_completed_ms=now,
                protocol=sem20.VERSION,
                status="completed",
                decision=dict(role=fixed),
                elapsed_ms=0.0,
                method="sync_prefix_act_guard_v20",
                input_prefix=text,
                prior_assistant_text=prior_text,
                tail_flush=tail_flush,
            )
            res = dict(role=fixed, role_reason_zh="v20 同步快路径守卫", role_error=None)
            record["observer_outcome"] = dict(**res, classifier_result_used_for_observer_return=True)
            if not self.closing and context["user_utterance_id"] not in self.accepted_users:
                self.semantic_ready.append((
                    dict(
                        asr,
                        **res,
                        version=sem20.VERSION,
                        role_backend=self.role_backend,
                        role_request_index=record["index"],
                        role_elapsed_ms=0.0,
                        asr_request_id=record.get("asr_request_id"),
                        asr_generation=record.get("asr_generation"),
                        asr_submitted_ms=record.get("asr_submitted_ms"),
                        asr_received_ms=record.get("asr_received_ms"),
                        semantic_completed_ms=now,
                        prior_assistant_text=prior_text,
                        tail_flush=tail_flush,
                    ),
                    context,
                ))
            self.save_roles()
            return
        # Inline v18 episode-coalescing queue + dispatch (NEVER call v18.ListenerV18.submit_semantics
        # by attribute lookup because install_v20_hooks() monkey-patches v18.ListenerV18 = ListenerV20!).
        record.setdefault("semantic_enqueued_ms", self.stamp())
        if self.closing or context["user_utterance_id"] in self.accepted_users:
            record.update(status="not_requested_after_yield_or_close")
            self.save_roles()
            return
        key = (context["user_utterance_id"], context["episode_id"])
        previous = self.pending_episodes.get(key)
        if previous:
            _, old, meta = previous
            rank = lambda rec, ctx: (
                ctx["heard_until_ms"],
                rec.get("asr_kind") == "secondary_crosscheck",
            )
            if rank(record, context) < rank(old, meta):
                record.update(status="superseded_within_episode")
                self.save_roles()
                return
            old.update(status="superseded_within_episode")
        self.pending_episodes[key] = (asr, record, context)
        record.update(status="waiting_episode_prefix")
        if len(self.pending_episodes) > 4:
            oldest = min(
                self.pending_episodes,
                key=lambda k: self.pending_episodes[k][2]["heard_until_ms"],
            )
            _, dropped, _ = self.pending_episodes.pop(oldest)
            dropped.update(status="dropped_pending_capacity")
        self.dispatch_pending()
        self.save_roles()


class ReactiveAudioInputsV20(v19.ReactiveAudioInputsV19):
    """Unified v20 reactive user simulator for BOTH USR and AST."""

    def __init__(self, port, scenario, listener=None):
        super().__init__(port, scenario, listener)
        self.policy.update(
            version="l23-v20-unified-causal-prefix",
            listener_role_policy=sem20.VERSION,
            listener_role_model=sem20.MODEL,
            listener_backend="deepseek-v20",
            min_gap_ms=MIN_GAP_MS,
            silent_wait_cap_ms=SILENT_WAIT_CAP_MS,
            quiet_after_ack_ms=QUIET_AFTER_ACK_MS,
            max_handoff_cap_ms=MAX_HANDOFF_CAP_MS,
            quiet_before_followup_ms=QUIET_BEFORE_FOLLOWUP_MS,
            listener_tail_flush_ms=LISTENER_TAIL_FLUSH_MS,
            listener_episode_gap_ms=LISTENER_EPISODE_GAP_MS,
            listener_min_prefix_ms=450,
            listener_step_ms=300,
            listener_closed_episode_min_prefix_ms=300,
            listener_poll_ms=150,
            listener_input_window_ms=7900,
            listener_role_request_timeout_ms=2500,
            turn0_tail_isolation=True,
            prior_episode_context_enabled=True,
            prior_episode_max_items=PRIOR_EPISODE_MAX_ITEMS,
            prior_episode_max_chars=PRIOR_EPISODE_MAX_CHARS,
        )
        # Turn-0 -> Turn-1 unified natural handoff state
        self.u0_end_ms: float | None = None
        self.u1_end_ms: float | None = None
        self.turn1_started: bool = False
        self.assistant_spoke_in_t0: bool = False
        self.turn0_isolated_assistant_uids: set[str] = set()
        self.handoff_info: dict | None = None

        # Same-turn prior episode transcripts per user utterance id
        self._episode_transcripts: dict[str, dict[int, str]] = {}
        self._episode_head_transcripts: dict[tuple[str, int], str] = {}
        self.prior_episode_texts: dict[str, list[str]] = {}

    def record_episode_transcript(
        self,
        user_uid: str,
        episode_id: int,
        text: str | None,
        *,
        prefix_truncated: bool = False,
    ) -> None:
        """Record latest non-empty transcript for `(user_uid, episode_id)` and refresh `prior_episode_texts`.

        Also retains the longest untruncated prefix of the current episode so that if the 7.9s
        sliding PCM window later chops off an initial conditional frame (e.g. '如果查询...'),
        `build_prior_assistant_text(..., include_current_episode_head=True)` preserves it.
        """
        clean = (text or "").strip()
        if not clean:
            return
        eid = int(episode_id)
        per_user = self._episode_transcripts.setdefault(user_uid, {})
        per_user[eid] = clean
        if not prefix_truncated:
            heads = getattr(self, "_episode_head_transcripts", None)
            if heads is None:
                heads = {}
                self._episode_head_transcripts = heads
            head_key = (user_uid, eid)
            prev_head = heads.get(head_key, "")
            if len(clean) >= len(prev_head):
                heads[head_key] = clean
        ordered = [per_user[k] for k in sorted(per_user) if per_user[k]]
        self.prior_episode_texts[user_uid] = ordered[-PRIOR_EPISODE_MAX_ITEMS:]

    def build_prior_assistant_text(
        self,
        user_uid: str,
        current_episode_id: int,
        *,
        include_current_episode_head: bool = False,
    ) -> str:
        """Build bounded read-only prior context from episodes `< current_episode_id` (plus untruncated head on >7.9s window slide)."""
        eid = int(current_episode_id)
        per_user = self._episode_transcripts.get(user_uid) or {}
        prior_items = [
            per_user[k]
            for k in sorted(per_user)
            if k < eid and per_user[k]
        ]
        if include_current_episode_head:
            cur_head = (getattr(self, "_episode_head_transcripts", None) or {}).get((user_uid, eid))
            if cur_head:
                prior_items.append(cur_head)
        if not prior_items:
            return ""
        joined = " ".join(prior_items[-PRIOR_EPISODE_MAX_ITEMS:]).strip()
        if len(joined) > PRIOR_EPISODE_MAX_CHARS:
            joined = joined[-PRIOR_EPISODE_MAX_CHARS:].lstrip()
        return joined

    def effective_net_deadline_ms(
        self,
        case_mode: str | None = None,
        base_net_ms: float | None = None,
        *,
        speech_renewals: int = 0,
    ) -> float | None:
        """Compute effective observation deadline once `u1_end_ms` is known."""
        if self.u1_end_ms is None:
            return None
        mode = case_mode or (self.scenario.get("v3_metadata") or {}).get("case_mode", "")
        net_override = base_net_ms if base_net_ms is not None else self.scenario.get("net_budget_ms")
        return compute_net_deadline_ms(
            self.u1_end_ms,
            mode,
            base_net_ms=net_override,
            speech_renewals=speech_renewals,
        )

    def _is_isolated_episode(self, episode: dict) -> bool:
        uids = episode.get("assistant_utterance_ids") or []
        return bool(uids) and all(u in self.turn0_isolated_assistant_uids for u in uids)

    def sync_floor_context(self):
        super().sync_floor_context()
        if self.turn0_isolated_assistant_uids and self.floor_episodes:
            kept = [ep for ep in self.floor_episodes if not self._is_isolated_episode(ep)]
            if len(kept) != len(self.floor_episodes):
                self.floor_episodes.clear()
                self.floor_episodes.extend(kept)

    def observe(self, event):
        if event["type"] != "playback.segment":
            return super().observe(event)

        asst_uid = event.get("utterance_id")
        if asst_uid in self.turn0_isolated_assistant_uids:
            # Keep detector state accurate, but completely isolate Turn-0 tail audio
            # from Turn-1 `heard` buffer and `floor_episodes`.
            ReactiveAudioInputs.observe(self, event)
            return

        super().observe(event)

        if self.u0_end_ms is not None and not self.turn1_started:
            last_v = self.detector.last_voice_end_ms
            if last_v is not None and last_v > self.u0_end_ms - TURN0_OVERLAP_MARGIN_MS:
                self.assistant_spoke_in_t0 = True

    def _uses_unified_handoff(self, turn: dict) -> bool:
        uid = turn.get("utterance_id")
        if uid != "user-1":
            return False
        after = turn.get("after")
        if after in ("user.turn.completed", "user.speech.end", None):
            return True
        return False

    async def inspect_floor(self, now, user_uid):
        self.sync_floor_context()
        if self.listener:
            while self.listener.semantic_ready:
                result, meta = self.listener.semantic_ready.pop(0)
                self.record_episode_transcript(
                    meta["user_utterance_id"],
                    meta["episode_id"],
                    result.get("text"),
                    prefix_truncated=bool(meta.get("prefix_truncated", False)),
                )
                ep = next((e for e in self.floor_episodes if e["id"] == meta["episode_id"]), None)
                if ep is not None:
                    ep["role"] = result.get("role")
                record = {
                    **meta,
                    **result,
                    "record_id": "semantic." + str(result["role_request_index"]),
                    "decision_ms": now,
                    "decision_latency_ms": now - meta["submitted_ms"],
                    "prior_assistant_text": meta.get("prior_assistant_text", ""),
                    "tail_flush": bool(meta.get("tail_flush", False)),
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
                            decision_source="causal_v20_local_Whisper_DeepSeek",
                            text=result["text"],
                            prior_assistant_text=meta.get("prior_assistant_text", ""),
                            tail_flush=bool(meta.get("tail_flush", False)),
                            **{
                                k: result[k]
                                for k in (
                                    "asr_request_id",
                                    "asr_generation",
                                    "asr_submitted_ms",
                                    "asr_received_ms",
                                    "semantic_completed_ms",
                                )
                                if k in result
                            },
                        )
                    await self.emit(dict(
                        type="listener.measurement_limitation",
                        t_ms=now,
                        reason="semantic_result_expired",
                        age_ms=age,
                        listener_record_id=record["record_id"],
                    ))

        if self.listener_job and self.listener_job.done():
            result, meta = self.listener_job.result()
            self.listener_job = None
            self.record_episode_transcript(
                meta["user_utterance_id"],
                meta["episode_id"],
                result.get("text"),
                prefix_truncated=bool(meta.get("prefix_truncated", False)),
            )
            record = {
                **meta,
                **result,
                "decision_ms": now,
                "decision_latency_ms": now - meta["submitted_ms"],
                "prior_assistant_text": meta.get("prior_assistant_text", ""),
                "tail_flush": bool(meta.get("tail_flush", False)),
            }
            self.listener_records.append(record)
            await self.emit(dict(type="listener.decision", t_ms=now, **record))
            if self.listener and self.listener.semantic_ready:
                return await self.inspect_floor(now, user_uid)
        if self.listener_job:
            return None

        while self.floor_episodes:
            episode = self.floor_episodes[0]
            if self._is_isolated_episode(episode):
                self.floor_episodes.popleft()
                continue
            start = episode["start"]
            last = (
                min(now, episode["voice_end_ms"], self.heard[-1][1])
                if self.heard
                else min(now, episode["voice_end_ms"])
            )
            closed = len(self.floor_episodes) > 1 or now - last > self.policy["listener_episode_gap_ms"]
            tail_ready = now - last >= self.policy.get("listener_tail_flush_ms", LISTENER_TAIL_FLUSH_MS)
            previous = episode["submitted_until_ms"]
            need_tail_flush_recheck = (
                tail_ready
                and not episode.get("submitted_tail_flush", False)
                and episode.get("role") in (None, "UNCERTAIN")
            )
            if previous is not None and last <= previous + 0.001 and not need_tail_flush_recheck:
                if closed:
                    self.floor_episodes.popleft()
                    continue
                return None
            age = now - last
            if age > self.policy["listener_max_result_age_ms"]:
                await self.emit(dict(
                    type="listener.measurement_limitation",
                    t_ms=now,
                    reason="unclassified_heard_tail_expired",
                    episode_id=episode["id"],
                    user_utterance_id=user_uid,
                    episode_start_ms=start,
                    last_voice_end_ms=last,
                    previous_heard_until_ms=previous,
                    age_ms=age,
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
                        type="listener.measurement_limitation",
                        t_ms=now,
                        reason="voice_episode_below_minimum_prefix",
                        episode_id=episode["id"],
                        user_utterance_id=user_uid,
                        episode_start_ms=start,
                        last_voice_end_ms=last,
                    ))
                    self.floor_episodes.popleft()
                    continue
                return None
            if now - self.last_request_ms < self.policy["listener_poll_ms"]:
                return None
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
                    type="listener.measurement_limitation",
                    t_ms=now,
                    reason="heard_tail_pcm_unavailable",
                    episode_id=episode["id"],
                    user_utterance_id=user_uid,
                    last_voice_end_ms=last,
                ))
                self.floor_episodes.popleft()
                continue
            source_spans = [
                dict(
                    utterance_id=s["utterance_id"],
                    start_ms=max(prefix_start, s["start_ms"]),
                    end_ms=min(heard_end, s["end_ms"]),
                )
                for s in episode["source_spans"]
                if s["end_ms"] > prefix_start and s["start_ms"] < heard_end
            ]
            source_ids = list(dict.fromkeys(s["utterance_id"] for s in source_spans))
            prefix_truncated = prefix_start > desired_start + 1
            prior_text = self.build_prior_assistant_text(
                user_uid,
                episode["id"],
                include_current_episode_head=prefix_truncated,
            )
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
                tail_flush=bool(tail_ready),
                prior_assistant_text=prior_text,
                previous_heard_until_ms=previous,
                prefix_start_ms=prefix_start,
                prefix_truncated=prefix_truncated,
            )

            async def request(pcm=pcm, meta=meta):
                value = await self.listener.recognize_prefix(pcm, meta)
                return value, meta

            self.listener_job = asyncio.create_task(request())
            self.last_request_ms = now
            episode["submitted_until_ms"] = heard_end
            if tail_ready:
                episode["submitted_tail_flush"] = True
            return None
        return None

    async def __aiter__(self):
        if self.clock is None or self.publish is None:
            raise RuntimeError("Clock/publisher missing")
        pending = list(self.turns)
        active = None
        opened = None
        paused = False
        pause_id = 0
        deferred = set()

        async def close_span(now, reason):
            nonlocal opened
            if opened is None:
                return
            uid = active["utterance_id"]
            if uid == "user-1" and self.u1_end_ms is None:
                self.u1_end_ms = now
            await self.emit(dict(
                type="user.speech.end",
                t_ms=now,
                utterance_id=uid,
                intent_version=active.get("intent_version"),
                reason=reason,
            ))
            await self.emit(dict(
                type="user.speech",
                t_ms=opened,
                end_ms=now,
                utterance_id=uid,
                intent_version=active.get("intent_version"),
                source_sample_start=0,
                source_sample_end=active["offset"] // 2,
                evidence="reactive_causal_capture",
            ))
            opened = None

        async def activate_turn(now, planned_start, handoff_reason=None):
            nonlocal active, paused
            active = pending.pop(0)
            active["offset"] = 0
            active["voiced_ms"] = 0
            active["voice_started"] = False
            paused = False
            self.episode = None
            self.active_user_start = None
            uid = active["utterance_id"]
            if uid == "user-1":
                self.turn1_started = True
            self.turn_records[uid] = dict(
                source_samples=len(active["pcm"]) // 2,
                captured_samples=0,
                planned_start_ms=planned_start,
                uninterrupted_end_ms=planned_start + len(active["pcm"]) / 32,
                natural_completion_ms=None,
                actual_voiced_start_ms=None,
                **({"handoff_reason": handoff_reason} if handoff_reason else {}),
            )
            await self.emit(dict(type="user.turn.planned", t_ms=now, utterance_id=uid, **self.turn_records[uid]))

        for frame_index in range(math.ceil(self.scenario["delivery_deadline_ms"] / self.frame_ms)):
            start = frame_index * self.frame_ms
            if start + self.frame_ms >= self.scenario["delivery_deadline_ms"]:
                break
            await self.clock.sleep_until(start)
            pcm = bytearray()
            spans = []
            frame_uid = None
            for sub in range(0, self.frame_ms, 20):
                sub_start = start + sub
                await self.clock.sleep_until(sub_start)
                now = self.clock.now_ms()

                if active is None and pending and frame_uid is None:
                    turn = pending[0]
                    uid = turn["utterance_id"]
                    if self._uses_unified_handoff(turn):
                        if self.u0_end_ms is not None:
                            last_voice = self.detector.last_voice_end_ms
                            if last_voice is not None and last_voice > self.u0_end_ms - TURN0_OVERLAP_MARGIN_MS:
                                self.assistant_spoke_in_t0 = True
                            should_start, handoff_reason = compute_handoff_decision(
                                now,
                                self.u0_end_ms,
                                self.assistant_spoke_in_t0,
                                last_voice,
                                min_gap_ms=self.policy["min_gap_ms"],
                                silent_wait_cap_ms=self.policy["silent_wait_cap_ms"],
                                quiet_after_ack_ms=self.policy["quiet_after_ack_ms"],
                                max_handoff_cap_ms=self.policy["max_handoff_cap_ms"],
                            )
                            if not should_start:
                                if handoff_reason == "waiting_quiet_after_ack" and uid not in deferred:
                                    deferred.add(uid)
                                    await self.emit(dict(
                                        type="user.turn.deferred",
                                        t_ms=now,
                                        utterance_id=uid,
                                        reason="existing_assistant_speech; waiting_quiet_after_ack",
                                        sent_samples=0,
                                    ))
                            else:
                                if handoff_reason == "forced_handoff_cap":
                                    active_asst_uid = self.detector.confirmed_uid
                                    if active_asst_uid:
                                        self.turn0_isolated_assistant_uids.add(active_asst_uid)
                                    if (
                                        self.detector.uid
                                        and self.detector.last_voice_end_ms is not None
                                        and (now - self.detector.last_voice_end_ms) < self.policy["quiet_after_ack_ms"]
                                    ):
                                        self.turn0_isolated_assistant_uids.add(self.detector.uid)
                                    cur_pb = getattr(self.port, "current_playback", None)
                                    if isinstance(cur_pb, dict) and cur_pb.get("utterance_id"):
                                        self.turn0_isolated_assistant_uids.add(cur_pb["utterance_id"])
                                    await self.emit({
                                        "type": "user.turn.forced_handoff",
                                        "t_ms": now,
                                        "utterance_id": uid,
                                        "u0_end_ms": self.u0_end_ms,
                                        "active_assistant_utterance_id": active_asst_uid,
                                        "isolated_assistant_utterance_ids": sorted(self.turn0_isolated_assistant_uids),
                                    })
                                self.handoff_info = {
                                    "utterance_id": uid,
                                    "t_ms": now,
                                    "u0_end_ms": self.u0_end_ms,
                                    "reason": handoff_reason,
                                    "assistant_spoke_in_t0": self.assistant_spoke_in_t0,
                                    "last_voice_end_ms": last_voice,
                                    "isolated_assistant_utterance_ids": sorted(self.turn0_isolated_assistant_uids),
                                }
                                await activate_turn(now, sub_start, handoff_reason=handoff_reason)
                    else:
                        when = self.followup_start(turn, sub_start)
                        last_voice = self.detector.last_voice_end_ms
                        quiet = (
                            last_voice is None
                            or (now - last_voice) >= self.policy["quiet_before_followup_ms"]
                        )
                        ready = when is not None and sub_start >= when
                        if ready and uid != "user-0" and not quiet:
                            if uid not in deferred:
                                deferred.add(uid)
                                await self.emit(dict(
                                    type="user.turn.deferred",
                                    t_ms=now,
                                    utterance_id=uid,
                                    reason="existing_assistant_speech; user has not started",
                                    sent_samples=0,
                                ))
                        elif ready:
                            await activate_turn(now, sub_start)

                if active:
                    uid = active["utterance_id"]
                    reactive = uid in self.policy["reactive_utterance_ids"]
                    if reactive and active["voice_started"] and not paused:
                        decision = await self.inspect_floor(now, uid)
                        if decision:
                            await close_span(now, "yield_to_assistant")
                            paused = True
                            pause_id += 1
                            await self.emit(dict(
                                type="user.paused",
                                t_ms=now,
                                utterance_id=uid,
                                pause_id=pause_id,
                                reason="audible_assistant_pcm",
                                assistant_utterance_id=self.detector.confirmed_uid,
                                assistant_voice_start_ms=decision["claim_start_ms"],
                                detected_at_ms=now,
                                source_sample_offset=active["offset"] // 2,
                                remaining_samples=(len(active["pcm"]) - active["offset"]) // 2,
                                planned_uninterrupted_end_ms=self.turn_records[uid]["uninterrupted_end_ms"],
                                detector="causal_independent_ASR_floor_claim",
                                **decision,
                            ))
                    if not paused:
                        if opened is None:
                            opened = now
                            await self.emit(dict(
                                type="user.speech.start",
                                t_ms=now,
                                utterance_id=uid,
                                intent_version=active.get("intent_version"),
                                source_sample_offset=0,
                                evidence="actual_captured_source_start; voiced onset separately recorded",
                            ))
                        before = active["offset"]
                        part = active["pcm"][before : before + 640]
                        active["offset"] += len(part)
                        pcm.extend(part.ljust(640, b"\0"))
                        frame_uid = uid
                        if part and audioop.rms(part, 2) >= self.policy["rms_threshold_pcm16"]:
                            active["voiced_ms"] += len(part) / 32
                            intervals = self.voiced_intervals.setdefault(uid, [])
                            if intervals and abs(intervals[-1][1] - sub_start) < 1:
                                intervals[-1][1] = sub_start + len(part) / 32
                            else:
                                intervals.append([sub_start, sub_start + len(part) / 32])
                            if not active["voice_started"] and active["voiced_ms"] >= self.policy["min_user_voiced_ms"]:
                                active["voice_started"] = True
                                voice_start = intervals[0][0]
                                self.active_user_start = voice_start
                                self.turn_records[uid]["actual_voiced_start_ms"] = voice_start
                                await self.clock.sleep_until(sub_start + len(part) / 32)
                                await self.emit(dict(
                                    type="user.voice.start",
                                    t_ms=self.clock.now_ms(),
                                    utterance_id=uid,
                                    first_voiced_ms=voice_start,
                                    voiced_ms=active["voiced_ms"],
                                    evidence="actual source PCM energy; causal100ms confirmation",
                                ))
                        spans.append(dict(
                            utterance_id=uid,
                            frame_sample_start=sub * 16,
                            source_sample_start=before // 2,
                            source_sample_end=active["offset"] // 2,
                            capture_start_ms=sub_start,
                            capture_end_ms=sub_start + len(part) / 32,
                        ))
                        self.turn_records[uid]["captured_samples"] = active["offset"] // 2
                        if active["offset"] == len(active["pcm"]):
                            end = sub_start + len(part) / 32
                            await self.clock.sleep_until(end)
                            completed_now = self.clock.now_ms()
                            await close_span(completed_now, "natural_completion")
                            self.turn_records[uid]["natural_completion_ms"] = completed_now
                            if uid == "user-0":
                                self.u0_end_ms = completed_now
                                if (
                                    self.detector.last_voice_end_ms is not None
                                    and self.detector.last_voice_end_ms > completed_now - TURN0_OVERLAP_MARGIN_MS
                                ):
                                    self.assistant_spoke_in_t0 = True
                            elif uid == "user-1":
                                self.u1_end_ms = completed_now
                            await self.emit(dict(
                                type="user.turn.completed",
                                t_ms=completed_now,
                                utterance_id=uid,
                                source_samples=active["offset"] // 2,
                            ))
                            active = None
                        continue
                pcm.extend(bytes(640))
            await self.clock.sleep_until(start + self.frame_ms)
            assert len(pcm) == self.frame_ms * 32
            yield dict(
                t_ms=start + self.frame_ms,
                sample_rate=16000,
                pcm=bytes(pcm),
                utterance_id=frame_uid,
                capture_managed=True,
                capture_start_ms=start,
                capture_end_ms=start + self.frame_ms,
                source_spans=spans,
            )
        if active and opened is not None:
            await close_span(self.clock.now_ms(), "observation_end")

    def diagnostics(self, now):
        # Drain semantic_ready safely with dict-merge literal before calling super().diagnostics(now),
        # avoiding v18.diagnostics()'s `dict(**meta, **result)` TypeError when both contain
        # `prior_assistant_text` / `tail_flush`.
        if self.listener:
            while self.listener.semantic_ready:
                result, meta = self.listener.semantic_ready.pop(0)
                self.listener_records.append({
                    **meta,
                    **result,
                    "decision_ms": None,
                    "observed_at_diagnostics_ms": now,
                    "applied": False,
                    "not_applied_reason": "user_no_longer_active_or_observation_ended",
                })
        summary = super().diagnostics(now)
        if summary and isinstance(summary[-1], dict):
            summary[-1]["handoff_info"] = self.handoff_info
            summary[-1]["turn0_isolated_assistant_uids"] = sorted(self.turn0_isolated_assistant_uids)
            summary[-1]["prior_episode_texts"] = dict(self.prior_episode_texts)
            summary[-1]["u0_end_ms"] = self.u0_end_ms
            summary[-1]["u1_end_ms"] = self.u1_end_ms
        return summary
