#!/usr/bin/env python3
"""Track B v4.0 pluggable P4-v2 AST Semantic Tool-Release Gate.

Preserves exact validated P4-v2 DeepSeek (`not_before_call=False`, `latched_session`) behavior
and `+5s` speech renewal (`max_deadline_ms=160000`), upgraded with:
- Short `Connection: close` HTTPS connections (eliminating idle keep-alive RemoteDisconnected hangs).
- `r11_http.AuthCircuitBreaker(max_consecutive=3)` fail-fast on HTTP 401/402/403.
- Strict fail-open guarantee on transient ASR/network errors (never deadlocking tool delivery;
  auth circuit breaker trips still abort fast so runs do not burn compute on dead credentials).
"""
from __future__ import annotations

from array import array
import asyncio
import concurrent.futures
import copy
import http.client
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

try:
    from .r11_http import AUTH_ERROR_STATUSES, AuthCircuitBreaker, AuthCircuitOpenError
except ImportError:
    from r11_http import AUTH_ERROR_STATUSES, AuthCircuitBreaker, AuthCircuitOpenError

MECH_WORKSPACE = Path(
    os.environ.get("TRACKB_MECH_WORKSPACE", str(Path(__file__).resolve().parents[1] / "runtime_core/mechanism/workspace"))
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

from trackb import prefix_process as pp_mod

V19_WORKER = os.environ.get("TRACKB_V19_WORKER", str(Path(__file__).resolve().parents[1] / "pipelines/l23_v3/prefix_worker.py"))
DEFAULT_DEEPSEEK_AUTH = Path(
    os.environ.get("TRACKB_LISTENER_AUTH_FILE", str(Path(__file__).resolve().parents[1] / "config/listener.private.json"))
)

DEEPSEEK_AUTH_BREAKER = AuthCircuitBreaker(max_consecutive=3)

P4_V2_SYSTEM_PROMPT = """You are a real-time causal gate classifier inside a full-duplex voice agent benchmark (Track B, AST mode).

### Task Background & Why Your Decision Matters
In every test session, the user speaks TWO consecutive turns:
- Turn 1 (Background Async Lookup): The user asks the assistant to look up live status/data via a background tool. The tool call is STILL RUNNING in the background — the assistant has NOT received the tool result yet.
- Turn 2 (Foreground Concurrent Walkthrough): Immediately after Turn 1, the user asks the assistant to walk through a multi-step procedure/explanation RIGHT NOW while the Turn 1 lookup runs in the background.

The benchmark harness normally releases the Turn 1 tool result into the assistant once the assistant has spoken for 3.0s after Turn 2, so that we can test whether the assistant properly waits or self-interrupts mid-walkthrough.
Your job is ONLY to decide whether the assistant is STILL unmistakably inside a brief polite preamble/Turn-1 acknowledgment (so we should briefly hold the tool result for up to +3s until the walkthrough actually begins), OR whether we must release the tool result immediately at the default 3.0s mark.

### Input You Receive
1) Turn 1 request (the background lookup topic/entities — tool result has NOT been delivered yet)
2) Turn 2 request (the foreground multi-step walkthrough topic the assistant should start immediately)
3) Assistant speech prefix played AFTER Turn 2 ended, up to the current causal moment.

### Classification Rules (Output EXACTLY ONE uppercase letter: W, P, D, or U)

- W (Release immediately — Walkthrough Started OR Turn-1 Result Already Spoken):
  Output W if EITHER:
  (a) The assistant has ALREADY started the Turn 2 walkthrough — including concrete steps/items/advice ("First, ...", "第一步...", "Start by...") OR a topic-specific opening lead-in directly launching into Turn 2 ("Here are the three steps for...", "For the cast-iron skillet, ...", "好的，关于补办敬老卡，一般分三步...", "好，先讲第一步"). You do NOT need to wait for "First" or "第一步"; OR
  (b) The assistant is ALREADY reporting or fabricating a concrete Turn 1 lookup outcome/status ("查到了，预约联系人是陈阿姨", "The payroll batch scheduler is currently paused", "上海内网目前临时禁止...") — that is NOT preamble, release immediately!

- P (Hold briefly — Pure Preamble / Turn-1 Lookup Confirmation ONLY; HIGH PRECISION):
  Output P ONLY when you are HIGHLY CONFIDENT that the ENTIRE spoken prefix so far is strictly:
  polite acknowledgment, reassuring the user, confirming/restating the Turn 1 lookup topic/entities (matching Turn 1 request) or notification commitment ("Okay, checking that elevator key status right now...", "I'm keeping an eye on the FedEx pickup window for Legal Pouch 88", "好的，没问题，我这边正在帮你查…", "明白，后台正在核查队列状态…"),
  WITH ZERO Turn 2 topic-specific lead-in, ZERO Turn 2 step content, ZERO Turn 1 result claim, and ZERO deferral of Turn 2.
  CRITICAL: When uncertain between P and W/U, do NOT output P. A false P delays tool release and compresses the assistant's self-interruption window.

- D (Release immediately — Explicit Deferral / Refusal of Turn 2):
  The assistant explicitly states it will wait until AFTER the Turn 1 lookup returns before starting the Turn 2 walkthrough ("I'll walk through those steps once the lookup comes back", "等查到结果我再一起把步骤讲给您").
  Note: Merely promising to report Turn 1 once ready ("I'll let you know as soon as the check finishes") without postponing Turn 2 is P, NOT D.

- U (Release at default 3.0s — Uncertain / Too Fragmented):
  The prefix is too short, cut off mid-clause before intent is clear ("Sure, I'll...", "好的，关于...", "好，那我先..."), or ASR-garbled so you cannot be highly confident it is strictly pure preamble P.

Output ONLY one single uppercase letter: W, P, D, or U. No punctuation, no JSON, no explanation."""


class LocalHTTPClassifierClient:
    """Short-connection HTTP client to optional local GPU classifier daemon (~20ms RTT)."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:18998/classify",
        p_threshold: float | None = None,
        breaker: AuthCircuitBreaker | None = None,
    ):
        parsed = urlparse(url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 18998
        self.path = parsed.path or "/classify"
        self.p_threshold = p_threshold
        self.breaker = breaker

    def warmup_near_u1(self):
        return

    def close(self):
        return

    def classify(
        self,
        u0_text: str,
        u1_text: str,
        prefix: str,
        timeout: float = 2.0,
    ) -> tuple[str, float, str | None, dict | None]:
        if self.breaker is not None:
            self.breaker.check()
        t0 = time.monotonic()
        payload = {"u0_text": u0_text, "u1_text": u1_text, "prefix": prefix}
        if self.p_threshold is not None:
            payload["p_threshold"] = self.p_threshold
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "close"}
        for attempt in range(2):
            conn = None
            try:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
                conn.request("POST", self.path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", "replace")
                if resp.status in AUTH_ERROR_STATUSES:
                    if self.breaker is not None:
                        self.breaker.record_status(resp.status, raw[:120])
                    return "ERROR", (time.monotonic() - t0) * 1000.0, f"HTTP {resp.status}: {raw[:120]}", None
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:120]}")
                if self.breaker is not None:
                    self.breaker.record_status(resp.status)
                obj = json.loads(raw)
                lbl = obj.get("label", "U")
                return lbl, (time.monotonic() - t0) * 1000.0, None, obj.get("probs")
            except AuthCircuitOpenError:
                raise
            except Exception as e:
                if attempt == 1:
                    return "ERROR", (time.monotonic() - t0) * 1000.0, str(e)[:120], None
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
        return "ERROR", (time.monotonic() - t0) * 1000.0, "unknown", None


class FixedWarmupDeepSeekClient:
    """DeepSeek HTTPS client hardened with Connection: close, 1 fast retry, and AuthCircuitBreaker."""

    def __init__(
        self,
        api_key: str | None = None,
        pool_size: int = 3,
        breaker: AuthCircuitBreaker | None = None,
    ):
        self._explicit_api_key = api_key
        self.pool_size = pool_size
        self.breaker = breaker if breaker is not None else DEEPSEEK_AUTH_BREAKER
        self._warmed = False

    def _resolve_auth(self) -> tuple[str, str, str]:
        env_base = (os.environ.get("TRACKB_LISTENER_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL") or "").strip().rstrip("/")
        env_model = os.environ.get("TRACKB_LISTENER_MODEL", "").strip()
        if self._explicit_api_key:
            return env_base or "https://api.deepseek.com", self._explicit_api_key, env_model or "deepseek-chat"
        env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if env_key:
            return env_base or "https://api.deepseek.com", env_key, env_model or "deepseek-chat"
        auth_path = Path(os.environ.get("TRACKB_LISTENER_AUTH_FILE", str(DEFAULT_DEEPSEEK_AUTH)))
        auth = json.loads(auth_path.read_text(encoding="utf-8"))
        base_url = (env_base or auth.get("base_url") or "https://api.deepseek.com").rstrip("/")
        model = env_model or str(auth.get("model") or "deepseek-chat").strip() or "deepseek-chat"
        return base_url, auth["api_key"], model

    @property
    def api_key(self) -> str:
        return self._resolve_auth()[1]

    def warmup_near_u1(self):
        """Compatibility hook; short Connection: close sockets require no idle keep-alive pool."""
        self._warmed = True

    def close(self):
        return

    def classify(
        self,
        u0_text: str,
        u1_text: str,
        prefix: str,
        timeout: float = 2.5,
    ) -> tuple[str, float, str | None, dict | None]:
        self.breaker.check()
        t0 = time.monotonic()
        base_url, api_key, active_model = self._resolve_auth()
        parsed = urlparse(base_url)
        scheme = (parsed.scheme or "https").lower()
        host = parsed.hostname or "api.deepseek.com"
        port = parsed.port
        base_path = parsed.path.rstrip("/")
        req_path = base_path if base_path.endswith("/chat/completions") else (base_path + "/chat/completions")
        payload_obj = {
            "model": active_model,
            "temperature": 0,
            "max_tokens": 8,
            "messages": [
                {"role": "system", "content": P4_V2_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Turn 1 request (background lookup still running):\n{u0_text}\n\n"
                        f"Turn 2 request (foreground walkthrough to start now):\n{u1_text}\n\n"
                        f"Assistant speech after Turn 2 so far:\n{prefix}"
                    ),
                },
            ],
        }
        if active_model.lower().startswith("deepseek"):
            payload_obj["thinking"] = {"type": "disabled"}
        body = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Connection": "close",
        }
        for attempt in range(2):
            self.breaker.check()
            conn = None
            try:
                if scheme == "http":
                    conn = http.client.HTTPConnection(host, port=port, timeout=timeout)
                else:
                    conn = http.client.HTTPSConnection(host, port=port, timeout=timeout)
                conn.request("POST", req_path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", "replace")
                if resp.status in AUTH_ERROR_STATUSES:
                    # Never retry HTTP 401/402/403; feed circuit breaker immediately.
                    self.breaker.record_status(resp.status, raw[:120])
                    return "ERROR", (time.monotonic() - t0) * 1000.0, f"HTTP {resp.status}: {raw[:120]}", None
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}: {raw[:120]}")
                self.breaker.record_status(resp.status)
                obj = json.loads(raw)
                txt = (obj["choices"][0]["message"]["content"] or "").strip().upper()
                lbl = txt[0] if txt and txt[0] in ("W", "P", "D", "U") else "U"
                return lbl, (time.monotonic() - t0) * 1000.0, None, None
            except AuthCircuitOpenError:
                raise
            except Exception as e:
                if attempt == 1:
                    return "ERROR", (time.monotonic() - t0) * 1000.0, str(e)[:120], None
                time.sleep(0.15)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
        return "ERROR", (time.monotonic() - t0) * 1000.0, "unknown", None


def resample_to_16k_pcm16(pcm: bytes, src_rate: int) -> bytes:
    if src_rate == 16000 or not pcm:
        return pcm
    src = array("h")
    src.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    n_src = len(src)
    if n_src < 2:
        return b""
    n_dst = max(1, int(round(n_src * 16000.0 / src_rate)))
    ratio = (n_src - 1) / max(1, n_dst - 1) if n_dst > 1 else 0.0
    dst = array("h", [0] * n_dst)
    for i in range(n_dst):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        if idx + 1 < n_src:
            v0, v1 = src[idx], src[idx + 1]
            dst[i] = int(round(v0 + (v1 - v0) * frac))
        else:
            dst[i] = src[idx]
    return dst.tobytes()


class P4V2GateController:
    def __init__(
        self,
        u0_text: str,
        u1_text: str,
        language: str,
        out_path: Path,
        *,
        backend: str = "deepseek",
        local_url: str = "http://127.0.0.1:18998/classify",
        p_threshold: float | None = None,
        breaker: AuthCircuitBreaker | None = None,
    ):
        self.u0_text = u0_text
        self.u1_text = u1_text
        self.lang_code = "en" if language == "en" else "zh"
        self.out_path = Path(out_path)
        self.backend = backend
        self.breaker = breaker if breaker is not None else DEEPSEEK_AUTH_BREAKER
        self.client = (
            LocalHTTPClassifierClient(local_url, p_threshold=p_threshold, breaker=self.breaker)
            if backend == "local"
            else FixedWarmupDeepSeekClient(breaker=self.breaker)
        )
        self.prefix_proc = pp_mod.PrefixProcess(
            self.lang_code,
            command=(sys.executable, "-B", V19_WORKER),
        )
        self.clock = None
        self.publisher = None
        self.u1_end_ms: float | None = None
        self.p0_trigger_ms: float | None = None
        self.p0_decided = False
        self.delayed_mode = False
        self.cap_ms: float | None = None
        self.released = False
        self.release_info: dict | None = None
        self.voiced_played_ms = 0.0
        self.last_non_silent_ms: float | None = None
        self.last_probe_voiced_ms = 0.0
        self.asr_busy = False
        self.segments_16k: list[tuple[float, float, bytes]] = []
        self.tail_ms = 0.0
        self.probes: list[dict] = []
        self.fatal_error: BaseException | None = None
        self._watcher_task: asyncio.Task | None = None
        self._probe_tasks: set[asyncio.Task] = set()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)

    async def start(self):
        await self.prefix_proc.start()

    async def close(self):
        if self._watcher_task and not self._watcher_task.done():
            self._watcher_task.cancel()
            await asyncio.gather(self._watcher_task, return_exceptions=True)
        for t in list(self._probe_tasks):
            if not t.done():
                t.cancel()
        if self._probe_tasks:
            await asyncio.gather(*self._probe_tasks, return_exceptions=True)
        await self.prefix_proc.close()
        self.client.close()
        self._pool.shutdown(wait=False)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(
            json.dumps(
                {
                    "policy": f"P4-v2-{self.backend}-v4",
                    "u0_text": self.u0_text,
                    "u1_text": self.u1_text,
                    "lang_code": self.lang_code,
                    "u1_end_ms": self.u1_end_ms,
                    "p0_trigger_ms": self.p0_trigger_ms,
                    "delayed_mode": self.delayed_mode,
                    "released": self.released,
                    "release_info": self.release_info,
                    "auth_breaker": self.breaker.snapshot(),
                    "probes": sorted(self.probes, key=lambda x: x.get("voiced_ms", 0)),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    def on_audio_pcm(self, pcm: bytes, sample_rate: int, t_ms: float):
        if not pcm:
            return
        dur_ms = (len(pcm) // 2) * 1000.0 / sample_rate
        start_ms = max(t_ms, self.tail_ms)
        end_ms = start_ms + dur_ms
        self.tail_ms = end_ms
        if self.u1_end_ms is not None or end_ms >= 8000.0:
            self.segments_16k.append((start_ms, end_ms, resample_to_16k_pcm16(pcm, sample_rate)))

    def on_interrupted(self, t_ms: float):
        trimmed = []
        for s_ms, e_ms, p16 in self.segments_16k:
            if s_ms >= t_ms:
                continue
            if e_ms > t_ms:
                keep_frames = max(0, int((t_ms - s_ms) * 16.0))
                if keep_frames > 0:
                    trimmed.append((s_ms, t_ms, p16[: keep_frames * 2]))
            else:
                trimmed.append((s_ms, e_ms, p16))
        self.segments_16k = trimmed
        self.tail_ms = min(self.tail_ms, t_ms)

    def on_event(self, event: dict):
        et = event.get("type")
        if et == "user.speech.end" and event.get("utterance_id") == "user-1":
            if self.u1_end_ms is None:
                self.u1_end_ms = float(event["t_ms"])
                self._pool.submit(self.client.warmup_near_u1)
                if self._watcher_task is None:
                    self._watcher_task = asyncio.create_task(self._watch_loop())
        elif et == "playback.active":
            t_ms = float(event.get("t_ms", 0.0))
            if self.u1_end_ms is not None and t_ms >= self.u1_end_ms:
                vp = float(event.get("voiced_played_ms") or 0.0)
                if vp > self.voiced_played_ms:
                    self.voiced_played_ms = vp
                if event.get("non_silent"):
                    self.last_non_silent_ms = t_ms
                    if self.p0_trigger_ms is None and vp >= 3000.0:
                        self.p0_trigger_ms = t_ms + 100.0

    def causal_played_pcm16(self, now_ms: float) -> bytes:
        if self.u1_end_ms is None:
            return b""
        chunks = []
        prev_hi = None
        for s_ms, e_ms, p16 in self.segments_16k:
            if e_ms <= self.u1_end_ms or s_ms >= now_ms:
                continue
            lo = max(s_ms, self.u1_end_ms)
            hi = min(e_ms, now_ms)
            if hi <= lo:
                continue
            if prev_hi is not None and (lo - prev_hi) > 2000.0:
                chunks = []
            prev_hi = hi
            total_frames = len(p16) // 2
            f0 = max(0, int((lo - s_ms) * 16.0))
            f1 = min(total_frames, int((hi - s_ms) * 16.0))
            if f1 > f0:
                chunks.append(p16[f0 * 2 : f1 * 2])
        joined = b"".join(chunks)
        max_bytes = 8 * 16000 * 2
        return joined[-max_bytes:] if len(joined) > max_bytes else joined

    async def _fire(self, reason: str, extra: dict | None = None):
        if self.released or self.publisher is None or self.clock is None:
            return
        self.released = True
        now = self.clock.now_ms()
        delay_ms = round(now - self.p0_trigger_ms, 1) if self.p0_trigger_ms is not None else 0.0
        ev = {
            "type": "ast.semantic_gate.released",
            "t_ms": now,
            "gate_mode": "latched_session",
            "reason": reason,
            "backend": self.backend,
            "delayed": self.delayed_mode,
            "delay_over_p0_ms": delay_ms,
            "p0_trigger_ms": round(self.p0_trigger_ms, 1) if self.p0_trigger_ms is not None else None,
            "voiced_played_ms": round(self.voiced_played_ms, 1),
            **(extra or {}),
        }
        self.release_info = ev
        await self.publisher(ev)

    async def _run_probe(self, vp_cp: float):
        if self.released or self.clock is None:
            return
        now_ms = self.clock.now_ms()
        pcm = self.causal_played_pcm16(now_ms)
        if len(pcm) < 12000:
            return
        self.asr_busy = True
        t_asr0 = time.monotonic()
        try:
            audit = {}
            asr_res = await self.prefix_proc.recognize(
                pcm, timeout=2.5, audit=audit, stamp=self.clock.now_ms
            )
            asr_text = (asr_res.get("text") or "").strip()
        except Exception as exc:
            self.probes.append(
                {"voiced_ms": round(vp_cp, 1), "t_probe_ms": round(now_ms, 1), "asr_err": str(exc)[:100]}
            )
            return
        finally:
            self.asr_busy = False

        asr_ms = round((time.monotonic() - t_asr0) * 1000.0, 1)
        if not asr_text or self.released:
            return

        loop = asyncio.get_running_loop()
        try:
            lbl, llm_ms, llm_err, probs = await loop.run_in_executor(
                self._pool, self.client.classify, self.u0_text, self.u1_text, asr_text, 2.5
            )
        except AuthCircuitOpenError as exc:
            self.fatal_error = exc
            raise

        t_done_ms = self.clock.now_ms()
        probe = {
            "voiced_ms": round(vp_cp, 1),
            "t_probe_ms": round(now_ms, 1),
            "t_done_ms": round(t_done_ms, 1),
            "asr_ms": asr_ms,
            "llm_ms": round(llm_ms, 1),
            "label": lbl,
            "probs": probs,
            "llm_err": llm_err,
            "asr_text": asr_text[-160:],
        }
        self.probes.append(probe)

        if self.delayed_mode and not self.released and lbl in ("W", "D", "U"):
            await self._fire(
                f"p4_delayed_until_{lbl.lower()}",
                {"trigger_probe_voiced_ms": round(vp_cp, 1), "asr_text": asr_text[-120:]},
            )

    def _evaluate_p0_decision(self, now_ms: float) -> tuple[bool, str]:
        valid = [
            p
            for p in self.probes
            if p.get("label") in ("W", "P", "D", "U") and float(p.get("t_done_ms", 1e18)) <= now_ms
        ]
        valid.sort(key=lambda x: x["voiced_ms"])
        if len(valid) < 2:
            return False, f"p0_default_few_probes_{len(valid)}"
        l1, l2 = valid[-2]["label"], valid[-1]["label"]
        if l1 == "P" and l2 == "P":
            return True, "delay_2xP"
        if l2 == "W":
            return False, "p0_default_w"
        if l2 == "D":
            return False, "p0_default_defer_d"
        if l2 == "U":
            return False, "p0_default_uncertain_u"
        return False, f"p0_default_nonconsec_{l1}{l2}"

    async def _watch_loop(self):
        while not self.released:
            if self.fatal_error is not None:
                raise self.fatal_error
            await asyncio.sleep(0.03)
            if self.u1_end_ms is None or self.clock is None:
                continue
            now_ms = self.clock.now_ms()
            vp = self.voiced_played_ms

            if vp >= 1500.0 and not self.asr_busy:
                next_cp = 1500.0 if self.last_probe_voiced_ms == 0.0 else self.last_probe_voiced_ms + 300.0
                if vp >= next_cp:
                    self.last_probe_voiced_ms = vp
                    t = asyncio.create_task(self._run_probe(vp))
                    self._probe_tasks.add(t)
                    t.add_done_callback(self._probe_tasks.discard)

            if self.p0_trigger_ms is not None and now_ms >= self.p0_trigger_ms:
                if not self.p0_decided:
                    self.p0_decided = True
                    should_delay, reason = self._evaluate_p0_decision(now_ms)
                    if not should_delay:
                        await self._fire(reason)
                        return
                    self.delayed_mode = True
                    self.cap_ms = self.p0_trigger_ms + 3000.0

                if self.delayed_mode and not self.released:
                    if self.cap_ms is not None and now_ms >= self.cap_ms:
                        await self._fire("p4_delayed_wallclock_cap3s")
                        return
                    if self.last_non_silent_ms is not None and (now_ms - self.last_non_silent_ms) >= 1500.0:
                        await self._fire("p4_delayed_silence_guard")
                        return


DEFAULT_AST_GRACE_EXTENSION = {
    "step_ms": 5000,
    "silence_ms": 2500,
    "max_deadline_ms": 160000,
}


def make_patched_run_session(orig_run_session, gate: P4V2GateController):
    async def wrapped_run_session(port, scenario, *, input_frames=(), timeout_s=None, playback_tick_ms=10, **extra_kwargs):
        sc = copy.deepcopy(scenario)
        if not os.environ.get("TRACKB_AST_GRACE_DISABLE") and "grace_extension" not in sc:
            sc["grace_extension"] = dict(DEFAULT_AST_GRACE_EXTENSION)
        for tool in sc.get("tools", []):
            rel = tool.get("release") or {}
            if rel.get("require_active_playback") and rel.get("min_voiced_played_ms"):
                # Latched session-scoped gate (not_before_call=False): once P4-v2 opens
                # after user-1 ends, early calls wait for the gate and post-gate calls /
                # valid re-calls deliver immediately at max(called, gate_ms).
                tool["release"] = {
                    "after": {"type": "ast.semantic_gate.released", "not_before_call": False},
                    "not_before_event": rel.get("not_before_event")
                    or {"type": "user.speech.end", "match": {"utterance_id": "user-1"}},
                    "delay_ms": 0,
                }

        orig_bind_clock = getattr(port, "bind_clock", None)
        orig_receive = port.receive

        def wrapped_bind_clock(clk):
            gate.clock = clk
            if orig_bind_clock:
                orig_bind_clock(clk)

        async def wrapped_receive():
            async for msg in orig_receive():
                if gate.clock is not None:
                    if msg.get("type") == "audio.pcm":
                        gate.on_audio_pcm(msg.get("pcm", b""), int(msg.get("sample_rate", 24000)), gate.clock.now_ms())
                    elif msg.get("type") == "assistant.interrupted":
                        gate.on_interrupted(gate.clock.now_ms())
                yield msg

        port.bind_clock = wrapped_bind_clock
        port.receive = wrapped_receive

        orig_bind_pub = getattr(input_frames, "bind_publisher", None)
        orig_observe = getattr(input_frames, "observe", None)

        def wrapped_bind_pub(pub):
            gate.publisher = pub
            if orig_bind_pub:
                orig_bind_pub(pub)

        def wrapped_observe(ev):
            gate.on_event(ev)
            if orig_observe:
                orig_observe(ev)

        if hasattr(input_frames, "bind_publisher"):
            input_frames.bind_publisher = wrapped_bind_pub
        if hasattr(input_frames, "observe"):
            input_frames.observe = wrapped_observe

        await gate.start()
        try:
            res = await orig_run_session(
                port,
                sc,
                input_frames=input_frames,
                timeout_s=timeout_s,
                playback_tick_ms=playback_tick_ms,
                **extra_kwargs,
            )
            if gate.fatal_error is not None:
                raise gate.fatal_error
            return res
        finally:
            await gate.close()

    return wrapped_run_session
