"""Shared r11 hardened HTTP transport + Auth/Quota circuit breaker for Track B v4.0.

Used across all 5 dual-brain backends (Sage, Gander, Realtime-Venus, MOSS Deleg, Duopra Deleg),
Gemini judge client, P4-v2 gate, and v20 semantic listener:
- Fresh short connections (`Connection: close`) eliminating idle keep-alive socket hangs.
- Fast timeouts (12.0s default for Track B single-tool; configurable 8.0s / chunk timeout for AB50).
- 5-6 retries with jittered short backoff on transient network/timeout/5xx/429 errors.
- Full `attempt_errors` telemetry in caller-supplied `record`.
- Thread-safe `AuthCircuitBreaker(max_consecutive=3)` fail-fast on HTTP 401/402/403 (never retried).
- Unified dual-brain v4 parameter enforcement: thinking={"type":"disabled"}, max_tokens >= 4096, temperature=0.0.
"""
from __future__ import annotations

import copy
import http.client
import json
import random
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

AUTH_ERROR_STATUSES = frozenset({401, 402, 403})
TRANSIENT_HTTP_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

DUAL_BRAIN_V4_PARAMS = {
    "thinking": {"type": "disabled"},
    "max_tokens": 4096,
    "temperature": 0.0,
}


class AuthCircuitOpenError(RuntimeError):
    """Raised immediately once consecutive HTTP 401/402/403 failures trip the circuit breaker."""

    def __init__(
        self,
        message: str,
        *,
        consecutive_failures: int = 0,
        last_status: int | None = None,
        last_detail: str = "",
    ):
        super().__init__(message)
        self.consecutive_failures = consecutive_failures
        self.last_status = last_status
        self.last_detail = last_detail


class R11HTTPError(RuntimeError):
    """Non-retryable HTTP error (e.g. 400, 401, 402, 403, 404, 422)."""

    def __init__(self, status_code: int, detail: str = ""):
        super().__init__(f"HTTP {status_code}" + (f": {detail}" if detail else ""))
        self.status_code = status_code
        self.detail = detail


class R11TransportError(RuntimeError):
    """Raised when all r11 retry attempts fail on transient network/timeout/5xx errors."""

    def __init__(self, message: str, *, attempt_errors: list[dict] | None = None, last_error: Exception | None = None):
        super().__init__(message)
        self.attempt_errors = list(attempt_errors or [])
        self.last_error = last_error


class AuthCircuitBreaker:
    """Thread-safe circuit breaker that trips after `max_consecutive` HTTP 401/402/403 responses."""

    def __init__(self, max_consecutive: int = 3):
        if max_consecutive < 1:
            raise ValueError("max_consecutive must be >= 1")
        self.max_consecutive = int(max_consecutive)
        self._lock = threading.Lock()
        self._consecutive = 0
        self._open = False
        self._last_status: int | None = None
        self._last_detail: str = ""
        self._tripped_at_monotonic: float | None = None
        self._history: list[dict[str, Any]] = []

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive

    def check(self) -> None:
        """Raise AuthCircuitOpenError immediately if the circuit is already open."""
        with self._lock:
            if self._open:
                raise AuthCircuitOpenError(
                    f"Auth/quota circuit open after {self._consecutive} consecutive auth failures "
                    f"(last HTTP {self._last_status})",
                    consecutive_failures=self._consecutive,
                    last_status=self._last_status,
                    last_detail=self._last_detail,
                )

    def ensure_closed(self) -> None:
        self.check()

    def record_success(self) -> None:
        with self._lock:
            if not self._open:
                self._consecutive = 0

    def record_status(self, status_code: int, detail: str = "") -> None:
        """Record an HTTP status code; trips and raises AuthCircuitOpenError on max_consecutive auth failures."""
        code = int(status_code)
        with self._lock:
            if self._open:
                raise AuthCircuitOpenError(
                    f"Auth/quota circuit already open (last HTTP {self._last_status})",
                    consecutive_failures=self._consecutive,
                    last_status=self._last_status,
                    last_detail=self._last_detail,
                )
            if code in AUTH_ERROR_STATUSES:
                self._consecutive += 1
                self._last_status = code
                self._last_detail = detail[:300]
                self._history.append({
                    "ts": time.time(),
                    "status": code,
                    "consecutive": self._consecutive,
                    "detail": self._last_detail,
                })
                if self._consecutive >= self.max_consecutive:
                    self._open = True
                    self._tripped_at_monotonic = time.monotonic()
                    raise AuthCircuitOpenError(
                        f"Auth/quota circuit tripped after {self._consecutive} consecutive HTTP 401/402/403 responses "
                        f"(last HTTP {code}: {self._last_detail})",
                        consecutive_failures=self._consecutive,
                        last_status=code,
                        last_detail=self._last_detail,
                    )
            else:
                self._consecutive = 0

    def reset(self) -> None:
        with self._lock:
            self._consecutive = 0
            self._open = False
            self._last_status = None
            self._last_detail = ""
            self._tripped_at_monotonic = None
            self._history.clear()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_consecutive": self.max_consecutive,
                "consecutive_failures": self._consecutive,
                "is_open": self._open,
                "last_status": self._last_status,
                "last_detail": self._last_detail,
                "history": list(self._history),
            }


def enforce_dual_brain_v4_params(body: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of `body` enforcing Track B v4.0 dual-brain parameters.

    Guarantees:
    - thinking == {"type": "disabled"}
    - max_tokens >= 4096 (preserves higher explicit limits, raises lower/missing ones to 4096)
    - temperature == 0.0
    - removes stale `reasoning_effort` incompatible with disabled thinking
    """
    out = copy.deepcopy(body)
    out["thinking"] = {"type": "disabled"}
    out.pop("reasoning_effort", None)
    cur_max = out.get("max_tokens")
    if not isinstance(cur_max, int) or isinstance(cur_max, bool) or cur_max < 4096:
        out["max_tokens"] = 4096
    out["temperature"] = 0.0
    return out


def _extract_secret_tokens(headers: dict[str, str] | None) -> list[str]:
    secrets = []
    for k, v in (headers or {}).items():
        if k.lower() in ("authorization", "x-api-key", "api-key") and isinstance(v, str):
            tok = v.strip()
            if tok.lower().startswith("bearer "):
                tok = tok[7:].strip()
            if len(tok) >= 6:
                secrets.append(tok)
    return secrets


def _redact(text: str, secrets: list[str]) -> str:
    out = text
    for s in secrets:
        if s in out:
            out = out.replace(s, "[REDACTED]")
    return out


def _normalize_r11_headers(headers: dict[str, str] | None) -> dict[str, str]:
    cleaned: dict[str, str] = {}
    has_content_type = False
    for k, v in (headers or {}).items():
        lk = k.lower()
        if lk == "connection":
            continue
        if lk == "content-type":
            has_content_type = True
        cleaned[k] = v
    if not has_content_type:
        cleaned["Content-Type"] = "application/json"
    cleaned["Connection"] = "close"
    return cleaned


def _encode_body(body: Any) -> bytes:
    if isinstance(body, bytes):
        return body
    if isinstance(body, str):
        return body.encode("utf-8")
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def _sleep_backoff(attempt: int, base_s: float, cap_s: float, jitter_s: float) -> None:
    delay = min(cap_s, base_s * attempt) + (random.uniform(0.0, jitter_s) if jitter_s > 0 else 0.0)
    if delay > 0:
        time.sleep(delay)


def post_json_r11(
    url: str,
    headers: dict[str, str] | None,
    body: Any,
    *,
    timeout_s: float = 12.0,
    retries: int = 5,
    breaker: AuthCircuitBreaker | None = None,
    record: dict[str, Any] | None = None,
    backoff_base_s: float = 0.4,
    backoff_cap_s: float = 3.0,
    jitter_s: float = 0.25,
    on_attempt_error: Callable[[dict[str, Any]], None] | None = None,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Execute a hardened r11 JSON POST with Connection: close, fast timeout, retries, and auth circuit breaker.

    Never retries HTTP 401/402/403 (feeds `breaker.record_status(code)` and fails fast).
    Logs every attempt failure into `record["attempt_errors"]` when `record` is provided.
    """
    if retries < 1:
        raise ValueError("retries must be >= 1")
    if breaker is not None:
        breaker.check()

    req_headers = _normalize_r11_headers(headers)
    secrets = _extract_secret_tokens(req_headers)
    raw_body = _encode_body(body)
    attempt_errors: list[dict[str, Any]] = []
    if record is not None:
        record.setdefault("attempt_errors", [])
        attempt_errors = record["attempt_errors"]

    open_fn = opener if opener is not None else urllib.request.urlopen
    t_total0 = time.monotonic()
    last_exc: Exception | None = None

    for attempt in range(1, retries + 1):
        if breaker is not None:
            breaker.check()
        t_att0 = time.monotonic()
        req = urllib.request.Request(url, data=raw_body, headers=req_headers, method="POST")
        try:
            with open_fn(req, timeout=timeout_s) as resp:
                status = int(getattr(resp, "status", 200))
                raw_resp = resp.read().decode("utf-8", "replace")
            if status in AUTH_ERROR_STATUSES:
                detail = _redact(raw_resp[:300], secrets)
                err_entry = {
                    "attempt": attempt,
                    "max_attempts": retries,
                    "status": status,
                    "error_type": "HTTPError",
                    "detail": detail,
                    "elapsed_ms": round((time.monotonic() - t_att0) * 1000.0, 1),
                    "retryable": False,
                }
                attempt_errors.append(err_entry)
                if on_attempt_error is not None:
                    on_attempt_error(err_entry)
                if record is not None:
                    record.update(
                        http_status=status,
                        attempts=attempt,
                        elapsed_ms=round((time.monotonic() - t_total0) * 1000.0, 1),
                    )
                if breaker is not None:
                    breaker.record_status(status, detail)
                raise R11HTTPError(status, detail)

            if status in TRANSIENT_HTTP_STATUSES:
                detail = _redact(raw_resp[:300], secrets)
                raise urllib.error.HTTPError(url, status, detail, None, None)

            if status < 200 or status >= 300:
                detail = _redact(raw_resp[:300], secrets)
                err_entry = {
                    "attempt": attempt,
                    "max_attempts": retries,
                    "status": status,
                    "error_type": "HTTPError",
                    "detail": detail,
                    "elapsed_ms": round((time.monotonic() - t_att0) * 1000.0, 1),
                    "retryable": False,
                }
                attempt_errors.append(err_entry)
                if on_attempt_error is not None:
                    on_attempt_error(err_entry)
                if breaker is not None:
                    breaker.record_status(status, detail)
                raise R11HTTPError(status, detail)

            parsed = json.loads(raw_resp)
            if breaker is not None:
                breaker.record_status(status)
            if record is not None:
                record.update(
                    http_status=status,
                    attempts=attempt,
                    elapsed_ms=round((time.monotonic() - t_total0) * 1000.0, 1),
                    connection_reused=False,
                )
            return parsed

        except AuthCircuitOpenError:
            raise
        except R11HTTPError:
            raise
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            body_snip = ""
            try:
                if exc.fp is not None:
                    body_snip = exc.read().decode("utf-8", "ignore")[:300]
            except Exception:
                pass
            detail = _redact((f"{exc.reason} | {body_snip}" if body_snip else str(exc))[:300], secrets)
            retryable = status in TRANSIENT_HTTP_STATUSES
            err_entry = {
                "attempt": attempt,
                "max_attempts": retries,
                "status": status,
                "error_type": "HTTPError",
                "detail": detail,
                "elapsed_ms": round((time.monotonic() - t_att0) * 1000.0, 1),
                "retryable": retryable,
            }
            attempt_errors.append(err_entry)
            if on_attempt_error is not None:
                on_attempt_error(err_entry)
            if record is not None:
                record["http_status"] = status
                record["attempts"] = attempt
            if status in AUTH_ERROR_STATUSES:
                if record is not None:
                    record["elapsed_ms"] = round((time.monotonic() - t_total0) * 1000.0, 1)
                if breaker is not None:
                    breaker.record_status(status, detail)
                raise R11HTTPError(status, detail) from exc
            if not retryable:
                if breaker is not None:
                    breaker.record_status(status, detail)
                raise R11HTTPError(status, detail) from exc
            last_exc = exc
            if attempt < retries:
                _sleep_backoff(attempt, backoff_base_s, backoff_cap_s, jitter_s)
                continue
        except (
            TimeoutError,
            socket.timeout,
            urllib.error.URLError,
            http.client.HTTPException,
            OSError,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            detail = _redact(str(exc)[:300], secrets)
            err_entry = {
                "attempt": attempt,
                "max_attempts": retries,
                "status": None,
                "error_type": type(exc).__name__,
                "detail": detail,
                "elapsed_ms": round((time.monotonic() - t_att0) * 1000.0, 1),
                "retryable": True,
            }
            attempt_errors.append(err_entry)
            if on_attempt_error is not None:
                on_attempt_error(err_entry)
            if record is not None:
                record["attempts"] = attempt
            last_exc = exc
            if attempt < retries:
                _sleep_backoff(attempt, backoff_base_s, backoff_cap_s, jitter_s)
                continue

    if record is not None:
        record["elapsed_ms"] = round((time.monotonic() - t_total0) * 1000.0, 1)
    raise R11TransportError(
        f"r11 POST failed after {retries} attempts: {type(last_exc).__name__ if last_exc else 'UnknownError'}: "
        f"{_redact(str(last_exc)[:240], secrets) if last_exc else ''}",
        attempt_errors=attempt_errors,
        last_error=last_exc,
    ) from last_exc


def _merge_sse_tool_calls(acc: dict[int, dict[str, Any]], delta_calls: list[dict[str, Any]]) -> None:
    for tc in delta_calls:
        idx = int(tc.get("index", 0))
        slot = acc.setdefault(
            idx,
            {
                "id": "",
                "type": tc.get("type") or "function",
                "function": {"name": "", "arguments": ""},
            },
        )
        if tc.get("id"):
            slot["id"] = tc["id"]
        if tc.get("type"):
            slot["type"] = tc["type"]
        fn = tc.get("function") or {}
        if fn.get("name"):
            slot["function"]["name"] += fn["name"]
        if fn.get("arguments"):
            slot["function"]["arguments"] += fn["arguments"]


def post_sse_json_r11(
    url: str,
    headers: dict[str, str] | None,
    body: dict[str, Any] | bytes | str,
    *,
    connect_timeout_s: float = 12.0,
    chunk_timeout_s: float = 8.0,
    retries: int = 5,
    breaker: AuthCircuitBreaker | None = None,
    record: dict[str, Any] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_attempt_error: Callable[[dict[str, Any]], None] | None = None,
    backoff_base_s: float = 0.4,
    backoff_cap_s: float = 3.0,
    jitter_s: float = 0.25,
    connection_factory: Callable[..., http.client.HTTPConnection] | None = None,
) -> dict[str, Any]:
    """Execute an r11 hardened SSE streaming JSON POST with per-chunk timeout and auth circuit breaker.

    Enforces `Connection: close`, per-chunk `chunk_timeout_s` (default 8.0s), retries on transient
    failures/chunk timeouts, never retries HTTP 401/402/403, and returns an assembled OpenAI-compatible
    response dictionary containing `choices`, `model`, `id`, `usage`, and `_sse_events`.
    """
    if retries < 1:
        raise ValueError("retries must be >= 1")
    if breaker is not None:
        breaker.check()

    parsed_url = urllib.parse.urlsplit(url)
    is_https = parsed_url.scheme.lower() == "https"
    host = parsed_url.hostname
    if not host:
        raise ValueError(f"Invalid URL without host: {url!r}")
    port = parsed_url.port or (443 if is_https else 80)
    path = parsed_url.path or "/"
    if parsed_url.query:
        path = f"{path}?{parsed_url.query}"

    if isinstance(body, dict):
        stream_body = dict(body)
        stream_body["stream"] = True
        raw_body = _encode_body(stream_body)
    else:
        raw_body = _encode_body(body)

    req_headers = _normalize_r11_headers(headers)
    req_headers.setdefault("Accept", "text/event-stream")
    secrets = _extract_secret_tokens(req_headers)

    attempt_errors: list[dict[str, Any]] = []
    if record is not None:
        record.setdefault("attempt_errors", [])
        attempt_errors = record["attempt_errors"]

    t_total0 = time.monotonic()
    last_exc: Exception | None = None

    for attempt in range(1, retries + 1):
        if breaker is not None:
            breaker.check()
        t_att0 = time.monotonic()
        conn: http.client.HTTPConnection | None = None
        try:
            if connection_factory is not None:
                conn = connection_factory(host, port, is_https=is_https, timeout=connect_timeout_s)
            elif is_https:
                conn = http.client.HTTPSConnection(
                    host,
                    port,
                    timeout=connect_timeout_s,
                    context=ssl.create_default_context(),
                )
            else:
                conn = http.client.HTTPConnection(host, port, timeout=connect_timeout_s)

            conn.request("POST", path, body=raw_body, headers=req_headers)
            resp = conn.getresponse()
            status = int(resp.status)
            if record is not None:
                record["http_status"] = status
                record["attempts"] = attempt

            if status in AUTH_ERROR_STATUSES:
                err_body = resp.read().decode("utf-8", "ignore")[:300]
                detail = _redact(err_body, secrets)
                err_entry = {
                    "attempt": attempt,
                    "max_attempts": retries,
                    "status": status,
                    "error_type": "HTTPError",
                    "detail": detail,
                    "elapsed_ms": round((time.monotonic() - t_att0) * 1000.0, 1),
                    "retryable": False,
                }
                attempt_errors.append(err_entry)
                if on_attempt_error is not None:
                    on_attempt_error(err_entry)
                if breaker is not None:
                    breaker.record_status(status, detail)
                raise R11HTTPError(status, detail)

            if status in TRANSIENT_HTTP_STATUSES:
                err_body = resp.read().decode("utf-8", "ignore")[:300]
                detail = _redact(err_body, secrets)
                err_entry = {
                    "attempt": attempt,
                    "max_attempts": retries,
                    "status": status,
                    "error_type": "HTTPError",
                    "detail": detail,
                    "elapsed_ms": round((time.monotonic() - t_att0) * 1000.0, 1),
                    "retryable": True,
                }
                attempt_errors.append(err_entry)
                if on_attempt_error is not None:
                    on_attempt_error(err_entry)
                last_exc = R11HTTPError(status, detail)
                if attempt < retries:
                    _sleep_backoff(attempt, backoff_base_s, backoff_cap_s, jitter_s)
                    continue
                break

            if status < 200 or status >= 300:
                err_body = resp.read().decode("utf-8", "ignore")[:300]
                detail = _redact(err_body, secrets)
                err_entry = {
                    "attempt": attempt,
                    "max_attempts": retries,
                    "status": status,
                    "error_type": "HTTPError",
                    "detail": detail,
                    "elapsed_ms": round((time.monotonic() - t_att0) * 1000.0, 1),
                    "retryable": False,
                }
                attempt_errors.append(err_entry)
                if on_attempt_error is not None:
                    on_attempt_error(err_entry)
                if breaker is not None:
                    breaker.record_status(status, detail)
                raise R11HTTPError(status, detail)

            if breaker is not None:
                breaker.record_status(status)

            if conn.sock is not None:
                conn.sock.settimeout(chunk_timeout_s)

            sse_events: list[dict[str, Any]] = []
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls_acc: dict[int, dict[str, Any]] = {}
            finish_reason: str | None = None
            resp_id = ""
            resp_model = ""
            usage: dict[str, Any] = {}
            saw_done = False

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", "replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    saw_done = True
                    break
                evt = json.loads(payload_str)
                sse_events.append(evt)
                if on_event is not None:
                    on_event(evt)
                if evt.get("id"):
                    resp_id = evt["id"]
                if evt.get("model"):
                    resp_model = evt["model"]
                if evt.get("usage"):
                    usage = evt["usage"]
                choices = evt.get("choices") or []
                if choices:
                    c0 = choices[0]
                    if c0.get("finish_reason") is not None:
                        finish_reason = c0["finish_reason"]
                    delta = c0.get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(delta["reasoning_content"])
                    if delta.get("tool_calls"):
                        _merge_sse_tool_calls(tool_calls_acc, delta["tool_calls"])

            message: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(content_parts),
            }
            if reasoning_parts:
                message["reasoning_content"] = "".join(reasoning_parts)
            if tool_calls_acc:
                message["tool_calls"] = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]

            elapsed_ms = round((time.monotonic() - t_total0) * 1000.0, 1)
            if record is not None:
                record.update(
                    http_status=status,
                    attempts=attempt,
                    elapsed_ms=elapsed_ms,
                    connection_reused=False,
                    saw_done=saw_done,
                    sse_event_count=len(sse_events),
                )
            return {
                "id": resp_id,
                "model": resp_model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                "usage": usage,
                "_sse_events": sse_events,
                "_saw_done": saw_done,
                "_attempts": attempt,
                "_elapsed_ms": elapsed_ms,
            }

        except AuthCircuitOpenError:
            raise
        except R11HTTPError:
            raise
        except (
            TimeoutError,
            socket.timeout,
            http.client.HTTPException,
            OSError,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            detail = _redact(str(exc)[:300], secrets)
            err_entry = {
                "attempt": attempt,
                "max_attempts": retries,
                "status": None,
                "error_type": type(exc).__name__,
                "detail": detail,
                "elapsed_ms": round((time.monotonic() - t_att0) * 1000.0, 1),
                "retryable": True,
            }
            attempt_errors.append(err_entry)
            if on_attempt_error is not None:
                on_attempt_error(err_entry)
            if record is not None:
                record["attempts"] = attempt
            last_exc = exc
            if attempt < retries:
                _sleep_backoff(attempt, backoff_base_s, backoff_cap_s, jitter_s)
                continue
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    if record is not None:
        record["elapsed_ms"] = round((time.monotonic() - t_total0) * 1000.0, 1)
    raise R11TransportError(
        f"r11 SSE POST failed after {retries} attempts: {type(last_exc).__name__ if last_exc else 'UnknownError'}: "
        f"{_redact(str(last_exc)[:240], secrets) if last_exc else ''}",
        attempt_errors=attempt_errors,
        last_error=last_exc,
    ) from last_exc


DEFAULT_AUTH_BREAKER = AuthCircuitBreaker(max_consecutive=3)
