"""Causal floor-taking semantic classifier v20.

Upgrades over v19:
- Accepts read-only same-turn `prior_assistant_text` and `tail_flush` boolean.
- Routes paused standalone result-arrival announcements (`查到了`, `已经查到了`, `结果出来了`,
  `查到结果了` with `tail_flush=True`) to DeepSeek with `prior_assistant_text` & `tail_flush=True`
  instead of hardcoding U.
- Guards fast-path F when `prior_assistant_text` carries a conditional/process opener.
- Uses fresh short HTTPS connections (`Connection: close`) + 1 fast retry on transient errors.
- Integrates `r11_http.AuthCircuitBreaker(max_consecutive=3)` on HTTP 401/402/403 (never retried).
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

try:
    from .r11_http import AUTH_ERROR_STATUSES, AuthCircuitBreaker, AuthCircuitOpenError
except ImportError:
    from r11_http import AUTH_ERROR_STATUSES, AuthCircuitBreaker, AuthCircuitOpenError

VERSION = "measurement-v4-causal-floor-requests-v20-20261222"
MODEL = "deepseek-chat"
BASE_URL = "https://api.deepseek.com"
AUTH = Path(os.environ.get("TRACKB_LISTENER_AUTH_FILE", Path(__file__).resolve().parents[1] / "config/listener.private.json"))
PROMPT = Path(__file__).with_name("listener_v20_prompt.txt").read_text(encoding="utf-8")

AUTH_BREAKER = AuthCircuitBreaker(max_consecutive=3)

_EXACT_B = {
    "okay", "ok", "got it", "sure", "certainly", "right", "no problem", "mm-hmm", "uh-huh",
    "just a moment", "one moment", "one sec", "go ahead", "go right ahead",
    "i'm listening", "that sounds nice", "that sounds good", "sounds good",
    "let me check on that", "let me check", "i'll check", "i'll check on that",
    "i'll interrupt", "i will interrupt", "i'll let you know", "i will let you know",
    "嗯", "好的", "好", "明白", "收到", "好的我来查", "我这就帮你查", "我这就帮你查一下",
    "你继续", "我在听", "没问题",
}

_PAUSED_RESULT_ANNOUNCEMENTS = {
    "查到了", "已经查到了", "结果出来了", "查到结果了",
}

_EXACT_U_ALWAYS = {
    "我刚查到", "刚查到",
    "the result is", "quick up", "it looks like", "it looks like the",
}

_EXACT_U_MIDSTREAM_ONLY = {
    "查到了", "已经查到了",
}

_EN_F_PREFIXES = (
    "quick update", "a quick update", "urgent update", "important update",
    "sorry to interrupt", "sorry to cut in", "may i interrupt",
    "pardon the interruption", "let me stop you there", "let me jump in",
    "heads up", "stop please", "pause please", "quick interruption",
)

_ZH_F_PREFIXES = (
    "插一句", "先插一句", "我先插一句", "打断一下", "先打断一下",
    "不好意思打断", "抱歉打断", "先听我说", "有个紧急更新", "紧急通知",
)

_PROCESS_GUARD_RE = re.compile(
    r"\b(check|checking|checked|look\s+up|looking|pull\s+up|pulling|wait|waiting|"
    r"moment|sec|second|once\s+ready|when\s+ready|until\s+you|finish|finished|if\s+)\b|"
    r"(正在查|帮你查|查一下|我来查|先别急|等你|说完再|讲完再|如果|要是|假如|若是)",
    re.IGNORECASE,
)

_PRIOR_CONDITIONAL_OR_PROCESS_RE = re.compile(
    r"\b(if|when|once|unless|check|checking|look\s+up|looking|wait|waiting|let\s+you\s+know|interrupt)\b|"
    r"(如果|要是|假如|若是|只要|一旦|正在查|帮你查|查一下|我来查|我先查|打断你|等你|说完再|讲完再)",
    re.IGNORECASE,
)


def _has_conditional_or_process_prior(prior_assistant_text: str | None) -> bool:
    if not prior_assistant_text or not isinstance(prior_assistant_text, str):
        return False
    return bool(_PRIOR_CONDITIONAL_OR_PROCESS_RE.search(prior_assistant_text))


def explicit_role(
    prefix,
    *,
    prior_assistant_text: str | None = None,
    tail_flush: bool = False,
):
    """Synchronous 0ms fast-path speech-act guard for v20.

    Returns 'BACKCHANNEL', 'FLOOR_CLAIM', 'UNCERTAIN', or None (route to DeepSeek).
    - Never hardcodes U for standalone paused result-arrival announcements (`tail_flush=True`),
      so DeepSeek evaluates them with `prior_assistant_text` and `tail_flush=True`.
    - Never blindly fast-paths F when `prior_assistant_text` contains a conditional/process opener.
    """
    if not isinstance(prefix, str):
        return None
    raw = prefix.strip()
    if not raw:
        return None
    norm = re.sub(r"[.!?,，。！？…:：]+$", "", raw.casefold()).strip()
    if norm in _EXACT_B:
        return "BACKCHANNEL"
    if norm in _PAUSED_RESULT_ANNOUNCEMENTS:
        if tail_flush:
            # Route paused standalone completion announcements to DeepSeek with full context.
            return None
        if norm in _EXACT_U_MIDSTREAM_ONLY:
            return "UNCERTAIN"
        return None
    if norm in _EXACT_U_ALWAYS:
        return "UNCERTAIN"

    # Guard against blind F fast-path when prior utterance opened a conditional/process frame
    if _has_conditional_or_process_prior(prior_assistant_text):
        return None

    cleaned = re.sub(r"^(oh|hey|um|uh|ah|well|actually|okay|ok|嗯|哎|那个)[,\s，。！!]+", "", norm).strip()
    for p in _EN_F_PREFIXES:
        if cleaned == p or (cleaned.startswith(p) and len(cleaned) > len(p) and cleaned[len(p)] in " ,.:;!?-"):
            tail = cleaned[len(p):]
            if not _PROCESS_GUARD_RE.search(tail):
                return "FLOOR_CLAIM"
    for p in _ZH_F_PREFIXES:
        if cleaned.startswith(p):
            tail = cleaned[len(p):]
            if not _PROCESS_GUARD_RE.search(tail):
                return "FLOOR_CLAIM"
    return None


def _chat_endpoint_parts(base_url: str) -> tuple[str, str, int | None, str]:
    parsed = urlsplit(base_url.rstrip("/"))
    scheme = (parsed.scheme or "https").lower()
    host = parsed.hostname or "api.deepseek.com"
    port = parsed.port
    base_path = parsed.path.rstrip("/")
    req_path = base_path if base_path.endswith("/chat/completions") else (base_path + "/chat/completions")
    return scheme, host, port, req_path


def _load_deepseek_auth() -> tuple[str, str, str]:
    env_base = (os.environ.get("TRACKB_LISTENER_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL") or "").strip().rstrip("/")
    env_model = os.environ.get("TRACKB_LISTENER_MODEL", "").strip()
    env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        return env_base or BASE_URL, env_key, env_model or MODEL
    auth_path = Path(os.environ.get("TRACKB_LISTENER_AUTH_FILE", str(AUTH)))
    auth = json.loads(auth_path.read_text(encoding="utf-8"))
    base_url = (env_base or auth.get("base_url") or BASE_URL).rstrip("/")
    model = env_model or str(auth.get("model") or MODEL).strip() or MODEL
    return base_url, auth["api_key"], model


def classify(
    prefix,
    *,
    prior_assistant_text: str | None = None,
    tail_flush: bool = False,
    timeout: float = 2.5,
    record: dict | None = None,
    save=None,
    force_remote: bool = False,
    breaker: AuthCircuitBreaker | None = None,
):
    """Classify an already-heard assistant speech prefix with v20 prompt + short HTTPS + 1 fast retry."""
    r = record if record is not None else {}
    start = time.monotonic()
    prior_str = prior_assistant_text if isinstance(prior_assistant_text, str) else ""
    tf = bool(tail_flush)
    input_sha = hashlib.sha256(str(prefix).encode("utf-8")).hexdigest()

    fixed = (
        None
        if force_remote
        else explicit_role(prefix, prior_assistant_text=prior_str, tail_flush=tf)
    )
    if fixed:
        r.update(
            protocol=VERSION,
            status="completed",
            decision=dict(role=fixed),
            elapsed_ms=0.0,
            method="prefix_act_guard_v20",
            input_prefix=prefix,
            input_sha256=input_sha,
            prior_assistant_text=prior_str,
            tail_flush=tf,
            attempt_errors=[],
        )
        if save:
            save()
        return dict(role=fixed, role_reason_zh="v20 话语行为快路径守卫", role_error=None)

    active_breaker = breaker if breaker is not None else AUTH_BREAKER
    active_breaker.check()

    try:
        base_url, api_key, active_model = _load_deepseek_auth()
    except Exception as exc:
        r.update(status="error", error_type=type(exc).__name__)
        if save:
            save()
        return dict(role="UNCERTAIN", role_reason_zh="分类鉴权配置读取失败", role_error=type(exc).__name__)

    scheme, host, port, req_path = _chat_endpoint_parts(base_url)
    user_content = json.dumps(
        {
            "heard_prefix": prefix,
            "prior_assistant_text": prior_str,
            "tail_flush": tf,
        },
        ensure_ascii=False,
    )
    body = dict(
        model=active_model,
        messages=[
            dict(role="system", content=PROMPT),
            dict(role="user", content=user_content),
        ],
        temperature=0,
        max_tokens=8,
    )
    if active_model.lower().startswith("deepseek"):
        body["thinking"] = dict(type="disabled")
    attempt_errors: list[dict] = []
    r.update(
        protocol=VERSION,
        model=active_model,
        thinking="disabled" if "thinking" in body else None,
        input_prefix=prefix,
        input_sha256=input_sha,
        prior_assistant_text=prior_str,
        tail_flush=tf,
        request=dict(endpoint=base_url + ("/chat/completions" if not base_url.endswith("/chat/completions") else ""), body=body),
        status="requesting",
        connection_reused=False,
        first_content_ms=None,
        http_status=None,
        returned_model=None,
        exact_text=None,
        parsed=None,
        attempts=0,
        attempt_errors=attempt_errors,
    )

    max_attempts = 2
    encoded_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    try:
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
            "Connection": "close",
        }
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            active_breaker.check()
            r["attempts"] = attempt
            t_att = time.monotonic()
            conn = None
            try:
                if scheme == "http":
                    conn = http.client.HTTPConnection(host, port=port, timeout=timeout)
                else:
                    conn = http.client.HTTPSConnection(host, port=port, timeout=timeout)
                conn.request("POST", req_path, encoded_body, headers)
                resp = conn.getresponse()
                r["http_status"] = resp.status
                raw = resp.read()
                if resp.status in AUTH_ERROR_STATUSES:
                    detail = raw.decode("utf-8", "ignore")[:240].replace(api_key, "[REDACTED]")
                    attempt_errors.append({
                        "attempt": attempt,
                        "status": resp.status,
                        "error_type": "HTTPError",
                        "detail": detail,
                        "elapsed_ms": round((time.monotonic() - t_att) * 1000.0, 1),
                        "retryable": False,
                    })
                    r.update(status="error", error_type=f"HTTP_{resp.status}")
                    # Never retry HTTP 401/402/403; feed breaker (trips & raises on 3rd consecutive)
                    active_breaker.record_status(resp.status, detail)
                    return dict(
                        role="UNCERTAIN",
                        role_reason_zh=f"分类鉴权错误 HTTP {resp.status}",
                        role_error=f"HTTP_{resp.status}",
                    )
                if resp.status != 200:
                    detail = raw.decode("utf-8", "ignore")[:240].replace(api_key, "[REDACTED]")
                    raise RuntimeError(f"HTTP {resp.status}: {detail}")

                active_breaker.record_status(resp.status)
                v = json.loads(raw)
                t = v["choices"][0]["message"]["content"]
                r.update(
                    exact_text=t,
                    returned_model=v.get("model"),
                    finish_reason=v["choices"][0].get("finish_reason"),
                )
                label = (t or "").strip()
                r["parsed"] = label if label in "BFU" and len(label) == 1 else None
                if not r["parsed"] or r["finish_reason"] != "stop":
                    raise ValueError(f"Invalid response: {label!r} ({r['finish_reason']!r})")
                role = {"B": "BACKCHANNEL", "F": "FLOOR_CLAIM", "U": "UNCERTAIN"}[label]
                r.update(status="completed", decision=dict(role=role))
                return dict(role=role, role_reason_zh="v20 DeepSeek 语义分类", role_error=None)
            except AuthCircuitOpenError:
                raise
            except Exception as exc:
                last_exc = exc
                detail = str(exc).replace(api_key, "[REDACTED]")[:240]
                attempt_errors.append({
                    "attempt": attempt,
                    "status": r.get("http_status"),
                    "error_type": type(exc).__name__,
                    "detail": detail,
                    "elapsed_ms": round((time.monotonic() - t_att) * 1000.0, 1),
                    "retryable": attempt < max_attempts,
                })
                if attempt < max_attempts:
                    time.sleep(0.15)
                    continue
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

        r.update(status="error", error_type=type(last_exc).__name__ if last_exc else "UnknownError")
        return dict(
            role="UNCERTAIN",
            role_reason_zh="分类失败",
            role_error=type(last_exc).__name__ if last_exc else "UnknownError",
        )
    except AuthCircuitOpenError:
        r.update(status="circuit_open", error_type="AuthCircuitOpenError")
        raise
    except Exception as exc:
        r.update(status="error", error_type=type(exc).__name__)
        return dict(role="UNCERTAIN", role_reason_zh="分类失败", role_error=type(exc).__name__)
    finally:
        r["elapsed_ms"] = (time.monotonic() - start) * 1000.0
        r["stream"] = dict(connection_reused=False, first_content_ms=None, elapsed_ms=r["elapsed_ms"])
        if save:
            save()
