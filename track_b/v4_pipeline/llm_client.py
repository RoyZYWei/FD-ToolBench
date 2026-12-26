"""Track B v4.0 Gemini-4-Neon client with durable receipts, API-key redaction, and Auth/Quota circuit breaker."""
from __future__ import annotations
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    from .r11_http import AUTH_ERROR_STATUSES, AuthCircuitBreaker, AuthCircuitOpenError
except ImportError:
    from r11_http import AUTH_ERROR_STATUSES, AuthCircuitBreaker, AuthCircuitOpenError

ROOT = Path(__file__).resolve().parent
BASE_URL = os.environ.get("TRACKB_LLM_BASE_URL", "https://api.openai.com").rstrip("/")
ENDPOINT = (BASE_URL if BASE_URL.endswith("/v1") else BASE_URL + "/v1") + "/chat/completions"
MODEL = os.environ.get("TRACKB_LLM_MODEL", "gemini-4-neon").strip() or "gemini-4-neon"
DEFAULT_EFFORT = os.environ.get("TRACKB_LLM_EFFORT", "high")
KEY_FILE = Path(os.environ.get("TRACKB_LLM_KEY_FILE", Path(__file__).resolve().parents[1] / "config/judge.private.key"))

AUTH_BREAKER = AuthCircuitBreaker(max_consecutive=3)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _api_key():
    env = os.environ.get("TRACKB_LLM_API_KEY", "").strip()
    if env:
        return env
    if KEY_FILE.is_file():
        return KEY_FILE.read_text(encoding="utf-8").strip()
    raise ValueError(
        "Set TRACKB_LLM_API_KEY (e.g. in track_b/config/local.env) or provide "
        f"TRACKB_LLM_KEY_FILE ({KEY_FILE}) for Track B rubric judging."
    )


def _extract_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def chat_json(
    folder,
    system_prompt,
    user_payload,
    *,
    effort=None,
    max_tokens=8192,
    timeout=180,
    retries=3,
    breaker=None,
):
    """Call gemini-4-neon chat completions with JSON output, reasoning_effort, and 401/402/403 circuit breaker."""
    active_breaker = breaker if breaker is not None else AUTH_BREAKER
    active_breaker.check()

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    user_str = (
        user_payload
        if isinstance(user_payload, str)
        else json.dumps(user_payload, ensure_ascii=False, indent=2)
    )
    body = {
        "model": MODEL,
        "reasoning_effort": (DEFAULT_EFFORT if effort is None else effort),
        "response_format": {"type": "json_object"},
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_str},
        ],
    }
    save_json(folder / "REQUEST.json", {"endpoint": ENDPOINT, "body": body})
    key = _api_key()
    last_err = None
    for attempt in range(1, retries + 1):
        active_breaker.check()
        req = urllib.request.Request(
            ENDPOINT,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Connection": "close",
            },
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                raw_txt = resp.read().decode("utf-8")
            active_breaker.record_status(status)
            raw = json.loads(raw_txt)
            raw["_elapsed_s"] = round(time.time() - t0, 2)
            save_json(folder / f"RESPONSE-{attempt}.json", raw)
            content = raw["choices"][0]["message"]["content"]
            parsed = _extract_json(content)
            save_json(folder / "PARSED.json", parsed)
            return parsed, raw
        except AuthCircuitOpenError:
            raise
        except Exception as exc:
            msg = str(exc).replace(key, "[REDACTED]")
            http_status = None
            if isinstance(exc, urllib.error.HTTPError):
                http_status = int(exc.code)
                try:
                    msg += " | " + exc.read().decode("utf-8", "ignore")[:400].replace(key, "[REDACTED]")
                except Exception:
                    pass
            save_json(
                folder / f"ERROR-{attempt}.json",
                {"type": type(exc).__name__, "http_status": http_status, "detail": msg},
            )
            if http_status in AUTH_ERROR_STATUSES:
                # Never retry HTTP 401/402/403; feed breaker and fail fast!
                active_breaker.record_status(http_status, msg)
                raise RuntimeError(f"{folder.name} auth/quota error HTTP {http_status}: {msg}") from exc
            last_err = RuntimeError(f"{folder.name} attempt {attempt} failed: {msg}")
            if attempt < retries:
                time.sleep(min(15, 2 * attempt))
    raise last_err
