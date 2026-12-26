"""Minimal OpenAI-compatible chat-completions client (stdlib only, so it runs on the eval server as-is)."""
from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List

from .config import JudgeConfig

RETRYABLE_HTTP = {408, 409, 429, 500, 502, 503, 504}


class JudgeAPIError(RuntimeError):
    pass


def _endpoint(cfg: JudgeConfig) -> str:
    base = cfg.base_url.rstrip("/")
    if cfg.azure_api_version:
        return f"{base}/chat/completions?api-version={cfg.azure_api_version}"
    return base if base.endswith("/chat/completions") else f"{base}/chat/completions"


def _headers(cfg: JudgeConfig) -> Dict[str, str]:
    h = {"Content-Type": "application/json"}
    if cfg.azure_api_version:
        h["api-key"] = cfg.api_key
    else:
        h["Authorization"] = f"Bearer {cfg.api_key}"
    h.update(cfg.extra_headers or {})
    return h


def chat_json(cfg: JudgeConfig, messages: List[Dict[str, str]]) -> Dict[str, Any]:
    """Send one chat request in JSON mode and return the parsed JSON object the model produced."""
    body: Dict[str, Any] = {
        "messages": messages,
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
        "response_format": {"type": "json_object"},
    }
    if not cfg.azure_api_version:
        body["model"] = cfg.model
    if cfg.seed is not None:
        body["seed"] = cfg.seed
    data = json.dumps(body).encode()
    last_err = ""
    for attempt in range(cfg.max_retries + 1):
        req = urllib.request.Request(_endpoint(cfg), data=data, headers=_headers(cfg), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                payload = json.loads(resp.read().decode())
            choice = payload["choices"][0]
            if choice.get("finish_reason") == "length":
                raise JudgeAPIError("judge answer truncated (finish_reason=length); raise max_tokens")
            text = choice["message"]["content"] or ""
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                last_err = f"non-JSON judge answer: {text[:200]!r}"
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code not in RETRYABLE_HTTP:
                raise JudgeAPIError(f"HTTP {e.code}: {detail}") from e
            last_err = f"HTTP {e.code}: {detail}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_err = f"{type(e).__name__}: {e}"
        if attempt < cfg.max_retries:
            time.sleep(min(60.0, 2.0 ** attempt) + random.random())
    raise JudgeAPIError(f"judge request failed after {cfg.max_retries + 1} attempts: {last_err}")
