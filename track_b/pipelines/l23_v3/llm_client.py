"""Gemini-4-Neon client with durable receipts and API-key redaction."""
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_URL = os.environ.get("TRACKB_LLM_BASE_URL", "").rstrip("/")
ENDPOINT = (BASE_URL if BASE_URL.endswith("/v1") else BASE_URL + "/v1") + "/chat/completions"
MODEL = os.environ.get("TRACKB_LLM_MODEL", "gemini-4-neon").strip() or "gemini-4-neon"
KEY_FILE = ROOT / ".api-key.private"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _api_key():
    if not BASE_URL.startswith(("http://", "https://")):
        raise ValueError("Set TRACKB_LLM_BASE_URL to the judge API base URL")
    key = os.environ.get("TRACKB_LLM_API_KEY", "").strip()
    if not key:
        raise ValueError("Set TRACKB_LLM_API_KEY for Gemini scoring")
    return key


def _extract_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def chat_json(folder, system_prompt, user_payload, *, effort="medium", max_tokens=4096, timeout=180, retries=3):
    """Call gemini-4-neon chat completions with JSON output and reasoning_effort."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    user_str = user_payload if isinstance(user_payload, str) else json.dumps(user_payload, ensure_ascii=False, indent=2)
    body = {
        "model": MODEL,
        "reasoning_effort": effort,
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
        req = urllib.request.Request(
            ENDPOINT,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_txt = resp.read().decode("utf-8")
            raw = json.loads(raw_txt)
            raw["_elapsed_s"] = round(time.time() - t0, 2)
            save_json(folder / f"RESPONSE-{attempt}.json", raw)
            content = raw["choices"][0]["message"]["content"]
            parsed = _extract_json(content)
            save_json(folder / "PARSED.json", parsed)
            return parsed, raw
        except Exception as exc:
            msg = str(exc).replace(key, "[REDACTED]")
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    msg += " | " + exc.read().decode("utf-8", "ignore").replace(key, "[REDACTED]")[:400]
                except Exception:
                    pass
            save_json(folder / f"ERROR-{attempt}.json", {"type": type(exc).__name__, "detail": msg})
            last_err = RuntimeError(f"{folder.name} attempt {attempt} failed: {msg}")
            if attempt < retries:
                time.sleep(min(15, 2 * attempt))
    raise last_err
