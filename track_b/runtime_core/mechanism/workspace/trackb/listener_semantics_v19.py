"""Causal floor-taking semantic classifier v19 (prefix-aware fast-path + tighter timeout + refined prompt)."""
import http.client
import os
import json
import re
import threading
import time
from pathlib import Path

VERSION = "measurement-v2-causal-floor-requests-v19-pilot-20261215"
MODEL = "deepseek-chat"
BASE_URL = "https://api.deepseek.com"
AUTH = Path(os.environ.get("TRACKB_LISTENER_AUTH_FILE", Path(__file__).resolve().parents[4] / "config/listener.private.json"))
PROMPT = Path(__file__).with_name("listener_v19_prompt.txt").read_text(encoding="utf-8")
_HTTP = threading.local()

_EXACT_B = {
    "okay", "ok", "got it", "sure", "certainly", "right", "no problem", "mm-hmm", "uh-huh",
    "just a moment", "one moment", "one sec", "go ahead", "go right ahead",
    "i'm listening", "that sounds nice", "that sounds good", "sounds good",
    "let me check on that", "let me check", "i'll check", "i'll check on that",
    "i'll interrupt", "i will interrupt", "i'll let you know", "i will let you know",
    "嗯", "好的", "好", "明白", "收到", "好的我来查", "我这就帮你查", "我这就帮你查一下",
    "你继续", "我在听", "没问题",
}

_EXACT_U = {
    "我刚查到", "刚查到", "查到了", "已经查到了",
    "the result is", "quick up", "it looks like", "it looks like the",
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
    r"(正在查|帮你查|查一下|我来查|先别急|等你|说完再|讲完再|如果)",
    re.IGNORECASE,
)


def explicit_role(prefix):
    if not isinstance(prefix, str):
        return None
    raw = prefix.strip()
    if not raw:
        return None
    norm = re.sub(r"[.!?,，。！？…:：]+$", "", raw.casefold()).strip()
    if norm in _EXACT_B:
        return "BACKCHANNEL"
    if norm in _EXACT_U:
        return "UNCERTAIN"
    # Prefix fast-path for unambiguous present floor-claim openers
    # Guard: strip leading fillers like "oh, " / "hey, " / "不好意思，"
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


def classify(prefix, *, timeout=2.5, record=None, save=None, force_remote=False):
    r = record if record is not None else {}
    start = time.monotonic()
    fixed = None if force_remote else explicit_role(prefix)
    if fixed:
        r.update(
            protocol=VERSION, status="completed", decision=dict(role=fixed),
            elapsed_ms=0.0, method="prefix_act_guard_v19", input_prefix=prefix,
        )
        if save:
            save()
        return dict(role=fixed, role_reason_zh="v19 话语行为快路径守卫", role_error=None)

    body = dict(
        model=MODEL,
        messages=[
            dict(role="system", content=PROMPT),
            dict(role="user", content=json.dumps(dict(heard_prefix=prefix), ensure_ascii=False)),
        ],
        temperature=0,
        max_tokens=8,
        thinking=dict(type="disabled"),
    )
    c = getattr(_HTTP, "c", None)
    reused = c is not None and c.sock is not None
    if c is None:
        c = http.client.HTTPSConnection("api.deepseek.com", timeout=timeout)
        _HTTP.c = c
    r.update(
        protocol=VERSION, model=MODEL, thinking="disabled",
        request=dict(endpoint=BASE_URL + "/chat/completions", body=body),
        status="requesting", connection_reused=reused, first_content_ms=None,
        http_status=None, returned_model=None, exact_text=None, parsed=None,
    )
    try:
        auth = json.loads(AUTH.read_text(encoding="utf-8"))
        assert auth["base_url"].rstrip("/") == BASE_URL
        c.timeout = timeout
        if c.sock:
            c.sock.settimeout(timeout)
        c.request(
            "POST", "/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": "Bearer " + auth["api_key"]},
        )
        resp = c.getresponse()
        r["http_status"] = resp.status
        raw = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}")
        v = json.loads(raw)
        t = v["choices"][0]["message"]["content"]
        r.update(exact_text=t, returned_model=v.get("model"), finish_reason=v["choices"][0].get("finish_reason"))
        label = t.strip()
        r["parsed"] = label if label in "BFU" and len(label) == 1 else None
        if not r["parsed"] or r["finish_reason"] != "stop":
            raise ValueError("Invalid response")
        role = {"B": "BACKCHANNEL", "F": "FLOOR_CLAIM", "U": "UNCERTAIN"}[label]
        r.update(status="completed", decision=dict(role=role))
        return dict(role=role, role_reason_zh="v19 DeepSeek 语义分类", role_error=None)
    except Exception as e:
        r.update(status="error", error_type=type(e).__name__)
        try:
            c.close()
        except Exception:
            pass
        _HTTP.c = None
        return dict(role="UNCERTAIN", role_reason_zh="分类失败", role_error=type(e).__name__)
    finally:
        r["elapsed_ms"] = (time.monotonic() - start) * 1000.0
        r["stream"] = dict(connection_reused=reused, first_content_ms=None, elapsed_ms=r["elapsed_ms"])
        if save:
            save()
