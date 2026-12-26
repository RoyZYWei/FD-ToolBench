"""Shared ask-with-votes machinery: cache lookup, request, answer validation, audit trail."""
from __future__ import annotations

import dataclasses
import time
from typing import Any, Callable, Dict, List, Optional

from .cache import AnswerCache, append_audit, stable_key
from .client import chat_json
from .config import JudgeConfig, load_config

_AUDIT_CONTEXT: Dict[str, Any] = {}


def set_audit_context(**kw: Any) -> None:
    """Attach labels (e.g. model='gpt', scenario_id=...) to audit records. Never sent to the judge."""
    _AUDIT_CONTEXT.clear()
    _AUDIT_CONTEXT.update({k: v for k, v in kw.items() if v is not None})


class Judge:
    def __init__(self, cfg: JudgeConfig, offline: bool = False):
        self.cfg = cfg
        self.offline = offline  # offline: answer only from cache, never call the API
        self.cache = AnswerCache(cfg.cache_path)
        self.calls = 0
        self.cache_hits = 0

    def ask(
        self,
        kind: str,
        prompt_version: str,
        question: Dict[str, Any],
        build_messages: Callable[[Dict[str, Any]], List[Dict[str, str]]],
        validate: Callable[[Dict[str, Any]], bool],
        votes: int,
    ) -> List[Optional[Dict[str, Any]]]:
        """Return one validated answer per vote (None for a vote whose answer was malformed)."""
        answers: List[Optional[Dict[str, Any]]] = []
        for v in range(votes):
            vote_cfg = dataclasses.replace(self.cfg, seed=None if self.cfg.seed is None else self.cfg.seed + v)
            key = stable_key(kind, prompt_version, vote_cfg.public_fingerprint(), question, v)
            ans = self.cache.get(key)
            if ans is not None:
                self.cache_hits += 1
            else:
                if self.offline:
                    raise LookupError(f"offline judge: no cached answer for {kind} question {key[:12]}")
                ans = chat_json(vote_cfg, build_messages(question))
                self.calls += 1
                self.cache.put(key, ans)
            answers.append(ans if validate(ans) else None)
        append_audit(self.cfg.audit_log_path, {
            "t": time.time(), "kind": kind, "prompt_version": prompt_version, "judge_model": self.cfg.model,
            "question": question, "answers": answers, "context": dict(_AUDIT_CONTEXT),
        })
        return answers


_DEFAULT: Optional[Judge] = None


def default_judge() -> Judge:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Judge(load_config())
    return _DEFAULT
