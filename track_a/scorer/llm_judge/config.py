"""Judge configuration: judge_config.json next to this file, overridden by FDB_JUDGE_* environment variables."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = HERE / "judge_config.json"


class JudgeConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class JudgeConfig:
    api_key: str
    base_url: str
    model: str = "gpt-4o"
    azure_api_version: str = ""
    extra_headers: Dict[str, str] = field(default_factory=dict)
    temperature: float = 0.0
    seed: Optional[int] = 20261129
    max_tokens: int = 400
    timeout_s: float = 60.0
    max_retries: int = 5
    # 3-vote majority for slot_judge gives near-100% uncached reproducibility at negligible cost (~25-45 calls per
    # full 880-item model trace); override via judge_config.json or FDB_JUDGE_SLOT_VOTES=1 for single-vote fast mode.
    slot_votes: int = 3
    response_votes: int = 1
    sna_votes: int = 1
    floor_votes: int = 1
    cache_path: str = str(HERE / "cache" / "judge_cache.sqlite")
    audit_log_path: str = str(HERE / "cache" / "judge_audit.jsonl")

    def public_fingerprint(self) -> Dict[str, Any]:
        """Everything that changes a judgment, without the secret. Stored with every cached answer."""
        return {
            "model": self.model,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
        }


def load_config(path: Optional[str] = None, require_credentials: bool = True) -> JudgeConfig:
    cfg_path = Path(path or os.environ.get("FDB_JUDGE_CONFIG") or DEFAULT_CONFIG_PATH)
    raw: Dict[str, Any] = {}
    if cfg_path.is_file():
        raw = {k: v for k, v in json.loads(cfg_path.read_text()).items() if not k.startswith("_")}
    env_map = {
        "FDB_JUDGE_API_KEY": "api_key",
        "FDB_JUDGE_BASE_URL": "base_url",
        "FDB_JUDGE_MODEL": "model",
        "FDB_JUDGE_AZURE_API_VERSION": "azure_api_version",
        "FDB_JUDGE_CACHE": "cache_path",
        "FDB_JUDGE_AUDIT_LOG": "audit_log_path",
    }
    for env, key in env_map.items():
        if os.environ.get(env):
            raw[key] = os.environ[env]
    if os.environ.get("FDB_JUDGE_SLOT_VOTES"):
        raw["slot_votes"] = int(os.environ["FDB_JUDGE_SLOT_VOTES"])
    if os.environ.get("FDB_JUDGE_SEED"):
        raw["seed"] = int(os.environ["FDB_JUDGE_SEED"])
    for key in ("cache_path", "audit_log_path"):
        if not raw.get(key):
            raw.pop(key, None)
    raw.setdefault("api_key", "")
    raw.setdefault("base_url", "")
    if require_credentials and (not raw["api_key"] or not raw["base_url"]):
        raise JudgeConfigError(
            f"LLM judge needs api_key and base_url: fill {DEFAULT_CONFIG_PATH.name} "
            f"(copy judge_config.example.json) or set FDB_JUDGE_API_KEY / FDB_JUDGE_BASE_URL."
        )
    known = set(JudgeConfig.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise JudgeConfigError(f"Unknown judge config keys: {sorted(unknown)}")
    return JudgeConfig(**raw)
