"""Shared deterministic stateful mock utilities for Track A v3 environments."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def merge(base: Any, extra: Any) -> Any:
    if not extra:
        return copy.deepcopy(base)
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def det_id(prefix: str, *parts: Any) -> str:
    raw = "|".join(str(p) for p in parts)
    h = hashlib.sha256(raw.encode()).hexdigest()[:6].upper()
    return f"{prefix}-{h}"


def norm_id_token(val: Any) -> str:
    """Normalize spoken/typed alphanumeric IDs by stripping spaces, hyphens, underscores and uppercasing."""
    return re.sub(r"[\s\-_]+", "", str(val or "")).upper()


def load_env_assets(env_dir: Path) -> tuple[dict[str, dict], dict, dict, dict]:
    tdir = env_dir / "tools"
    proto = json.loads((tdir / "_protocol.json").read_text())
    tools: dict[str, dict] = {}
    for p in sorted(tdir.rglob("*.json")):
        if p.name.startswith("_"):
            continue
        t = json.loads(p.read_text())
        tools[t["name"]] = t
    world_base = json.loads((env_dir / "world_base.json").read_text())
    context_base = json.loads((env_dir / "user_context_base.json").read_text())
    return tools, proto, world_base, context_base


def coerce_call_args(spec: dict, kwargs: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Validate and coerce wire-type arguments according to tool schema.

    Fixes:
      - Stringified booleans ('false'/'False'/'0'/'no' -> False, 'true'/'True'/'1'/'yes' -> True)
        instead of Python truthiness bool('false') == True.
      - Stringified numbers ('425' -> 425, '72.0' -> 72 for int; '72.5' -> 72.5 for float)
        preventing TypeError on comparisons/arithmetic and preserving canonical state types.
      - Optional unset empty string '' on non-required args -> None (when '' not in x_enum).
    """
    arg_map = {a["name"]: a for a in spec.get("args", [])}
    cleaned: dict[str, Any] = {}

    for k, v in kwargs.items():
        if k not in arg_map:
            return {}, f"Unknown argument {k!r}"
        a = arg_map[k]
        req = bool(a.get("required"))
        atype = a.get("type", "str")
        enum = a.get("x_enum")

        if v is None:
            cleaned[k] = None
            continue

        # Optional empty string '' -> None (unless required or explicitly allowed in enum)
        if isinstance(v, str) and v.strip() == "" and not req and (enum is None or "" not in enum):
            cleaned[k] = None
            continue

        if atype == "bool":
            if isinstance(v, bool):
                cv = v
            elif isinstance(v, (int, float)) and v in (0, 1):
                cv = bool(v)
            elif isinstance(v, str):
                low = v.strip().lower()
                if low in ("true", "1", "yes"):
                    cv = True
                elif low in ("false", "0", "no"):
                    cv = False
                else:
                    return {}, f"Invalid boolean value {v!r} for {k!r}"
            else:
                return {}, f"Invalid boolean value {v!r} for {k!r}"
            cleaned[k] = cv
        elif atype == "int":
            if isinstance(v, bool):
                return {}, f"Invalid integer value {v!r} for {k!r}"
            if isinstance(v, int):
                cv = v
            elif isinstance(v, float) and v.is_integer():
                cv = int(v)
            elif isinstance(v, str):
                s = v.strip()
                try:
                    fv = float(s)
                    if not fv.is_integer():
                        return {}, f"Invalid integer value {v!r} for {k!r}"
                    cv = int(fv)
                except ValueError:
                    return {}, f"Invalid integer value {v!r} for {k!r}"
            else:
                return {}, f"Invalid integer value {v!r} for {k!r}"
            cleaned[k] = cv
        elif atype == "float":
            if isinstance(v, bool):
                return {}, f"Invalid numeric value {v!r} for {k!r}"
            if isinstance(v, (int, float)):
                cv = float(v)
            elif isinstance(v, str):
                try:
                    cv = float(v.strip())
                except ValueError:
                    return {}, f"Invalid numeric value {v!r} for {k!r}"
            else:
                return {}, f"Invalid numeric value {v!r} for {k!r}"
            cleaned[k] = cv
        else:
            cleaned[k] = v

        if enum is not None and cleaned[k] is not None and cleaned[k] not in enum:
            return {}, f"Invalid value {cleaned[k]!r} for {k!r}; allowed: {enum}"

    for a in spec.get("args", []):
        name = a["name"]
        if a.get("required") and (name not in cleaned or cleaned[name] is None or (isinstance(cleaned[name], str) and cleaned[name].strip() == "")):
            return {}, f"Missing required argument {name!r}"

    return cleaned, None


def validate_call_args(spec: dict, kwargs: dict[str, Any]) -> str | None:
    _, err = coerce_call_args(spec, kwargs)
    return err


def to_function_schema(spec: dict) -> dict:
    type_map = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array", "dict": "object"}
    props = {}
    req = []
    for a in spec.get("args", []):
        p = {"type": type_map.get(a["type"], "string"), "description": a.get("doc", "")}
        if "x_enum" in a:
            p["enum"] = a["x_enum"]
        props[a["name"]] = p
        if a.get("required"):
            req.append(a["name"])
    return {
        "type": "function",
        "function": {
            "name": spec["name"],
            "description": spec["description"],
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }
