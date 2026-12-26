from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def milliseconds(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"expected finite nonnegative relative milliseconds: {value!r}")
    return float(value)


@dataclass
class Event:
    type: str
    t_ms: float
    end_ms: float | None = None
    text: str = ""
    tool: str | None = None
    result: Any = None
    facts: list[str] = field(default_factory=list)
    utterance_id: str | None = None
    payload: dict = field(default_factory=dict)

    def __post_init__(self):
        self.t_ms = milliseconds(self.t_ms)
        if self.end_ms is not None:
            self.end_ms = milliseconds(self.end_ms)
            if self.end_ms < self.t_ms:
                raise ValueError("event end precedes start")
        if not self.type:
            raise ValueError("event type required")

    @classmethod
    def from_dict(cls, raw: dict) -> Event:
        p = dict(raw.get("payload") or {})
        p.update({k: v for k, v in raw.items() if k != "payload"})
        if "t_ms" in p:
            t = p["t_ms"]
        elif "time_seconds" in p:
            t = p["time_seconds"] * 1000
        elif "at_ms" in p and p.get("clock") == "relative":
            t = p["at_ms"]
        else:
            raise ValueError("relative t_ms/time_seconds required; normalize epoch/server clocks explicitly")
        uid = p.get("utterance_id", p.get("generation_id"))
        result = p["result"] if "result" in p else p.get("output")
        return cls(type=str(p.get("type", p.get("event", ""))), t_ms=t,
                   end_ms=p.get("end_ms"), text=str(p.get("text") or ""),
                   tool=p.get("tool", p.get("name")), result=result,
                   facts=list(p.get("facts") or []),
                   utterance_id=str(uid) if uid is not None else None, payload=p)

    def as_dict(self) -> dict:
        d = dict(self.payload)
        d.update(type=self.type, t_ms=self.t_ms)
        for k in ("end_ms", "tool", "result", "utterance_id"):
            if getattr(self, k) is not None:
                d[k] = getattr(self, k)
        if self.text:
            d["text"] = self.text
        if self.facts:
            d["facts"] = self.facts
        d.pop("payload", None)
        return d


def load_events(path: str) -> list[Event]:
    p = Path(path)
    if p.suffix == ".jsonl":
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    else:
        raw = json.loads(p.read_text())
        rows = raw.get("events") if isinstance(raw, dict) else raw
        if not isinstance(rows, list):
            raise ValueError("expected event array or object with events")
    return sorted([Event.from_dict(row) for row in rows], key=lambda e: e.t_ms)
