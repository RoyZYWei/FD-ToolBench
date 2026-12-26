#!/usr/bin/env python3
"""Minimal Track B custom agent Port template.

Track B's transport-independent harness (`track_b/runtime_core/mechanism/workspace/trackb/harness.py`)
runs any full-duplex voice agent that implements three async methods:
  1. `send_audio(pcm: bytes, sample_rate: int)` — receive 16 kHz mono PCM16 user audio frames.
  2. `send_tool_result(result: MockResult)`     — receive deterministic tool results released by
                                                  Track B's causal MockToolController broker.
  3. `receive() -> AsyncIterator[dict]`         — yield canonical Track B events:
       - {"type": "tool.call", "call_id": str, "tool": str, "arguments": dict}
       - {"type": "audio.pcm", "utterance_id": str, "pcm": bytes, "sample_rate": 24000}
       - {"type": "assistant.interrupted", "utterance_id": str, ...}   (optional on barge-in)
       - {"type": "assistant.transcript", "utterance_id": str, "text": str}

See full production adapters in:
  - track_b/runtime_core/mechanism/workspace/trackb/gptlive_adapter.py
  - track_b/runtime_core/mechanism/workspace/seed_adapter.py
  - track_b/runtime_core/mechanism/qwen_adapter.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "track_b/runtime_core/mechanism/workspace"))

from trackb.harness import run_session  # noqa: E402


class MyCustomDuplexPort:
    """Skeleton Port implementation for integrating any new voice agent into Track B."""

    def __init__(self, scenario: Dict[str, Any]):
        self.scenario = scenario
        self.clock = None
        self._incoming: asyncio.Queue[Dict[str, Any] | None] = asyncio.Queue()

    def bind_clock(self, clock: Any) -> None:
        self.clock = clock

    async def send_audio(self, pcm: bytes, sample_rate: int = 16000) -> None:
        """Forward a 16 kHz PCM16 frame to your voice agent (WebSocket / gRPC / local GPU)."""
        # TODO: stream `pcm` to your agent session
        _ = (pcm, sample_rate)

    async def send_tool_result(self, result: Any) -> None:
        """Inject the broker-released deterministic mock tool result into your voice agent.

        Fields on `result`:
          - result.call_id: matching tool call ID
          - result.tool:    tool name
          - result.result:  JSON-serializable dict payload released at the causal benchmark trigger
        """
        # TODO: forward `result.result` to your agent's tool-response channel
        _ = result

    async def playback_cancelled(self, receipt: Dict[str, Any]) -> None:
        """Optional hook called when the client sink cancels buffered playback on barge-in."""
        _ = receipt

    async def receive(self) -> AsyncIterator[Dict[str, Any]]:
        """Yield canonical Track B events emitted by your voice agent until session end."""
        while True:
            event = await self._incoming.get()
            if event is None:
                break
            yield event


async def _smoke_check_import() -> None:
    print("Track B harness & custom Port interface imported cleanly:", run_session.__name__)
    print("Implement send_audio / send_tool_result / receive on MyCustomDuplexPort to evaluate a live model.")


if __name__ == "__main__":
    asyncio.run(_smoke_check_import())
