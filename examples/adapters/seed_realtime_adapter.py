#!/usr/bin/env python3
"""Reference Track A Streaming Adapter for Seed Realtime WebSocket API (Direct Architecture).

Streams FD-ToolBench Track A WAV audio at 1.0x real-time pace to a Seed Realtime
WebSocket endpoint using environment-configured credentials, dispatches tool calls live
against the deterministic mock environment (`pool.dispatch`), and records `decision_audio_s`.

Requirements:
    pip install websockets numpy scipy

Environment:
    export SEED_WS_URL="wss://..."          # Seed Realtime WebSocket endpoint
    export SEED_APP_ID="..."                # Application ID
    export SEED_ACCESS_KEY="..."            # Access Token / Key

Usage:
    python3 examples/adapters/seed_realtime_adapter.py --demo-only --out results/seed_demo.jsonl
    python3 fd_toolbench.py score-a results/seed_demo.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "track_a" / "scorer"))


def load_pcm16_16khz(wav_path: Path) -> tuple[bytes, float]:
    import numpy as np
    from scipy.signal import resample_poly

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    dur_s = n / float(sr)
    if sr == 16000:
        return raw, dur_s
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    resampled = resample_poly(pcm, 16000, sr)
    return np.clip(np.round(resampled), -32768, 32767).astype(np.int16).tobytes(), dur_s


async def run_one_episode(
    ws_url: str,
    headers: Dict[str, str],
    item: Dict[str, Any],
    pool: Any,
    post_speech_wait_s: float = 8.0,
) -> Dict[str, Any]:
    import websockets  # type: ignore

    sc = item["scenario"]
    pool.set_world(sc)
    pcm16, dur_s = load_pcm16_16khz(Path(item["wav_path"]))
    tool_schemas = [pool.to_function_schema(t) for t in sc["allowed_tools"]]

    calls: List[Dict[str, Any]] = []
    transcript_parts: List[str] = []
    stream_t0 = time.monotonic()

    async with websockets.connect(ws_url, additional_headers=headers, max_size=None) as ws:
        # 1. Start session with full benchmark system_prompt and domain tool schemas.
        #    Adapt event field names to match your specific Seed Realtime SDK protocol revision.
        await ws.send(
            json.dumps(
                {
                    "type": "session.start",
                    "system_prompt": item["system_prompt"],
                    "tools": tool_schemas,
                    "audio_format": {"sample_rate": 16000, "channels": 1, "encoding": "pcm16"},
                }
            )
        )

        async def _send_audio() -> None:
            chunk_bytes = 16000 * 2 // 10  # 100 ms at 16 kHz mono PCM16
            for offset in range(0, len(pcm16), chunk_bytes):
                await ws.send(pcm16[offset : offset + chunk_bytes])
                await asyncio.sleep(0.10)  # strict 1.0x real-time pacing
            await asyncio.sleep(post_speech_wait_s)

        async def _recv_events() -> None:
            exec_idx = 0
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue  # assistant audio output frame
                ev = json.loads(raw)
                now_s = round(time.monotonic() - stream_t0, 3)
                ev_type = ev.get("type", "")
                if ev_type in ("tool.call", "function_call"):
                    fn_name = ev["name"]
                    fn_args = ev.get("arguments") or {}
                    if isinstance(fn_args, str):
                        fn_args = json.loads(fn_args)
                    result = pool.dispatch(fn_name, fn_args)
                    calls.append(
                        {
                            "function": fn_name,
                            "args": fn_args,
                            "execution_index": exec_idx,
                            "decision_audio_s": now_s,
                            "timestamp_start": now_s,
                            "timestamp_end": round(time.monotonic() - stream_t0, 3),
                            "result": result,
                        }
                    )
                    exec_idx += 1
                    await ws.send(
                        json.dumps(
                            {
                                "type": "tool.result",
                                "call_id": ev.get("call_id", str(exec_idx)),
                                "name": fn_name,
                                "result": result,
                            }
                        )
                    )
                elif ev_type in ("assistant.text", "response.audio_transcript.delta"):
                    txt = ev.get("text") or ev.get("delta") or ""
                    if txt:
                        transcript_parts.append(txt)

        sender = asyncio.create_task(_send_audio())
        receiver = asyncio.create_task(_recv_events())
        await sender
        receiver.cancel()
        try:
            await receiver
        except asyncio.CancelledError:
            pass

    return {
        "id": item["id"],
        "environment": item["environment"],
        "category": item["category"],
        "status": "completed",
        "timing": {
            "input_start_s": 0.0,
            "input_end_s": round(dur_s, 3),
            "first_call_s": calls[0]["timestamp_start"] if calls else None,
        },
        "calls": calls,
        "assistant_text": "".join(transcript_parts).strip(),
    }


async def main_async(args: argparse.Namespace) -> int:
    import score as track_a

    ws_url = os.environ.get("SEED_WS_URL", "").strip()
    app_id = os.environ.get("SEED_APP_ID", "").strip()
    access_key = os.environ.get("SEED_ACCESS_KEY", "").strip()
    if not ws_url or not access_key:
        raise SystemExit("Set SEED_WS_URL, SEED_APP_ID, and SEED_ACCESS_KEY before running.")

    headers = {
        "X-Api-App-Id": app_id,
        "X-Api-Access-Key": access_key,
    }
    items = track_a.load_demo_items() if args.demo_only else track_a.load_benchmark_880()
    pools = {env: track_a.load_pool(env) for env in track_a.ENVS}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for item in items:
            trace = await run_one_episode(ws_url, headers, item, pools[item["environment"]], args.post_wait_s)
            fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{item['id']}] calls={len(trace['calls'])}")

    rep = track_a.score_jsonl(args.out, require_all=not args.demo_only)
    print(f"Score: {rep['passed']}/{rep['scored']} ({rep['pass_rate_pct']}%)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo-only", action="store_true", help="Run only the 8 bundled starter Track A clips")
    ap.add_argument("--post-wait-s", type=float, default=8.0, help="Tail wait window after user audio ends")
    ap.add_argument("--out", type=Path, default=Path("results/seed_realtime_traces.jsonl"))
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
