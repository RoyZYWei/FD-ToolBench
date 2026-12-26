#!/usr/bin/env python3
"""Reference WebSocket streaming adapter template for OpenAI/Qwen-Realtime-compatible voice agents on Track A.

Requires:
    pip install websockets

Usage:
    export REALTIME_WS_URL="wss://api.openai.com/v1/realtime?model=gpt-realtime"
    export REALTIME_API_KEY="your-api-key"
    python3 examples/track_a_realtime_ws_template.py --demo-only --out results/my_realtime_traces.jsonl
    python3 fd_toolbench.py score-a results/my_realtime_traces.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "track_a" / "scorer"))

import score as track_a_score  # noqa: E402


def read_wav_pcm24k(wav_path: Path) -> tuple[bytes, float]:
    with wave.open(str(wav_path), "rb") as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 24000, 2), (
            f"Expected 24kHz mono PCM16, got {(w.getnchannels(), w.getframerate(), w.getsampwidth())}"
        )
        pcm = w.readframes(w.getnframes())
        return pcm, w.getnframes() / 24000.0


async def eval_one_realtime_ws(
    ws_url: str,
    api_key: str,
    item: Dict[str, Any],
    pool: Any,
    chunk_ms: int = 100,
    tail_silence_s: float = 6.0,
) -> Dict[str, Any]:
    import websockets

    pool.set_world(item["scenario"])
    tools = [
        {"type": "function", **pool.to_function_schema(name)["function"]}
        for name in item["scenario"]["allowed_tools"]
    ]
    pcm, dur_s = read_wav_pcm24k(item["wav_path"])
    bytes_per_chunk = int(24000 * 2 * (chunk_ms / 1000.0))

    calls: List[Dict[str, Any]] = []
    transcripts: List[str] = []
    headers = {"Authorization": f"Bearer {api_key}"}

    async with websockets.connect(ws_url, additional_headers=headers, max_size=16 * 1024 * 1024) as ws:
        # 1. Configure session with scenario policy & mock tool schemas
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "instructions": item["system_prompt"],
                "tools": tools,
                "tool_choice": "auto",
                "input_audio_format": "pcm16",
                "turn_detection": {"type": "server_vad"},
            },
        }))

        t0 = time.monotonic()
        done_streaming = asyncio.Event()

        async def sender() -> None:
            # Stream input audio in real-time paced chunks, followed by tail silence
            silence = bytes(bytes_per_chunk)
            for off in range(0, len(pcm), bytes_per_chunk):
                chunk = pcm[off:off + bytes_per_chunk]
                await ws.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(chunk).decode("ascii"),
                }))
                await asyncio.sleep(chunk_ms / 1000.0)
            for _ in range(int(tail_silence_s * 1000 // chunk_ms)):
                await ws.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(silence).decode("ascii"),
                }))
                await asyncio.sleep(chunk_ms / 1000.0)
            done_streaming.set()

        async def receiver() -> None:
            while True:
                timeout = 3.0 if done_streaming.is_set() else 30.0
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                except asyncio.TimeoutError:
                    if done_streaming.is_set():
                        break
                    continue
                ev = json.loads(raw)
                etype = ev.get("type", "")

                if etype == "response.function_call_arguments.done":
                    t_call = round(time.monotonic() - t0, 4)
                    fn_name = ev["name"]
                    call_id = ev["call_id"]
                    try:
                        args_obj = json.loads(ev.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args_obj = {}
                    try:
                        res = pool.dispatch(fn_name, args_obj)
                    except Exception as exc:
                        res = {"status": "error", "message": str(exc)}
                    t_end = round(max(time.monotonic() - t0, t_call + 0.001), 4)
                    calls.append({
                        "function": fn_name,
                        "args": args_obj,
                        "call_id": call_id,
                        "execution_index": len(calls),
                        "timestamp_start": t_call,
                        "timestamp_end": t_end,
                        "result": res,
                    })
                    await ws.send(json.dumps({
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": json.dumps(res, ensure_ascii=False),
                        },
                    }))
                    await ws.send(json.dumps({"type": "response.create"}))

                elif etype == "response.audio_transcript.done" or etype == "response.output_audio_transcript.done":
                    if ev.get("transcript"):
                        transcripts.append(ev["transcript"])

        await asyncio.gather(sender(), receiver())

    return {
        "id": item["id"],
        "environment": item["environment"],
        "category": item["category"],
        "status": "completed",
        "timing": {
            "input_start_s": 0.0,
            "input_end_s": round(dur_s, 4),
            "first_call_s": calls[0]["timestamp_start"] if calls else None,
        },
        "calls": calls,
        "assistant_text": " ".join(transcripts).strip(),
    }


async def main_async(args) -> None:
    ws_url = os.environ.get("REALTIME_WS_URL")
    api_key = os.environ.get("REALTIME_API_KEY")
    if not ws_url or not api_key:
        raise SystemExit("Set REALTIME_WS_URL and REALTIME_API_KEY environment variables first.")

    items = track_a_score.load_demo_items() if args.demo_only else track_a_score.load_benchmark_880()
    pools = {env: track_a_score.load_pool(env) for env in track_a_score.ENVS}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for idx, item in enumerate(items, 1):
            trace = await eval_one_realtime_ws(ws_url, api_key, item, pools[item["environment"]])
            fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{idx}/{len(items)}] {item['id']} calls={len(trace['calls'])}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="OpenAI/Qwen Realtime WebSocket Track A template")
    ap.add_argument("--demo-only", action="store_true", help="Evaluate only the 8 bundled starter clips")
    ap.add_argument("--out", type=Path, default=Path("results/realtime_ws_traces.jsonl"))
    asyncio.run(main_async(ap.parse_args()))
