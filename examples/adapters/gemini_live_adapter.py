#!/usr/bin/env python3
"""Reference Track A Streaming Adapter for Gemini Live API (Direct Architecture).

Streams FD-ToolBench Track A 24 kHz WAVs (resampled to 16 kHz mono PCM16 at 1.0x pace)
to Gemini Live via `google-genai`, executes live tool calls against the deterministic
mock environment (`pool.dispatch`), and emits official Track A JSONL traces.

Requirements:
    pip install google-genai numpy scipy

Environment:
    export GEMINI_API_KEY="..."
    export GEMINI_LIVE_MODEL="gemini-2.5-flash-native-audio-preview-09-2025"  # or your target Live model

Usage:
    python3 examples/adapters/gemini_live_adapter.py --demo-only --out results/gemini_live_demo.jsonl
    python3 fd_toolbench.py score-a results/gemini_live_demo.jsonl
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
    """Load a 24 kHz mono PCM16 WAV and resample to 16 kHz mono PCM16 for Gemini Live."""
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
    out = np.clip(np.round(resampled), -32768, 32767).astype(np.int16).tobytes()
    return out, dur_s


def to_gemini_tool_declarations(pool: Any, allowed_tools: List[str]) -> List[Dict[str, Any]]:
    decls = []
    for name in allowed_tools:
        schema = pool.to_function_schema(name)
        decls.append(
            {
                "name": schema["name"],
                "description": schema.get("description", ""),
                "parameters": schema.get("parameters", {"type": "object", "properties": {}}),
            }
        )
    return [{"function_declarations": decls}]


async def run_one_episode(
    client: Any,
    model: str,
    item: Dict[str, Any],
    pool: Any,
    post_speech_wait_s: float = 8.0,
) -> Dict[str, Any]:
    from google.genai import types  # type: ignore

    sc = item["scenario"]
    pool.set_world(sc)
    pcm16, dur_s = load_pcm16_16khz(Path(item["wav_path"]))
    tools = to_gemini_tool_declarations(pool, sc["allowed_tools"])

    config = {
        "response_modalities": ["AUDIO"],
        "system_instruction": item["system_prompt"],
        "tools": tools,
    }

    calls: List[Dict[str, Any]] = []
    transcript_parts: List[str] = []
    stream_t0 = time.monotonic()

    async with client.aio.live.connect(model=model, config=config) as session:
        async def _send_audio() -> None:
            chunk_bytes = 16000 * 2 // 10  # 100 ms chunks at 16 kHz mono PCM16
            for offset in range(0, len(pcm16), chunk_bytes):
                chunk = pcm16[offset : offset + chunk_bytes]
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")
                )
                await asyncio.sleep(0.10)  # strict 1.0x real-time pacing
            await asyncio.sleep(post_speech_wait_s)

        async def _recv_events() -> None:
            exec_idx = 0
            async for resp in session.receive():
                now_s = round(time.monotonic() - stream_t0, 3)
                if getattr(resp, "tool_call", None):
                    fn_responses = []
                    for fc in resp.tool_call.function_calls:
                        fn_name = fc.name
                        fn_args = dict(fc.args or {})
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
                        fn_responses.append(
                            types.FunctionResponse(id=fc.id, name=fn_name, response=result)
                        )
                    await session.send_tool_response(function_responses=fn_responses)

                sc_content = getattr(resp, "server_content", None)
                if sc_content and getattr(sc_content, "output_transcription", None):
                    txt = getattr(sc_content.output_transcription, "text", "")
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
    from google import genai  # type: ignore

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY before running gemini_live_adapter.py.")
    model = args.model or os.environ.get("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-09-2025")

    client = genai.Client(api_key=api_key)
    items = track_a.load_demo_items() if args.demo_only else track_a.load_benchmark_880()
    pools = {env: track_a.load_pool(env) for env in track_a.ENVS}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for item in items:
            trace = await run_one_episode(client, model, item, pools[item["environment"]], args.post_wait_s)
            fh.write(json.dumps(trace, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{item['id']}] calls={len(trace['calls'])}")

    rep = track_a.score_jsonl(args.out, require_all=not args.demo_only)
    print(f"Score: {rep['passed']}/{rep['scored']} ({rep['pass_rate_pct']}%)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo-only", action="store_true", help="Run only the 8 bundled starter Track A clips")
    ap.add_argument("--model", default="", help="Override GEMINI_LIVE_MODEL")
    ap.add_argument("--post-wait-s", type=float, default=8.0, help="Tail wait window after user audio ends")
    ap.add_argument("--out", type=Path, default=Path("results/gemini_live_traces.jsonl"))
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
