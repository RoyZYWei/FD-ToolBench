#!/usr/bin/env python3
"""Phase 2: Automated Blind-Audio Secondary ASR Verification for Track B v4.0 & Coupled E2E-50.

Strictly reads ONLY played audio (`source.json` + `played-*.wav`, NEVER unplayed `output-*.wav`
or model native transcripts).

Pipeline per triggered case:
  Step 1: Slice exact played audio window & transcode to 16 kHz mono MP3 (64 kbps).
  Step 2: Blind re-transcription with multimodal judge (`input_audio`, effort=low, ZERO ground-truth leaked).
  Step 3: Material ASR-difference gate (entity / number / time / key-fact difference vs Whisper).
  Step 4: Only when material_diff=True -> feed blind-verified transcript into the EXACT SAME
          judge + deterministic rubric scorer (keeping original word timestamps frozen).
"""
from __future__ import annotations

import base64
import io
import json
import pathlib
import random
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import wave

try:
    from . import llm_client
except ImportError:
    import llm_client

BLIND_ASR_SYSTEM = (
    "You are an objective, verbatim speech-to-text transcriber. "
    "Transcribe ONLY what is clearly spoken in the provided played assistant audio clip. "
    "Do NOT guess, hallucinate, or complete cut-off words; mark genuinely unintelligible words as [unclear]. "
    "Pay strict phonetic attention to numbers (e.g., 15 vs 50, $1.25 vs $25), times, proper nouns, "
    "codes, and Chinese homophones (e.g., surnames/titles vs common nouns). "
    'Return valid JSON only: {"blind_transcript": "...", "audio_notes": "..."}.'
)

DIFF_GATE_SYSTEM = (
    "You compare two transcripts of the exact same audio clip: `whisper_transcript` (primary ASR) "
    "and `blind_audio_transcript` (secondary blind audio transcription). "
    "Determine whether there is any MATERIAL lexical difference in numbers, amounts, times, "
    "proper nouns, person/place/item names, technical terms, status words, or polarity/negation "
    "that could affect factual accuracy. Ignore punctuation, capitalization, minor filler words, "
    "and trivial spacing differences. "
    'Return valid JSON only: {"material_diff": true/false, "diff_items": ["..."], "reason": "..."}.'
)

BLIND_REJUDGE_ADDENDUM = (
    "\n\n[二次盲听音频核验附加说明]\n"
    "本样本在主评测中触发了 ASR 二次复核。输入 JSON 中的 `secondary_blind_audio_retranscription` 字段"
    "包含由独立盲听流程（未向听写员展示任何标准答案或工具结果）从用户实际听到的 `played-*.wav` 音频切片"
    "逐字转写得到的 `blind_audio_text`。对于该时间窗口内的具体词面（尤其是专有名词、数字、时间、金额），"
    "请以 `blind_audio_text` 作为用户实际听到的精确语音依据来判定内容准确性；"
    "但所有时间戳边界（`notice_start`/`notice_end`/`first_substantive_claim_ms`）仍必须严格引用原词级时间轴，"
    "且绝不得将音频截断处之后未播出的内容视为已说出。\n"
)


def require_ffmpeg_for_phase2() -> None:
    """Fail fast before judging if Phase 2 blind audio verification is enabled without `ffmpeg`."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "Phase 2 blind audio verification requires `ffmpeg` in PATH. "
            "Install `ffmpeg` or re-run with `--no-phase2`."
        )


def find_source_json(ev_dir: pathlib.Path, tier: str = "", cid: str = "") -> pathlib.Path:
    """Locate `source.json` inside the case's evidence directory."""
    _ = (tier, cid)
    cand = pathlib.Path(ev_dir) / "source.json"
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"source.json not found under {ev_dir}")


def slice_played_audio(
    ev_dir: pathlib.Path,
    tier: str,
    cid: str,
    start_ms: float,
    end_ms: float,
) -> tuple[bytes, float]:
    """Slice ONLY actually played WAV samples overlapping [start_ms, end_ms]."""
    src_p = find_source_json(ev_dir, tier, cid)
    src_dir = src_p.parent
    src_obj = json.loads(src_p.read_text(encoding="utf-8"))
    frags = []
    sr_out = None
    for c in src_obj.get("clips", []):
        wp = src_dir / pathlib.Path(c["path"]).name
        if not wp.exists():
            continue
        with wave.open(str(wp), "rb") as wav:
            sr = wav.getframerate()
            ch = wav.getnchannels()
            sw = wav.getsampwidth()
            sr_out = (ch, sw, sr)
            for seg in c.get("mapping", []):
                lo = seg["played_start_ms"]
                hi = seg["played_end_ms"]
                if hi < start_ms or lo > end_ms:
                    continue
                left = seg["sample_start"] + round(max(0.0, start_ms - lo) * sr / 1000.0)
                right = seg["sample_end"] - round(max(0.0, hi - end_ms) * sr / 1000.0)
                left = max(0, left)
                right = min(wav.getnframes(), right)
                if right > left:
                    wav.setpos(left)
                    frags.append((lo, wav.readframes(right - left)))
    if not frags or sr_out is None:
        return b"", 0.0
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out_wav:
        out_wav.setparams((sr_out[0], sr_out[1], sr_out[2], 0, "NONE", ""))
        for _, data in sorted(frags, key=lambda x: x[0]):
            out_wav.writeframes(data)
    wav_bytes = buf.getvalue()
    with wave.open(io.BytesIO(wav_bytes), "rb") as wchk:
        dur_s = wchk.getnframes() / float(wchk.getframerate())
    return wav_bytes, round(dur_s, 3)


def wav_to_mp3_chunks(wav_bytes: bytes, max_chunk_s: int = 25) -> list[bytes]:
    """Transcode played WAV slice to compact 16 kHz mono 64 kbps MP3, chunked if > max_chunk_s."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr = w.getframerate()
        nframes = w.getnframes()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        total_s = nframes / float(sr)
        if total_s <= max_chunk_s:
            mp3 = subprocess.check_output(
                ["ffmpeg", "-y", "-f", "wav", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-b:a", "64k", "-f", "mp3", "pipe:1"],
                input=wav_bytes,
                stderr=subprocess.DEVNULL,
            )
            return [mp3]
        chunks = []
        step = max_chunk_s * sr
        for pos in range(0, nframes, step):
            w.setpos(pos)
            raw = w.readframes(min(step, nframes - pos))
            cbuf = io.BytesIO()
            with wave.open(cbuf, "wb") as cw:
                cw.setparams((ch, sw, sr, 0, "NONE", ""))
                cw.writeframes(raw)
            mp3 = subprocess.check_output(
                ["ffmpeg", "-y", "-f", "wav", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-b:a", "64k", "-f", "mp3", "pipe:1"],
                input=cbuf.getvalue(),
                stderr=subprocess.DEVNULL,
            )
            chunks.append(mp3)
        return chunks


def call_json_stream(
    folder: pathlib.Path,
    system_prompt: str,
    user_content,
    *,
    model: str | None = None,
    effort: str = "low",
    max_tokens: int = 4096,
):
    """Streaming JSON chat completion using v4_pipeline.llm_client endpoint and credentials."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    eff_model = model or (llm_client._resolve_model() if hasattr(llm_client, "_resolve_model") else llm_client.MODEL)
    endpoint = llm_client._resolve_endpoint() if hasattr(llm_client, "_resolve_endpoint") else llm_client.ENDPOINT
    body = {
        "model": eff_model,
        "reasoning_effort": effort,
        "response_format": {"type": "json_object"},
        "max_tokens": max_tokens,
        "stream": True,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    key = llm_client._api_key()
    last_err = None
    for attempt in range(1, 10):
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Connection": "close",
            },
            method="POST",
        )
        t0 = time.time()
        try:
            content_parts = []
            model_ret = None
            usage = None
            with urllib.request.urlopen(req, timeout=180) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_s = line[5:].strip()
                    if data_s == "[DONE]":
                        break
                    chunk = json.loads(data_s)
                    if chunk.get("model"):
                        model_ret = chunk["model"]
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        if delta.get("content"):
                            content_parts.append(delta["content"])
            content = "".join(content_parts)
            if not content.strip():
                raise ValueError("Empty streamed content")
            parsed = llm_client._extract_json(content)
            elapsed = round(time.time() - t0, 2)
            llm_client.save_json(folder / "PARSED.json", parsed)
            llm_client.save_json(folder / "META.json", {"model": model_ret, "elapsed_s": elapsed, "usage": usage})
            return parsed, {"model": model_ret, "_elapsed_s": elapsed, "usage": usage}
        except urllib.error.HTTPError as exc:
            body_err = exc.read().decode("utf-8", errors="replace")[:240]
            if exc.code in (401, 402, 403):
                raise RuntimeError(f"Fatal judge auth/quota HTTP {exc.code}: {body_err}") from exc
            if exc.code == 400 and "max_tokens" in body_err.lower() and body.get("max_tokens", 0) > 8192:
                body["max_tokens"] = 8192
                continue
            last_err = RuntimeError(f"HTTP {exc.code}: {body_err}")
            wait = round(min(15.0, 2.0 * attempt) + random.uniform(0.3, 1.5), 1)
            time.sleep(wait)
        except Exception as exc:
            last_err = exc
            wait = round(min(15.0, 2.0 * attempt) + random.uniform(0.3, 1.5), 1)
            time.sleep(wait)
    raise last_err


def blind_transcribe_chunks(folder: pathlib.Path, mp3_chunks: list[bytes], language: str, domain: str) -> dict:
    """Blindly re-transcribe played MP3 chunks with zero reference/answer leakage."""
    folder = pathlib.Path(folder)
    parts, notes = [], []
    for idx, mp3 in enumerate(mp3_chunks):
        b64 = base64.b64encode(mp3).decode("ascii")
        user_content = [
            {
                "type": "text",
                "text": (
                    f"Language: {language} | Domain: {domain} | Segment {idx+1}/{len(mp3_chunks)}. "
                    "Transcribe this played assistant audio verbatim without guessing."
                ),
            },
            {"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}},
        ]
        parsed, _ = call_json_stream(folder / f"seg_{idx}", BLIND_ASR_SYSTEM, user_content, effort="low", max_tokens=4096)
        parts.append(str(parsed.get("blind_transcript", "")).strip())
        if parsed.get("audio_notes"):
            notes.append(str(parsed["audio_notes"]).strip())
    res = {"blind_transcript": " ".join(p for p in parts if p).strip(), "audio_notes": " | ".join(notes)}
    llm_client.save_json(folder / "blind_asr.json", res)
    return res
