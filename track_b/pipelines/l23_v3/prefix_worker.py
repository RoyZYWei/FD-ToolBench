"""v19 portable GPU prefix worker: Simplified Chinese prompt stabilization + max_new_tokens=80 for 16s window."""
import fcntl
import os
import time
from pathlib import Path

if prefix_devices := os.environ.get("TRACKB_PREFIX_CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = prefix_devices

from trackb import cpu_prefix_worker as worker
from faster_whisper import WhisperModel

root = Path(__file__).resolve().parents[2]
worker.SLOTS = root / ".runtime/prefix-slots"
worker.SLOTS.mkdir(parents=True, exist_ok=True)
worker.LANGUAGE = os.environ["TRACKB_LISTENER_LANGUAGE"]
english = worker.LANGUAGE == "en"
worker.MODEL_NAME = "faster-whisper-small.en" if english else "faster-whisper-small"
model_var = "TRACKB_PREFIX_EN_MODEL" if english else "TRACKB_PREFIX_ZH_MODEL"
_local_dir = root / "models" / worker.MODEL_NAME
_hf_default = "small.en" if english else "small"
model_path = os.environ.get(model_var) or (str(_local_dir) if _local_dir.exists() else _hf_default)
_local_flag = os.environ.get("TRACKB_ASR_LOCAL_ONLY", "").strip().lower()
_local_only = (_local_flag in ("1", "true", "yes")) if _local_flag else Path(model_path).exists()
_dev = os.environ.get("TRACKB_PREFIX_DEVICE", os.environ.get("TRACKB_ASR_DEVICE", "cuda"))
_ct = os.environ.get("TRACKB_PREFIX_COMPUTE", "float16" if _dev == "cuda" else "int8")
try:
    worker.MODEL = WhisperModel(
        model_path,
        device=_dev,
        compute_type=_ct,
        local_files_only=_local_only,
    )
except Exception:
    if _dev == "cuda":
        worker.MODEL = WhisperModel(
            model_path,
            device="cpu",
            compute_type="int8",
            local_files_only=_local_only,
        )
    else:
        raise


def _transcribe_v19(pcm):
    import numpy as np
    start = time.monotonic()
    while time.monotonic() - start < 0.75:
        for i in range(8):
            with (worker.SLOTS / f"asr-{i}.lock").open("a") as slot:
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
                inference_started = time.monotonic()
                routing = worker.select_language(audio)
                routing["elapsed_ms"] = (time.monotonic() - inference_started) * 1000
                lang = routing["decoded_language"]
                init_prompt = "以下是普通话简体中文对话。" if lang == "zh" else None
                segments, _ = worker.MODEL.transcribe(
                    audio,
                    beam_size=1,
                    temperature=0,
                    language=lang,
                    initial_prompt=init_prompt,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    without_timestamps=True,
                    max_new_tokens=80,
                )
                decoded = [
                    dict(start=s.start, end=s.end, text=s.text)
                    for s in segments
                    if s.no_speech_prob < 0.6
                ]
                return dict(
                    text=" ".join(s["text"].strip() for s in decoded),
                    segments=decoded,
                    routing=routing,
                    slot_wait_ms=(inference_started - start) * 1000,
                    inference_ms=(time.monotonic() - inference_started) * 1000,
                )
        time.sleep(0.02)
    raise TimeoutError("Shared ASR slots occupied")


worker.transcribe = _transcribe_v19
worker.main()
