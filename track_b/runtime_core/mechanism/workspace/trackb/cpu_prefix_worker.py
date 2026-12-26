"""Isolated CPU Whisper prefix transcription with the shared ASR slot cap."""
import base64
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
SLOTS = ROOT / ".runtime/prefix-slots"
MODEL = None
MODEL_NAME = None
LANGUAGE = None
ROUTING_VERSION = 'listener-bilingual-acoustic-r6'


def select_language(audio):
    if LANGUAGE == 'en':
        return dict(version=ROUTING_VERSION, decoded_language='en', mode='english_only_model')
    if LANGUAGE == 'zh':
        return dict(version=ROUTING_VERSION, decoded_language='zh', mode='mandarin_locked')
    # Use the acoustic encoder's language candidates. Forced-language
    # transcribe() reports a synthetic language probability of 1.0.
    detected, probability, candidates = MODEL.detect_language(audio=audio)
    runner_up = candidates[1][1]
    corroborates_english = (detected == 'en' and probability >= 0.96
                            and probability - runner_up >= 0.35)
    return dict(version=ROUTING_VERSION, detected_language=detected,
                detected_probability=probability, language_candidates=candidates[:4],
                decoded_language='en' if corroborates_english else 'zh',
                mode='acoustic_english' if corroborates_english else 'multilingual_mandarin_default')


def transcribe(pcm):
    import numpy as np
    start = time.monotonic()
    while time.monotonic()-start < 0.75:
        for i in range(8):
            with (SLOTS / f'asr-{i}.lock').open('a') as slot:
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                audio = np.frombuffer(pcm, dtype='<i2').astype(np.float32)/32768
                inference_started = time.monotonic()
                routing = select_language(audio)
                routing['elapsed_ms'] = (time.monotonic()-inference_started)*1000
                segments, _ = MODEL.transcribe(audio, beam_size=1, temperature=0,
                    language=routing['decoded_language'], condition_on_previous_text=False, vad_filter=False,
                    without_timestamps=True,max_new_tokens=48)
                decoded = [dict(start=s.start,end=s.end,text=s.text) for s in segments
                           if s.no_speech_prob < 0.6]
                return dict(text=' '.join(s['text'].strip() for s in decoded),segments=decoded,routing=routing,
                            slot_wait_ms=(inference_started-start)*1000,
                            inference_ms=(time.monotonic()-inference_started)*1000)
        time.sleep(0.05)
    raise TimeoutError('Shared ASR slots occupied')


def initialize():
    global MODEL, MODEL_NAME, LANGUAGE
    from faster_whisper import WhisperModel
    LANGUAGE = os.environ.get('TRACKB_LISTENER_LANGUAGE') or None
    english = LANGUAGE=='en'
    directory = ROOT/'models' if english else Path(__file__).resolve().parents[2]/'models'
    MODEL_NAME='faster-whisper-small.en' if english else 'faster-whisper-small'
    local_dir = directory / MODEL_NAME
    env_var = 'TRACKB_PREFIX_EN_MODEL' if english else 'TRACKB_PREFIX_ZH_MODEL'
    model_ref = os.environ.get(env_var) or (str(local_dir) if local_dir.exists() else ('small.en' if english else 'small'))
    MODEL = WhisperModel(model_ref,device='cpu',compute_type='int8',
                         cpu_threads=2 if english else 4,local_files_only=Path(model_ref).exists())


def main():
    started=time.monotonic()
    if MODEL is None:
        initialize()
    loaded=time.monotonic()
    warm=transcribe(bytes(16000*2))
    print(json.dumps(dict(ready=True,model=MODEL_NAME,language=LANGUAGE,
                          routing_version=ROUTING_VERSION,
                          model_load_ms=(loaded-started)*1000,warm_inference_ms=warm['inference_ms'],
                          warm_slot_wait_ms=warm['slot_wait_ms'])),flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        pcm = base64.b64decode(request['pcm'], validate=True)
        started = time.perf_counter()
        result = dict(id=request['id'], text='', segments=[], audio_samples=len(pcm)//2, role='UNCERTAIN')
        try:
            decoded = transcribe(pcm)
            result.update(text=decoded['text'], segments=decoded['segments'],
                          routing=decoded['routing'],
                          discarded_reason=decoded.get('discarded_reason'),
                          inference_ms=decoded['inference_ms'],slot_wait_ms=decoded['slot_wait_ms'])
        except (OSError, ValueError, RuntimeError) as exc:
            result['asr_error'] = type(exc).__name__
            result['asr_http_status'] = getattr(exc, 'code', None)
        result['asr_elapsed_ms'] = (time.perf_counter()-started)*1000
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
