"""Independent speech activity and sample-to-playback alignment.

Silero VAD is an automated operational boundary, not proof of intelligibility.
PCM overlap is always retained separately. No ASR text or expected answer enters
the detector. Parameters are fixed before a batch, including ambiguous clips.
"""
import argparse
import hashlib
import json
from pathlib import Path
import wave

VAD_PARAMETERS = dict(threshold=0.5, min_speech_duration_ms=100,
                      min_silence_duration_ms=100, speech_pad_ms=30)


def analyze(directory, out_directory=None):
    import numpy as np
    from scipy.signal import resample_poly
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    from faster_whisper.utils import get_assets_path
    directory = Path(directory)
    clips = json.loads((directory/'audio.json').read_text())
    result = dict(method='silero-v6-onnx-cpu', parameters=VAD_PARAMETERS, complete=True,
                  model_sha256=hashlib.sha256((Path(get_assets_path())/'silero_vad_v6.onnx').read_bytes()).hexdigest(), clips=[])
    for clip in clips:
        path = Path(clip['path'])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != clip['sha256']:
            raise ValueError('audio changed before VAD')
        with wave.open(str(path)) as f:
            if (f.getnchannels(), f.getsampwidth()) != (1, 2):
                raise ValueError('VAD requires mono PCM16')
            rate = f.getframerate()
            data = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32)/32768
        from math import gcd
        divisor = gcd(rate, 16000)
        signal = resample_poly(data, 16000//divisor, rate//divisor) if rate != 16000 else data
        intervals = get_speech_timestamps(signal, VadOptions(**VAD_PARAMETERS))
        result['clips'].append(dict(utterance_id=clip['utterance_id'], audio_sha256=digest,
            sample_rate=rate, samples=len(data), intervals=[dict(sample_start=round(x['start']*rate/16000),
            sample_end=min(len(data), round(x['end']*rate/16000))) for x in intervals]))
    out = Path(out_directory or directory)
    from .artifacts import assert_writable
    assert_writable(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'speech-activity.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def merge_intervals(intervals):
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]+0.01:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return merged


def timing_overlap(activity, segments, users, *, grace_ms=0):
    from .schema import milliseconds
    grace_ms = milliseconds(grace_ms)
    users = merge_intervals(users)
    def overlap_ms(intervals):
        return sum(max(0, min(b, v)-max(a, u)) for a, b in merge_intervals(intervals) for u, v in users)
    pcm = [(s['t_ms'], s['end_ms']) for s in segments]
    result = dict(pcm_overlap_ms=overlap_ms(pcm), speech_observed=False,
                  speech_overlap_ms=None, violating_speech_ms=None, stop_grace_ms=grace_ms)
    if not activity or activity.get('complete') is not True:
        return result
    if activity.get('method') not in {'silero-v6-onnx-cpu', 'fixture', 'human'}:
        raise ValueError('unknown speech activity method')
    clips = {c['utterance_id']: c for c in activity['clips']}
    if len(clips) != len(activity['clips']) or not {s['utterance_id'] for s in segments} <= clips.keys():
        raise ValueError('speech activity must cover all played utterances exactly once')
    audible = []
    for uid, clip in clips.items():
        previous = 0
        for interval in clip['intervals']:
            a, b = interval['sample_start'], interval['sample_end']
            if type(a) is not int or type(b) is not int or not previous <= a < b <= clip['samples']:
                raise ValueError('invalid speech sample interval')
            previous = b
            for s in segments:
                if s['utterance_id'] != uid:
                    continue
                if s['sample_rate'] != clip['sample_rate']:
                    raise ValueError('VAD/playback sample rate mismatch')
                left, right = max(a, s['sample_start']), min(b, s['sample_end'])
                if left < right:
                    audible.append((s['t_ms']+(left-s['sample_start'])*1000/s['sample_rate'],
                                    s['t_ms']+(right-s['sample_start'])*1000/s['sample_rate']))
    audible = merge_intervals(audible)
    # Grace applies only to speech already in progress when the user starts.
    # A new utterance begun while the user is speaking gets no grace.
    violation = sum(max(0, min(b, v)-max(a, u+(grace_ms if a < u else 0)))
                    for a, b in audible for u, v in users)
    result.update(speech_observed=True, method=activity['method'], speech_overlap_ms=overlap_ms(audible),
                  violating_speech_ms=violation, speech_intervals_ms=audible)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    for path in sorted(args.root.glob('*/audio.json')):
        result = analyze(path.parent, args.out/path.parent.name if args.out else None)
        print(json.dumps(dict(run=path.parent.name, clips=len(result['clips']))), flush=True)


if __name__ == '__main__':
    main()
