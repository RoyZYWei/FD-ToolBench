"""Check source spans, submitted audio, and provider-wire hashes before admission."""
import hashlib,wave
from benchmark_measurement.io import read,digest
from pathlib import Path

def pcm(path):
    with wave.open(str(path),'rb') as f:
        assert (f.getnchannels(),f.getsampwidth())==(1,2)
        return f.readframes(f.getnframes()),f.getframerate()

def verify_input(d, *, require_wire=True):
    d=Path(d);s=read(d/'scenario.json');capture=read(d/'input-capture.json');sources={}
    for u in [s['initial_user'],*s['followups']]:
        p=Path(u['audio']['path']);assert digest(p)==u['audio']['sha256']
        raw,rate=pcm(p);assert rate==16000 and len(raw)//2==u['audio']['sample_count']
        sources[u['utterance_id']]=raw
    expected=bytearray();blocks=[]
    for f in capture['frames']:
        block=bytearray(round((f['capture_end_ms']-f['capture_start_ms'])*32))
        for sp in f['source_spans']:
            raw=sources[sp['utterance_id']][sp['source_sample_start']*2:sp['source_sample_end']*2]
            offset=sp['frame_sample_start']*2;assert offset+len(raw)<=len(block)
            block[offset:offset+len(raw)]=raw
        blocks.append(bytes(block));expected.extend(block)
    sent,rate=pcm(d/'input-sent.wav');assert rate==16000 and sent==expected,'CAPTURE_PCM_MISMATCH'
    h=lambda b:hashlib.sha256(b).hexdigest()
    if (d/'wire-input.wav').exists():
        wire,rate=pcm(d/'wire-input.wav');frames=read(d/'wire-input-frames.json')
        assert len(frames)==len(blocks),'WIRE_FRAME_COUNT_MISMATCH'
        last=0
        for f,block in zip(frames,blocks):
            lo=f.get('wire_sample_start',f.get('sample_start'));hi=f.get('wire_sample_end',f.get('sample_end'))
            assert lo==last and hi>lo;last=hi
            assert h(wire[lo*2:hi*2])==f.get('wire_sha256',f.get('pcm_sha256'))
            if 'source_sha256' in f:assert h(block)==f['source_sha256']
        assert last*2==len(wire)
        if rate==16000:assert wire==sent
        else:assert all('source_sha256' in f for f in frames),'RESAMPLED_WIRE_WITHOUT_SOURCE_BINDING'
        wire_scope='Persisted wire PCM and per-frame source binding verified'
    elif (d/'native-events.jsonl').exists():
        # Qwen stores the exact PCM hash in each outgoing native append receipt.
        frames=[__import__('json').loads(line) for line in (d/'native-events.jsonl').read_text().splitlines()]
        frames=[f for f in frames if f.get('direction')=='client' and f.get('type')=='input_audio_buffer.append']
        assert len(frames)==len(blocks)
        assert all(f['pcm_sha256']==h(b) and f['pcm_bytes']==len(b) for f,b in zip(frames,blocks))
        wire_scope='Every submitted native append hash verified; no separate wire WAV'
    elif not require_wire:
        wire_scope='Persisted input-sent.wav source spans verified (custom Port; no separate wire log)'
    else:
        raise FileNotFoundError(f"Missing wire-input.wav or native-events.jsonl in {d}")
    return dict(valid=True,source_spans_exact=True,frames=len(blocks),sent_pcm_sha256=h(sent),wire_evidence=wire_scope)
