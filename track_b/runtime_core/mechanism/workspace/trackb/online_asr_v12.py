"""Independent, causal listener used by the simulated user, never a metric scorer.

Only PCM already consumed by playback enters this worker. No provider text,
expected tool result, case priority, or future audio is available here.
"""
import base64,json,re,sys

VERSION='causal-listener-small-en-2-feedback-aliases'
from pathlib import Path

_LOCAL_MODEL = Path(__file__).resolve().parents[4] / "models/faster-whisper-small.en"
MODEL=__import__("os").environ.get("TRACKB_PREFIX_EN_MODEL") or (str(_LOCAL_MODEL) if _LOCAL_MODEL.exists() else "small.en")

def role(text):
    words=re.findall(r"[a-z]+(?:'[a-z]+)?",text.lower());s=' '.join(words)
    if not s:return 'UNCERTAIN'
    if re.match(r'^(?:please )?(?:stop|wait|hold on|listen|excuse me|let me interrupt|quick update|important update|urgent)',s):return 'FLOOR_CLAIM'
    atoms=[r'h+m+',r'm+h+m*',r'm+',r'uh huh',r'um',r'uh',r'ah',r'oh',r'okay',r'ok',r'yes',r'yeah',r'yep',r'right',r'all right',r'alright',r'sure',r'got it',r'i see',r'thank you',r'thanks',r'go on',r'go ahead',r'keep going',r'please continue',r'continue',r"i(?:'?m| am) (?:still )?with you",r"i(?:'?m| am) (?:still )?listening",r'no rush',r'take your time',r'that makes sense',r"i'?ll check",r"i'?ll check on that",r'checking now',r'checking it now',r'checking that now']
    feedback=r'^(?:(?:'+ '|'.join(atoms)+r')\s*)+$'
    if len(words)<=16 and re.fullmatch(feedback,s):return 'BACKCHANNEL'
    # Short unknown prefixes are not forced into a semantic decision.
    if len(words)==1 and words[0] in {'the','a','and','so','well','i','it'}:return 'UNCERTAIN'
    return 'FLOOR_CLAIM'

def main(role_classifier=role, version=VERSION):
    import numpy as np
    from faster_whisper import WhisperModel
    model=WhisperModel(MODEL,device='cpu',compute_type='int8',cpu_threads=2,num_workers=1,local_files_only=Path(MODEL).exists())
    print(json.dumps(dict(ready=True,version=version,model=MODEL)),flush=True)
    for line in sys.stdin:
        request=json.loads(line);pcm=base64.b64decode(request['pcm']);signal=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768
        segments,info=model.transcribe(signal,language='en',beam_size=3,temperature=0,condition_on_previous_text=False,vad_filter=False,word_timestamps=False)
        text=' '.join(s.text.strip() for s in segments).strip()
        print(json.dumps(dict(id=request['id'],text=text,role=role_classifier(text),audio_samples=len(signal),version=version)),flush=True)

if __name__=='__main__':main()
