"""Formal single judge, shared transport budget, program-owned status resolution."""
import json,time,concurrent.futures
from pathlib import Path
from .io import read,write,digest as sha,ROOT
from . import transport as net
from .rules_l23 import validate,signature
SYSTEM=Path(__file__).with_name('L23_JUDGE.txt').read_text()
def call(p,out,system,auth,extra=None):
 from .local_asr_pool import require_usable_word_intervals
 for clip in p.get('clips', []):
  require_usable_word_intervals(tuple(w['played_ms']) for w in clip.get('whisper_words', []))
 if (out/'public-input.json').exists() and read(out/'public-input.json')!=p:
  raise ValueError('CACHED_JUDGE_INPUT_CHANGED: '+str(out))
 if (out/'system-prompt.txt').exists() and (out/'system-prompt.txt').read_text()!=system:
  raise ValueError('CACHED_JUDGE_PROMPT_CHANGED: '+str(out))
 if (out/'verdict.json').exists():return validate(read(out/'verdict.json'),p)
 if (out/'ERROR.json').exists():return None
 out.mkdir(parents=True,exist_ok=True)
 write(out/'public-input.json',p);(out/'system-prompt.txt').write_text(system)
 messages=[dict(role='system',content=system),dict(role='user',content=json.dumps(p,ensure_ascii=False))]
 if extra:messages.append(dict(role='user',content=extra))
 base_messages=list(messages)
 # Resume saved responses locally before any new upload; requests and responses append-only.
 requests=sorted(out.glob('request-*.json'),key=lambda z:int(z.stem.split('-')[-1]))
 start=1
 if requests:
  previous=requests[-1];n=int(previous.stem.split('-')[-1]);response=out/f'response-{n}.json'
  messages=read(previous)['body']['input']
  if messages[:len(base_messages)]!=base_messages:raise ValueError('CACHED_JUDGE_CONTEXT_CHANGED: '+str(out))
  messages=base_messages+messages[len(base_messages):][-8:]
  if response.exists():
   raw=read(response);prior_content=None
   try:
    prior_content=net.content(raw);v=validate(json.loads(prior_content),p);write(out/'verdict.json',v);return v
   except (ValueError,KeyError,AssertionError,TypeError) as exc:
    if prior_content is not None:
     messages=base_messages+messages[len(base_messages):][-6:]
     messages.extend([dict(role='assistant',content=prior_content),dict(role='user',content='Correct only the structural/evidence/self-consistency problem, without aiming for any score. Return complete JSON: '+str(exc))])
  # Recovery is authorized only after the external controller has archived an
  # incomplete-stage ERROR marker. Preserve all old requests and responses;
  # continue with the same input/prompt and a new request number.
  start=n+1
  write(out/f'resume-{n}.json',dict(reason='Resume incomplete transport/schema stage; no valid verdict exists',prior_request_sha256=sha(previous),next_attempt=start))
 # One HTTP call per stage execution. The durable parent owns the five-attempt
 # backoff/cooldown budget, including structural corrections across processes.
 for attempt in range(start,start+1):
  body=net.body(messages,16000);write(out/f'request-{attempt}.json',{'body':body})
  try:raw=net.transport(net.BASE_URL+'/responses',auth['api_key'],body,timeout=600,max_attempts=1)
  except Exception as exc:
   write(out/'ERROR.json',dict(error_type=type(exc).__name__,http_status=getattr(exc,'code',None)));return None
  write(out/f'response-{attempt}.json',raw)
  content=None
  try:
   content=net.content(raw)
   v=validate(json.loads(content),p)
  except (ValueError,KeyError,AssertionError,TypeError) as exc:
   write(out/f'validation-{attempt}.json',dict(error_type=type(exc).__name__,detail=str(exc)))
   continue
  v['provenance']=dict(requested_model=net.MODEL,returned_model=raw.get('model'),reasoning='high',usage=raw.get('usage'),input_sha256=sha(out/'public-input.json'),prompt_sha256=sha(out/'system-prompt.txt'),endpoint=net.BASE_URL,review_protocol='single-v1',direct_audio=False,private_text_seen=False,semantic_statuses_from_llm=True,attempt=attempt)
  write(out/'verdict.json',v);return v
 write(out/'ERROR.json',dict(reason='Structural correction deferred to the parent stage retry budget'));return None

