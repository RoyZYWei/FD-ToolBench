"""Azure Responses transport; exact requests and raw replies remain auditable."""
import hashlib,json,threading,time,urllib.request,urllib.error
from pathlib import Path
from .io import write as write_json
_log=None
_lock=threading.Lock()
BASE_URL=__import__("os").environ.get("TRACKB_LEGACY_RESPONSES_BASE_URL", "")
MODEL=__import__('os').environ.get('TRACKB_LLM_MODEL', 'gpt-4o')
REASONING='high'

def body(messages,max_output_tokens):
 return dict(model=MODEL,input=messages,reasoning={'effort':REASONING},max_output_tokens=max_output_tokens,
             text={'format':{'type':'json_object'}},store=False)

def content(response):
 if response.get('status')!='completed':raise ValueError('Responses status not completed: '+str(response.get('status')))
 if response.get('model')!=MODEL:raise ValueError('Unexpected returned Judge deployment')
 return ''.join(c['text'] for x in response.get('output',[]) for c in x.get('content',[]) if c.get('type')=='output_text')

def transport(url,secret,body,timeout=360,max_attempts=3):
 assert url==BASE_URL+'/responses' and body['model']==MODEL
 assert 1<=max_attempts<=5
 fingerprint=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
 for attempt in range(1,max_attempts+1):
  start=time.monotonic()
  request=urllib.request.Request(url,json.dumps(body,ensure_ascii=False).encode(),headers={'Authorization':'Bearer '+secret,'Content-Type':'application/json'})
  try:
   with urllib.request.urlopen(request,timeout=timeout) as response:value=json.load(response)
   record=dict(event='response',request_sha256=fingerprint,attempt=attempt,seconds=time.monotonic()-start,model=value.get('model'),usage=value.get('usage'),status=value.get('status'))
   if _log:
    with _lock:
     with Path(_log).open('a') as f:f.write(json.dumps(record)+'\n')
   return value
  except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError,ConnectionError) as error:
   status=getattr(error,'code',None);raw=error.read().decode(errors='replace').replace(secret,'[REDACTED]') if isinstance(error,urllib.error.HTTPError) else None
   retry=attempt<max_attempts and (status is None or status in {408,429,500,502,503,504})
   if _log:
    directory=Path(_log).parent/'transport-errors';directory.mkdir(exist_ok=True)
    write_json(directory/(fingerprint+'-'+str(time.time_ns())+'.json'),dict(request_sha256=fingerprint,attempt=attempt,status=status,error_type=type(error).__name__,response_body=raw,same_request_retry=retry))
   if not retry:raise
   time.sleep(5*attempt)
