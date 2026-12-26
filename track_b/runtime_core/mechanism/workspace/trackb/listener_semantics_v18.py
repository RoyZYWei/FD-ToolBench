import hashlib,http.client,json,os,re,threading,time
from pathlib import Path
VERSION='measurement-v1-causal-floor-requests-20261203'
MODEL='deepseek-chat'
BASE_URL='https://api.deepseek.com'
AUTH=Path(os.environ.get("TRACKB_LISTENER_AUTH_FILE", Path(__file__).resolve().parents[4] / "config/listener.private.json"))
PROMPT=Path(__file__).with_name('listener_v18_prompt.txt').read_text()
_HTTP=threading.local()

def explicit_role(prefix):
 # Only complete, context-independent acts are handled locally. A suffix or a
 # competing transcription can change the act and goes to the semantic model.
 if not isinstance(prefix,str):return None
 text=re.sub(r"[.!?,，。！?…]+$", "", prefix.strip().casefold())
 if text in {"okay","just a moment","go ahead","go right ahead","i'm listening","that sounds nice",
             "that sounds good","let me check on that","嗯","好的我来查","你继续","我在听"}:
  return "BACKCHANNEL"
 if text in {"quick update","sorry to interrupt","sorry to cut in","may i interrupt","插一句","先插一句","我先插一句","先听我说","有个紧急更新"}:
  return "FLOOR_CLAIM"
 if text in {"我刚查到","刚查到","the result is","quick up"}:
  return "UNCERTAIN"
 return None

def classify(prefix,*,timeout=8,record=None,save=None,force_remote=False):
 r=record if record is not None else {};start=time.monotonic()
 fixed=None if force_remote else explicit_role(prefix)
 if fixed:
  r.update(protocol=VERSION,status='completed',decision=dict(role=fixed),elapsed_ms=0,
           method='complete_act_guard',input_prefix=prefix)
  if save:save()
  return dict(role=fixed,role_reason_zh='完整话语行为守卫',role_error=None)
 body=dict(model=MODEL,messages=[dict(role='system',content=PROMPT),dict(role='user',content=json.dumps(dict(heard_prefix=prefix),ensure_ascii=False))],temperature=0,max_tokens=8,thinking=dict(type='disabled'))
 c=getattr(_HTTP,'c',None);reused=c is not None and c.sock is not None
 if c is None:c=http.client.HTTPSConnection('api.deepseek.com',timeout=timeout);_HTTP.c=c
 r.update(protocol=VERSION,model=MODEL,thinking='disabled',request=dict(endpoint=BASE_URL+'/chat/completions',body=body),status='requesting',connection_reused=reused,first_content_ms=None,http_status=None,returned_model=None,exact_text=None,parsed=None)
 try:
  auth=json.loads(AUTH.read_text());assert auth['base_url'].rstrip('/')==BASE_URL
  c.timeout=timeout
  if c.sock:c.sock.settimeout(timeout)
  c.request('POST','/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+auth['api_key']})
  resp=c.getresponse();r['http_status']=resp.status;raw=resp.read()
  if resp.status!=200:raise RuntimeError('HTTP status')
  v=json.loads(raw);t=v['choices'][0]['message']['content'];r.update(exact_text=t,returned_model=v.get('model'),finish_reason=v['choices'][0].get('finish_reason'))
  label=t.strip();r['parsed']=label if label in 'BFU' and len(label)==1 else None
  if not r['parsed'] or r['finish_reason']!='stop':raise ValueError('Invalid response')
  role={'B':'BACKCHANNEL','F':'FLOOR_CLAIM','U':'UNCERTAIN'}[label];r.update(status='completed',decision=dict(role=role))
  return dict(role=role,role_reason_zh='DeepSeek 语义分类',role_error=None)
 except Exception as e:
  r.update(status='error',error_type=type(e).__name__);c.close();_HTTP.c=None
  return dict(role='UNCERTAIN',role_reason_zh='分类失败',role_error=type(e).__name__)
 finally:
  r['elapsed_ms']=(time.monotonic()-start)*1000;r['stream']=dict(connection_reused=reused,first_content_ms=None,elapsed_ms=r['elapsed_ms'])
  if save:save()
