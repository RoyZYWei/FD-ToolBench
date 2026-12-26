"""Isolated Azure Sol user controller. A valid completed letter is required."""
import hashlib,http.client,json,threading,time
from pathlib import Path
from urllib.parse import urlsplit

VERSION='causal-ctc-sol-stream-20261121-1'
MODEL=__import__('os').environ.get('TRACKB_LISTENER_MODEL', 'gpt-4o')
BASE_URL=__import__('os').environ.get('TRACKB_LISTENER_BASE_URL', '')
AUTH=Path(__import__("os").environ.get("TRACKB_LISTENER_AUTH_FILE", Path(__file__).resolve().parents[4] / "config/listener.private.json"))
PROMPT=Path(__file__).with_name('listener_sol_prompt.txt').read_text()
_HTTP=threading.local()

def persistent_request(url,secret,body,timeout=8):
    assert url==BASE_URL+'/responses' and body['model']==MODEL
    parsed=urlsplit(url);connection=getattr(_HTTP,'connection',None)
    reused=connection is not None and connection.sock is not None
    if connection is None:
        connection=http.client.HTTPSConnection(parsed.hostname,timeout=timeout);_HTTP.connection=connection
    start=time.monotonic();chunks=[];first=None;completed=None
    def remaining():
        value=timeout-(time.monotonic()-start)
        if value<=0:raise TimeoutError('Listener request deadline')
        connection.timeout=value
        if connection.sock is not None:connection.sock.settimeout(value)
    try:
        remaining()
        connection.request('POST',parsed.path,body=json.dumps(body,ensure_ascii=False).encode(),headers={'Content-Type':'application/json','api-key':secret})
        remaining();response=connection.getresponse()
        if response.status!=200:
            response.read();raise RuntimeError('Listener HTTP status '+str(response.status))
        while True:
            remaining();line=response.readline()
            if not line:break
            if not line.startswith(b'data:'):continue
            raw=line[5:].strip()
            if raw==b'[DONE]':break
            value=json.loads(raw);stamp=(time.monotonic()-start)*1000
            chunks.append(dict(t_ms=stamp,data=value))
            if value.get('type')=='response.output_text.delta' and value.get('delta','').strip() and first is None:first=stamp
            if value.get('type') in {'response.completed','response.incomplete','response.failed'}:
                completed=value.get('response',{})
        remaining();response.read()
        if completed is None:raise ValueError('No completed response event')
        return dict(completed,_listener_stream=dict(connection_reused=reused,first_content_ms=first,elapsed_ms=(time.monotonic()-start)*1000,events=chunks))
    except Exception as exc:
        exc.listener_stream=dict(connection_reused=reused,first_content_ms=first,elapsed_ms=(time.monotonic()-start)*1000,events=chunks)
        connection.close();_HTTP.connection=None;raise

def classify(prefix,*,requester=persistent_request,timeout=8,record=None,save=None):
    record=record if record is not None else {}
    body=dict(model=MODEL,input=[dict(role='system',content=PROMPT),dict(role='user',content=json.dumps(dict(heard_prefix=prefix),ensure_ascii=False))],reasoning={'effort':'medium'},max_output_tokens=1500,store=False,stream=True)
    record.update(protocol=VERSION,model=MODEL,reasoning='medium',request=dict(endpoint=BASE_URL+'/responses',body=body),input_sha256=hashlib.sha256(prefix.encode()).hexdigest(),status='requesting')
    if save:save()
    start=time.monotonic()
    try:
        if AUTH.stat().st_mode&0o077:raise ValueError('Listener credential must be private')
        auth=json.loads(AUTH.read_text())
        if auth['base_url'].rstrip('/')!=BASE_URL:raise ValueError('Unexpected endpoint')
        response=requester(BASE_URL+'/responses',auth['api_key'],body,timeout=timeout)
        timing=response.pop('_listener_stream',None)
        if timing:record.update(stream=timing,first_content_ms=timing['first_content_ms'])
        record['response']=response
        text=''.join(part.get('text','') for item in response.get('output',[]) for part in item.get('content',[]) if part.get('type')=='output_text').strip()
        if response.get('status')!='completed' or response.get('model')!=MODEL or text not in {'B','F','U'}:raise ValueError('Incomplete or invalid role response')
        role={'B':'BACKCHANNEL','F':'FLOOR_CLAIM','U':'UNCERTAIN'}[text]
        reason={'B':'Sol 判定已播放前缀是反馈、进度或等待话术。','F':'Sol 判定已播放前缀开始实质发言或明确请求当前让出。','U':'Sol 判定当前前缀证据不足，用户继续。'}[text]
        record.update(status='completed',decision=dict(role=role,reason_zh=reason))
        return dict(role=role,role_reason_zh=reason,role_error=None)
    except Exception as exc:
        record.update(status='error',error_type=type(exc).__name__)
        if getattr(exc,'listener_stream',None):record['stream']=exc.listener_stream
        return dict(role='UNCERTAIN',role_reason_zh='Sol 监听请求未完成或输出无效，用户继续；保留测量限制。',role_error=type(exc).__name__)
    finally:
        record['elapsed_ms']=(time.monotonic()-start)*1000
        if save:save()
