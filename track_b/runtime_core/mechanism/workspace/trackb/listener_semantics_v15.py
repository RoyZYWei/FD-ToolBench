"""LLM-only floor decisions from a causal transcript, with no task metadata."""
import hashlib,json,time
from .listener_semantics_v13 import AUTH,BASE_URL,MODEL,PROMPT,persistent_request

VERSION='causal-incremental-asr-flash-15-pilot-1'

def classify(prefix, *, requester=persistent_request, timeout=4, record=None, save=None):
    record=record if record is not None else {}
    body=dict(model=MODEL,messages=[dict(role='system',content=PROMPT),
        dict(role='user',content=json.dumps(dict(heard_transcript_prefix=prefix),ensure_ascii=False))],
        temperature=0,max_tokens=4,thinking=dict(type='disabled'))
    record.update(protocol=VERSION,model=MODEL,thinking='disabled',
        request=dict(endpoint=BASE_URL+'/chat/completions',body=body),
        input_sha256=hashlib.sha256(prefix.encode()).hexdigest(),status='requesting')
    if save:save()
    start=time.monotonic()
    try:
        if AUTH.stat().st_mode & 0o077:raise ValueError('Listener credential must be private')
        auth=json.loads(AUTH.read_text())
        if auth['base_url'].rstrip('/')!=BASE_URL:raise ValueError('Unexpected listener endpoint')
        response=requester(BASE_URL+'/chat/completions',auth['api_key'],body,timeout=timeout)
        record['response']=response
        choice=response['choices'][0];label=choice['message']['content'].strip()
        if label not in {'B','F','U'} or choice.get('finish_reason')!='stop':raise ValueError('Incomplete or invalid role label')
        role={'B':'BACKCHANNEL','F':'FLOOR_CLAIM','U':'UNCERTAIN'}[label]
        reason={'B':'已播放前缀为反馈、进度或请用户继续。','F':'已播放前缀开始实质发言或明确要求让出。','U':'已播放前缀尚不足以识别实质发言。'}[label]
        record.update(status='completed',decision=dict(role=role,reason_zh=reason))
        return dict(role=role,role_reason_zh=reason,role_error=None)
    except Exception as exc:
        record.update(status='error',error_type=type(exc).__name__)
        return dict(role='UNCERTAIN',role_reason_zh='语义监听请求失败；保留模拟器测量限制。',role_error=type(exc).__name__)
    finally:
        record['elapsed_ms']=(time.monotonic()-start)*1000
        if save:save()
