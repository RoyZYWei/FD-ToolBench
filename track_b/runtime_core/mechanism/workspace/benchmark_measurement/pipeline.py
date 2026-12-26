"""Single evidence/review/freeze path for calibration and bounded holdout runs."""
import concurrent.futures
import fcntl
import json
import shutil
from pathlib import Path
from .io import ROOT, CATALOGUE, read,write,digest,object_digest
from .contract import require_case,catalogue_preflight,attach
from .pcm import extract_pcm
from .extract import extract
from .evidence import enrich
from .judge import call,signature,SYSTEM,validate
from . import transport
from .holds import require_run_open,active_holds

def scenario(key):
    return next(s for s in read(CATALOGUE)['scenarios'] if s['id']==key)

def require_prepared_input(p,s):
    if 'l23_contract' in s:
        if p.get('l23_contract')!=s['l23_contract'] or not p.get('asr_ready'):
            raise ValueError('INCOMPLETE_OR_CHANGED_L23_EVIDENCE: '+s['id'])
        return
    if p.get('protocol')!='measurement-v1' or not p.get('asr_ready') or not p.get('annotation'):
        raise ValueError('Incomplete or obsolete public evidence: '+s['id'])
    current=attach(p,s)
    fields=['annotation','tool_definitions','task_answer_requirements','required_facts',
            'metric_names','metric_prerequisites','latest_intent_requirements',
            'obligations','reference_fa_applicable']
    if s['primary_layer'] in ('L2','L3') and s['interaction']!='B8-CANCEL-STALE':fields.append('notice_requirements')
    if p.get('old_topic_plan'):fields.append('old_topic_plan')
    if any(p.get(k)!=current.get(k) for k in fields):
        raise ValueError('PREPARED_ANNOTATION_CHANGED: rebuild evidence in a new revision for '+s['id'])

def require_cached_review(out,p):
    expected=prompt_for(out)
    for stage in ['initial','secondary','adjudication']:
        directory=out/stage
        if (directory/'public-input.json').exists() and read(directory/'public-input.json')!=p:
            raise ValueError('CACHED_REVIEW_INPUT_CHANGED: '+str(directory))
        if (directory/'system-prompt.txt').exists() and (directory/'system-prompt.txt').read_text()!=expected:
            raise ValueError('CACHED_REVIEW_PROMPT_CHANGED: '+str(directory))

def prepare(item,run):
    require_run_open(run)
    out=run/'evidence'/item['case_id'];out.mkdir(parents=True,exist_ok=True)
    # ASR preparation and the judge scheduler may both discover a ready case.
    # Serialize publication, and never expose the raw pre-enrichment input.
    with (out/'.prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _prepare_locked(item,run)

def _prepare_locked(item,run):
    require_run_open(run)
    key=item['case_id'];s=scenario(key);out=run/'evidence'/key
    if (out/'public-input.json').exists():
        p=read(out/'public-input.json')
        require_prepared_input(p,s)
        source=read(out/'source.json')
        for f,h in source['sha256'].items():
            if digest(Path(source['source'])/f)!=h:raise ValueError('SOURCE_RECORDING_CHANGED: '+key)
        for clip in source['clips']:
            if digest(clip['path'])!=clip['sha256']:raise ValueError('CONSUMED_PCM_CHANGED: '+key)
        return 'READY'
    if item['action']=='REUSE_RECORDING_RESCORE':
        d=Path(item['prior_source'])
        assert all(digest(d/f)==h for f,h in item['prior_source_hashes'].items())
        original=Path(item['prior_input']);p=read(original)
        source=next(z/'source.json' for z in original.parents if (z/'source.json').exists())
        row=read(source)
        assert row['source']==str(d)
        assert all(digest(c['path'])==c['sha256'] for c in row['clips'])
        write(out/'source.json',dict(row,original_evidence_file=str(source),original_input_file=str(original),original_input_sha256=digest(original),action='REUSED_UNCHANGED_PCM_AND_ASR'))
    else:
        receipt_paths=sorted((run/'recordings'/key).glob('a*/RECEIPT.json'))
        authority=run/'recordings'/key/'AUTHORITATIVE_RECORDING.json'
        if authority.exists():
            selected=read(authority)
            if digest(selected['receipt'])!=selected['receipt_sha256']:raise ValueError('AUTHORITATIVE_RECEIPT_CHANGED: '+key)
            receipt_paths=[Path(selected['receipt'])]
        selection_path=run/'recordings'/key/'measurement-exclusions.json'
        exclusions=read(selection_path)['excluded'] if selection_path.exists() else {}
        captured=[]
        for receipt_path in receipt_paths:
            receipt=read(receipt_path)
            if receipt['state']!='CAPTURED':continue
            excluded=exclusions.get(digest(receipt_path))
            if excluded:
                assert excluded['receipt']==str(receipt_path) and excluded['source']==receipt['source']
                assert digest(excluded['final_archive'])==excluded['final_sha256']
                invalid=read(excluded['final_archive'])
                assert invalid['case_id']==key and invalid['measurement']=='INVALID' and invalid['measurement_faults']==['CONTROLLER']
                continue
            captured.append(receipt)
        if not captured:return 'RECORD_PENDING'
        d=Path(captured[0]['source']);row=extract_pcm(d,key,run)
        if not all(Path(c['path']).with_suffix('.asr.json').exists() for c in row['clips']):return 'ASR_PENDING'
        p=extract(row,run)
    p=enrich(p,s,d,run);p['source_key']=key
    assert p['asr_ready']
    write(out/'public-input.json',p)
    return 'READY'

def prompt():
    value=SYSTEM+'\n'+Path(__file__).with_name('CONTRACT.zh-CN.md').read_text()
    extra=Path(__file__).with_name('ASR_POLICY.zh-CN.md')
    return value+'\n\n'+extra.read_text() if extra.exists() else value

def prompt_for(out):
    # An interrupted independent review keeps its original approved rubric.
    # A deliberate rescore uses a new directory after archiving the old review.
    cached=[p.read_text() for p in out.glob('*/system-prompt.txt')]
    value=cached[0] if cached else prompt()
    if any(x!=value for x in cached):raise ValueError('MIXED_JUDGE_PROMPTS: '+str(out))
    policy=Path(__file__).with_name('JUDGE_PROMPT_POLICY.json')
    if policy.exists():
        import hashlib
        if hashlib.sha256(value.encode()).hexdigest() not in read(policy)['approved']:
            raise ValueError('UNAPPROVED_JUDGE_PROMPT: '+str(out))
    elif value!=prompt():raise ValueError('CACHED_REVIEW_PROMPT_CHANGED: '+str(out))
    return value

def auth():
    v=read(ROOT/'runtime/secrets/trackb-v2-judge-20261203.private.json')
    assert v['base_url'].rstrip('/')==transport.BASE_URL
    transport.REASONING='high'
    return v

def review_one(item,run,stage,credentials=None):
    require_run_open(run)
    key=item['case_id'];out=run/'judgments'/stage/key
    p=read(run/'evidence'/key/'public-input.json')
    require_prepared_input(p,scenario(key))
    if (out/'FINAL.json').exists():
        result=read(out/'FINAL.json')
        if digest(run/'evidence'/key/'public-input.json')!=result['input_sha256']:
            raise ValueError('FINAL_REVIEW_INPUT_CHANGED: '+key)
        prior=Path(result.get('carried_from',out/'FINAL.json'))
        if 'carried_from' in result and digest(prior)!=result['parent_final_sha256']:
            raise ValueError('CARRIED_REVIEW_CHANGED: '+key)
        require_cached_review(prior.parent,p)
        v=validate(read(result['verdict']),p)
        if any(result[k]!=value for k,value in signature(v).items()):
            raise ValueError('FINAL_REVIEW_SIGNATURE_CHANGED: '+key)
        return result
    require_cached_review(out,p)
    a=credentials or auth();system=prompt_for(out)
    first=call(p,out/'initial',system,a)
    if first is None:return None
    v=first;source='initial'
    result=dict(case_id=key,stage=stage,**signature(v),input_path=str(run/'evidence'/key/'public-input.json'),input_sha256=digest(run/'evidence'/key/'public-input.json'),verdict=str(out/source/'verdict.json'),review_count=1,review_protocol='single-v1',judge_model=transport.MODEL,judge_endpoint=transport.BASE_URL)
    import hashlib
    result['judge_prompt_sha256']=hashlib.sha256(system.encode()).hexdigest()
    policy=Path(__file__).with_name('JUDGE_PROMPT_POLICY.json')
    if policy.exists():result['scoring_revision']=read(policy)['approved'][result['judge_prompt_sha256']]
    write(out/'FINAL.json',result)
    print(key,result['metric_set_result'],result['metrics'],flush=True)
    return result

def frozen_files(run):
    pkg=Path(__file__).parent
    files=[p for p in pkg.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.md')]
    files += [p for p in (run/'workspace').rglob('*') if p.is_file() and p.suffix in ('.py','.txt','.md')]
    files += [run/'record.py',run/'controller_acceptance.py',run/'audio_audit.py',run/'AUDIO_REVIEW.json',run/'ASR_SOURCE_LOCK.json',run/'SCOPE_ADMISSION.json',run/'ANNOTATION_STANDARD.zh-CN.md',run/'test_gate.py',run/'PLAN.json',run/'fixtures/PLAN.json',CATALOGUE,
        ROOT/'experiments/v2-protocol-design-20261129/render_prompt.py',
        ROOT/'runtime/benchmark-v14-20261118-r1/CTC_ASR_SOURCE_LOCK.json']
    files += list((run/'fixtures').glob('*/public-input.json'))
    files += [run/p for p in ['TEST_RESULT.json','PARENT_HOLD_RESOLUTION.json','QUARANTINE.json','REVISION.json',
        'ANCHOR_REPAIR.json','FRESH_SELECTION.json','build_source_controls.py','repair_admission_findings.py',
        'HOLD_GUARD_ACCEPTANCE.json','run_engineering_tests.py','resolve_parent_hold.py',
        'source-conformance/PLAN.json','source-conformance/RESULT.json'] if (run/p).exists()]
    files += list((run/'source-conformance/inputs').glob('*.json'))
    return {str(p):digest(p) for p in sorted(set(files))}

def freeze(run):
    require_run_open(run)
    from .scope_review import require_scope
    from .source_conformance import require_passed
    plan=read(run/'PLAN.json')
    for key in [x['case_id'] for x in plan['cases']]+plan.get('scope_only_case_ids',[]):require_scope(scenario(key),run)
    require_passed(run)
    assert read(run/'TEST_RESULT.json')['passed'],'engineering admission checks incomplete'
    assert read(run/'controller-acceptance/RESULT.json')['all_passed'],'controller regression incomplete'
    assert read(run/'fixtures/RESULT.json')['all_passed'],'semantic acceptance incomplete'
    calibration=[x for x in read(run/'PLAN.json')['cases'] if x['phase']=='calibration']
    for x in calibration:
        f=read(run/'judgments/calibration'/x['case_id']/'FINAL.json')
        assert f['measurement']=='VALID' and not f['blocks_expansion'],'natural controller validation failed'
    value=dict(version='measurement-v1-source-admission-v2',files=frozen_files(run),judge=dict(model=transport.MODEL,reasoning='high'),
        asr=dict(primary='faster-whisper-large-v3 CPU int8 beam3',secondary='hash-matched CTC when already available; unresolved ambiguity stays unresolved',direct_audio=False),
        boundary='GPT-Live integrated native system; correlated backend receipt does not prove frontend ingestion',
        controller='causal Whisper primary + concurrent CTC crosscheck + DeepSeek role; no task truth or future audio',
        holdout_ids=[x['case_id'] for x in read(run/'PLAN.json')['cases'] if x['phase']=='holdout'])
    path=run/'FREEZE.json'
    if path.exists():assert read(path)==value,'Never overwrite an existing freeze'
    else:
        archive={}
        for source,h in value['files'].items():
            destination=run/'frozen/source'/Path(source).relative_to(ROOT)
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,destination)
            assert digest(destination)==h
            archive[source]=dict(snapshot=str(destination),sha256=h)
        write(run/'frozen/SOURCE_MANIFEST.json',archive)
        write(path,value)
    return value

def verify_freeze(run):
    lock=read(run/'FREEZE.json')
    changed=[p for p,h in lock['files'].items() if not Path(p).exists() or digest(p)!=h]
    if changed:raise ValueError('FROZEN_PIPELINE_CHANGED: '+', '.join(changed))
    return lock

def run_reviews(run,phase,workers=2):
    require_run_open(run)
    if phase=='holdout':verify_freeze(run)
    selected=[x for x in read(run/'PLAN.json')['cases'] if x['phase']==phase]
    credentials=auth();transport._log=str(run/f'{phase}-judge-transport.jsonl')
    # Only a bounded wave can be in flight when a defect is discovered.
    for start in range(0,len(selected),workers):
        require_run_open(run)
        wave=selected[start:start+workers]
        for item in wave:
            assert prepare(item,run)=='READY',item['case_id']+' evidence not ready'
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results=list(pool.map(lambda x:review_one(x,run,phase,credentials),wave))
        if any(x is None or x['blocks_expansion'] for x in results):
            write(run/(phase.upper()+'_HOLD.json'),dict(reason='Missing verdict or measurement/annotation/controller defect; no new wave scheduled',results=results))
            return False
    return True

def readiness(run):
    run=Path(run)
    # A persisted hold wins even when the old snapshot is stale or absent.
    # Never turn an unresolved review defect into READY by refreshing statistics.
    issues=active_holds(run)
    if not issues:
        try:verify_freeze(run)
        except (ValueError,OSError,KeyError) as exc:issues.append(dict(reason=str(exc)))
    if issues:
        previous=read(run/'READINESS.json') if (run/'READINESS.json').exists() else {}
        result=dict(previous,decision='NOT_READY',issues=issues,admission_guard='persistent-holds-v1')
        write(run/'READINESS.json',result);return result
    from .scope_review import require_scope
    plan=read(run/'PLAN.json');selected=[x for x in plan['cases'] if x['phase']=='holdout'];rows=[];issues=[]
    for key in [x['case_id'] for x in plan['cases']]+plan.get('scope_only_case_ids',[]):
        try:require_scope(scenario(key),run)
        except (ValueError,KeyError,AssertionError,OSError) as exc:issues.append(dict(case_id=key,reason=str(exc)))
    for item in selected:
        path=run/'judgments/holdout'/item['case_id']/'FINAL.json'
        if not path.exists():issues.append(dict(case_id=item['case_id'],reason='missing frozen holdout verdict'));continue
        f=read(path);rows.append(f)
        try:
            p=read(f['input_path']);require_prepared_input(p,scenario(item['case_id']))
            assert digest(f['input_path'])==f['input_sha256'],'Final input hash changed'
            v=validate(read(f['verdict']),p)
            assert all(f[k]==value for k,value in signature(v).items()),'Final verdict signature changed'
        except (ValueError,KeyError,AssertionError,OSError) as exc:issues.append(dict(case_id=item['case_id'],reason=str(exc)))
        if f['blocks_expansion'] or f['measurement']!='VALID':issues.append(dict(case_id=item['case_id'],reason='measurement problem',verdict=f['verdict']))
    # A positive claim about acoustic identities still requires an independent
    # audio review. Text-only double judging cannot discharge that gate.
    audio=run/'AUDIO_REVIEW.json'
    audio_ok=audio.exists() and read(audio).get('verified',False) is True
    if not audio_ok:issues.append(dict(reason='No independent direct-audio semantic audit yet; ASR concordance is not listening'))
    result=dict(decision='READY_FOR_BOUNDED_EXPANSION' if not issues else 'NOT_READY',holdout_expected=len(selected),holdout_completed=len(rows),issues=issues,
        annotation_preflight=catalogue_preflight(),holdout=rows,
        policy='10–20 cases per future batch; stop on new systematic issue; pure model FAIL never triggers rule changes or selective re-recording')
    write(run/'READINESS.json',result)
    return result
