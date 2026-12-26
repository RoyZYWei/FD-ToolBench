"""Persistent stops are admission facts, never cleared by a readiness refresh."""
from pathlib import Path
from .io import read,digest

class AdmissionHeld(ValueError):
    pass

def local_holds(run):
    run=Path(run);rows=[]
    files=sorted(set(run.glob('*_HOLD.json'))|({run/'STOP'} if (run/'STOP').exists() else set()))
    for path in files:
        reason='Explicit recording stop'
        if path.name!='STOP':
            try:
                value=read(path);reason=value.get('reason_zh',value.get('reason','Unresolved admission hold'))
            except (ValueError,TypeError,AttributeError):reason='Unreadable hold record; admission remains closed'
        rows.append(dict(path=str(path.resolve()),sha256=digest(path),reason=reason))
    return rows

def _parent_resolution_valid(run,parent,held):
    """A fresh revision may resolve an old stop only with current, checked evidence."""
    from .scope_review import protocol_digest,require_scope
    from .contract import ANNOTATIONS
    from .pipeline import scenario
    proof_path=run/'PARENT_HOLD_RESOLUTION.json'
    if not proof_path.exists():return False
    proof=read(proof_path);plan=read(run/'PLAN.json')
    if not any(Path(x['path']).name!='STOP' for x in held):return False
    if proof.get('parent_run')!=str(parent) or proof.get('parent_holds')!={x['path']:x['sha256'] for x in held}:return False
    if proof.get('scope_protocol_digest')!=protocol_digest():return False
    if proof.get('annotations_sha256')!=digest(ANNOTATIONS):return False
    ids={x['case_id'] for x in plan['cases']}|set(plan.get('scope_only_case_ids',[]))
    quarantined=set(proof.get('quarantined_case_ids',[]))
    annotations=read(ANNOTATIONS)['cases']
    if not quarantined or quarantined&ids or any(annotations.get(k,{}).get('annotation_status')!='AMBIGUOUS' for k in quarantined):return False
    for item in held:
        if Path(item['path']).name!='STOP':
            case_id=read(item['path']).get('case_id')
            if not case_id or case_id not in quarantined:return False
    for name in ['scope_conformance','engineering_tests']:
        artifact=proof.get(name,{})
        expected=run/('source-conformance/RESULT.json' if name=='scope_conformance' else 'TEST_RESULT.json')
        if artifact.get('path')!=str(expected):return False
        if not artifact.get('path') or digest(artifact['path'])!=artifact.get('sha256'):return False
        result=read(artifact['path'])
        if not result.get('all_passed',result.get('passed',False)):return False
        if name=='scope_conformance' and result.get('protocol_digest')!=protocol_digest():return False
    from .source_conformance import require_passed
    require_passed(run)
    for key in ids:require_scope(scenario(key),run)
    return True

def active_holds(run,_ancestors=None):
    run=Path(run).resolve();ancestors=set(_ancestors or ())
    if run in ancestors:return [dict(path=str(run/'PLAN.json'),reason='Cyclic parent run history')]
    ancestors.add(run);rows=local_holds(run)
    plan=read(run/'PLAN.json') if (run/'PLAN.json').exists() else {}
    if plan.get('parent_run'):
        parent=Path(plan['parent_run']).resolve()
        if parent==run.resolve():rows.append(dict(path=str(run/'PLAN.json'),reason='Parent run cannot refer to itself'));return rows
        inherited=active_holds(parent,ancestors)
        if inherited:
            try:resolved=_parent_resolution_valid(run,parent,inherited)
            except (ValueError,KeyError,TypeError,OSError):resolved=False
            if not resolved:rows += [dict(x,inherited=True) for x in inherited]
    return rows

def require_run_open(run):
    root=Path(run)
    if any((p/'orchestration/PAUSED.json').exists() for p in [root,root.parent]):
        raise AdmissionHeld('USER_PAUSED: no production recording or judgment permitted')
    rows=active_holds(run)
    if rows:raise AdmissionHeld('RUN_ADMISSION_HELD: '+', '.join(x['path'] for x in rows))
