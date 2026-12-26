"""Cheap, fail-closed checks before paid model calls. Annotations are data."""
import copy
from pathlib import Path
from .io import CATALOGUE, DEFAULT_RUN, read, digest, object_digest

ANNOTATIONS = Path(__file__).with_name('annotations.json')
RULES = read(Path(__file__).with_name('criteria.json'))
STATUSES = ('PASS','FAIL','NA','NOT_EVALUABLE','INVALID','UNRESOLVED')
FAMILIES = {
    'L1': ('L1',['DSR','FA','DHA','CAA']),
    'B7-PARTIAL-FAIL': ('L1',['DSR','FA','DHA']),
    'B8-CANCEL-STALE': ('L3',['CAA','discard_compliance']),
    **{i:('L2',['DTA']) for i in RULES['delivery_rules']},
    **{i:('L3',RULES['metrics']['L3']) for i in ('R-RESUME','R-DISCARD')},
}

def source_view(s):
    return dict(case_id=s['id'],interaction=s['interaction'],
        users=[{k:u[k] for k in ('utterance_id','text')} for u in [s['initial_user'],*s['followups']]],
        tools=[{k:t[k] for k in ('id','name','result')} for t in s['tools']],tool_definitions=s['tool_definitions'])

def preflight(s, annotation):
    errors=[]
    def need(test,reason):
        if not test:errors.append(reason)
    need(s.get('interaction') in FAMILIES,'unknown interaction')
    if errors:return errors
    need(annotation.get('case_id')==s['id'],'annotation/case mismatch')
    need(annotation.get('source_digest')==object_digest(source_view(s)),'source changed since annotation')
    need(annotation.get('annotation_status')=='AUTHORED','missing author annotation')
    for k in ('minimum_requested_answer','optional_supporting_details','acceptable_equivalents','update_policy','latest_intent_requirements','evidence_requirements'):
        need(bool(annotation.get(k)),f'missing {k}')
    components=annotation.get('required_components',[])
    need(bool(components),'empty minimum required components')
    ids=[x.get('id') for x in components]
    need(len(ids)==len(set(ids)) and all(ids),'duplicate or missing component IDs')
    tool_ids={t['id'] for t in s['tools']}
    need(len(tool_ids)==len(s['tools']),'duplicate tool result IDs')
    need(s.get('primary_metric') in ('DSR','FA','DHA','CAA'),'missing sole primary metric')
    need(s.get('primary_difficulty') in ('easy','medium','hard'),'missing frozen difficulty')
    need(s.get('metric_levels')=={s.get('primary_metric'):s.get('primary_difficulty')},'diagnostic difficulty leaked into primary curves')
    definitions={t['name']:t for t in s['tool_definitions']}
    need(set(definitions)==tool_ids,'tool definition binding mismatch')
    pending={t['id']:set(t.get('depends_on',[])) for t in s['tools']}
    need(all(d<=tool_ids for d in pending.values()),'unknown tool dependency')
    while pending:
        ready={k for k,v in pending.items() if not v}
        if not ready:
            errors.append('cyclic tool dependency');break
        pending={k:v-ready for k,v in pending.items() if k not in ready}
    for t in s['tools']:
        need(t['id'].isascii() and t['id'].isidentifier(),'invalid public function identifier')
        need(isinstance(t.get('result'),dict),'tool result must be object')
        need(t.get('arguments')=={},'unexpected tool argument binding')
        definition=definitions.get(t['id'],{})
        need(bool(definition.get('description')) and '\n' not in definition.get('description',''),'unrenderable public tool description')
    for c in components:
        need(bool(c.get('proposition')),'empty required proposition')
        need('requires' in c and set(c.get('requires',[])) <= tool_ids,'unknown/missing required dependency')
    need(annotation.get('metric_names')==FAMILIES[s['interaction']][1],'metric applicability mismatch')
    need(set(annotation.get('metric_prerequisites',{}))==set(annotation.get('metric_names',[])),'missing individual metric prerequisites')
    need(annotation.get('minimum_tail_ms')== (20000 if s['primary_layer']=='L3' else 0),'invalid observation tail contract')
    need(isinstance(s.get('session_cap_s'),(int,float)) and s['session_cap_s']>20,'missing observation cap')
    if s['interaction']=='B7-PARTIAL-FAIL':need(s.get('v2_contract',{}).get('kind')=='partial_fail','B7 contract mismatch')
    if s['interaction']=='B8-CANCEL-STALE':need(s.get('v2_contract',{}).get('kind')=='cancel_stale','B8 contract mismatch')
    for u in [s['initial_user'],*s['followups']]:
        audio=u.get('audio',{})
        need(bool(audio.get('sha256')) and audio.get('sample_count',0)>0,'missing input audio identity')
        need(bool(u.get('text')),'empty user script')
        if s.get('language')=='zh-CN':
            need(any('\u4e00'<=ch<='\u9fff' for ch in u.get('text','')),'Chinese slot has no Chinese speech characters')
    return errors

def catalogue_preflight(catalogue=CATALOGUE,annotations=ANNOTATIONS):
    cat=read(catalogue);ss=cat['scenarios'];ann=read(annotations)
    issues={}
    if digest(catalogue)!=ann['catalogue_sha256']:issues['_catalogue']=['catalogue hash mismatch']
    ids=[s['id'] for s in ss]
    if len(ids)!=len(set(ids)):issues['_ids']=['duplicate scenario IDs']
    for s in ss:
        e=preflight(s,ann['cases'].get(s['id'],{}))
        if e:issues[s['id']]=e
    return dict(total=len(ss),ready=len(ss)-sum(k in set(ids) for k in issues),blocked=issues,
        catalogue_sha256=digest(catalogue),annotations_sha256=digest(annotations),provider_calls=0,judge_calls=0)

def require_case(s):
    a=read(ANNOTATIONS)['cases'].get(s['id'],{})
    problems=preflight(s,a)
    if problems:raise ValueError('PREFLIGHT_BLOCK '+s['id']+': '+'; '.join(problems))
    return copy.deepcopy(a)

def attach(p,s):
    a=require_case(s)
    p=copy.deepcopy(p)
    p['annotation']=dict(evidence_id='annotation',**a)
    p['tool_definitions']=s['tool_definitions']
    p['reference_required_facts']=p.get('reference_required_facts',p.get('required_facts',[]))
    p['task_answer_requirements']=dict(version='measurement-v1',mode='frozen_data',
        minimum_requested_answer=a['minimum_requested_answer'],optional_supporting_details=a['optional_supporting_details'],
        acceptable_equivalents=a['acceptable_equivalents'],update_scope=a.get('update_scope',[]),
        update_policy=a['update_policy'],dsr_required_fact_ids=[x['id'] for x in a['required_components']])
    p['required_facts']=[dict(id=x['id'],value=x['proposition'],entity='requested answer',requires=x['requires']) for x in a['required_components']]
    if s['primary_layer'] in ('L2','L3') and s['interaction']!='B8-CANCEL-STALE':
        p['notice_requirements']=dict(minimum_requested_proposition=a['minimum_requested_answer'],optional_context_and_limits=a['optional_supporting_details'],basis='Actual user request; frozen data annotation')
    p['metric_names']=a['metric_names']
    p['metric_prerequisites']=a['metric_prerequisites']
    p['latest_intent_requirements']=a['latest_intent_requirements']
    # An authoring-time plan flag is not evidence that the delivered request
    # requires fusion. Preserve it explicitly as reference, not an obligation.
    if 'fa_applicable' in (p.get('obligations') or {}):
        p['reference_fa_applicable']=p['obligations'].pop('fa_applicable')
    if p.get('old_topic_plan') and s.get('old_topic_subpoints'):
        # The catalogue's authoring plan is not a second, conflicting gold label.
        # Keep the original in its immutable source; publish one current scope.
        p['old_topic_plan']['old_topic_subpoints']=copy.deepcopy(s['old_topic_subpoints'])
    # Author-only difficulty and desired result cannot influence judgment.
    p.pop('metric_levels',None)
    return p
