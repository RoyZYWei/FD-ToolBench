"""Source-only positive/negative controls; expected labels are never uploaded."""
from pathlib import Path
from .io import DEFAULT_RUN,read,write,digest,object_digest
from .scope_review import audit_inputs,protocol_digest

def require_passed(run):
    """Do not let a stale successful control result authorize changed inputs."""
    directory=Path(run)/'source-conformance';plan=read(directory/'PLAN.json');result=read(directory/'RESULT.json')
    if result.get('protocol_digest')!=protocol_digest() or result.get('all_passed') is not True:
        raise ValueError('SOURCE_CONFORMANCE_STALE_OR_FAILED')
    rows={x['id']:x for x in result['rows']}
    if len(rows)!=len(plan['cases']) or result.get('total')!=len(rows) or result.get('passed')!=len(rows):
        raise ValueError('SOURCE_CONFORMANCE_INCOMPLETE')
    for item in plan['cases']:
        row=rows.get(item['id'],{});actual=row.get('result',{})
        if (digest(item['input'])!=item['input_sha256'] or actual.get('input_digest')!=object_digest(read(item['input']))
            or row.get('passed') is not True or actual.get('status')!=item['expected']['admission']):
            raise ValueError('SOURCE_CONFORMANCE_INPUT_CHANGED: '+item['id'])
        reviews=actual.get('reviews',[])
        if len(reviews)!=2 or any(x['source']['decision']!=item['expected']['source'] for x in reviews):
            raise ValueError('SOURCE_CONFORMANCE_REVIEW_CHANGED: '+item['id'])
    return result

def run(run=DEFAULT_RUN):
    directory=Path(run)/'source-conformance';plan=read(directory/'PLAN.json')
    inputs=[]
    for item in plan['cases']:
        assert digest(item['input'])==item['input_sha256']
        inputs.append(read(item['input']))
    results=audit_inputs(inputs,directory/'reviews');rows=[]
    for item in plan['cases']:
        actual=results[item['id']];expected=item['expected']
        problems=[]
        if actual['status']!=expected['admission']:problems.append(dict(field='admission',expected=expected['admission'],actual=actual['status']))
        for i,review in enumerate(actual['reviews']):
            if review['source']['decision']!=expected['source']:problems.append(dict(field='source',reviewer=i+1,expected=expected['source'],actual=review['source']['decision']))
        rows.append(dict(id=item['id'],name=item['name'],coverage=item['coverage'],passed=not problems,mismatches=problems,result=actual))
    result=dict(protocol_digest=protocol_digest(),total=len(rows),all_passed=all(x['passed'] for x in rows),
                passed=sum(x['passed'] for x in rows),expected_admit=sum(x['expected']['admission']=='APPROVED' for x in plan['cases']),
                expected_hold=sum(x['expected']['admission']=='HOLD' for x in plan['cases']),
                source_stage_sees_annotation=False,expected_labels_uploaded=False,sut_recordings=0,rows=rows)
    write(directory/'RESULT.json',result)
    print('source controls',result['passed'],'/',result['total'],'failures',[x['name'] for x in rows if not x['passed']],flush=True)
    return result

if __name__=='__main__':run()
