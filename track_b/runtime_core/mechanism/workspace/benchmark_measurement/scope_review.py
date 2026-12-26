"""Execution structure admission explicitly authorized for primary360; no semantic review."""
from pathlib import Path
from .io import read,object_digest
from .contract import require_case
VERSION='primary360-execution-structure-v1'
def protocol_digest(model=None):return object_digest(dict(version=VERSION,semantic_review=False))
def require_scope(s,run):
    root=Path(__file__).resolve().parents[2]
    document=read(root/'INPUT_BINDING.json')
    assert document['admission_kind']=='execution_structure_only'
    record=document['cases'][s['id']]
    if record['scenario_sha256']!=object_digest(s) or record['annotation_sha256']!=object_digest(require_case(s)):
        raise ValueError('STRUCTURAL_ADMISSION_CHANGED: '+s['id'])
    return dict(input_digest=record['scenario_sha256'],basis=VERSION,**record)
