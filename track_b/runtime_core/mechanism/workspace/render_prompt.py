"""Pure CPU prompt rendering; no provider/torch imports or network calls."""
import argparse,hashlib,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TOKEN='{{INJECTION_FORMAT_CLAUSE}}'
def digest(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
def render_prompt(model,definitions=None,format_contract=None,variant=None):
 package=json.loads((ROOT/'PROMPTS_V2.json').read_text());entry=package['models'][model]
 template=entry['frontend_template']
 if variant:
  template=entry['variants'][variant]['frontend_template']
 prompt=template
 if '{{BACKEND_CAPABILITIES}}' in prompt:
  if not definitions:raise ValueError('This template requires actual scenario tool_definitions')
  names=[t['name'] for t in definitions]
  if len(names)!=len(set(names)):raise ValueError('Duplicate tool name')
  if any('\n' in t['name'] or '\n' in t['description'] for t in definitions):raise ValueError('Capability fields must be one line')
  prompt=prompt.replace('{{BACKEND_CAPABILITIES}}','\n'.join(t['name']+': '+t['description'] for t in definitions))
 if TOKEN in prompt:
  c=format_contract or {}
  if c.get('model')!=model or c.get('format_approved') is not True:raise ValueError('DEC-001 approved model-specific format contract required')
  clause=c.get('injection_format_clause','')
  if not clause.strip() or '\n' in clause or not c.get('wire_template') or not re.fullmatch('[0-9a-f]{64}',c.get('smoke_evidence_sha256','')):raise ValueError('Incomplete format contract')
  if re.search(r'interrupt|continuing earlier|latest corrections|resume|discard|cancel|priority',clause,re.I):raise ValueError('Format clause contains task-policy coaching')
  prompt=prompt.replace(TOKEN,clause)
 if re.search(r'\{\{[A-Z_]+\}\}',prompt):raise ValueError('Unresolved prompt token')
 return dict(model=model,variant=variant or entry['status'],group=entry['group'],frontend_prompt=prompt,frontend_sha256=digest(prompt),template_sha256=digest(template),backend_prompt=entry['backend_prompt'],backend_sha256=entry.get('backend_sha256'),tool_definitions=definitions or [],tool_definitions_sha256=digest(json.dumps(definitions or [],ensure_ascii=False,separators=(',',':'))),format_contract=format_contract,format_contract_sha256=digest(json.dumps(format_contract,ensure_ascii=False,sort_keys=True,separators=(',',':'))) if format_contract else None,server_confirmation='NOT_PERFORMED')
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=['seed','qwen','gptlive','minicpm','haru']);p.add_argument('--scenario');p.add_argument('--format-contract');p.add_argument('--variant',choices=['P1-anchored']);p.add_argument('--output',required=True);a=p.parse_args()
 output=Path(a.output);output=(output if output.is_absolute() else ROOT/output).resolve()
 if not output.is_relative_to(ROOT):p.error('Output must remain inside the design directory')
 scenario=json.loads(Path(a.scenario).read_text()) if a.scenario else None
 contract=json.loads(Path(a.format_contract).read_text()) if a.format_contract else None
 result=render_prompt(a.model,scenario['tool_definitions'] if scenario else None,contract,a.variant)
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
