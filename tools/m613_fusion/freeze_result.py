"""Seal completed local13 and combined study, preserving parent evidence."""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m613_20261031_v1';L=P/'outputs/modelopt_m13_20261031_v1'
def read(f):return json.loads(f.read_text())
def sha(f):
    h=hashlib.sha256()
    with f.open('rb')as stream:
        for b in iter(lambda:stream.read(4194304),b''):h.update(b)
    return h.hexdigest()
def verify(base,v):
    for n,h in v.items():assert sha(base/n)==h,(base,n)
def files(base):
    return {str(f.relative_to(base)):sha(f)for f in sorted(base.rglob('*'))if f.is_file()and'__pycache__'not in f.parts}
def write(f,v):
    with f.open('x')as stream:json.dump(v,stream,indent=2,ensure_ascii=False)
assert read(R/'FINAL_RUNTIME_STATE.json')['no_pending_sudo_or_GPU']
assert read(L/'LOCAL_RESULT.json')['formal_local_gate_pass']
v=read(R/'FULL_RESULT.json');core=read(R/'full_model/runner_identity.json')['source_sha256'];verify(P,core)
parents={}
for base,seal in [(R,'FULL_QUALITY_FROZEN.json'),(P/'outputs/modelopt_m6_20261031_v1','LOCAL_RESULT_FROZEN.json'),(P/'outputs/modelopt_m2_20261031_v1','RESULT_FROZEN.json')]:
    x=read(base/seal);verify(base,x['files_sha256'])
    for key in ['public_sources_sha256','public_results_sha256']:verify(P,x.get(key,{}))
    parents[str(base/seal)]=dict(sha256=sha(base/seal),files=len(x['files_sha256']))
local_summaries=[L/'local_v1/pulled/local_measurement/review/summary.json',L/'local_v1/host_local_review/summary.json',L/'local_independent_review/summary.json']
full_summaries=[R/'full_raw_qualified/review/summary.json',R/'full_host_review/summary.json',R/'full_review_independent/summary.json']
assert len({f.read_bytes()for f in local_summaries})==len({f.read_bytes()for f in full_summaries})==1
local=files(L)
write(L/'LOCAL_RESULT_FROZEN.json',dict(scope='completed_model13_local_16Conv_monitored_and_numerical',files_sha256=local,
    summary_sha256=sha(local_summaries[0]),descriptive_scope_erratum_sha256=sha(L/'LOCAL_AUDIT_SCOPE_ERRATUM.json'),
    full_result_sha256=sha(R/'FULL_RESULT.json'),deployment_replaced=False))
sources=[*P.glob('tools/m613_fusion/*'),*P.glob('tools/m13_fusion/*'),*P.glob('tools/modelopt_m613*.py'),P/'tools/modelopt_m13_local.py',*P.glob('tests/modelopt_m613*_test.py')]
sources={str(f.relative_to(P)):sha(f)for f in sources if f.is_file()}
public=['docs/results/modelopt-m13-local-2026-10-31.json','docs/results/modelopt-model613-full-performance-2026-10-31.json','docs/results/modelopt-model613-selected-reference-2026-10-31.json','docs/results/modelopt-model613-full-preparation-2026-10-31.json']
complete=files(R)
write(R/'RESULT_FROZEN.json',dict(status='complete_model613_full_RAW_audited',files_sha256=complete,
    public_sources_sha256=sources,public_results_sha256={n:sha(P/n)for n in public},
    verified_parent_seals=parents,model13_local_seal_sha256=sha(L/'LOCAL_RESULT_FROZEN.json'),
    original_core_sha256=core,candidate_adopted_for_research=v['adopt_candidate'],
    selected_engine=read(R/'SELECTED_RESEARCH_REFERENCE.json')['label'],
    formal_rounds=16,independent_Profiles=2,hardware_counter_reports=0,
    deployment_replaced=False,no_pending_GPU_or_authentication=True))
print(json.dumps(dict(status='pass',local13_files=len(local),combined_files=len(complete),core=len(core),parents=parents),ensure_ascii=False))
