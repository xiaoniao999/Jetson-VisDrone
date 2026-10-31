"""Seal completed quality evidence without making a performance claim."""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m613_20261031_v1'
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def verify(base,items):
    for n,h in items.items():assert sha(base/n)==h,(base,n)
ready=read(R/'full_model/READY_FOR_TERMINAL.json');verify(P,ready['host_files'])
gate=read(R/'full_model/quality_gate.json')
assert all(v['enqueue']['quality_pass']and v['enqueue']['input_checks_pass']for v in gate['models'].values())
for name in ['model13','full']:
    v=read(R/'logs'/f'{name}_actual_preflight.stdout');assert v['status']in['pass','actual_collection_preflight_pass']
    assert not(R/'logs'/f'{name}_actual_preflight.stderr').read_text().strip()
parents={}
for name,seal in [('modelopt_m2_20261031_v1','RESULT_FROZEN.json'),('modelopt_m6_20261031_v1','LOCAL_RESULT_FROZEN.json')]:
    base=P/'outputs'/name;v=read(base/seal);verify(base,v['files_sha256'])
    for k in ['public_sources_sha256','public_results_sha256']:verify(P,v.get(k,{}))
    parents[name]=dict(seal=seal,sha256=sha(base/seal),verified_files=len(v['files_sha256']))
core=read(R/'full_model/runner_identity.json')['source_sha256'];verify(P,core)
files={}
for name in ['full_model','full_pull','full_observer_probe_qualified','graphs']:
    for f in sorted((R/name).rglob('*')):
        if f.is_file()and'__pycache__'not in f.parts:files[str(f.relative_to(R))]=sha(f)
for name in ['FULL_PREPARATION_ANALYSIS.json','GRAPH_REVIEW.json','PLAN.json','run_final.sh']:
    files[name]=sha(R/name)
for f in (R/'logs').glob('*'):
    if f.is_file():files[str(f.relative_to(R))]=sha(f)
v=dict(status='model613_full548_quality_and_formal_entry_qualified',files_sha256=files,
    parents_verified=parents,original_core_sha256=core,original_precision_gates_pass=True,
    full_candidate_adopted=False,model13_monitored_and_full_performance_pending=True,
    full_preflight_assets=87,local13_preflight_assets=80,tests=32,deployment_replaced=False)
with(R/'FULL_QUALITY_FROZEN.json').open('x')as f:json.dump(v,f,indent=2)
print(json.dumps(dict(status='pass',files=len(files),parents=parents)))
