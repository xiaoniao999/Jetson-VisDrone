"""Seal full quality, original gates and actually checked monitored entry inputs."""
from pathlib import Path
import json,hashlib
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';D=R/'full_model'
read=lambda f:json.loads(f.read_text())
def sha(f):
    with f.open('rb')as src:return hashlib.file_digest(src,'sha256').hexdigest()
def verify(base,items):
    for n,h in items.items():assert sha(base/n)==h,(base,n)
def main():
    ready=read(D/'READY_FOR_TERMINAL.json');verify(P,ready['host_files']);verify(P,read(R/'local_v1/LOCAL_READY.json')['host_files'])
    gate=read(D/'quality_gate.json');assert all(q['quality_pass']and q['input_checks_pass']for modes in gate['models'].values()for q in modes.values())
    for name in ['model19','full']:
        v=read(R/'logs'/f'{name}_actual_preflight.stdout');assert v['status']in ['pass','actual_collection_preflight_pass']
        assert not(R/'logs'/f'{name}_actual_preflight.stderr').read_text().strip()
    assert read(R/'ACTUAL_CLOCK_PROBE.json')['status']=='actual_CPU_observer_probe_pass'
    parents={}
    for name in ['modelopt_m613_20261031_v1','modelopt_graph613_20261031_v1']:
        base=P/'outputs'/name;v=read(base/'RESULT_FROZEN.json');verify(base,v['files_sha256'])
        for k in ['public_sources_sha256','public_results_sha256']:verify(P,v.get(k,{}))
        parents[name]=dict(sha256=sha(base/'RESULT_FROZEN.json'),verified_files=len(v['files_sha256']))
    core=read(D/'runner_identity.json')['source_sha256'];verify(P,core)
    files={}
    for name in ['full_model','full_pull','graphs','local_v1','native_pull','source']:
        for f in sorted((R/name).rglob('*')):
            if f.is_file()and '__pycache__'not in f.parts:files[str(f.relative_to(R))]=sha(f)
    for name in ['FULL_PREPARATION_ANALYSIS.json','GRAPH_REVIEW.json','PLAN.json','run_final.sh','NATIVE_REVIEW.json','MATH_IDENTITY.json','MATH_DAG_REVIEW.json','FINITE_DOMAIN.json','SCREEN_REVIEW.json','LAUNCH_SCREEN_REVIEW.json','ACTUAL_CLOCK_PROBE.json','BUILD_PLAN_PROVENANCE_NOTE.json']:
        files[name]=sha(R/name)
    for f in(R/'logs').glob('*'):
        if f.is_file():files[str(f.relative_to(R))]=sha(f)
    v=dict(status='model19_full548_and_graph_quality_entry_qualified',files_sha256=files,parents_verified=parents,original_core_sha256=core,original_precision_gates_pass=True,full_candidate_adopted=False,monitored_local_and_full_performance_pending=True,tests=52,deployment_replaced=False)
    with(R/'FULL_QUALITY_FROZEN.json').open('x')as f:json.dump(v,f,indent=2)
    print(json.dumps(dict(status='pass',files=len(files),parents=parents)))
if __name__=='__main__':main()
