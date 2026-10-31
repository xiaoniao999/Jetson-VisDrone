"""Seal completed raw evidence, launch-aware selection and all reporting sources."""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1'
read=lambda f:json.loads(f.read_text())
def sha(f):
    with f.open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def main():
    assert read(R/'WORK_STATE.json')['entry_finished_do_not_rerun']
    assert read(R/'FULL_RESULT.json')['strict_RAW_failures']==0
    assert sha(R/'formal_pull/review/summary.json')==sha(R/'full_host_review/summary.json')==sha(R/'full_review_independent/summary.json')
    q=read(R/'FULL_QUALITY_FROZEN.json')
    for n,h in q['files_sha256'].items():assert sha(R/n)==h,n
    for n,h in q['original_core_sha256'].items():assert sha(P/n)==h,n
    parents={}
    for name in ['modelopt_m613_20261031_v1','modelopt_graph613_20261031_v1']:
        d=P/'outputs'/name;v=read(d/'RESULT_FROZEN.json')
        for n,h in v['files_sha256'].items():assert sha(d/n)==h,n
        for k in ['public_sources_sha256','public_results_sha256']:
            for n,h in v.get(k,{}).items():assert sha(P/n)==h,n
        parents[name]=sha(d/'RESULT_FROZEN.json')
    sources=[*list((P/'tools/m19_fusion').glob('*.py')),*list((P/'tools/m19_fusion').glob('*.cu')),*list((P/'tools/m19_fusion').glob('*.cuh')),*list((P/'tools/m19_fusion').glob('*.sh')),*list((P/'tools').glob('modelopt_m19*.py')),*list((P/'tests').glob('modelopt_m19*.py'))]
    files={str(f.relative_to(R)):sha(f)for f in sorted(R.rglob('*'))if f.is_file()and '__pycache__'not in f.parts and f.name!='RESULT_FROZEN.json'}
    public=[P/'docs/results/modelopt-model19-full-preparation-2026-10-31.json',P/'docs/results/modelopt-model19-graph-full-2026-10-31.json']
    v=dict(status='completed_model19_graph_quality_local_and_2x2_capacity_sealed',files_sha256=files,public_sources_sha256={str(f.relative_to(P)):sha(f)for f in sources},public_results_sha256={str(f.relative_to(P)):sha(f)for f in public},original_core_sha256=q['original_core_sha256'],parents_verified=parents,deployment_replaced=False)
    with(R/'RESULT_FROZEN.json').open('x')as f:json.dump(v,f,indent=2)
    print(json.dumps(dict(status='pass',files=len(files),sources=len(sources),parents=parents)))
if __name__=='__main__':main()
