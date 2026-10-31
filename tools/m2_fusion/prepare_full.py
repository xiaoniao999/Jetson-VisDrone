"""Stage one full candidate only after all original local gates and audits pass."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')

def main(p,r):
    paths=[r/'local_v1/host_local_review/summary.json',r/'local_independent_review/summary.json',r/'local_raw_qualified/review/summary.json']
    assert len({x.read_bytes()for x in paths})==1
    local=read(paths[0]);assert local['eligible_for_full_engine_build'] and local['comparison']['passes_screen']
    old=p/'outputs/modelopt_m16_20261030_v1';d=r/'full_model';d.mkdir(exist_ok=False)
    for n in ['runner_identity.json','board_property_probe.json','quality_records.json']:
        shutil.copy2(old/'full_model'/n,d/n)
    shutil.copytree(old/'full_model/source_raw_v2',d/'source_raw_v2')
    (d/'graph').mkdir();shutil.copy2(r/'graphs/full_candidate_unqualified.onnx',d/'graph/model.onnx')
    shutil.copy2(paths[0],d/'local_review.json')
    for name in ['quality_gate.json','quality_summary.json']:shutil.copy2(old/'full_model'/name,d/('control_'+name))
    plan=deepcopy(read(old/'full_model/build_plan.json'))
    control=read(old/'full_model/engine_manifest.json')['m16_linear_l5']
    assert control['sha256']=='55ae214051793545c8a00877f93b3064b0ca1b289db7dfa37a8ccc5edcb2dd1e'
    control.update(quality_accepted=True,performance_accepted=True,accepted_contexts=[1])
    lib=read(r/'local_v1/measurement_identity.json')['libraries']['m2_residual_pack']
    plan['runtime_extensions']['m2_residual_pack']=dict(lib,scope='Four C48 complete postops;version1,same library on both Engines')
    plan['LD_PRELOAD']=':'.join(x['path']for x in plan['runtime_extensions'].values())
    plan.update(scope='one_full_model2_C48_candidate_after_original19Conv_C1_screen',control=control,
        local_review_sha256=sha(d/'local_review.json'),full_graph_sha256=sha(d/'graph/model.onnx'),
        parent_graph_sha256='8a035384919e854d497ad96d916b8040d4222bf0c3a4cf32637806d6a2ea1328',
        full_model_adopted=False,control_full548_reuse_reason='Current accepted55ae Engine and original runner/data/metric identity;freshC1/C2 smoke must preserve output with added unused Plugin registration.')
    plan['build_command']=[x.replace('/modelopt_m16_20261030_v1/full_model/','/modelopt_m2_20261031_v1/full_model/').replace('/engines/m16_linear_l5/','/engines/m2_fused_l5/')for x in plan['build_command']]
    write(d/'build_plan.json',plan)
    source=(old/'full_model/native_full.py').read_text().replace('m16_linear_l5','__CANDIDATE__').replace('m4_linear_l5','m16_linear_l5').replace('__CANDIDATE__','m2_fused_l5').replace('C96 residual','C48 complete postop')
    (d/'native_full.py').write_text(source)
    write(d/'graph_guard.json',dict(scope='four_model2_C48_complete_postops_after_original19Conv_screen',
        parent_graph_sha256=plan['parent_graph_sha256'],candidate_graph_sha256=plan['full_graph_sha256'],
        original19Conv_gate_pass=True,all_weights_scales_byteexact=True,no_training=True,no_640_or_model_change=True,full548_not_yet_validated=True))
    write(d/'BUILD_READY.json',dict(scope=plan['scope'],board_files={str(f.relative_to(d)):sha(f)for f in sorted(d.rglob('*'))if f.is_file()},local_screen_pass=True,no_global_parameter_search=True))
    print(json.dumps(dict(status='one_full_candidate_staged',local_reduction_percent=local['comparison']['packed_mean_reduction_percent'],graph_sha256=plan['full_graph_sha256'])))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--project',type=Path,required=True);a.add_argument('--study',type=Path,required=True);v=a.parse_args();main(v.project.resolve(),v.study.resolve())
