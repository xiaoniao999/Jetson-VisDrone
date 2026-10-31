"""Combine qualified model6/model13 edits for one isolated full-engine validation."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,shutil
import onnx
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m613_20261031_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as f:json.dump(x,f,indent=2)
def rename(s):
    return s.replace('m2_fused_l5','__NEW__').replace('m16_linear_l5','m2_fused_l5').replace('__NEW__','m613_fused_l5')
def main():
    a=P/'outputs/modelopt_m6_20261031_v1';b=P/'outputs/modelopt_m13_20261031_v1';old=P/'outputs/modelopt_m2_20261031_v1'
    assert read(a/'LOCAL_RESULT.json')['formal_local_gate_pass']
    screen=read(b/'SCREEN_REVIEW.json');assert screen['all_pairs_faster'] and screen['reduction_percent']>=5
    assert read(b/'NATIVE_REVIEW.json')['status']=='model13_native_numerical_and_16Conv_qualified'
    parent=onnx.load(old/'full_model/graph/model.onnx');m=onnx.load(a/'graphs/full_candidate_unqualified.onnx');other=onnx.load(b/'graphs/full_candidate_unqualified.onnx')
    original={n.name:n for n in parent.graph.node};target={n.name:n for n in other.graph.node}
    removed=set(original)-set(target);replacements={}
    for c in read(b/'PLAN.json')['cases']:
        at=c['stem']+('/Add' if c['concat'] else '/Add_output_0_QuantizeLinear')
        replacements[at]=[target[c['stem']+'/ResidualPackPlugin']]+([target[c['stem']+'/FusedOutputDQ']]if c['concat']else [])
    rebuilt=[]
    for n in m.graph.node:
        if n.name in replacements:rebuilt.extend(deepcopy(replacements[n.name]))
        elif n.name not in removed:rebuilt.append(n)
    del m.graph.node[:];m.graph.node.extend(rebuilt)
    produced={x for n in m.graph.node for x in n.output};vi=[v for v in m.graph.value_info if v.name in produced]
    del m.graph.value_info[:];m.graph.value_info.extend(vi)
    assert [v.SerializeToString()for v in m.graph.initializer]==[v.SerializeToString()for v in parent.graph.initializer]
    assert all(n.SerializeToString()==original[n.name].SerializeToString()for n in m.graph.node if n.name in original)
    assert sum(n.op_type=='VisDroneM6ResidualPack'for n in m.graph.node)==4 and sum(n.op_type=='VisDroneM13ResidualPack'for n in m.graph.node)==4
    onnx.checker.check_model(m);R.mkdir(exist_ok=False);(R/'graphs').mkdir();onnx.save(m,R/'graphs/full_candidate_unqualified.onnx')
    d=R/'full_model';d.mkdir();(d/'graph').mkdir();shutil.copy2(R/'graphs/full_candidate_unqualified.onnx',d/'graph/model.onnx')
    for n in ['runner_identity.json','board_property_probe.json','quality_records.json']:shutil.copy2(old/'full_model'/n,d/n)
    shutil.copytree(old/'full_model/source_raw_v2',d/'source_raw_v2')
    for n in ['quality_gate.json','quality_summary.json']:shutil.copy2(old/'full_model'/n,d/('control_'+n))
    plan=read(old/'full_model/build_plan.json');control=read(old/'full_model/engine_manifest.json')['m2_fused_l5'];control.update(quality_accepted=True,performance_accepted=True,accepted_contexts=[1])
    for label,study in [('m6',a),('m13',b)]:
        lib=study/f'native_pull/build/lib{label}_residual_pack.so'
        plan['runtime_extensions'][label+'_residual_pack']=dict(path='/home/zhang/Jetson-VisDrone/outputs/'+study.name+'/build/'+lib.name,sha256=sha(lib),scope='Four C192 residual postops; unchanged weights/scales')
    plan['LD_PRELOAD']=':'.join(v['path']for v in plan['runtime_extensions'].values())
    plan.update(scope='one_full_model6_model13_C192_candidate',control=control,parent_graph_sha256=sha(old/'full_model/graph/model.onnx'),full_graph_sha256=sha(d/'graph/model.onnx'),full_model_adopted=False,
        local_evidence=dict(model6='monitored8 rounds qualified',model13='numeric+paired exploratory screen; monitored confirmation staged with final full protocol'),control_full548_reuse_reason='Exact current53022 Engine/runner/data/metric identity; fresh C1/C2 smoke under both new unused plugin registrations')
    plan['build_command']=[x.replace('modelopt_m2_20261031_v1','modelopt_m613_20261031_v1').replace('/engines/m2_fused_l5/','/engines/m613_fused_l5/')for x in plan['build_command']]
    write(d/'build_plan.json',plan)
    source=rename((old/'full_model/native_full.py').read_text()).replace('C48 complete postop','model6/model13 C192 postop')
    (d/'native_full.py').write_text(source)
    local=dict(eligible_for_full_engine_build=True,model6_monitored=read(a/'LOCAL_RESULT.json'),model13_exploratory=screen,model13_monitored_confirmation_pending=True)
    write(d/'local_review.json',local)
    write(d/'graph_guard.json',dict(scope='eight_model6_model13_C192_residual_postops',parent_graph_sha256=plan['parent_graph_sha256'],candidate_graph_sha256=plan['full_graph_sha256'],weights_scales_byteexact=True,no_training=True,no_resolution_or_model_change=True,full548_pending=True))
    conv=read(a/'PLAN.json')['Conv_nodes']+read(b/'PLAN.json')['Conv_nodes'];write(R/'PLAN.json',dict(Conv_nodes=conv,model6_monitored_gate_pass=True,model13_monitored_gate_pending=True))
    shutil.copy2(old/'full_raw_qualified/profile_m2_fused_l5/layers.json',R/'CURRENT_FULL_LAYERS.json')
    shutil.copy2(old/'native_scope_support.py',R/'native_scope_support.py')
    write(d/'BUILD_READY.json',dict(scope=plan['scope'],board_files={str(f.relative_to(d)):sha(f)for f in d.rglob('*')if f.is_file()},one_isolated_candidate=True,no_deployment=True))
    print('Combined full candidate staged',plan['full_graph_sha256'])
if __name__=='__main__':main()
