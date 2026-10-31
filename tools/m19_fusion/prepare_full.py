"""One isolated full model19 build after numerical and complete16Conv screening."""
from pathlib import Path
import json,hashlib,shutil
import onnx
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';OLD=P/'outputs/modelopt_m613_20261031_v1'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
    with p.open('x')as f:json.dump(x,f,indent=2)
def labels(s):return s.replace('m613_fused_l5','__NEXT__').replace('m2_fused_l5','m613_fused_l5').replace('__NEXT__','m19_fused_l5')
def main():
    nr=read(R/'NATIVE_REVIEW.json');sc=read(R/'SCREEN_REVIEW.json')
    assert nr['status']=='model19_native_numerical_and_16Conv_qualified'
    assert sc['all_pairs_faster']and sc['reduction_percent']>=5
    parent=onnx.load(OLD/'full_model/graph/model.onnx');m=onnx.load(R/'graphs/full_candidate_unqualified.onnx');onnx.checker.check_model(m)
    before={n.name:n.SerializeToString()for n in parent.graph.node}
    assert all(n.SerializeToString()==before[n.name]for n in m.graph.node if n.name in before)
    for attr in ['initializer','input','output']:
        assert [v.SerializeToString()for v in getattr(m.graph,attr)]==[v.SerializeToString()for v in getattr(parent.graph,attr)]
    assert sum(n.op_type=='Conv'for n in m.graph.node)==166
    assert sum(n.op_type=='VisDroneM19ResidualPack'for n in m.graph.node)==4
    d=R/'full_model';d.mkdir(exist_ok=False);(d/'graph').mkdir();shutil.copy2(R/'graphs/full_candidate_unqualified.onnx',d/'graph/model.onnx')
    for n in ['runner_identity.json','board_property_probe.json','quality_records.json','input4.bin']:shutil.copy2(OLD/'full_model'/n,d/n)
    shutil.copytree(OLD/'full_model/source_raw_v2',d/'source_raw_v2')
    for n in ['quality_gate.json','quality_summary.json']:shutil.copy2(OLD/'full_model'/n,d/('control_'+n))
    plan=read(OLD/'full_model/build_plan.json');control=read(OLD/'full_model/engine_manifest.json')['m613_fused_l5'];control.update(quality_accepted=True,performance_accepted=True,accepted_contexts=[1])
    lib=R/'native_pull/build/libm19_residual_pack.so'
    plan['runtime_extensions']['m19_residual_pack']=dict(path='/home/zhang/Jetson-VisDrone/outputs/'+R.name+'/build/'+lib.name,sha256=sha(lib),scope='Four model19 residual paths; unchanged weights/scales')
    plan['LD_PRELOAD']=':'.join(v['path']for v in plan['runtime_extensions'].values())
    plan.update(scope='one_full_model19_C192_candidate',control=control,parent_graph_sha256=sha(OLD/'full_model/graph/model.onnx'),full_graph_sha256=sha(d/'graph/model.onnx'),full_model_adopted=False,
        local_evidence=dict(model19='numeric+paired complete16Conv exploratory screen; monitored confirmation pending'),control_full548_reuse_reason='Exact accepted7c6e Engine/RAW/data/metric identity; fresh C1/C2 smoke under added unused library')
    plan['build_command']=[x.replace('modelopt_m613_20261031_v1','modelopt_m19_20261031_v1').replace('/engines/m613_fused_l5/','/engines/m19_fused_l5/')for x in plan['build_command']]
    source=labels((OLD/'full_model/native_full.py').read_text()).replace('model6/model13 C192 postop','model19 C192 postop')
    (d/'native_full.py').write_text(source)
    shutil.copy2(P/'tools/m19_fusion/native_graph_full.py',d/'native_graph_full.py')
    write(d/'local_review.json',dict(eligible_for_full_engine_build=True,model19_exploratory=sc,model19_monitored_confirmation_pending=True))
    plan['local_review_sha256']=sha(d/'local_review.json')
    write(d/'build_plan.json',plan)
    guard=dict(scope='four_model19_C192_residual_postops',parent_graph_sha256=plan['parent_graph_sha256'],candidate_graph_sha256=plan['full_graph_sha256'],weights_scales_byteexact=True,IO_byteexact=True,original_Conv_count=166,no_training=True,no_resolution_or_model_change=True,full548_pending=True)
    write(d/'graph_guard.json',guard);write(R/'GRAPH_REVIEW.json',guard)
    shutil.copy2(OLD/'full_raw_qualified/profile_m613_fused_l5/layers.json',R/'CURRENT_FULL_LAYERS.json');shutil.copy2(OLD/'native_scope_support.py',R/'native_scope_support.py')
    write(d/'BUILD_READY.json',dict(scope=plan['scope'],board_files={str(f.relative_to(d)):sha(f)for f in d.rglob('*')if f.is_file()},one_isolated_candidate=True,no_deployment=True))
    print('Model19 full build staged',plan['full_graph_sha256'])
if __name__=='__main__':main()
