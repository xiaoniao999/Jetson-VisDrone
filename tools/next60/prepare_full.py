"""One isolated full candidate combining two separately qualified exact mechanisms."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,shutil,re,shlex
import onnx
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_20261031_v1';OLD=P/'outputs/modelopt_m19_20261031_v1';M8=P/'outputs/modelopt_m8_20261031_v1';M2=P/'outputs/modelopt_m2_compact_20261031_v1';LABEL='m8_m2unary_l5'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):
 with p.open('x')as f:json.dump(v,f,indent=2)
def labels(s):return s.replace('m19_fused_l5','__NEW__').replace('m613_fused_l5','m19_fused_l5').replace('__NEW__',LABEL)
def main():
 n8=read(M8/'NATIVE_REVIEW.json');s8=read(M8/'SCREEN_REVIEW.json');n2=read(M2/'NATIVE_REVIEW.json');s2=read(M2/'UNARY_REVIEW.json')
 assert s8['all_pairs_faster']and s8['reduction_percent']>=5 and s2['all_pairs_faster']and s2['saving_ms']>.05
 assert n8['status']=='model8_native_numeric_and_16Conv_qualified'and n2['eligible_for_screen']
 parent=onnx.load(OLD/'full_model/graph/model.onnx');m=onnx.load(M8/'graphs/full_candidate_unqualified.onnx');count=0
 for n in m.graph.node:
  if n.op_type=='VisDroneM2ResidualPack'and next(a.i for a in n.attribute if a.name=='concat')==0:n.op_type='VisDroneM2CompactResidualPack';count+=1
 assert count==2 and sum(n.op_type=='VisDroneM8ResidualPack'for n in m.graph.node)==4 and sum(n.op_type=='Conv'for n in m.graph.node)==166
 for attr in ['initializer','input','output']:assert [v.SerializeToString()for v in getattr(m.graph,attr)]==[v.SerializeToString()for v in getattr(parent.graph,attr)]
 old={n.name:n for n in parent.graph.node}
 for n in m.graph.node:
  if n.name in old:
   original=deepcopy(old[n.name])
   if n.op_type=='VisDroneM2CompactResidualPack':original.op_type=n.op_type
   assert n.SerializeToString()==original.SerializeToString(),n.name
 onnx.checker.check_model(m);R.mkdir(exist_ok=False);d=R/'full_model';(d/'graph').mkdir(parents=True);onnx.save(m,d/'graph/model.onnx')
 for name in ['runner_identity.json','board_property_probe.json','quality_records.json','input4.bin']:shutil.copy2(OLD/'full_model'/name,d/name)
 shutil.copytree(OLD/'full_model/source_raw_v2',d/'source_raw_v2')
 for name in ['quality_gate.json','quality_summary.json']:shutil.copy2(OLD/'full_model'/name,d/('control_'+name))
 control=deepcopy(read(OLD/'SELECTED_RESEARCH_REFERENCE.json')['engine']);plan=read(OLD/'full_model/build_plan.json')
 for name,study,file in [('m8_residual_pack',M8,'libm8_residual_pack.so'),('m2_compact',M2,'libm2_compact.so')]:
  plan['runtime_extensions'][name]=dict(path='/home/zhang/Jetson-VisDrone/outputs/'+study.name+'/build/'+file,sha256=sha(study/'native_pull/build'/file),scope='Four model8 residual paths'if name.startswith('m8')else'Two unary C48 compact maps; original concat retained')
 plan['LD_PRELOAD']=':'.join(v['path']for v in plan['runtime_extensions'].values());assert len(plan['runtime_extensions'])==13
 plan.update(scope='one_full_m8_and_two_m2_unary_candidate',control=control,parent_graph_sha256=sha(OLD/'full_model/graph/model.onnx'),full_graph_sha256=sha(d/'graph/model.onnx'),full_model_adopted=False,local_evidence=dict(model8=s8,model2_unary=s2),control_full548_reuse_reason='Fresh control548 enqueue and Graph outputs must match accepted6b4a; only accepted metric scoring is reused.')
 plan['build_command']=[x.replace(OLD.name,R.name).replace('/engines/m19_fused_l5/','/engines/'+LABEL+'/')for x in plan['build_command']]
 source=labels((OLD/'full_model/native_full.py').read_text()).replace('model19 C192 postop','model8 residual and two C48 unary maps')
 block="            if label=='m19_fused_l5' and scope=='full':\n                finished.append('m19_fused_l5_full548_reused_accepted_evidence');continue\n"
 assert block in source;source=source.replace(block,'');source=source.replace('One candidate full548 and four smoke exports complete; accepted control full548 reused; host scoring pending.','Both engines fresh548 and four smoke exports complete; host scoring pending.')
 (d/'native_full.py').write_text(source)
 source=labels((OLD/'full_model/native_graph_full.py').read_text()).replace("('m19_fused_l5',1,'smoke')","('m19_fused_l5',1,'full')")
 source=source.replace("control_full548_requires_graph613_reused_identity=True","control_full548_fresh=True")
 a=source.index('    cases=[');b=source.index('    for i,(label,launch)',a)
 source=source[:a]+"    cases=[('m19_fused_l5','graph'),('"+LABEL+"','graph')]\n    order=(cases+list(reversed(cases)))*2;write(d/'PLAN.json',dict(order=order,contexts=1,formal_resource_acceptance=False))\n"+source[b:]
 source=source.replace('bounded_2x2_screen_complete','bounded_graph_pair_screen_complete').replace('2x2 exploratory','Graph pair exploratory').replace('identical resident B4 input, binary and11 preloaded libraries','identical resident B4 input, binary and13 preloaded libraries')
 (d/'native_graph_full.py').write_text(source)
 write(d/'local_review.json',dict(eligible_for_full_engine_build=True,model8=s8,model2_unary=s2,formal_local_resources_qualified=False,selected_only_verified_lossless_mechanisms=True));plan['local_review_sha256']=sha(d/'local_review.json');write(d/'build_plan.json',plan)
 guard=dict(scope='model8 four residual fusions plus model2 two unary compact maps',parent_graph_sha256=plan['parent_graph_sha256'],candidate_graph_sha256=plan['full_graph_sha256'],weights_scales_byteexact=True,IO_byteexact=True,original_Conv_count=166,no_training=True,no_resolution_or_model_change=True,full548_pending=True,one_full_build=True)
 write(d/'graph_guard.json',guard);write(R/'GRAPH_REVIEW.json',guard);shutil.copy2(OLD/'formal_pull/profile_m19_fused_l5/layers.json',R/'CURRENT_FULL_LAYERS.json')
 write(d/'BUILD_READY.json',dict(scope=plan['scope'],board_files={str(f.relative_to(d)):sha(f)for f in d.rglob('*')if f.is_file()},one_isolated_candidate=True,no_deployment=True))
 assert re.fullmatch(r'/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so(?::/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so)*',plan['LD_PRELOAD'])
 script='#!/usr/bin/env bash\nset -euo pipefail\ncd /home/zhang/Jetson-VisDrone\nexport PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4\nexport LD_PRELOAD='+shlex.quote(plan['LD_PRELOAD'])+'\n'
 script+='python3 -u outputs/'+R.name+'/full_model/native_full.py "$@"\nif [[ $# == 0 ]]; then python3 -u outputs/'+R.name+'/full_model/native_graph_full.py; fi\n';(R/'run_build.sh').write_text(script)
 write(R/'WORK_STATE.json',dict(status='one_combined_full_candidate_prepared',accepted_reference_FPS=59.5946665358667,new_full_model_accepted=False,precision_policy='original FP16-relative gates unchanged',deployment_replaced=False))
 print(plan['full_graph_sha256'])
if __name__=='__main__':main()
