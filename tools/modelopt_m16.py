"""One model16 C96 boundary experiment using the qualified residual96 binary."""
from pathlib import Path
from copy import deepcopy
import argparse,hashlib,json
import numpy as np
import onnx
from onnx import helper,numpy_helper,TensorProto as T
from modelopt_concat import rename_ports

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def write(f,v):
 f=Path(f);assert not f.exists(),f;f.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

def prepare(study):
 study=Path(study);parent=study.parent/'modelopt_m4_20261030_v1';root=study/'candidate_v1';(root/'graphs').mkdir(parents=True);(root/'source').mkdir()
 evidence=read(study/'ANALYSIS.json');text=read(study/'NATIVE_TEXT_IDENTITY.json');budget=evidence['budget']
 assert text['status']=='actual_current_and_original_native_embedded_C96_full_text_sections_byteexact'
 assert budget['conditional_same_cost_scenario_reduction_percent']>5 and budget['ideal_zero_four_Half_copy_reduction_percent']<5
 cases=[]
 for i,r in enumerate(evidence['residual_paths']):
  stem=r['stem'];rs=r['skip_DQ']['scale'];os=r['output_Q']['scale'];shape=[4,96,80,80]
  nodes=[helper.make_node('DequantizeLinear',['b','rs','zero'],['skip'],name='skip_DQ'),helper.make_node('Sigmoid',['a'],['sig'],name=stem+'/cv2/act/Sigmoid'),helper.make_node('Mul',['a','sig'],['activated'],name=stem+'/cv2/act/Mul'),helper.make_node('Add',['activated','skip'],['reg'],name=stem+'/Add'),helper.make_node('QuantizeLinear',['reg','os','zero'],['cls'],name='output_Q'),helper.make_node('Identity',['skip'],['neck'],name='observe_native_skip_round')]
  initial=[numpy_helper.from_array(np.array(rs,np.float16),'rs'),numpy_helper.from_array(np.array(os,np.float16),'os'),numpy_helper.from_array(np.array(0,np.int8),'zero')]
  g=helper.make_graph(nodes,f'm16_native_oracle_{i}',[helper.make_tensor_value_info('a',T.FLOAT16,shape),helper.make_tensor_value_info('b',T.INT8,shape)],[helper.make_tensor_value_info('cls',T.INT8,shape),helper.make_tensor_value_info('reg',T.FLOAT16,shape),helper.make_tensor_value_info('neck',T.FLOAT16,shape)],initial)
  oracle=helper.make_model(g,opset_imports=[helper.make_opsetid('',21)],ir_version=10);onnx.checker.check_model(oracle);f=root/f'graphs/oracle_{i}.onnx';onnx.save(oracle,f)
  bridge=helper.make_model(helper.make_graph([helper.make_node('DequantizeLinear',['b','os','zero'],['x'],name='inverse_DQ'),helper.make_node('QuantizeLinear',['x','os','zero'],['cls'],name='original_Q')],f'bridge_{i}',[helper.make_tensor_value_info('b',T.INT8,shape)],[helper.make_tensor_value_info('cls',T.INT8,shape)],[deepcopy(v)for v in initial if v.name in['os','zero']]),opset_imports=[helper.make_opsetid('',21)],ir_version=10);onnx.checker.check_model(bridge);bf=root/f'graphs/bridge_{i}.onnx';onnx.save(bridge,bf)
  cases.append(dict(index=i,stem=stem,residual_scale=rs,output_scale=os,native_math_tactic=r['SiLU_Add_layer']['tactic'],oracle_sha256=sha(f),bridge_sha256=sha(bf),original_DQ=r['skip_DQ'],original_Q=r['output_Q']))
 write(root/'NATIVE_CASES.json',dict(status='model16_four_original_scales_prepared_not_executed',cases=cases,current_native_text_identity_sha256=sha(study/'NATIVE_TEXT_IDENTITY.json'),parent_graph_sha256='412a534ac0a7a433b35cc72c57a4c86313e26874725f228e3d9fd1990bac2b9a',same_accepted_library=True,no_new_CUDA_source=True,no_timing=True))
 # Existing code/SASS proof,explicitly linked to actual current text sections.
 import shutil
 shutil.copy2(parent/'linear_candidate_v1/numeric/SASS_MATH_BINDING.json',root/'source/SASS_MATH_BINDING.json')
 shutil.copy2(parent/'linear_candidate_v1/native_sass_source/oracle0_embedded_1.cubin',root/'source/oracle0_embedded_1.cubin')
 shutil.copy2(Path(__file__).parent/'m4_linear/numeric_run.py',root/'source/numeric_run.py')
 write(root/'CHOICE.json',dict(mechanism='Uniform four-site completeC96 residual postop fusion via the already accepted original vector4/block256 library,using eachmodel16 original scale',library_source='modelopt_m4_20261030_v1',same_device_code=True,no_parameter_search=True,why_vector4='Reuse byte-identical qualified code;do not introduce a thread-layout factor',why_no_copy_only='Conditional zero-copy budget4.0143% below5%',why_full_path='Measured native four paths2.1201ms;new fullpath needs<=1.3760ms in the current conditional25Conv ledger,not a prediction',why_no_new_NCU='Current embedded native text identical and actual415 map matches allfour invocations;existing fused devicebinary andshape unchanged. Old counters only static/mechanism context,not model16 runtime utilization. Recollect only if actual new neighborhood evidence requires it.',required_local_scope_Conv=25,required_accuracy='Original gates unchanged',candidate_adopted=False))
 return cases


def rewrite(study):
 study=Path(study);root=study/'candidate_v1';parent=study.parent/'modelopt_m4_20261030_v1';source=parent/'full_pull/graph/model.onnx';assert sha(source)=='412a534ac0a7a433b35cc72c57a4c86313e26874725f228e3d9fd1990bac2b9a'
 proof=read(root/'numeric/EXHAUSTIVE_COMPLETE.json');assert proof['status']=='native_numeric_byteexact'and len(proof['cases'])==28
 original=onnx.load(source);m=deepcopy(original);nodes={n.name:n for n in m.graph.node};init={v.name:numpy_helper.to_array(v)for v in m.graph.initializer};producer={v:n for n in m.graph.node for v in n.output};users={}
 for n in m.graph.node:
  for x in n.input:users.setdefault(x,[]).append(n.name)
 removed=set();replacement={};dead=set();new_info=[];changes=[]
 for c in read(root/'NATIVE_CASES.json')['cases']:
  stem=c['stem'];sig=nodes[stem+'/cv2/act/Sigmoid'];mul=nodes[stem+'/cv2/act/Mul'];add=nodes[stem+'/Add'];dq=nodes[c['original_DQ']['node']];q=nodes[c['original_Q']['node']]
  assert list(mul.input)==[sig.input[0],sig.output[0]]and set(add.input)=={mul.output[0],dq.output[0]}
  assert users[sig.output[0]]==[mul.name]and users[mul.output[0]]==[add.name]
  assert float(init[dq.input[1]])==c['residual_scale']and float(init[q.input[1]])==c['output_scale']
  direct=q.input[0]==add.output[0]
  if direct:
   assert users[add.output[0]]==[q.name];out=q.output[0];at=q.name;bridge=[];remove=[sig,mul,add,q]
  else:
   cat=producer[q.input[0]];assert cat.op_type=='Concat'and users[add.output[0]]==[cat.name];out=stem+'/Residual96LinearQuantized';at=add.name;remove=[sig,mul,add]
   bridge=[helper.make_node('DequantizeLinear',[out,q.input[1],q.input[2]],list(add.output),name=stem+'/OriginalConcatScaleInverseDQ')];new_info.append(helper.make_tensor_value_info(out,T.INT8,[4,96,80,80]))
  plug=helper.make_node('VisDroneM4Residual96',[sig.input[0],dq.input[0]],[out],name=stem+'/Residual96LinearPlugin',domain='jetson_visdrone',plugin_namespace='JetsonVisDrone',plugin_version='1',residual_scale=c['residual_scale'],output_scale=c['output_scale'])
  replacement[at]=[plug,*bridge];removed.update(n.name for n in remove);dead.update(v for n in remove for v in n.output if v not in([out]if direct else list(add.output)))
  changes.append(dict(stem=stem,direct_Q=direct,removed=[n.name for n in remove],output=out,bridge=[n.name for n in bridge],Concat_kept=True,existing_binary_reused=True))
 new=[]
 for n in m.graph.node:
  if n.name in replacement:new.extend(replacement[n.name])
  elif n.name not in removed:new.append(n)
 del m.graph.node[:];m.graph.node.extend(new);keep=[v for v in m.graph.value_info if v.name not in dead];del m.graph.value_info[:];m.graph.value_info.extend([*keep,*new_info])
 old={n.name:n.SerializeToString()for n in original.graph.node};assert all(n.SerializeToString()==old[n.name]for n in m.graph.node if n.name in old);assert[v.SerializeToString()for v in m.graph.initializer]==[v.SerializeToString()for v in original.graph.initializer];onnx.checker.check_model(m)
 scope=read(study/'OFFLINE_SCOPE.json');inputs=[v['name']for v in scope['source_inputs']];outputs=[v['name']for v in scope['source_outputs']];local=onnx.utils.Extractor(m).extract_model(inputs,outputs);rename_ports(local,dict(zip(inputs+outputs,['a','b','cls','reg','neck'])));onnx.checker.check_model(local);assert sum(n.op_type=='Conv'for n in local.graph.node)==25
 f=study/'graph/neighborhood_candidate.onnx';assert not f.exists();onnx.save(local,f);full=study/'graph/full_candidate.onnx';assert not full.exists();onnx.save(m,full)
 write(root/'GRAPH_DERIVATION.json',dict(status='one_uniform_four_model16_sites_rewritten_after_native_numeric',changes=changes,parent_graph_sha256=sha(source),full_candidate_sha256=sha(full),local_candidate_sha256=sha(f),original_25Conv_preserved=True,all_other_original_nodes_byteexact=True,all_initializers_byteexact=True,required_native_25Conv_Tactics_formats_unchanged=True,no_new_CUDA=True,no_new_scale=True,no_performance_claim=True))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','rewrite']);ap.add_argument('--study',type=Path,required=True);a=ap.parse_args();(prepare if a.command=='prepare'else rewrite)(a.study)
