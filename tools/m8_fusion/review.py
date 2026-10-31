"""Independently audit model8 native arithmetic, inputs, outputs and Conv tactics."""
from pathlib import Path
import json,hashlib,re,sys
import numpy as np
import onnx
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m8_20261031_v1';N=R/'native_pull';OLD=P/'outputs/modelopt_m19_20261031_v1'
read=lambda p:json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 for manifest,base in [(R/'READY.json',R),(R/'oracle_v2/READY.json',R)]:
  for n,h in read(manifest)['files'].items():assert sha(base/n)==sha(N/n)==h,n
 complete=read(N/'oracle_v2/build/COMPLETE.json');assert sha(N/'build/libm8_residual_pack.so')==complete['library_sha256']
 for n,h in complete['engines'].items():assert sha(N/'oracle_v2/build'/n)==h,n
 parent=onnx.load(OLD/'full_model/graph/model.onnx');candidate=onnx.load(R/'graphs/full_candidate_unqualified.onnx')
 assert [v.SerializeToString()for v in parent.graph.initializer]==[v.SerializeToString()for v in candidate.graph.initializer]
 old={n.name:n.SerializeToString()for n in parent.graph.node};assert all(n.SerializeToString()==old[n.name]for n in candidate.graph.node if n.name in old)
 data=read(N/'v2_exhaustive/COMPLETE.json');assert data['all_finite_half_by_all_int8']and data['unique_pairs_per_case']==63488*256 and len(data['cases'])==212
 finite=np.arange(65536,dtype=np.uint16);finite=finite[(finite&0x7c00)!=0x7c00];count=4*192*20*20;total=len(finite)*256;verified=0
 for c in read(R/'oracle_v2/PLAN.json')['cases']:
  rows=[v for v in data['cases']if v['case']==c['index']];assert [v['chunk']for v in rows]==list(range(53))
  for row in rows:
   d=N/f'v2_exhaustive/case{c["index"]}_chunk{row["chunk"]+1}';assert read(d/'COMPARISON.json')==row and row['different']==0
   for n,h in row['files'].items():assert sha(d/n)==h,n
   k=(np.arange(count,dtype=np.int64)+row['chunk']*count)%total
   assert np.array_equal(np.fromfile(d/'a.bin',np.uint16),finite[k//256]);assert np.array_equal(np.fromfile(d/'b.bin',np.uint8),(k%256).astype(np.uint8))
   assert np.array_equal(np.fromfile(d/'c.bin',np.uint16),finite[(np.arange(count)*37)%len(finite)])
   a=np.fromfile(d/'reference.cls.bin',np.int8);b=np.fromfile(d/'candidate.cls.bin',np.int8);assert a.size==b.size==2*count and np.array_equal(a,b);verified+=a.size
 done=read(N/'neighborhood_bound/COMPLETE.json')
 for label,h in done['engines'].items():assert sha(N/f'neighborhood_bound/{label}/model.engine')==h
 for mode in ['generated','real']:
  a=np.fromfile(N/f'neighborhood_bound/{mode}/reference.cls.bin',np.int8);b=np.fromfile(N/f'neighborhood_bound/{mode}/candidate.cls.bin',np.int8);assert a.size==b.size==4*768*20*20 and np.array_equal(a,b)
 ls={l:read(N/f'neighborhood_bound/real/{l}.layers.json')['Layers']for l in ['reference','candidate']};ls['full']=read(OLD/'formal_pull/profile_m19_fused_l5/layers.json')['Layers'];conv=[]
 for name in read(R/'PLAN.json')['Conv_nodes']:
  found={k:[v for v in arr if v['LayerType']in ['CaskConvolution','CaskJitConv','CaskGemmConvolution']and name in re.findall(r'\[ONNX Layer: ([^\]]+)\]',v.get('Metadata',''))]for k,arr in ls.items()};assert all(len(v)==1 for v in found.values())
  def sig(x):return {k:v for k,v in x.items()if k not in ['Name','Metadata','StreamId','Inputs','Outputs']},[[{k:v for k,v in z.items()if k!='Name'}for z in x[io]]for io in ['Inputs','Outputs']]
  tactics={k:v[0]['TacticValue']for k,v in found.items()};assert sig(found['reference'][0])==sig(found['candidate'][0]),name
  conv.append(dict(name=name,tactics=tactics,current_tactic_equal=len(set(tactics.values()))==1,reference_candidate_signature_equal=True))
 assert all(v['current_tactic_equal']for v in conv),'Local reference must match current full Conv tactics'
 assert read(R/'MATH_DAG_REVIEW.json')['pass_check'];selected=read(OLD/'SELECTED_RESEARCH_REFERENCE.json')
 for n,h in selected['runner']['source_sha256'].items():assert sha(P/n)==h,n
 assert sha(Path(selected['host_engine_path']))==selected['engine_sha256']
 result=dict(status='model8_native_numeric_and_16Conv_qualified',exhaustive_compared_int8_values=verified,unique_half_int8_pairs_per_scale=total,scales=4,diagnostic_concat_on_all_oracles=True,neighborhood_compared_int8_values=2*4*768*20*20,conv=conv,unchanged_application_core_files=len(selected['runner']['source_sha256']),current_engine_unchanged=True,full_model_accuracy_accepted=False)
 with(R/'NATIVE_REVIEW.json').open('x')as f:json.dump(result,f,indent=2)
 print(json.dumps({k:v for k,v in result.items()if k!='conv'}))
if __name__=='__main__':main()
