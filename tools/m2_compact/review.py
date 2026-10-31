"""Independent audit of replayed exhaustive evidence and current nineteen Conv."""
from pathlib import Path
import json,hashlib,re,onnx
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m2_compact_20261031_v1';N=R/'native_pull';CURRENT=P/'outputs/modelopt_m19_20261031_v1'
read=lambda p:json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 ready=read(R/'READY.json');plan=read(R/'PLAN.json')
 for n,h in ready['files'].items():assert sha(R/n)==sha(N/n)==h,n
 assert read(R/'ADDRESS_INDEPENDENT.json')['all_expected_values_and_positions_exact']
 build=read(N/'build/COMPLETE.json');assert sha(N/'build/libm2_compact.so')==build['library_sha256']
 for n,h in build['engines'].items():assert sha(N/'build'/n)==h,n
 records=read(N/'exhaustive/COMPLETE.json')['records'];assert len(records)==16;compared=0
 for i,row in enumerate(records):
  src=plan['exhaustive_records'][i];assert (src['case'],src['chunk'])==(row['case'],row['chunk']);d=N/f'exhaustive/case{row["case"]}_chunk{row["chunk"]+1}'
  for label in ['reference','candidate']:assert sha(d/(label+'.cls.bin'))==src['expected']['sha256']==row['output_sha256']
  compared+=(d/'candidate.cls.bin').stat().st_size
 done=read(N/'neighborhood/NUMERIC_COMPLETE.json')
 for label,h in done['engines'].items():assert sha(N/f'neighborhood/{label}/model.engine')==h
 for mode in ['generated','real']:
  a=N/f'neighborhood/{mode}/reference.cls.bin';b=N/f'neighborhood/{mode}/candidate.cls.bin';assert sha(a)==sha(b)and a.stat().st_size==b.stat().st_size==4*384*80*80
 ls={l:read(N/f'neighborhood/real/{l}.layers.json')['Layers']for l in ['reference','candidate']};ls['full']=read(CURRENT/'formal_pull/profile_m19_fused_l5/layers.json')['Layers'];conv=[]
 def sig(v):return {k:x for k,x in v.items()if k not in ['Name','Metadata','StreamId','Inputs','Outputs']},[[{k:v for k,v in x.items()if k!='Name'}for x in v[io]]for io in ['Inputs','Outputs']]
 for name in plan['Conv_nodes']:
  found={k:[v for v in arr if v['LayerType'].startswith('Cask')and name in re.findall(r'\[ONNX Layer: ([^\]]+)\]',v.get('Metadata',''))]for k,arr in ls.items()};assert all(len(v)==1 for v in found.values()),name
  tactics={k:v[0]['TacticValue']for k,v in found.items()};assert len(set(tactics.values()))==1,(name,tactics);assert sig(found['reference'][0])==sig(found['candidate'][0]),name;conv.append(dict(name=name,tactics=tactics,reference_candidate_signature_equal=True))
 parent=onnx.load(CURRENT/'full_model/graph/model.onnx');cand=onnx.load(R/'graphs/full_candidate_unqualified.onnx');assert len(parent.graph.node)==len(cand.graph.node)
 for a,b in zip(parent.graph.node,cand.graph.node):
  if a.op_type=='VisDroneM2ResidualPack':a.op_type='VisDroneM2CompactResidualPack'
  assert a.SerializeToString()==b.SerializeToString()
 for attr in ['initializer','input','output']:assert [v.SerializeToString()for v in getattr(parent.graph,attr)]==[v.SerializeToString()for v in getattr(cand.graph,attr)]
 current=read(CURRENT/'SELECTED_RESEARCH_REFERENCE.json');assert sha(Path(current['host_engine_path']))==current['engine_sha256']
 for n,h in current['runner']['source_sha256'].items():assert sha(P/n)==h,n
 result=dict(status='compact_C48_exhaustive_and_current19Conv_qualified',eligible_for_screen=True,physical_int8_values_compared=compared,unique_finite_half_int8_pairs_per_scale=63488*256,scales=4,neighborhood_int8_values_compared=2*4*384*80*80,conv=conv,math_weights_scales_IO_unchanged=True,full_model_accepted=False)
 with(R/'NATIVE_REVIEW.json').open('x')as f:json.dump(result,f,indent=2)
 print(json.dumps({k:v for k,v in result.items()if k!='conv'}))
if __name__=='__main__':main()
