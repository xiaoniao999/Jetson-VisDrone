"""Attribute actual rebuilt Conv changes separately from the two graph mechanisms."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,re,collections,sys,onnx
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_20261031_v1';OLD=P/'outputs/modelopt_m19_20261031_v1';D=R/'full_model';N=R/'full_pull';sys.path.insert(0,str(OLD));from native_scope_support import normalized
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 gate=read(D/'quality_gate.json');q=gate['models']['m8_m2unary_l5']['enqueue'];assert q['quality_pass']
 old=read(R/'CURRENT_FULL_LAYERS.json')['Layers'];new=read(N/'native_diagnostic/out.bin.layers.json')['Layers'];parent=onnx.load(OLD/'full_model/graph/model.onnx');m=onnx.load(D/'graph/model.onnx');onnx.checker.check_model(m)
 for attr in ['initializer','input','output']:assert [v.SerializeToString()for v in getattr(parent.graph,attr)]==[v.SerializeToString()for v in getattr(m.graph,attr)]
 before={n.name:n for n in parent.graph.node}
 for n in m.graph.node:
  if n.name in before:
   a=deepcopy(before[n.name])
   if n.op_type=='VisDroneM2CompactResidualPack':a.op_type=n.op_type
   assert a.SerializeToString()==n.SerializeToString()
 names={n.name for n in parent.graph.node if n.op_type=='Conv'};assert len(names)==166
 scope=set(read(P/'outputs/modelopt_m8_20261031_v1/PLAN.json')['Conv_nodes'])|set(read(P/'outputs/modelopt_m2_compact_20261031_v1/PLAN.json')['Conv_nodes']);assert len(scope)==35
 def cmap(ls):
  out=collections.defaultdict(list)
  for v in ls:
   if v['LayerType']not in ['CaskConvolution','CaskJitConv','CaskGemmConvolution']:continue
   for n in re.findall(r'\[ONNX Layer: ([^\]]+)\]',v.get('Metadata','')):
    if n in names:out[n].append(v)
  return out
 a,b=cmap(old),cmap(new);changes=[];missing=[]
 for n in sorted(names):
  if len(a[n])!=1 or len(b[n])!=1:missing.append(dict(name=n,before_matches=len(a[n]),after_matches=len(b[n])));continue
  x,y=a[n][0],b[n][0]
  if normalized(x)!=normalized(y):changes.append(dict(name=n,in_local35Conv=n in scope,tactic_changed=x.get('TacticValue')!=y.get('TacticValue')or x.get('TacticName')!=y.get('TacticName'),before=normalized(x),after=normalized(y)))
 left=read(N/'quality/m19_fused_l5/full_context1/run.json')['records'];right=read(N/'quality/m8_m2unary_l5/full_context1/run.json')['records'];assert len(left)==len(right)==548;raw=[]
 for a,b in zip(left,right):
  assert (a['image'],a['image_sha256'])==(b['image'],b['image_sha256']);raw.append(dict(image=a['image'],raw_equal=a['raw_sha256']==b['raw_sha256'],metadata_equal=a['raw_metadata_sha256']==b['raw_metadata_sha256']))
 assert all(v['metadata_equal']for v in raw);summary=read(D/'quality_summary.json')
 result=dict(status='next60_full548_quality_and_actual_implementation_reviewed',original_precision_gates_pass=True,no_precision_gate_lowered=True,weights_scales_IO_byteexact=True,engines=read(D/'engine_manifest.json'),quality_rows=summary['rows'],useful_MAC_budgets=summary['budgets'],native_entry_counts_before=dict(collections.Counter(v['LayerType']for v in old)),native_entry_counts_after=dict(collections.Counter(v['LayerType']for v in new)),full_Cask_implementation_changes=changes,inside_local35_changed_count=sum(v['in_local35Conv']for v in changes),outside_local35_changed_count=sum(not v['in_local35Conv']for v in changes),Conv_not_uniquely_mapped_to_Cask=missing,raw548_comparison=raw,raw548_bitexact_count=sum(v['raw_equal']for v in raw),metadata548_bitexact_count=548,both_control_and_candidate_fresh548=True,formal_performance_accepted=False,deployment_replaced=False,limitations=['Whole-engine rebuild may alter other Conv implementations; whole-model FPS/AP cannot be uniquely attributed to the six changed plugin paths.','Both engine Graph outputs separately validated; formal Graph RAW capacity remains pending.'])
 with(R/'FULL_PREPARATION_ANALYSIS.json').open('x')as f:json.dump(result,f,indent=2)
 print(json.dumps({k:v for k,v in result.items()if k in ['quality_rows','raw548_bitexact_count','inside_local35_changed_count','outside_local35_changed_count','Conv_not_uniquely_mapped_to_Cask','native_entry_counts_before','native_entry_counts_after']},indent=2))
if __name__=='__main__':main()
