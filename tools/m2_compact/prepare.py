"""One C48 work-mapping change; all math, scales and formats are preserved."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,re,shutil,sys
import numpy as np
import onnx
from onnx import helper as H,TensorProto as T
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m2_compact_20261031_v1';OLD=P/'outputs/modelopt_m2_20261031_v1';CURRENT=P/'outputs/modelopt_m19_20261031_v1';BOARD='/home/zhang/Jetson-VisDrone/'
sys.path.insert(0,str(P/'tools'));from modelopt_concat import rename_ports
read=lambda p:json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 with p.open('x')as f:json.dump(v,f,indent=2)
def main():
 R.mkdir(exist_ok=False);(R/'graphs').mkdir();(R/'source').mkdir()
 original=(P/'tools/m2_fusion/residual_pack.cu').read_text();candidate=(P/'tools/m2_compact/residual_pack.cu').read_text()
 def arithmetic(s):return re.sub(r'\s+','',s[s.index('uint2 xb='):s.index('\n    } else if constexpr') if '\n    } else if constexpr'in s else s.index('\n    if constexpr(Concat)')])
 # Strip only the enclosing old channel predicate's closing brace.
 assert arithmetic(original).rstrip('}')==arithmetic(candidate).rstrip('}')
 assert sha(P/'tools/m2_fusion/native_gate.cuh')==sha(P/'tools/m2_compact/native_gate.cuh')
 hw=25600;w=np.arange(4*hw*12,dtype=np.int64);batch=w//(hw*12);within=w%(hw*12);tail=within>=hw*8;local=np.where(tail,within-hw*8,within);pixel=local//np.where(tail,4,8);piece=local%np.where(tail,4,8);channel=np.where(tail,32,0)+piece*4;source=((batch*2+tail)*hw+pixel)*8+piece
 assert np.unique(source).size==len(w)
 unary=np.r_[source,source[tail]+4];assert np.array_equal(np.sort(unary),np.arange(4*hw*16))
 dest=((batch*3+channel//32)*hw+pixel)*8+channel%32//4;bc=channel+48;bd=((batch*3+bc//32)*hw+pixel)*8+bc%32//4;assert np.array_equal(np.sort(np.r_[dest,bd]),np.arange(4*hw*24))
 write(R/'ADDRESS_REVIEW.json',dict(status='CPU_mapping_bijective_for_all_physical_output_words',valid_source_words=len(w),padding_never_read=True,unary_padding_initialized=True,concat_outputs_covered_once=True,math_source_identical=True,old_CTA_unary=6400,old_CTA_concat=9600,new_CTA=4800))
 parent=onnx.load(CURRENT/'full_model/graph/model.onnx');m=deepcopy(parent)
 changed=[]
 for n in m.graph.node:
  if n.op_type=='VisDroneM2ResidualPack':n.op_type='VisDroneM2CompactResidualPack';changed.append(n.name)
 assert len(changed)==4;onnx.checker.check_model(m);onnx.save(m,R/'graphs/full_candidate_unqualified.onnx')
 port='/model.3/act/Mul_output_0_QuantizeLinear_Output'
 for label,model in [('reference',parent),('candidate',m)]:
  if port not in {v.name for v in model.graph.value_info}:model.graph.value_info.append(H.make_tensor_value_info(port,T.INT8,[4,384,80,80]))
  local=onnx.utils.Extractor(model).extract_model(['images'],[port]);rename_ports(local,{port:'cls'});onnx.checker.check_model(local);onnx.save(local,R/f'graphs/neighborhood_{label}.onnx')
  conv=[n.name for n in local.graph.node if n.op_type=='Conv'];assert len(conv)==19
 for c in read(OLD/'PLAN.json')['cases']:
  model=onnx.load(OLD/f'graphs/oracle_{c["index"]}_candidate.onnx');found=[n for n in model.graph.node if n.op_type=='VisDroneM2ResidualPack'];assert len(found)==1;found[0].op_type='VisDroneM2CompactResidualPack';onnx.checker.check_model(model);onnx.save(model,R/f'graphs/oracle_{c["index"]}_candidate.onnx')
 # Bind all format alternatives of the two differing Conv to current full tactics.
 text=(OLD/'native_pull/native_logs/neighborhood_reference.stdout').read_text();measured={};key=None
 for line in text.splitlines():
  z=re.search(r'Autotuning format combination: .*\{key: (0x[0-9a-f]+)\}',line)
  if z:key=z[1]
  z=re.search(r'Tactic: (0x[0-9a-f]+) Time: ([0-9.e-]+)',line)
  if z and key:measured[key,z[1]]=float(z[2])
 keys=['0xd2bf462cf25dd30f52e6d35f11ecda7d','0xf5154df9973a208bd1a7551dc9896705','0xd0859884359ca5996da8319b51c47ab4'];target='0x458f02d2b10db57c';cache={v['key']:v for v in read(OLD/'native_pull/neighborhood/candidate/cache_after.json')['entries']};patch=[]
 for k in keys:
  assert cache[k]['tactic']=='0xc1a4243b1f1cfe6d';patch.append(f'{k}\t{cache[k]["tactic"]}\t{target}\t{measured[k,target]}\n')
 (R/'patch.tsv').write_text(''.join(patch));(R/'empty.tsv').write_text('')
 ready=read(P/'outputs/modelopt_m19_layout_20261031_v1/READY.json');external=ready['external'].copy();records=[]
 def bind(host,relative):
  board=BOARD+relative;h=sha(host);external[board]=h;return dict(path=board,sha256=h)
 for row in read(OLD/'native_pull/exhaustive/COMPLETE.json')['cases']:
  sub=f'exhaustive/case{row["case"]}_chunk{row["chunk"]+1}';d=OLD/'native_pull'/sub;inputs=read(d/'INPUT_SHA256.json')
  for name,h in inputs.items():assert sha(d/name)==h;bind(d/name,f'outputs/{OLD.name}/{sub}/{name}')
  expected=bind(d/'candidate.cls.bin',f'outputs/{OLD.name}/{sub}/candidate.cls.bin');assert expected['sha256']==row['output_sha256']['candidate'];records.append(dict(case=row['case'],chunk=row['chunk'],input_dir=BOARD+f'outputs/{OLD.name}/{sub}',expected=expected))
 refs={}
 for i in range(4):refs[str(i)]=bind(OLD/f'native_pull/build/oracle_{i}_candidate/model.engine',f'outputs/{OLD.name}/build/oracle_{i}_candidate/model.engine')
 timing=bind(OLD/'native_pull/neighborhood/candidate/timing.cache',f'outputs/{OLD.name}/neighborhood/candidate/timing.cache')
 fixtures={mode:bind(OLD/f'native_pull/neighborhood/{mode}/images.bin',f'outputs/{OLD.name}/neighborhood/{mode}/images.bin')for mode in ['generated','real']}
 plan=dict(cases=read(OLD/'PLAN.json')['cases'],Conv_nodes=conv,oracle_reference_engines=refs,exhaustive_records=records,fixtures=fixtures,timing_cache=timing,scope='one compact C48 mapping; unchanged arithmetic and all nineteen Conv',parent_graph_sha256=sha(CURRENT/'full_model/graph/model.onnx'),current_engine_sha256='6b4a342266d7c2b794640cdf6cf26f9908c94113d60bc05821aa6adca452954d',one_mechanism=True,no_deployment=True)
 write(R/'PLAN.json',plan)
 for f in Path(__file__).parent.iterdir():
  if f.is_file():shutil.copy2(f,R/'source'/f.name)
 ready.update(external=external,files={str(f.relative_to(R)):sha(f)for f in R.rglob('*')if f.is_file()});write(R/'READY.json',ready)
 print('C48 source math and complete address bijection passed; isolated candidate prepared.')
if __name__=='__main__':main()
