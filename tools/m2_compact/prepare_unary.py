from pathlib import Path
import json,hashlib,onnx
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m2_compact_20261031_v1';B='/home/zhang/Jetson-VisDrone/outputs/'+R.name
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 d=R/'unary';d.mkdir(exist_ok=False)
 for name in ['neighborhood_candidate','full_candidate_unqualified']:
  m=onnx.load(R/f'graphs/{name}.onnx');count=0
  for n in m.graph.node:
   if n.op_type=='VisDroneM2CompactResidualPack' and next(a.i for a in n.attribute if a.name=='concat')==1:n.op_type='VisDroneM2ResidualPack';count+=1
  assert count==2;onnx.checker.check_model(m);onnx.save(m,d/(name+'.onnx'))
 source=(P/'tools/m19_layout/neighborhood_c768.py').read_text()
 source=source.replace("r/'neighborhood_c768_run'","r/'unary_run'").replace("r/'build/libm19_layout.so'","r/'build/libm2_compact.so'").replace("d/'candidate.onnx'","d/'neighborhood_candidate.onnx'").replace("'chw32','chw32',refs['timing_cache']","'linear','chw32',refs['timing_cache']").replace("'--loadInputs=a:'","'--loadInputs=images:'").replace("'--noDataTransfers','--infStreams=1'","'--useCudaGraph','--noDataTransfers','--infStreams=1'").replace("'whole16Conv_half_bitexact'","'whole19Conv_INT8_bitexact'")
 # Exact reference/candidate signatures are checked before measurement by this runner.
 (d/'neighborhood.py').write_text(source);(P/'tools/m2_compact/unary_native.py').write_text(source);(d/'empty.tsv').write_text('')
 refs={}
 for key,rel in [('reference_engine','neighborhood/reference/model.engine'),('timing_cache','neighborhood/reference/timing.cache'),('expected_real','neighborhood/real/reference.cls.bin'),('expected_generated','neighborhood/generated/reference.cls.bin')]:refs[key]=dict(path=B+'/'+rel,sha256=sha(R/'native_pull'/rel))
 plan=read(R/'PLAN.json');refs['real_input']=plan['fixtures']['real'];refs['generated_input']=plan['fixtures']['generated']
 proof=dict(files={f.name:sha(f)for f in d.iterdir()if f.is_file()},references=refs,Conv_nodes=plan['Conv_nodes'],library_sha256=sha(R/'native_pull/build/libm2_compact.so'),scope='Only two non-concat residual plugins; whole19Conv CUDA Graph eight paired short rounds',formal_resources_qualified=False)
 (d/'READY.json').write_text(json.dumps(proof,indent=2))
if __name__=='__main__':main()
