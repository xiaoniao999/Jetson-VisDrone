"""Diagnostic concat forces original separate Half math and Q/DQ boundaries.

Only the validation oracles change. Production candidate and kernel stay fixed.
"""
from pathlib import Path
from copy import deepcopy
import json,hashlib,onnx
from onnx import helper as H,TensorProto as T
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m8_20261031_v1'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 d=R/'oracle_v2';(d/'graphs').mkdir(parents=True,exist_ok=False)
 plan=json.loads((R/'PLAN.json').read_text())
 for c in plan['cases']:
  idx=c['index']
  ref=onnx.load(R/f'graphs/oracle_{idx}_reference.onnx')
  for label in ['reference','candidate']:
   m=onnx.load(R/f'graphs/oracle_{idx}_{label}.onnx')
   if not c['concat']:
    q=next(n for n in ref.graph.node if n.op_type=='QuantizeLinear');scale,zero=q.input[1:]
    m.graph.input.append(H.make_tensor_value_info('c',T.FLOAT16,[4,192,20,20]));m.graph.output[0].type.tensor_type.shape.dim[1].dim_value=384
    if label=='reference':
     q=next(n for n in m.graph.node if n.op_type=='QuantizeLinear');q.input[0]='diagnostic_concat'
     nodes=list(m.graph.node);at=next(i for i,n in enumerate(nodes)if n.op_type=='QuantizeLinear');nodes.insert(at,H.make_node('Concat',['neck','c'],['diagnostic_concat'],axis=1,name='DiagnosticConcatBoundary'));del m.graph.node[:];m.graph.node.extend(nodes)
    else:
     plug=next(n for n in m.graph.node if n.op_type=='VisDroneM8ResidualPack');assert plug.output[0]=='cls';plug.output[0]='diagnostic_packed'
     existing={v.name for v in m.graph.initializer}
     m.graph.initializer.extend(deepcopy(v)for v in ref.graph.initializer if v.name in [scale,zero]and v.name not in existing)
     m.graph.node.extend([H.make_node('DequantizeLinear',['diagnostic_packed',scale,zero],['diagnostic_half'],name='DiagnosticOutputDQ'),H.make_node('Concat',['diagnostic_half','c'],['diagnostic_concat'],axis=1,name='DiagnosticConcatBoundary'),H.make_node('QuantizeLinear',['diagnostic_concat',scale,zero],['cls'],name='DiagnosticOutputQ')])
   onnx.checker.check_model(m);onnx.save(m,d/f'graphs/oracle_{idx}_{label}.onnx')
  if not c['concat']:c['concat']=1;c['inputs'].append('diagnostic_c')
 (d/'PLAN.json').write_text(json.dumps(plan,indent=2))
 source=(P/'tools/m8_fusion/native.py').read_text().replace("plan=read(r/'PLAN.json');ready=read(r/'READY.json')","plan=read(r/'oracle_v2/PLAN.json');ready=read(r/'READY.json')\n    for n,h in read(r/'oracle_v2/READY.json')['files'].items():assert sha(r/n)==h,n")
 source=source.replace("build=r/'build';lib=build/'libm8_residual_pack.so'","build=r/'oracle_v2/build';lib=r/'build/libm8_residual_pack.so'")
 start=source.index("        run('compile'");end=source.index("        env['LD_PRELOAD']",start);source=source[:start]+"        assert sha(lib)==read(r/'build/COMPLETE.json')['library_sha256']\n"+source[end:]
 source=source.replace("r/'graphs'/(name+'.onnx')","r/'oracle_v2/graphs'/(name+'.onnx')").replace("run(name,[ready['builder']","run('v2_'+name,[ready['builder']")
 source=source.replace("out=r/phase;out.mkdir", "out=r/('v2_'+phase);out.mkdir").replace("run(f'{phase}_{d.name}_{label}'","run(f'v2_{phase}_{d.name}_{label}'")
 source=source.replace("read(r/'exhaustive/COMPLETE.json')","read(r/'v2_exhaustive/COMPLETE.json')")
 (P/'tools/m8_fusion/native_v2.py').write_text(source);(d/'native_v2.py').write_text(source)
 note=dict(reason='Initial case0/2 standalone reference fused Q/DQ into Myelin and changed rounding; not the current full engine. Diagnostic concat keeps original separate Half math and Q/DQ. Full candidate/kernel unchanged.',original_failure_retained=True,all_cases_diagnostic_concat=True,math_binding_required=True)
 (d/'NOTE.json').write_text(json.dumps(note,indent=2));(d/'READY.json').write_text(json.dumps(dict(files={str(f.relative_to(R)):sha(f)for f in d.rglob('*')if f.is_file()}),indent=2))
if __name__=='__main__':main()
