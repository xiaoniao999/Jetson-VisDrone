"""Isolated model.19 residual fusion; preserve all learned values and scales."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,shutil
import numpy as np
import onnx
from onnx import helper as H,numpy_helper as N,TensorProto as T
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from modelopt_concat import rename_ports

ROOT=Path(__file__).resolve().parents[2]
STUDY=ROOT/'outputs/modelopt_m19_20261031_v1'
PARENT=ROOT/'outputs/modelopt_m613_20261031_v1/full_model/graph/model.onnx'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2);f.write('\n')
def prepare():
    gate=json.loads((ROOT/'outputs/modelopt_m6_20261031_v1/local_independent_review/summary.json').read_text());assert gate['eligible_for_full_engine_build'] and gate['comparison']['passes_screen']
    assert sha(PARENT)=='4bd3cc55b60e89af20a8b82dfc5c5845e82605dafb0834e4ed0977f83cc69ed2'
    parent=onnx.load(PARENT);m=deepcopy(parent)
    nodes={n.name:n for n in m.graph.node};prod={o:n for n in m.graph.node for o in n.output}
    vals={v.name:N.to_array(v) for v in m.graph.initializer};users={}
    for n in m.graph.node:
        for x in n.input:users.setdefault(x,[]).append(n)
    drop=set();replace={};cases=[]
    for b in range(2):
        for i in range(2):
            stem=f'/model.19/m.{b}/m/m.{i}'
            sig,mul,add=[nodes[stem+s] for s in ['/cv2/act/Sigmoid','/cv2/act/Mul','/Add']]
            dq=prod[add.input[0]];raw=sig.input[0]
            assert dq.op_type=='DequantizeLinear' and prod[raw].op_type=='Conv'
            assert list(mul.input)==[raw,sig.output[0]] and list(add.input)==[dq.output[0],mul.output[0]]
            assert [x.name for x in users[raw]]==[sig.name,mul.name]
            assert users[sig.output[0]]==[mul] and users[mul.output[0]]==[add]
            end=users[add.output[0]][0];assert len(users[add.output[0]])==1
            if i==0:
                q=end;assert q.op_type=='QuantizeLinear';out=q.output[0]
                replacement_at=q.name;extra=[];inputs=[raw,dq.input[0]];endpoint=out
            else:
                assert end.op_type=='Concat' and end.input[0]==add.output[0]
                q=users[end.output[0]][0];assert q.op_type=='QuantizeLinear'
                out=stem+'/FusedQuantized';replacement_at=add.name
                extra=[H.make_node('DequantizeLinear',[out,q.input[1],q.input[2]],[add.output[0]],name=stem+'/FusedOutputDQ')]
                inputs=[raw,dq.input[0],end.input[1]];endpoint=q.output[0]
            rs=float(vals[dq.input[1]]);os=float(vals[q.input[1]])
            assert vals[dq.input[2]].item()==vals[q.input[2]].item()==0
            plug=H.make_node('VisDroneM19ResidualPack',[raw,dq.input[0]],[out],name=stem+'/ResidualPackPlugin',domain='jetson_visdrone',plugin_namespace='JetsonVisDrone',plugin_version='1',residual_scale=rs,output_scale=os)
            dead=[sig,mul,add]+([q] if i==0 else [])
            if users[dq.output[0]]==[add]:dead.append(dq)
            drop.update(n.name for n in dead);replace[replacement_at]=[plug,*extra]
            cases.append(dict(index=len(cases),stem=stem,residual_scale=rs,output_scale=os,concat=i,inputs=inputs,endpoint=endpoint,removed=[n.name for n in dead]))
    rebuilt=[]
    for n in m.graph.node:
        if n.name in replace:rebuilt.extend(replace[n.name])
        elif n.name not in drop:rebuilt.append(n)
    del m.graph.node[:];m.graph.node.extend(rebuilt)
    produced={x for n in m.graph.node for x in n.output}
    vi=[x for x in m.graph.value_info if x.name in produced]
    del m.graph.value_info[:];m.graph.value_info.extend(vi)
    assert [x.SerializeToString() for x in m.graph.initializer]==[x.SerializeToString() for x in parent.graph.initializer]
    old={n.name:n.SerializeToString() for n in parent.graph.node}
    assert all(n.SerializeToString()==old[n.name] for n in m.graph.node if n.name in old)
    STUDY.mkdir(exist_ok=False);g=STUDY/'graphs';g.mkdir();(STUDY/'source').mkdir()
    onnx.checker.check_model(m);onnx.save(m,g/'full_candidate_unqualified.onnx')
    inp='/model.18/Concat_output_0_QuantizeLinear_Output';out='/model.19/cv2/act/Mul_output_0'
    scopes={}
    for label,model in [('reference',parent),('candidate',m)]:
        known={v.name for v in [*model.graph.input,*model.graph.output,*model.graph.value_info]}
        def annotate(n,t,c):
            if n not in known:model.graph.value_info.append(H.make_tensor_value_info(n,t,[4,c,40,40]));known.add(n)
        annotate(inp,T.INT8,1152);annotate(out,T.FLOAT16,768)
        for c in cases:
            for k,port in enumerate(c['inputs']):annotate(port,T.INT8 if k==1 else T.FLOAT16,192)
            annotate(c['endpoint'],T.INT8,384 if c['concat'] else 192)
            if label=='candidate':annotate(c['stem']+'/FusedQuantized',T.INT8,192)
        local=onnx.utils.Extractor(model).extract_model([inp],[out]);rename_ports(local,{inp:'a',out:'cls'})
        onnx.checker.check_model(local);onnx.save(local,g/f'neighborhood_{label}.onnx')
        scopes[label]=[n.name for n in local.graph.node if n.op_type=='Conv']
        for c in cases:
            sub=onnx.utils.Extractor(model).extract_model(c['inputs'],[c['endpoint']]);rename_ports(sub,dict(zip(c['inputs']+[c['endpoint']],['a','b','c'][:len(c['inputs'])]+['cls'])))
            onnx.checker.check_model(sub);onnx.save(sub,g/f'oracle_{c["index"]}_{label}.onnx')
    # Keep Half DQ/Add boundaries in reference oracles from the start.
    for c in cases:
        f=g/f'oracle_{c["index"]}_reference.onnx';sub=onnx.load(f)
        prod={o:n for n in sub.graph.node for o in n.output};add=next(n for n in sub.graph.node if n.name==c['stem']+'/Add');dq=prod[add.input[0]]
        for port,name in [(dq.output[0],'reg'),(add.output[0],'neck')]:
            rename_ports(sub,{port:name})
            vi=[v for v in sub.graph.value_info if v.name!=name];del sub.graph.value_info[:];sub.graph.value_info.extend(vi)
            sub.graph.output.append(H.make_tensor_value_info(name,T.FLOAT16,[4,192,40,40]))
        onnx.checker.check_model(sub);onnx.save(sub,f)
    # Reference prefix makes a true historical-scene fixture, never timed as model19.
    prefix_input='/model.12/Concat_output_0_QuantizeLinear_Output'
    early_input='/model.4/cv2/act/Mul_output_0_QuantizeLinear_Output'
    prefix=onnx.utils.Extractor(parent).extract_model([prefix_input,early_input],[inp]);rename_ports(prefix,{prefix_input:'a',early_input:'b',inp:'cls'});onnx.checker.check_model(prefix);onnx.save(prefix,g/'fixture_prefix.onnx')
    assert scopes['reference']==scopes['candidate'] and len(scopes['reference'])==16
    write(STUDY/'PLAN.json',dict(status='prepared_unqualified',parent_sha256=sha(PARENT),cases=cases,Conv_nodes=scopes['reference'],scope='All model19 sixteen Conv and residual/concat paths; fixed model18 INT8 output to model19 Half output. Downstream model20 and model23 require full-engine validation.',weights_scales_unchanged=True,model19_started=True,model6_monitored_gate_pass=True,local_gate='Same-round whole16Conv mean improvement >=5%, all four pairs faster, output qualification; full quality/performance before adoption.',launch='four adjacent values per thread, 256 threads, fixed CHW32 C192 H40 W40; no tuning sweep'))
    for f in Path(__file__).parent.iterdir():
        if f.is_file():shutil.copy2(f,STUDY/'source'/f.name)
    print(json.dumps(dict(cases=cases,convs=len(scopes['reference']))))
if __name__=='__main__':prepare()
