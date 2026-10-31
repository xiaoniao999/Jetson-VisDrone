"""Integrate two bit-copy boundaries only after qualified micro evidence."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,shutil,sys
import onnx
from onnx import helper as H,TensorProto as T
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_layout_20261031_v1';OLD=P/'outputs/modelopt_m19_20261031_v1'
sys.path.insert(0,str(P/'tools'));from modelopt_concat import rename_ports
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    review=read(R/'MICRO_REVIEW.json');assert all(x['all_pairs_faster']for x in review['shapes'])
    parent=onnx.load(OLD/'full_model/graph/model.onnx');m=deepcopy(parent);before={v.name:v.SerializeToString()for v in parent.graph.node};infos={v.name:v for v in [*m.graph.input,*m.graph.output,*m.graph.value_info]};changes={};insert={}
    for target,c in [('/model.19/cv1/act/Mul_output_0',768),('/model.19/m.1/cv3/act/Mul_output_0',384)]:
        tt=infos[target].type.tensor_type;assert tt.elem_type==T.FLOAT16 and [d.dim_value for d in tt.shape.dim]==[4,c,40,40]
        producer=next(n for n in m.graph.node if target in n.output);users=[n for n in m.graph.node if target in n.input];assert len(users)==1 and users[0].op_type==('Split'if c==768 else'Concat')
        out=target+'_BitLayoutHWC8';name=f'/model.19/BitLayoutC{c}Plugin'
        insert[producer.name]=H.make_node('VisDroneM19FP16Layout',[target],[out],name=name,domain='jetson_visdrone',plugin_namespace='JetsonVisDrone',plugin_version='1',tile=64)
        changes[users[0].name]=(target,out)
        for i,x in enumerate(users[0].input):
            if x==target:users[0].input[i]=out
        m.graph.value_info.append(H.make_tensor_value_info(out,T.FLOAT16,[4,c,40,40]))
    nodes=[]
    for n in m.graph.node:
        nodes.append(n)
        if n.name in insert:nodes.append(insert[n.name])
    del m.graph.node[:];m.graph.node.extend(nodes)
    for n in m.graph.node:
        if n.name not in before:continue
        restored=deepcopy(n)
        if n.name in changes:
            a,b=changes[n.name]
            for i,v in enumerate(restored.input):
                if v==b:restored.input[i]=a
        assert restored.SerializeToString()==before[n.name]
    for attr in ['initializer','input','output']:assert [x.SerializeToString()for x in getattr(parent.graph,attr)]==[x.SerializeToString()for x in getattr(m.graph,attr)]
    onnx.checker.check_model(m);d=R/'neighborhood_inputs';d.mkdir(exist_ok=False);onnx.save(m,d/'full_candidate_unqualified.onnx')
    sub=onnx.utils.Extractor(m).extract_model(['/model.18/Concat_output_0_QuantizeLinear_Output'],['/model.19/cv2/act/Mul_output_0']);rename_ports(sub,{'/model.18/Concat_output_0_QuantizeLinear_Output':'a','/model.19/cv2/act/Mul_output_0':'cls'});onnx.checker.check_model(sub);onnx.save(sub,d/'candidate.onnx')
    names=[n.name for n in sub.graph.node if n.op_type=='Conv'];assert names==read(OLD/'PLAN.json')['Conv_nodes']and len(names)==16
    (d/'empty.tsv').write_text('');shutil.copy2(P/'tools/m19_layout/neighborhood.py',d/'neighborhood.py')
    base='/home/zhang/Jetson-VisDrone/outputs/modelopt_m19_20261031_v1';native=OLD/'native_pull'
    paths=[('reference_engine','neighborhood/candidate/model.engine'),('timing_cache','neighborhood/candidate/timing.cache'),('real_input','fixtures/real/a.bin'),('generated_input','neighborhood/generated/a.bin'),('expected_real','neighborhood/real/candidate.cls.bin'),('expected_generated','neighborhood/generated/candidate.cls.bin')]
    refs={k:dict(path=base+'/'+n,sha256=sha(native/n))for k,n in paths}
    ready=dict(files={str(f.relative_to(d)):sha(f)for f in d.iterdir()if f.is_file()},references=refs,Conv_nodes=names,parent_graph_sha256=sha(OLD/'full_model/graph/model.onnx'),library_sha256=sha(R/'native_pull/build/libm19_layout.so'),no_precision_changes=True)
    (d/'READY.json').write_text(json.dumps(ready,indent=2));print('Complete16Conv candidate staged; all learned values and original operations retained.')
if __name__=='__main__':main()
