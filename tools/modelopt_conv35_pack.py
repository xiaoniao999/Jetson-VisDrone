"""Exact window packing + native1x1; no pruning, changed scales, or training."""
from copy import deepcopy
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import onnx
from onnx import helper,numpy_helper,TensorProto as T
from modelopt_concat import rename_ports
PARENT_SHA='b42ca6c01206068c564e1f2ac69d0591931741e0366b4bd6e2bdc1c567876f10'
PLUGIN='VisDroneStride2WindowPack'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,v):
    with Path(f).open('x')as s:json.dump(v,s,ensure_ascii=False,indent=2);s.write('\n')
def pack_numpy(x):
    n,c,h,w=x.shape;assert c%32==0 and h%2==w%2==0
    padded=np.pad(x,((0,0),(0,0),(1,1),(1,1)))
    taps=np.stack([padded[:,:,ky:ky+h:2,kx:kx+w:2]for ky in range(3)for kx in range(3)],axis=2)
    return taps.reshape(n,c//32,32,9,h//2,w//2).transpose(0,1,3,2,4,5).reshape(n,c*9,h//2,w//2).copy()
def reorder_weights(w):
    o,c,r,s=w.shape;assert r==s==3 and c%32==0
    return w.reshape(o,c//32,32,9).transpose(0,1,3,2).reshape(o,c*9,1,1).copy()
def rewrite(parent,index):
    assert index in [3,5];m=deepcopy(parent);nodes={n.name:n for n in m.graph.node};prod={o:n for n in m.graph.node for o in n.output};initial={v.name:v for v in m.graph.initializer}
    conv=nodes[f'/model.{index}/conv/Conv'];dq=prod[conv.input[0]];wname=f'model.{index}.conv.weight'
    assert dq.op_type=='DequantizeLinear' and len(dq.input)==3
    assert {a.name:helper.get_attribute_value(a)for a in conv.attribute}==dict(dilations=[1,1],group=1,kernel_shape=[3,3],pads=[1,1,1,1],strides=[2,2])
    scale=numpy_helper.to_array(initial[dq.input[1]]);zp=numpy_helper.to_array(initial[dq.input[2]])
    assert scale.size==zp.size==1 and zp.item()==0
    w=numpy_helper.to_array(initial[wname]);c=384 if index==3 else 768;h=160 if index==3 else 80
    assert w.shape==(c,c,3,3)
    initial[wname].CopyFrom(numpy_helper.from_array(reorder_weights(w),wname))
    packed=f'/model.{index}/WindowPack_output';dequant=packed+'_DQ'
    plug=helper.make_node(PLUGIN,[dq.input[0]],[packed],name=f'/model.{index}/WindowPackPlugin',domain='jetson_visdrone',plugin_namespace='JetsonVisDrone',plugin_version='1',channels=c)
    ndq=deepcopy(dq);ndq.name=dequant;ndq.input[0]=packed;ndq.output[0]=dequant
    conv.input[0]=dequant;del conv.attribute[:]
    for k,v in dict(dilations=[1,1],group=1,kernel_shape=[1,1],pads=[0,0,0,0],strides=[1,1]).items():conv.attribute.append(helper.make_attribute(k,v))
    rebuilt=[]
    for n in m.graph.node:
        if n.name==conv.name:rebuilt.extend([plug,ndq])
        rebuilt.append(n)
    # Delete only the now-unused original DQ; retain all shared consumers.
    used={i for n in rebuilt for i in n.input}|{v.name for v in m.graph.output}
    dead={dq.output[0]}if dq.output[0]not in used else set()
    del m.graph.node[:];m.graph.node.extend(n for n in rebuilt if not set(n.output)&dead)
    infos=[v for v in m.graph.value_info if v.name not in dead];del m.graph.value_info[:];m.graph.value_info.extend(infos)
    for v in m.graph.value_info:
        if v.name in [wname+'_QuantizeLinear_Output',wname+'_DequantizeLinear_Output']:
            for dim,size in zip(v.type.tensor_type.shape.dim,[c,c*9,1,1]):dim.dim_value=size
    m.graph.value_info.extend([helper.make_tensor_value_info(packed,T.INT8,[4,c*9,h//2,h//2]),helper.make_tensor_value_info(dequant,T.FLOAT16,[4,c*9,h//2,h//2])])
    before={n.name:n.SerializeToString()for n in parent.graph.node}
    assert all(n.SerializeToString()==before[n.name]for n in m.graph.node if n.name in before and n.name!=conv.name)
    old={v.name:v.SerializeToString()for v in parent.graph.initializer}
    assert all(v.SerializeToString()==old[v.name]for v in m.graph.initializer if v.name!=wname)
    onnx.checker.check_model(m)
    return m,dict(index=index,C=c,H=h,input=dq.input[0],output=f'/model.{index}/act/Mul_output_0_QuantizeLinear_Output',packed=packed,
        source_weight_sha256=hashlib.sha256(w.tobytes()).hexdigest(),all_weight_values_preserved=True,scales_bias_byteexact=True,
        original_MACs_B4=4*(h//2)**2*c*c*9,packed_bytes_B4=4*(h//2)**2*c*9,
        pack_input_bytes_B4=4*c*h*h,added_pack_launches=1,retained_original_silu_and_output_quantization=True)
def prepare(project,root):
    source=project/'outputs/modelopt_m2_20261031_v1/full_model/graph/model.onnx';assert sha(source)==PARENT_SHA
    parent=onnx.load(source);root.mkdir(exist_ok=False);(root/'graphs').mkdir();(root/'source').mkdir();(root/'logs').mkdir()
    cases=[]
    for index in [3,5]:
        candidate,case=rewrite(parent,index);c=case['C'];h=case['H']
        for label,model in [('reference',parent),('candidate',candidate)]:
            sub=onnx.utils.Extractor(model).extract_model([case['input']],[case['output']]);rename_ports(sub,{case['input']:'a',case['output']:'cls'})
            onnx.checker.check_model(sub);onnx.save(sub,root/f'graphs/conv{index}_{label}.onnx')
        sub=onnx.utils.Extractor(candidate).extract_model([case['input']],[case['packed']]);rename_ports(sub,{case['input']:'a',case['packed']:'cls'});onnx.checker.check_model(sub);onnx.save(sub,root/f'graphs/pack{index}.onnx')
        # Full producer and complete consumer block, including producer side output.
        start=f'/model.{index-1}/Concat_output_0_QuantizeLinear_Output';end=f'/model.{index+1}/cv2/act/Mul_output_0_QuantizeLinear_Output'
        for label,model in [('reference',parent),('candidate',candidate)]:
            sub=onnx.utils.Extractor(model).extract_model([start],[case['input'],end]);assert sum(n.op_type=='Conv'for n in sub.graph.node)==18
            rename_ports(sub,{start:'images',case['input']:'reg',end:'cls'});onnx.checker.check_model(sub);onnx.save(sub,root/f'graphs/neighborhood{index}_{label}.onnx')
        cases.append(case)
    write(root/'PLAN.json',dict(status='exact_graph_prepared_not_native_qualified',parent_sha256=PARENT_SHA,cases=cases,
        user_preference='Prioritize no loss;no pruning or relaxed precision gates applied',
        mechanism='One explicit vector16 CHW32 window pack replaces repeated implicit3x3 addressing;native1x1 Conv preserves every original multiply and fused epilogue',
        risks=['Additional88.47/44.24MB packed tensors and one pack launch may erase compute benefit.','Native1x1 tactics may differ in epilogue rounding;verify outputs,not only algebra.'],
        scope='Each fixed18Conv neighborhood includes producer and entire following block,plus original producer side output;never target-only adoption',
        full_gates='Original FP16B1/B4 quality and paired C1 RAW/tail/resource gates;user prioritizes any verified gain over a60FPS guarantee',
        graphs={f.name:sha(f)for f in(root/'graphs').glob('*.onnx')}))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--project',type=Path,required=True);a.add_argument('--study',type=Path,required=True);v=a.parse_args();prepare(v.project.resolve(),v.study.resolve())
