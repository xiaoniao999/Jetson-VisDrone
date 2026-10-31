#!/usr/bin/env python3
"""Change only the input Plugin version on the accepted m.1 ModelOpt graph."""
from pathlib import Path
import argparse,hashlib,json
import onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as T
from modelopt_input_pack import STEM_OUT,rename_out
PARENT_SHA='77d96d892aa035559cc80911cd9114cf96ef4da1812a0f2e337dc9102c2252bf'
PLUGIN='VisDroneInputQuantizePack'
SCALE=0.007843017578125
NODE='images_QuantizePackPlugin'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def attrs(n):return {x.name:h.get_attribute_value(x) for x in n.attribute}
def replace(model):
    result=onnx.ModelProto();result.CopyFrom(model)
    matches=[x for x in result.graph.node if x.name==NODE]
    if len(matches)!=1:raise ValueError('Expected one original input Plugin')
    n=matches[0];a=attrs(n)
    if n.op_type!=PLUGIN or n.domain!='jetson_visdrone' or list(n.input)!=['images'] or list(n.output)!=['images_QuantizeLinear_Output']:
        raise ValueError('Wrong input boundary')
    if a!={'plugin_namespace':b'JetsonVisDrone','plugin_version':b'1','scale':SCALE}:
        raise ValueError('Input version, scale or attributes changed')
    consumers=[x.name for x in result.graph.node if n.output[0] in x.input]
    if consumers!=['images_DequantizeLinear']:raise ValueError('Input consumer changed')
    for x in n.attribute:
        if x.name=='plugin_version':x.s=b'2'
    unchanged=[(x.name,x.SerializeToString()) for x in model.graph.node if x.name!=NODE]
    if unchanged!=[(x.name,x.SerializeToString()) for x in result.graph.node if x.name!=NODE]:
        raise ValueError('Changed nodes outside Plugin version')
    onnx.checker.check_model(result)
    return result
def derive(parent,folder,fixture):
    if sha(parent)!=PARENT_SHA:raise ValueError('Wrong accepted m.1 graph')
    before=onnx.load(str(parent));after=replace(before);folder.mkdir(exist_ok=False)
    onnx.save(after,str(folder/'model.onnx'))
    for label,m in [('reference',before),('packed',after)]:
        stem=rename_out(onnx.utils.Extractor(m).extract_model(['images'],[STEM_OUT]),STEM_OUT)
        onnx.checker.check_model(stem);onnx.save(stem,str(folder/('stem_'+label+'.onnx')))
    quant=onnx.load(str(fixture));nodes=[x for x in quant.graph.node if x.op_type==PLUGIN]
    if len(nodes)!=1 or attrs(nodes[0])['plugin_version']!=b'1' or attrs(nodes[0])['scale']!=SCALE:
        raise ValueError('Wrong existing quantization fixture')
    for batch in [1,2,3,4]:
        for label,version in [('reference',b'1'),('packed',b'2')]:
            q=onnx.ModelProto();q.CopyFrom(quant)
            for v in [*q.graph.input,*q.graph.output,*q.graph.value_info]:
                shape=v.type.tensor_type.shape
                if len(shape.dim)==4:shape.dim[0].dim_value=batch
            for n in q.graph.node:
                if n.op_type==PLUGIN:
                    for a in n.attribute:
                        if a.name=='plugin_version':a.s=version
            onnx.checker.check_model(q);onnx.save(q,str(folder/f'quant_{label}_b{batch}.onnx'))
    result=dict(parent_sha256=sha(parent),candidate_sha256=sha(folder/'model.onnx'),scale=SCALE,
        sole_graph_factor='Only images_QuantizePackPlugin plugin_version1 to2; arithmetic/scale/interfaces and all other nodes unchanged.',
        kernel_factor='Thread maps to16-byte output piece, instead of32-byte pixel; same block256 and original pixel-derived gridcap4096.',
        all_initializers_byteexact=[x.SerializeToString() for x in before.graph.initializer]==[x.SerializeToString() for x in after.graph.initializer],
        external_ports_byteexact=before.graph.input==after.graph.input and before.graph.output==after.graph.output,
        Conv_MatMul_byteexact=[x.SerializeToString() for x in before.graph.node if x.op_type in ['Conv','MatMul']]==[x.SerializeToString() for x in after.graph.node if x.op_type in ['Conv','MatMul']],
        nodes_before=len(before.graph.node),nodes_after=len(after.graph.node),useful_MACs_unchanged=True,extra_zero_MACs=0,
        native_quantization='Original FP32 division/clamp/RNE, no intermediate half conversion; all29 physical padding channels written.',
        full_engine_built=False,full_model_quality_pass=False,performance_measured=False)
    assert result['all_initializers_byteexact'] and result['external_ports_byteexact'] and result['Conv_MatMul_byteexact']
    (folder/'derivation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--parent',type=Path,required=True);a.add_argument('--folder',type=Path,required=True);a.add_argument('--fixture',type=Path,required=True);args=a.parse_args()
    print(json.dumps(derive(args.parent,args.folder,args.fixture),ensure_ascii=False,indent=2))
