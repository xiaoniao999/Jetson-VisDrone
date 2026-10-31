#!/usr/bin/env python3
"""Replace only the measured native input quantize/pack boundary, retaining the stem Conv."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as T
PARENT_SHA='b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224'
PLUGIN='VisDroneInputQuantizePack';DOMAIN='jetson_visdrone';NAMESPACE='JetsonVisDrone';VERSION='1'
CAST='images_cast_to_fp16';QUANT='images_QuantizeLinear'
STEM_OUT='/model.0/act/Mul_output_0_QuantizeLinear_Output'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def replace(model):
 before={n.name:n.SerializeToString() for n in model.graph.node};nodes={n.name:n for n in model.graph.node};v={x.name:nh.to_array(x) for x in model.graph.initializer}
 cast,q=nodes[CAST],nodes[QUANT]
 if cast.op_type!='Cast' or h.get_attribute_value(cast.attribute[0])!=T.FLOAT16 or list(cast.input)!=['images'] or q.op_type!='QuantizeLinear' or q.input[0]!=cast.output[0]:raise ValueError('Input topology differs')
 consumers={}
 for n in model.graph.node:
  for x in n.input:consumers.setdefault(x,[]).append(n.name)
 if consumers[cast.output[0]]!=[q.name] or consumers[q.output[0]]!=['images_DequantizeLinear']:raise ValueError('Extra input boundary consumer')
 scale,z=v[q.input[1]],v[q.input[2]]
 if scale.dtype!=np.float16 or scale.size!=1 or not np.isfinite(scale).all() or scale.item()<=0 or z.dtype!=np.int8 or z.size!=1 or z.item()!=0:raise ValueError('Unsupported scale/zero')
 dq=nodes['images_DequantizeLinear']
 if not np.array_equal(v[dq.input[1]],scale) or not np.array_equal(v[dq.input[2]],z):raise ValueError('Input DQ scale differs')
 plugin=h.make_node(PLUGIN,['images'],list(q.output),name='images_QuantizePackPlugin',domain=DOMAIN,plugin_version=VERSION,plugin_namespace=NAMESPACE,scale=float(scale.item()))
 new=[plugin if n.name==q.name else n for n in model.graph.node if n.name!=CAST]
 del model.graph.node[:];model.graph.node.extend(new)
 if DOMAIN not in {x.domain for x in model.opset_import}:model.opset_import.append(h.make_opsetid(DOMAIN,1))
 keep=[x for x in model.graph.value_info if x.name!=cast.output[0]];del model.graph.value_info[:];model.graph.value_info.extend(keep)
 onnx.checker.check_model(model)
 if any(n.SerializeToString()!=before[n.name] for n in model.graph.node if n.name in before):raise ValueError('Changed node outside input boundary')
 return model,float(scale.item())
def rename_out(model,name):
 for n in model.graph.node:
  for i,x in enumerate(n.input):
   if x==name:n.input[i]='out'
  for i,x in enumerate(n.output):
   if x==name:n.output[i]='out'
 for x in list(model.graph.output)+list(model.graph.value_info):
  if x.name==name:x.name='out'
 return model
def derive(parent,folder):
 if sha(parent)!=PARENT_SHA:raise ValueError('Wrong frozen graph')
 folder.mkdir(exist_ok=False);original=onnx.load(str(parent));candidate,scale=replace(onnx.load(str(parent)));onnx.save(candidate,str(folder/'model.onnx'))
 for label,m in [('reference',original),('packed',candidate)]:
  stem=onnx.utils.Extractor(m).extract_model(['images'],[STEM_OUT]);stem=rename_out(stem,STEM_OUT);onnx.checker.check_model(stem);onnx.save(stem,str(folder/('stem_'+label+'.onnx')))
 # Fixture-only downstream Q/DQ preserves explicit scale context for strong typing.
 constants=[nh.from_array(np.array(scale,np.float16),name='scale'),nh.from_array(np.array(0,np.int8),name='zero')]
 ns=[h.make_node(PLUGIN,['images'],['raw'],domain=DOMAIN,plugin_version=VERSION,plugin_namespace=NAMESPACE,scale=scale),h.make_node('DequantizeLinear',['raw','scale','zero'],['half']),h.make_node('QuantizeLinear',['half','scale','zero'],['out'])]
 fixture=h.make_model(h.make_graph(ns,'input_pack_fixture',[h.make_tensor_value_info('images',T.FLOAT,[4,3,640,640])],[h.make_tensor_value_info('out',T.INT8,[4,3,640,640])],initializer=constants),opset_imports=[h.make_opsetid('',21),h.make_opsetid(DOMAIN,1)],ir_version=10);onnx.checker.check_model(fixture);onnx.save(fixture,str(folder/'quant_packed.onnx'))
 result=dict(parent_sha256=sha(parent),candidate_sha256=sha(folder/'model.onnx'),scale=scale,original_nodes=len(original.graph.node),candidate_nodes=len(candidate.graph.node),sole_factor='Replace input Cast+Q with one native-behavior FP32-to-INT8-CHW32 quantize/pack Plugin; downstream DQ/Conv/learned values unchanged.',numeric_scope='Native TensorRT boundary behavior, not a proof of ONNX Cast intermediate FP16 equivalence. Broad native equality and fullval required.',all_initializers_unchanged=[i.SerializeToString() for i in original.graph.initializer]==[i.SerializeToString() for i in candidate.graph.initializer],useful_MACs_unchanged=True,added_zero_MACs=0,input_contract='FP32 LINEAR [4,3,640,640]',plugin_output='INT8 CHW32 logicalC3/physicalC32; all29 padding channels written zero',local_output='INT8 CHW32 [4,96,320,320] after original stem Conv/SiLU/Q')
 (folder/'derivation.json').write_text(json.dumps(result,indent=2)+'\n');return result
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--parent',type=Path,required=True);a.add_argument('--folder',type=Path,required=True);a=a.parse_args();print(json.dumps(derive(a.parent,a.folder),indent=2))
