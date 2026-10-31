#!/usr/bin/env python3
"""Single m.1 Concat/Q adapter for the accepted m.0+input-pack parent.

Uses the existing ONNX boundary utilities and native local measurement protocol.
Does not rewrite any m.0 node, learned initializer, residual arithmetic or scale.
"""
from copy import deepcopy
from pathlib import Path
import argparse,json
import numpy as np
import onnx
from onnx import TensorProto as T,helper as h,numpy_helper as nh
from modelopt_concat import rename_ports,sha,DOMAIN,NAMESPACE
PARENT_SHA='c9c1f590883856233a776e25911f0ff1262a991ba0e1b8c9e060cb730330bffb'
BASE='/model.2/m.1/'
CONCAT=BASE+'Concat';QUANT=BASE+'Concat_output_0_QuantizeLinear'
INPUT='/model.1/act/Mul_output_0_QuantizeLinear_Output'
OUTPUT='/model.2/Concat_output_0_QuantizeLinear_Output'
SCALE=.085205078125
PLUGIN='VisDroneConcatQuantizePackM1'

def boundary(model):
 nodes={n.name:n for n in model.graph.node};values={v.name:nh.to_array(v) for v in model.graph.initializer}
 c,q=nodes[CONCAT],nodes[QUANT];consumers={}
 for n in model.graph.node:
  for value in n.input:consumers.setdefault(value,[]).append(n.name)
 if c.op_type!='Concat' or list(c.input)!=[BASE+'m/m.1/Add_output_0',BASE+'cv2/act/Mul_output_0']:raise ValueError('Changed m.1 branch/order')
 if {a.name:h.get_attribute_value(a) for a in c.attribute}!={'axis':1}:raise ValueError('Changed m.1 axis')
 if q.op_type!='QuantizeLinear' or q.input[0]!=c.output[0] or consumers[c.output[0]]!=[q.name]:raise ValueError('Changed m.1 topology/consumer')
 if consumers[q.output[0]]!=[BASE+'Concat_output_0_DequantizeLinear']:raise ValueError('Extra Q consumer')
 infos={v.name:v for v in [*model.graph.input,*model.graph.output,*model.graph.value_info]}
 for name,dtype,channels in [(x,T.FLOAT16,48) for x in c.input]+[(q.output[0],T.INT8,96),(INPUT,T.INT8,192),(OUTPUT,T.INT8,384),(BASE+'cv3/act/Mul_output_0',T.FLOAT16,96)]:
  tt=infos[name].type.tensor_type
  if tt.elem_type!=dtype or [d.dim_value for d in tt.shape.dim]!=[4,channels,160,160]:raise ValueError('Changed m.1 contract')
 scale,zero=values[q.input[1]],values[q.input[2]];dq=nodes[BASE+'Concat_output_0_DequantizeLinear']
 if scale.dtype!=np.float16 or scale.shape!=() or float(scale)!=SCALE:raise ValueError('Wrong original m.1 scale')
 if zero.dtype!=np.int8 or zero.shape!=() or zero.item()!=0:raise ValueError('Wrong m.1 zero')
 if not np.array_equal(values[dq.input[1]],scale) or not np.array_equal(values[dq.input[2]],zero):raise ValueError('Changed downstream DQ')
 old=[n for n in model.graph.node if n.op_type=='VisDroneConcatQuantizePack']
 if len(old)!=1 or old[0].name!='/model.2/m.0/ConcatQuantizePackPlugin':raise ValueError('Qualified m.0 Plugin missing')
 return c,q,float(scale)

def rewrite(parent):
 model=deepcopy(parent);c,q,scale=boundary(model);before={n.name:n.SerializeToString() for n in model.graph.node}
 branch=h.make_node('QuantizeLinear',[c.input[1],*q.input[1:]],[BASE+'concat_branch_conv_q'],name=BASE+'concat_branch_conv_QuantizeLinear')
 plugin=h.make_node(PLUGIN,[c.input[0],branch.output[0]],list(q.output),name=BASE+'ConcatQuantizePackPlugin',domain=DOMAIN,plugin_version='1',plugin_namespace=NAMESPACE,scale=scale)
 nodes=[]
 for node in model.graph.node:
  if node.name==c.name:nodes.extend([branch,plugin])
  elif node.name!=q.name:nodes.append(node)
 del model.graph.node[:];model.graph.node.extend(nodes)
 infos=[v for v in model.graph.value_info if v.name!=c.output[0]]
 del model.graph.value_info[:];model.graph.value_info.extend(infos)
 for node in model.graph.node:
  if node.name in before and node.SerializeToString()!=before[node.name]:raise ValueError('Node outside m.1 changed')
 if [v.SerializeToString() for v in parent.graph.initializer]!=[v.SerializeToString() for v in model.graph.initializer]:raise ValueError('Initializer changed')
 if [v.SerializeToString() for v in [*parent.graph.input,*parent.graph.output]]!=[v.SerializeToString() for v in [*model.graph.input,*model.graph.output]]:raise ValueError('External IO changed')
 onnx.checker.check_model(model);return model

def derive(parent,folder):
 if sha(parent)!=PARENT_SHA:raise ValueError('Wrong accepted m.0 full parent')
 original=onnx.load(str(parent));c,q,scale=boundary(original);candidate=rewrite(original);folder.mkdir(exist_ok=False)
 onnx.save(candidate,str(folder/'model_packed.onnx'))
 for label,model in [('reference',original),('packed',candidate)]:
  local=onnx.utils.Extractor(model).extract_model([INPUT],[OUTPUT]);rename_ports(local,{INPUT:'images',OUTPUT:'out'});onnx.save(local,str(folder/('neighborhood_'+label+'.onnx')))
 prefix=onnx.utils.Extractor(original).extract_model(['images'],[INPUT]);rename_ports(prefix,{INPUT:'out'});onnx.save(prefix,str(folder/'prefix.onnx'))
 oracle=onnx.utils.Extractor(original).extract_model(list(c.input),list(q.output));rename_ports(oracle,{c.input[0]:'a',c.input[1]:'b',q.output[0]:'out'});onnx.save(oracle,str(folder/'concat_reference.onnx'))
 constants=[nh.from_array(np.array(scale,np.float16),name='scale'),nh.from_array(np.array(0,np.int8),name='zero')]
 nodes=[h.make_node(PLUGIN,['a','b'],['packed'],domain=DOMAIN,plugin_version='1',plugin_namespace=NAMESPACE,scale=scale),h.make_node('DequantizeLinear',['packed','scale','zero'],['half']),h.make_node('QuantizeLinear',['half','scale','zero'],['out'])]
 fixture=h.make_model(h.make_graph(nodes,'m1_concat_fixture',[h.make_tensor_value_info('a',T.FLOAT16,[4,48,160,160]),h.make_tensor_value_info('b',T.INT8,[4,48,160,160])],[h.make_tensor_value_info('out',T.INT8,[4,96,160,160])],initializer=constants),opset_imports=[h.make_opsetid('',21),h.make_opsetid(DOMAIN,1)],ir_version=10)
 onnx.checker.check_model(fixture);onnx.save(fixture,str(folder/'concat_packed.onnx'))
 result=dict(scope='m.1 only change; complete model.2 including m.0 and outer Concat/Q retained to preserve consuming Conv fusion',parent_sha256=sha(parent),scale=scale,distinct_from_m0_scale=True,input=INPUT,output=OUTPUT,local_input_shape=[4,192,160,160],local_output_shape=[4,384,160,160],local_scope_reason='m.1 cv3 has FP16 ONNX output with its Q fused from outer Concat in native full Engine; do not invent a new Q or lose that context',changed_region=[CONCAT,QUANT],unchanged_initializers=True,unchanged_other_nodes=True,unchanged_external_IO=True,original_residual_math_unchanged=True,original_useful_MACs_unchanged=True,extra_zero_MACs=0,nodes_before=len(original.graph.node),nodes_after=len(candidate.graph.node),files_sha256={f.name:sha(f) for f in sorted(folder.glob('*.onnx'))})
 (folder/'derivation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');return result
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--parent',type=Path,required=True);a.add_argument('--folder',type=Path,required=True);x=a.parse_args();print(json.dumps(derive(x.parent,x.folder),ensure_ascii=False,indent=2))
