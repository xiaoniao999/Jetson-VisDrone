#!/usr/bin/env python3
"""One FP16 layout boundary; graph extraction and physical-address oracle.

No candidate is selected by this module. Native arithmetic, learned values,
quantization and the complete model2 consumer remain in the neighborhood.
"""
from pathlib import Path
from copy import deepcopy
import hashlib,json
import numpy as np
import onnx
from onnx import helper as h,TensorProto as T
from modelopt_concat import rename_ports

PARENT_SHA='a96f7f400dbb68beab0a3079116d0333c53da03251c7650b01e757e238a12ba3'
INPUT='/model.1/act/Mul_output_0_QuantizeLinear_Output'
OUTPUT='/model.2/Concat_output_0_QuantizeLinear_Output'
TARGET='/model.2/m.1/m/m.0/cv2/conv/Conv_output_0'
CONV='/model.2/m.1/m/m.0/cv2/conv/Conv'
PLUGIN='VisDroneFP16LayoutCopy'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,v):f.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def derive(parent,folder):
 if sha(parent)!=PARENT_SHA:raise ValueError('Wrong selected P3 parent')
 m=onnx.load(str(parent));onnx.checker.check_model(m)
 infos={v.name:v for v in [*m.graph.input,*m.graph.output,*m.graph.value_info]}
 for name,shape,dtype in [(INPUT,[4,192,160,160],T.INT8),(OUTPUT,[4,384,160,160],T.INT8),(TARGET,[4,48,160,160],T.FLOAT16)]:
  tt=infos[name].type.tensor_type
  if tt.elem_type!=dtype or [d.dim_value for d in tt.shape.dim]!=shape:raise ValueError('Boundary differs:'+name)
 local=onnx.utils.Extractor(m).extract_model([INPUT],[OUTPUT])
 originals={x.name:x.SerializeToString() for x in m.graph.node}
 assert all(x.SerializeToString()==originals[x.name] for x in local.graph.node)
 assert len([x for x in local.graph.node if x.op_type=='Conv'])==15
 consumers=[x.name for x in local.graph.node if TARGET in x.input]
 assert consumers==['/model.2/m.1/m/m.0/cv2/act/Sigmoid','/model.2/m.1/m/m.0/cv2/act/Mul']
 init={x.name:x.SerializeToString() for x in m.graph.initializer}
 assert all(x.SerializeToString()==init[x.name] for x in local.graph.initializer)
 folder.mkdir(exist_ok=False);rename_ports(local,{INPUT:'images',OUTPUT:'out'})
 onnx.save(local,str(folder/'neighborhood.onnx'))
 for n in [1,2,3,4]:
  oracle=h.make_model(h.make_graph([h.make_node('Identity',['a'],['out'],name='NativeFP16LayoutCopy')],f'native_fp16_copy_b{n}',
   [h.make_tensor_value_info('a',T.FLOAT16,[n,48,160,160])],[h.make_tensor_value_info('out',T.FLOAT16,[n,48,160,160])]),opset_imports=[h.make_opsetid('',21)],ir_version=10)
  onnx.checker.check_model(oracle);onnx.save(oracle,str(folder/f'oracle_reference_b{n}.onnx'))
 result=dict(status='exact15Conv_model2_neighborhood_and_native_copy_oracles',parent_sha256=sha(parent),input=INPUT,output=OUTPUT,target=TARGET,
  target_Conv=CONV,target_original_consumers=consumers,Conv=[x.name for x in local.graph.node if x.op_type=='Conv'],
  complete_original_model2_through_outer_ConcatQ=True,no_added_QDQ=True,all_original_nodes_initializers_byteexact=True,
  graph_nodes=len(local.graph.node),files_sha256={f.name:sha(f) for f in folder.glob('*.onnx')})
 write(folder/'derivation.json',result);return result

def oracle_inputs(folder,n):
 """Use uint16 throughout: NaN payloads, +/-0 and padding are bitpatterns."""
 if n not in [1,2,3,4]:raise ValueError('Only qualified batch1..4')
 folder.mkdir(exist_ok=False)
 count=n*48*160*160
 bits=(np.arange(count,dtype=np.uint64)%65536).astype(np.uint16).reshape(n,48,160,160)
 # Distinct padding poison must not appear in a valid output. Logical data
 # spans every16-bit pattern; numerical equality would not test NaN payloads.
 physical=np.full((n,2,160,160,32),0xa5a5,dtype=np.uint16)
 valid=bits.reshape(n,6,8,160,160).transpose(0,3,4,1,2).copy().reshape(n,160,160,48)
 physical[:,0]=bits[:,:32].transpose(0,2,3,1)
 physical[:,1,:,:,:16]=bits[:,32:].transpose(0,2,3,1)
 physical.tofile(folder/'a.bin');valid.tofile(folder/'expected_hwc8.bin')
 assert set(np.unique(bits).tolist())==set(range(65536))
 return dict(batch=n,all65536_FP16_bitpatterns=True,physical_input_bytes=physical.nbytes,output_bytes=valid.nbytes,padding_poison='0xa5a5',arithmetic='none',files_sha256={f.name:sha(f) for f in folder.glob('*.bin')})

def address_ledger():
 return dict(shape=[4,48,160,160],physical_input_shape=[4,2,160,160,32],physical_output_shape=[4,160,160,6,8],
  source_half_offset='((n*2+c//32)*25600+p)*32+c%32',
  destination_half_offset='(n*25600+p)*48+c',
  input_allocation_bytes=13107200,minimum_useful_read_bytes=9830400,output_bytes=9830400,
  minimum_useful_copy_bytes=19660800,source_padded_channels=16,output_padded_channels=0,
  HWC8_HWC16_same_physical_order_for_C48=True,
  limits=['HWC8/HWC16 physical equivalence atC48 does not make their format descriptors identical.',
   'No current nativeKernel lane mapping, vector width, coalescing, traffic or bottleneck inferred from tensor layout alone.',
   'Scalar address formulas specify semantics, not the candidate implementation or warp geometry.'])

def candidate(parent):
 """Insert one bitwise layout Plugin; native SiLU/Add/Q nodes retained."""
 model=deepcopy(parent);before={n.name:n.SerializeToString() for n in model.graph.node}
 consumers=[n for n in model.graph.node if TARGET in n.input]
 assert [n.name for n in consumers]==['/model.2/m.1/m/m.0/cv2/act/Sigmoid','/model.2/m.1/m/m.0/cv2/act/Mul']
 output='fp16_layout_m1m0_cv2_hwc8'
 plugin=h.make_node(PLUGIN,[TARGET],[output],name='FP16LayoutM1M0CopyPlugin',domain='jetson_visdrone',plugin_version='1',plugin_namespace='JetsonVisDrone',tile=32)
 for node in consumers:
  for i,value in enumerate(node.input):
   if value==TARGET:node.input[i]=output
 nodes=[]
 for node in model.graph.node:
  nodes.append(node)
  if node.name==CONV:nodes.append(plugin)
 del model.graph.node[:];model.graph.node.extend(nodes)
 if not any(v.domain=='jetson_visdrone' for v in model.opset_import):model.opset_import.append(h.make_opsetid('jetson_visdrone',1))
 model.graph.value_info.append(h.make_tensor_value_info(output,T.FLOAT16,[4,48,160,160]))
 assert [n.name for n in model.graph.node if n.name in before and n.SerializeToString()!=before[n.name]]==[n.name for n in consumers]
 assert [v.SerializeToString() for v in parent.graph.initializer]==[v.SerializeToString() for v in model.graph.initializer]
 assert [v.SerializeToString() for v in [*parent.graph.input,*parent.graph.output]]==[v.SerializeToString() for v in [*model.graph.input,*model.graph.output]]
 onnx.checker.check_model(model);return model
