#!/usr/bin/env python3
"""Exact model2 cv2 graph boundaries and a compulsory-work ledger, not a roofline proof."""
from pathlib import Path
import hashlib,json
import onnx
from onnx import numpy_helper
from modelopt_concat import rename_ports
PARENT_SHA='a96f7f400dbb68beab0a3079116d0333c53da03251c7650b01e757e238a12ba3'
TARGET='/model.2/cv2/conv/Conv'
INPUT='/model.2/Concat_output_0_QuantizeLinear_Output'
OUTPUT='/model.2/cv2/act/Mul_output_0_QuantizeLinear_Output'
NEIGHBOR_INPUT='/model.1/act/Mul_output_0_QuantizeLinear_Output'
NEIGHBOR_OUTPUT='/model.3/act/Mul_output_0_QuantizeLinear_Output'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,v):f.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def derive(parent,folder):
 assert sha(parent)==PARENT_SHA
 m=onnx.load(str(parent));onnx.checker.check_model(m)
 ns={n.name:n for n in m.graph.node};initial={x.name:x for x in m.graph.initializer};info={x.name:x for x in [*m.graph.input,*m.graph.output,*m.graph.value_info]};conv=ns[TARGET]
 attrs={a.name:onnx.helper.get_attribute_value(a) for a in conv.attribute};assert attrs==dict(dilations=[1,1],group=1,kernel_shape=[1,1],pads=[0,0,0,0],strides=[1,1])
 shapes={k:[d.dim_value for d in info[k].type.tensor_type.shape.dim] for k in [INPUT,OUTPUT,NEIGHBOR_INPUT,NEIGHBOR_OUTPUT]}
 assert shapes[INPUT]==shapes[OUTPUT]==[4,384,160,160] and shapes[NEIGHBOR_INPUT]==[4,192,160,160] and shapes[NEIGHBOR_OUTPUT]==[4,384,80,80]
 assert all(info[k].type.tensor_type.elem_type==3 for k in shapes)
 folder.mkdir(exist_ok=False);graphs={}
 for name,start,end,port in [('conv',INPUT,OUTPUT,'a'),('neighborhood',NEIGHBOR_INPUT,NEIGHBOR_OUTPUT,'images'),('producer',NEIGHBOR_INPUT,INPUT,'images')]:
  local=onnx.utils.Extractor(m).extract_model([start],[end]);assert all(x.SerializeToString()==ns[x.name].SerializeToString() for x in local.graph.node)
  assert all(x.SerializeToString()==initial[x.name].SerializeToString() for x in local.graph.initializer)
  rename_ports(local,{start:port,end:'out'});onnx.checker.check_model(local);onnx.save(local,str(folder/(name+'.onnx')))
  graphs[name]=dict(sha256=sha(folder/(name+'.onnx')),input=port,output='out',source_input=start,source_output=end,nodes=len(local.graph.node),Conv=[x.name for x in local.graph.node if x.op_type=='Conv'],initializers_byteexact=True,no_new_QDQ=True)
 assert len(graphs['conv']['Conv'])==1 and len(graphs['neighborhood']['Conv'])==17 and len(graphs['producer']['Conv'])==15
 weight=initial['model.2.cv2.conv.weight'];bias=initial['model.2.cv2.conv.bias'];N,C,H,W=shapes[INPUT];macs=N*C*H*W*C
 ledger=dict(logical_GEMM=dict(M=N*H*W,N=C,K=C),MACs_per_image=macs//N,MACs_per_batch=macs,integer_multiply_add_ops_per_batch=macs*2,physical_input_bytes=N*C*H*W,physical_output_bytes=N*C*H*W,native_INT8_weight_bytes=C*C,ONNX_source_weight_dtype=weight.data_type,ONNX_source_weight_bytes=numpy_helper.to_array(weight).nbytes,bias_bytes=numpy_helper.to_array(bias).nbytes,output_epilogue_elements=N*C*H*W,
  input_reuse_across_output_channels=C,weight_reuse_across_spatial_batch=N*H*W,
  lower_bound_bytes_excluding_bias_scale=N*C*H*W*2+C*C,minimum_payload_arithmetic_intensity_ops_per_byte=macs*2/(N*C*H*W*2+C*C),
  limits=['Compulsory input/output/weight payload assumes each loaded once, excludes bias/scales/cacheline/temporary traffic; not actual DRAM bandwidth or a verified roofline bound.','Fused layer also performs bias, scales, SiLU and requantization; Tensor instruction activity does not measure all epilogue work.','Storage format is CHW32: logical GEMM does not mean physically contiguous NHWC rows.','Cache keys and valid format/tactic choices require actual local builder; local keys cannot be assumed valid for full graph.'])
 result=dict(status='exact_graph_and_work_ledger_pass',parent_sha256=PARENT_SHA,target=TARGET,shapes=shapes,graphs=graphs,ledger=ledger,graph_intervention=False,original_full_graph_unchanged=True,precision_gates_unchanged=True)
 write(folder/'derivation.json',result);return result
