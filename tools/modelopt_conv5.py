#!/usr/bin/env python3
"""Exact model5 scope and stride-two reuse evidence; no assumed candidate."""
from pathlib import Path
import hashlib,json
import onnx
from onnx import numpy_helper
from modelopt_concat import rename_ports
PARENT_SHA='a96f7f400dbb68beab0a3079116d0333c53da03251c7650b01e757e238a12ba3'
TARGET='/model.5/conv/Conv'
INPUT='/model.4/cv2/act/Mul_output_0_QuantizeLinear_Output'
OUTPUT='/model.5/act/Mul_output_0_QuantizeLinear_Output'
NEIGHBOR_INPUT='/model.4/Concat_output_0_QuantizeLinear_Output'
NEIGHBOR_OUTPUT='/model.6/cv2/act/Mul_output_0_QuantizeLinear_Output'
PREFIX_INPUT='/model.3/act/Mul_output_0_QuantizeLinear_Output'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,v):Path(f).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def derive(parent,folder):
 assert sha(parent)==PARENT_SHA
 model=onnx.load(str(parent));onnx.checker.check_model(model)
 ns={n.name:n for n in model.graph.node};initial={t.name:t for t in model.graph.initializer}
 info={x.name:x for x in [*model.graph.input,*model.graph.output,*model.graph.value_info]}
 names=[INPUT,OUTPUT,NEIGHBOR_INPUT,NEIGHBOR_OUTPUT,PREFIX_INPUT]
 shapes={n:[x.dim_value for x in info[n].type.tensor_type.shape.dim] for n in names}
 assert shapes[INPUT]==shapes[NEIGHBOR_INPUT]==[4,768,80,80]
 assert shapes[OUTPUT]==shapes[NEIGHBOR_OUTPUT]==[4,768,40,40] and shapes[PREFIX_INPUT]==[4,384,80,80]
 assert all(info[n].type.tensor_type.elem_type==3 for n in names)
 attrs={a.name:onnx.helper.get_attribute_value(a) for a in ns[TARGET].attribute}
 assert attrs==dict(dilations=[1,1],group=1,kernel_shape=[3,3],pads=[1,1,1,1],strides=[2,2])
 folder.mkdir(exist_ok=False);graphs={}
 for name,start,end,port,count in [('conv',INPUT,OUTPUT,'a',1),('neighborhood',NEIGHBOR_INPUT,NEIGHBOR_OUTPUT,'images',18),('fixture_prefix',PREFIX_INPUT,NEIGHBOR_INPUT,'images',15),('producer',NEIGHBOR_INPUT,INPUT,'images',1)]:
  local=onnx.utils.Extractor(model).extract_model([start],[end]);assert all(n.SerializeToString()==ns[n.name].SerializeToString() for n in local.graph.node)
  assert all(t.SerializeToString()==initial[t.name].SerializeToString() for t in local.graph.initializer)
  convs=[n.name for n in local.graph.node if n.op_type=='Conv'];assert len(convs)==count
  rename_ports(local,{start:port,end:'out'});onnx.checker.check_model(local);onnx.save(local,str(folder/(name+'.onnx')))
  graphs[name]=dict(source_input=start,source_output=end,input=port,output='out',nodes=len(local.graph.node),Conv=convs,sha256=sha(folder/(name+'.onnx')),initializers_byteexact=True,no_new_QDQ=True)
 M,N,K=4*40*40,768,768*9;mac=M*N*K;valid_taps=(2+39*3)**2
 tiles=[]
 for tile in range(M//128):
  visits=0;pixels=set()
  for m in range(tile*128,(tile+1)*128):
   batch,t=divmod(m,1600);y,x=divmod(t,40)
   for dy in range(3):
    for dx in range(3):
     a,b=2*y-1+dy,2*x-1+dx
     if 0<=a<80 and 0<=b<80:visits+=1;pixels.add((batch,a,b))
  tiles.append(dict(tile=tile,valid_visits=visits,unique_pixels=len(pixels)))
 ledger=dict(logical_GEMM=dict(M=M,N=N,K=K),MACs_per_image=mac//4,MACs_per_batch=mac,valid_input_MACs_per_batch=4*valid_taps*768*768,padding_zero_MACs_per_batch=mac-4*valid_taps*768*768,
  input_bytes=4*768*80*80,output_bytes=M*N,native_INT8_weight_bytes=768*K,source_weight_bytes=numpy_helper.to_array(initial['model.5.conv.weight']).nbytes,
  minimum_payload_bytes=4*768*80*80+M*N+768*K,
  source_tactic_geometry=dict(spatial=128,output_channels=256,K=64,stage=4,warps=[2,4,1]),predicted_grid=[3,50,1],predicted_CTA=150,predicted_threads=256,predicted_IMMA=mac//4096,
  valid_spatial_taps_per_image=valid_taps,mean_input_spatial_reuse=valid_taps/6400,
  valid_input_CTA_request_bytes=4*valid_taps*768*3,weight_CTA_request_bytes=768*K*50,
  ideal_CTA_unique_input_bytes=sum(t['unique_pixels'] for t in tiles)*768*3,tiles=tiles,
  limits=['Predicted launch must be checked against exact current mapping; tile name is not a lane-map proof.',
   'Weight5.3MB exceeds4MiBL2 as a footprint fact, not proof of cache bottleneck; actual hit/sector/pipeline needed.',
   'Low CTA residency does not mean low hardware efficiency; prior samefunctionNCU has high Tensor activity and must be treated with its scope/identity limits.',
   'Operand model is not DRAM and does not include bias/scales/address or staging costs.'])
 out=dict(status='exact18Conv_model5_graph_and_ledger_pass',parent_sha256=PARENT_SHA,target=TARGET,shapes=shapes,graphs=graphs,ledger=ledger,primary_contexts=1,secondary_contexts=2,candidate_selected=False,graph_intervention=False,precision_gates_unchanged=True,
  fixture_scope='Missing m4ConcatQ fixture requires15Conv original prefix from existing qualified m3 activation, then1Conv producer output must match previous qualified m4cv2 output SHA. No fullprefix/images recalculation.')
 write(folder/'derivation.json',out);return out
