#!/usr/bin/env python3
"""Bounded Detect P3 graph extraction and editable-cache log evidence.

The local graph preserves the model.16 producer, both P3 heads, and the other
model.17 consumer through its original outer Concat/Q fusion boundary.
"""
from pathlib import Path
from copy import deepcopy
import argparse,hashlib,json,re
import onnx
from onnx import helper as h,TensorProto as T
from onnx import numpy_helper as nh
from modelopt_concat import rename_ports

PARENT_SHA='77d96d892aa035559cc80911cd9114cf96ef4da1812a0f2e337dc9102c2252bf'
INPUTS=['/model.16/Concat_output_0_QuantizeLinear_Output','/model.13/cv2/act/Mul_output_0']
OUTPUTS=['/model.23/cv3.0/cv3.0.2/Conv_output_0','/model.23/cv2.0/cv2.0.2/Conv_output_0','/model.18/Concat_output_0_QuantizeLinear_Output']
SHAPES=[[4,768,80,80],[4,768,40,40],[4,11,80,80],[4,4,80,80],[4,1152,40,40]]
TYPES=[3,10,10,10,3]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(f,v):f.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def derive(parent,folder):
 if sha(parent)!=PARENT_SHA:raise ValueError('Wrong selected m.1 graph')
 m=onnx.load(str(parent));onnx.checker.check_model(m);infos={v.name:v for v in [*m.graph.input,*m.graph.output,*m.graph.value_info]}
 for name,shape,dtype in zip(INPUTS+OUTPUTS,SHAPES,TYPES):
  t=infos[name].type.tensor_type
  if t.elem_type!=dtype or [d.dim_value for d in t.shape.dim]!=shape:raise ValueError('Boundary changed: '+name)
 folder.mkdir(exist_ok=False);local=onnx.utils.Extractor(m).extract_model(INPUTS,OUTPUTS)
 compute=[n for n in local.graph.node if n.op_type=='Conv'];assert len(compute)==10
 source={n.name:n.SerializeToString() for n in m.graph.node}
 assert all(n.SerializeToString()==source[n.name] for n in local.graph.node)
 rename_ports(local,dict(zip(INPUTS+OUTPUTS,['a','b','cls','reg','neck'])))
 onnx.checker.check_model(local);onnx.save(local,str(folder/'neighborhood.onnx'))
 prefix=onnx.utils.Extractor(m).extract_model(['images'],INPUTS);rename_ports(prefix,dict(zip(INPUTS,['a','b'])));onnx.checker.check_model(prefix);onnx.save(prefix,str(folder/'prefix.onnx'))
 original_initializers={v.name:v.SerializeToString() for v in m.graph.initializer}
 assert all(v.SerializeToString()==original_initializers[v.name] for v in local.graph.initializer)
 result=dict(scope='Complete model.16 producer, both P3 heads, other model.17 consumer and outer model.18Concat/Q context; not bare copy or isolated depthwise.',parent_sha256=sha(parent),original_inputs=INPUTS,original_outputs=OUTPUTS,input_names=['a','b'],output_names=['cls','reg','neck'],shapes=SHAPES,dtypes=TYPES,input_formats=['int8:chw32','fp16:chw32'],output_formats=['fp16:chw','fp16:chw','int8:chw32'],original_Conv_count=10,compute_nodes=[n.name for n in compute],no_graph_rewrite=True,all_extracted_initializers_byteexact=True,no_added_quantization=True,model17_outer_Q_preserved=True,files_sha256={f.name:sha(f) for f in folder.glob('*.onnx')},limitations=['Extracted standalone neighborhood must reproduce full Engine tactics/formats before attributing its timing.','Prefix activations are a fixed native graph-derived real-input fixture, not proof of bit-identical internal tensors in the original full serialized Engine.'])
 write(folder/'derivation.json',result);return result

def parse_log(text):
 records=[];current=None;in_table=False
 for line in text.splitlines():
  found=re.search(r'Autotuning op (.+?)\(key: (0x[0-9a-fA-F]{32})\)',line)
  if found:
   current=dict(op=found[1],key=found[2],tactics=[]);records.append(current);in_table=False;continue
  if current is None:continue
  if 'tactic_id, cost(in ms), cost/fastest_cost' in line:in_table=True;continue
  selected=re.search(r'\(tactic hash, cost\(in ms\)\):\s*(0x[0-9a-fA-F]+),\s*([0-9.eE+-]+)',line)
  if selected:current.update(selected=selected[1],selected_ms=float(selected[2]));in_table=False;continue
  if in_table:
   row=re.search(r'(?<![A-Za-z0-9.])(\d+),\s*([0-9.eE+-]+),\s*([0-9.eE+-]+),\s*([0-9.eE+-]+),\s*([^,]+),\s*(0x[0-9a-fA-F]+)(?:,|$)',line)
   if row:current['tactics'].append(dict(id=int(row[1]),cost_ms=float(row[2]),kernel=row[5].strip(),hash=row[6]))
 return records

def parse_native_formats(text):
 """Keep tested and rejected layouts; actual native Cask table is not foreignNode."""
 records=[];op=None;current=None;runner=None
 for line in text.splitlines():
  found=re.search(r'=+ Computing costs for (.+)$',line)
  if found:op=found[1];current=None;runner=None;continue
  found=re.search(r'Autotuning (format combination|Reformat): (.+?)\s*\{key: (0x[0-9a-fA-F]{32})\}',line)
  if found:
   current=dict(op=op,kind=found[1],formats=found[2],key=found[3],tactics=[],skips=[],fastest_by_runner=[]);records.append(current);runner=None;continue
  if current is None:continue
  found=re.search(r'Timing Runner: (.+)$',line)
  if found:runner=found[1];continue
  found=re.search(r'Tactic Name: (.+?) Tactic: (0x[0-9a-fA-F]+) Time: ([0-9.eE+-]+)',line)
  if found:current['tactics'].append(dict(kernel=found[1],hash=found[2],cost_ms=float(found[3]),runner=runner));continue
  found=re.search(r'\] Tactic: (0x[0-9a-fA-F]+) Time: ([0-9.eE+-]+)',line)
  if found:current['tactics'].append(dict(kernel=None,hash=found[1],cost_ms=float(found[2]),runner=runner));continue
  found=re.search(r'Skipping (.+)$',line)
  if found:current['skips'].append(found[1]);continue
  found=re.search(r'profiling completed in .+? Fastest Tactic: (0x[0-9a-fA-F]+) Time: ([0-9.eE+-]+)',line)
  if found:current['fastest_by_runner'].append(dict(hash=found[1],cost_ms=float(found[2]),runner=runner))
 return records

def layout_candidate(parent):
 """Branch-local identity bytes copy; keep shared DQ and all original scales."""
 m=deepcopy(parent);nodes={n.name:n for n in m.graph.node}
 dq=nodes['/model.16/cv2/act/Mul_output_0_DequantizeLinear']
 conv=nodes['/model.23/cv3.0/cv3.0.0/cv3.0.0.0/conv/Conv'];assert conv.input[0]==dq.output[0]
 plugin=h.make_node('VisDroneP3Layout',[dq.input[0]],['p3_layout_packed'],name='P3EntryLayoutPlugin',domain='jetson_visdrone',plugin_version='1',plugin_namespace='JetsonVisDrone',tile=32)
 branch=deepcopy(dq);branch.name='P3EntryLayout_DequantizeLinear';branch.input[0]=plugin.output[0];branch.output[0]='p3_layout_dequantized'
 conv.input[0]=branch.output[0]
 out=[]
 for n in m.graph.node:
  if n.name==conv.name:out.extend([plugin,branch])
  out.append(n)
 del m.graph.node[:];m.graph.node.extend(out)
 if not any(x.domain=='jetson_visdrone' for x in m.opset_import):m.opset_import.append(h.make_opsetid('jetson_visdrone',1))
 for name,dtype in [(plugin.output[0],T.INT8),(branch.output[0],T.FLOAT16)]:m.graph.value_info.append(h.make_tensor_value_info(name,dtype,[4,384,80,80]))
 onnx.checker.check_model(m)
 assert [x.SerializeToString() for x in parent.graph.initializer]==[x.SerializeToString() for x in m.graph.initializer]
 old={n.name:n.SerializeToString() for n in parent.graph.node}
 assert [n.name for n in m.graph.node if n.name in old and n.SerializeToString()!=old[n.name]]==[conv.name]
 return m

if __name__=='__main__':
 a=argparse.ArgumentParser();sub=a.add_subparsers(dest='mode',required=True)
 d=sub.add_parser('derive');d.add_argument('--parent',type=Path,required=True);d.add_argument('--folder',type=Path,required=True)
 q=sub.add_parser('parse-cache-log');q.add_argument('--log',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
 x=a.parse_args()
 if x.mode=='derive':print(json.dumps(derive(x.parent,x.folder),ensure_ascii=False,indent=2))
 else:
  records=parse_log(x.log.read_text());assert records and all(v.get('selected') and v['tactics'] for v in records),'Incomplete real autotuning table'
  assert not x.output.exists();write(x.output,dict(source_sha256=sha(x.log),records=records))
  print(json.dumps(dict(records=len(records),tactics=sum(len(v['tactics']) for v in records))))
