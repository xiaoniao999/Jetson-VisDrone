"""Conservative INT8 Conv bounds close the finite-Half exhaustive-test domain."""
from pathlib import Path
import hashlib,json,math
import numpy as np
import onnx
from onnx import numpy_helper as N
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_20261031_v1';PARENT=P/'outputs/modelopt_m19_20261031_v1/full_model/graph/model.onnx'
def main():
 m=onnx.load(PARENT);nodes={n.name:n for n in m.graph.node};prod={o:n for n in m.graph.node for o in n.output};vals={v.name:N.to_array(v)for v in m.graph.initializer};rows=[]
 cases=[]
 for b in range(2):
  for i in range(2):cases.append((f'/model.8/m.{b}/m/m.{i}',None))
 old=json.loads((P/'outputs/modelopt_m2_20261031_v1/PLAN.json').read_text())
 for c in old['cases']:
  if not c['concat']:cases.append((c['stem'],c['residual_scale']))
 for stem,rs in cases:
  conv=nodes[stem+'/cv2/conv/Conv'];adq=prod[conv.input[0]];wdq=prod[conv.input[1]];assert adq.op_type==wdq.op_type=='DequantizeLinear';wq=prod[wdq.input[0]];assert wq.op_type=='QuantizeLinear'
  w=vals[wq.input[0]];bias=vals[conv.input[2]];a=vals[adq.input[1]].astype(np.float64);s=vals[wdq.input[1]].astype(np.float64)
  assert a.size==1 and np.all(np.isfinite(s))and np.all(s>0)and np.all(np.isfinite(bias))and float(a)>0
  assert vals[adq.input[2]].dtype==np.int8 and vals[wdq.input[2]].dtype==np.int8 and np.all(vals[adq.input[2]]==0)and np.all(vals[wdq.input[2]]==0)
  acc=math.prod(w.shape[1:])*128*128;assert acc<2**31
  raw=acc*float(a)*float(s.max())+float(np.abs(bias.astype(np.float64)).max());bound=raw*1.01+1
  if rs is None:
   add=nodes[stem+'/Add'];dq=prod[add.input[0]];assert dq.op_type=='DequantizeLinear';rs=float(vals[dq.input[1]])
  residual=128*rs*1.01+1;assert bound+residual<65504
  rows.append(dict(stem=stem,accumulator_abs_bound=acc,activation_scale=float(a),weight_scale_max=float(s.max()),raw_abs_bound_including_rounding=bound,residual_abs_bound=residual,sum_abs_bound=bound+residual,finite_half=True))
 result=dict(status='all_six_changed_paths_have_finite_Half_inputs_and_sums',parent_graph_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),assumptions='All legal signedINT8 values, zero-point0, observed finite positive scales and finite bias; conservative1%+1 allowance for FP32/Half rounding; SiLU magnitude does not exceed raw magnitude.',rows=rows)
 with(R/'FINITE_DOMAIN.json').open('x')as f:json.dump(result,f,indent=2)
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
