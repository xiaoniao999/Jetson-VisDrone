#!/usr/bin/env python3
"""Protect P3 scope and real long-name/multi-key cache log parsing."""
from pathlib import Path
import sys,unittest
import onnx
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
from modelopt_p3 import parse_log,parse_native_formats,layout_candidate,INPUTS,OUTPUTS

class P3Tests(unittest.TestCase):
 def test_complete_branch_boundary(self):
  m=onnx.load(str(ROOT/'outputs/modelopt_p3_20261028_v1/graph/neighborhood.onnx'))
  self.assertEqual([x.name for x in m.graph.input],['a','b'])
  self.assertEqual([x.name for x in m.graph.output],['cls','reg','neck'])
  conv=[n for n in m.graph.node if n.op_type=='Conv'];self.assertEqual(len(conv),10)
  self.assertTrue(any(n.name=='/model.17/conv/Conv' for n in conv))
  self.assertTrue(any(n.name=='/model.18/Concat_output_0_QuantizeLinear' for n in m.graph.node))
 def test_weights_scales_preserved(self):
  a=onnx.load(str(ROOT/'outputs/modelopt_concat_m1_20261028_v1/full_quality_qualified/graph/model.onnx'))
  b=onnx.load(str(ROOT/'outputs/modelopt_p3_20261028_v1/graph/neighborhood.onnx'))
  values={v.name:v.SerializeToString() for v in a.graph.initializer}
  for v in b.graph.initializer:self.assertEqual(v.SerializeToString(),values[v.name])
 def test_no_extra_Q_or_activation(self):
  a=onnx.load(str(ROOT/'outputs/modelopt_concat_m1_20261028_v1/full_quality_qualified/graph/model.onnx'))
  b=onnx.load(str(ROOT/'outputs/modelopt_p3_20261028_v1/graph/neighborhood.onnx'))
  original={n.name:n for n in a.graph.node}
  for n in b.graph.node:self.assertEqual(n.op_type,original[n.name].op_type)
 def fixture(self,op='depthwise',key='0x'+'a'*32):
  return f'[4] Autotuning op {op}(key: {key})\n[4] tactic_id, cost(in ms), cost/fastest_cost, prediction_correlation, kernel_name, tactic_hash, tunable_parameter\n[4] 0, 0.25, 1.0, 1.0, kernel_one, 0x1,\n[4] 1, 2.50e-1, 1.0, 1.0, kernel_two, 0x2,\n[4] The selected tactic is (tactic hash, cost(in ms)):0x1, 0.25\n'
 def test_long_fused_names_not_truncated(self):
  name='model.23.'+'long_name_'*40;x=parse_log(self.fixture(name));self.assertEqual(x[0]['op'],name);self.assertEqual(len(x[0]['tactics']),2)
 def test_same_op_different_format_keys_retained(self):
  v=parse_log(self.fixture()+self.fixture(key='0x'+'b'*32));self.assertEqual(len(v),2);self.assertNotEqual(v[0]['key'],v[1]['key'])
 def test_actual_foreignNode_prefix(self):
  text=self.fixture().replace('[4] ','[4]  (foreignNode) ')
  v=parse_log(text);self.assertEqual(len(v[0]['tactics']),2);self.assertEqual(v[0]['selected'],'0x1')
 def test_partial_not_claimed_complete(self):
  v=parse_log('[4] Autotuning op unfinished(key: 0x'+'a'*32+')\n');self.assertNotIn('selected',v[0]);self.assertEqual(v[0]['tactics'],[])
 def test_unrelated_logs_not_tactics(self):self.assertEqual(parse_log('[4] Total GPU memory 123, 45\n'),[])
 def test_native_rejected_layout_not_omitted(self):
  text='[4] =============== Computing costs for dw\n[4] Autotuning format combination: Int8(C32) -> Half(C32) {key: 0x'+'a'*32+'}\n[4] Skipping CaskConvolution: No valid tactics for dw\n'
  v=parse_native_formats(text);self.assertEqual(v[0]['tactics'],[]);self.assertEqual(len(v[0]['skips']),1)
 def test_native_runner_bound_to_format(self):
  text='[4] =============== Computing costs for dw\n[4] Autotuning format combination: Int8(C16) -> Half(C16) {key: 0x'+'b'*32+'}\n[4] Timing Runner: dw (CaskConvolution)\n[4] Tactic Name: native_dw Tactic: 0x0123 Time: 0.5\n[4] dw profiling completed in 1 seconds. Fastest Tactic: 0x0123 Time: 0.5\n'
  v=parse_native_formats(text);self.assertEqual(v[0]['tactics'][0]['kernel'],'native_dw');self.assertEqual(v[0]['op'],'dw')
 def test_real_C32_side_context_shapes(self):
  m=onnx.load(str(ROOT/'outputs/modelopt_p3_20261028_v1/graph/neighborhood.onnx'))
  dims=lambda x:[d.dim_value for d in x.type.tensor_type.shape.dim]
  self.assertEqual(dims(m.graph.input[0]),[4,768,80,80]);self.assertEqual(dims(m.graph.output[2]),[4,1152,40,40])
 def test_layout_rewrite_only_branch(self):
  m=onnx.load(str(ROOT/'outputs/modelopt_concat_m1_20261028_v1/full_quality_qualified/graph/model.onnx'));n=layout_candidate(m)
  original={v.name:v.SerializeToString() for v in m.graph.node}
  changed=[v.name for v in n.graph.node if v.name in original and v.SerializeToString()!=original[v.name]]
  self.assertEqual(changed,['/model.23/cv3.0/cv3.0.0/cv3.0.0.0/conv/Conv']);self.assertEqual(len(n.graph.node),len(m.graph.node)+2)
  branch=next(v for v in n.graph.node if v.name=='P3EntryLayout_DequantizeLinear');old=next(v for v in m.graph.node if v.name=='/model.16/cv2/act/Mul_output_0_DequantizeLinear');self.assertEqual(list(branch.input[1:]),list(old.input[1:]))
 def test_tile_address_bijection_and_full_bytes(self):
  # Independent block oracle covers all source and destination16B words.
  import numpy as np
  source=np.arange(12*6400*2).reshape(12,6400,2)
  expected=source.transpose(1,0,2).reshape(6400,24)
  actual=np.full((6400,24),-1)
  for bx in range(200):
   for by in range(3):
    shared=np.empty((32,8),dtype=int)
    for t in range(256):shared[(t//2)%32,2*(t//64)+t%2]=source[by*4+t//64,bx*32+(t//2)%32,t%2]
    for t in range(256):actual[bx*32+t//8,by*8+t%8]=shared[t//8,t%8]
  np.testing.assert_array_equal(actual,expected)
 def test_shared_transaction_bank_model(self):
  for start in range(0,256,8):
   stores=[];loads=[]
   for t in range(start,start+8):
    stores += [(((t//2)%32*10+2*(t//64)+t%2)*4+j)%32 for j in range(4)]
    loads += [((t//8*10+t%8)*4+j)%32 for j in range(4)]
   self.assertEqual(len(set(stores)),32);self.assertEqual(len(set(loads)),32)

if __name__=='__main__':unittest.main()
