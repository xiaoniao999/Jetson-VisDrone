#!/usr/bin/env python3
"""Guard the actual accepted graph and prevent m.0 assumptions leaking into m.1."""
from pathlib import Path
from copy import deepcopy
import sys,tempfile,unittest
import numpy as np,onnx
from onnx import helper as h,numpy_helper as nh
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P/'tools'));import modelopt_concat_m1 as m
class Guards(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.original=onnx.load(str(P/'outputs/modelopt_concat_20261027_v1/full_quality_qualified/graph/model.onnx'))
 def changed(self):return deepcopy(self.original)
 def test_contract_and_own_scale(self):
  _,_,s=m.boundary(self.original);self.assertEqual(s,.085205078125);self.assertNotEqual(s,.07818603515625)
 def test_original_nodes_weights_and_m0_preserved(self):
  x=m.rewrite(self.original);old={n.name:n.SerializeToString() for n in self.original.graph.node};new={n.name:n.SerializeToString() for n in x.graph.node}
  for n in old.keys()-{m.CONCAT,m.QUANT}:self.assertEqual(old[n],new[n],n)
  self.assertEqual([v.SerializeToString() for v in self.original.graph.initializer],[v.SerializeToString() for v in x.graph.initializer])
  self.assertEqual(new['/model.2/m.0/ConcatQuantizePackPlugin'],old['/model.2/m.0/ConcatQuantizePackPlugin'])
 def test_axis_rejected(self):
  x=self.changed();c=next(n for n in x.graph.node if n.name==m.CONCAT);c.attribute[0].i=0
  with self.assertRaises(ValueError):m.boundary(x)
 def test_branch_order_rejected(self):
  x=self.changed();c=next(n for n in x.graph.node if n.name==m.CONCAT);v=list(c.input);del c.input[:];c.input.extend(v[::-1])
  with self.assertRaises(ValueError):m.boundary(x)
 def test_m0_scale_rejected(self):
  x=self.changed();q=next(n for n in x.graph.node if n.name==m.QUANT);v=next(v for v in x.graph.initializer if v.name==q.input[1]);v.CopyFrom(nh.from_array(np.array(.07818603515625,np.float16),v.name))
  with self.assertRaises(ValueError):m.boundary(x)
 def test_extra_concat_consumer_rejected(self):
  x=self.changed();c=next(n for n in x.graph.node if n.name==m.CONCAT);x.graph.node.append(h.make_node('Identity',[c.output[0]],['extra'],name='extra'))
  with self.assertRaises(ValueError):m.boundary(x)
 def test_shape_rejected(self):
  x=self.changed();v=next(v for v in x.graph.value_info if v.name==m.OUTPUT);v.type.tensor_type.shape.dim[1].dim_value=96
  with self.assertRaises(ValueError):m.boundary(x)
 def test_required_parent_plugin_rejected(self):
  x=self.changed();n=next(n for n in x.graph.node if n.op_type=='VisDroneConcatQuantizePack');n.op_type='Other'
  with self.assertRaises(ValueError):m.boundary(x)
 def test_wrong_parent_rejected_before_folder_creation(self):
  with tempfile.TemporaryDirectory() as folder:
   src=Path(folder)/'wrong.onnx';src.write_bytes(b'wrong');dest=Path(folder)/'output'
   with self.assertRaises(ValueError):m.derive(src,dest)
   self.assertFalse(dest.exists())
 def test_no_new_terminal_quantizer(self):
  x=m.rewrite(self.original);self.assertFalse(any(n.name=='/model.2/m.1/cv3/act/Mul_output_0_QuantizeLinear' for n in x.graph.node));self.assertEqual(m.OUTPUT,'/model.2/Concat_output_0_QuantizeLinear_Output')
 def test_kernel_only_scope_identity_scale_changes(self):
  old=(P/'tools/concat_pack/concat_quantize_pack.cu').read_text();new=(P/'tools/concat_pack_m1/concat_quantize_pack_m1.cu').read_text()
  expected=old.replace('model.2.m.0','model.2.m.1').replace('namespace visdrone_concat_pack','namespace visdrone_concat_pack_m1').replace('VisDroneConcatQuantizePack"','VisDroneConcatQuantizePackM1"').replace('constexpr float kScale = 0.07818603515625F;','constexpr float kScale = 0.085205078125F;')
  self.assertEqual(new,expected)
if __name__=='__main__':unittest.main()
