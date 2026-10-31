"""Guard against silent branch loss, scale drift and incomplete timed scope."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import onnx
from onnx import helper
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from modelopt_m2 import derive

class M2GraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent=onnx.load(ROOT/'outputs/modelopt_m16_20261030_v1/graph/full_candidate.onnx')

    def test_weights_convolutions_and_scales_are_preserved(self):
        result,cases=derive(self.parent)
        self.assertEqual(len(cases),4)
        self.assertEqual([x.SerializeToString()for x in self.parent.graph.initializer],
                         [x.SerializeToString()for x in result.graph.initializer])
        self.assertEqual([x.SerializeToString()for x in self.parent.graph.node if x.op_type=='Conv'],
                         [x.SerializeToString()for x in result.graph.node if x.op_type=='Conv'])
        self.assertEqual([c['concat']for c in cases],[0,1,0,1])
        self.assertTrue(all(c['finite_raw_bound']<65504 for c in cases))
        onnx.checker.check_model(result)

    def test_extra_add_consumer_is_rejected(self):
        m=deepcopy(self.parent)
        m.graph.node.append(helper.make_node('Identity',['/model.2/m.0/m/m.1/Add_output_0'],['extra'],name='extra'))
        with self.assertRaises(AssertionError):derive(m)

    def test_extra_layout_consumer_is_rejected(self):
        m=deepcopy(self.parent)
        m.graph.node.append(helper.make_node('Identity',['fp16_layout_m0m0_cv2_hwc8'],['extra'],name='extra'))
        with self.assertRaises(AssertionError):derive(m)

    def test_shared_skip_dequantization_is_retained(self):
        result,_=derive(self.parent)
        names={n.name for n in result.graph.node}
        self.assertIn('/model.2/m.0/cv1/act/Mul_output_0_DequantizeLinear',names)
        self.assertIn('/model.2/m.1/m/m.0/Add_output_0_DequantizeLinear',names)

    def test_saved_scope_contains_full_producer_and_consumer(self):
        r=ROOT/'outputs/modelopt_m2_20261031_v1/graphs'
        graphs=[onnx.load(r/f'neighborhood_{label}.onnx')for label in ['reference','candidate']]
        convs=[[n.name for n in m.graph.node if n.op_type=='Conv']for m in graphs]
        self.assertEqual(convs[0],convs[1]);self.assertEqual(len(convs[0]),19)
        self.assertIn('/model.0/conv/Conv',convs[0]);self.assertIn('/model.3/conv/Conv',convs[0])

if __name__=='__main__':unittest.main()
