"""Safety regressions for frozen-scale interventions, not GPU or AP evidence."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
import onnx
from onnx import helper as h,numpy_helper as nh,TensorProto as T
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_quantization_analysis import bypass,pair_index


def fixture():
    nodes=[h.make_node('QuantizeLinear',['images_cast_to_fp16','scale_q','zero_q'],['q'],name='input_Q'),
           h.make_node('DequantizeLinear',['q','scale_dq','zero_dq'],['dq'],name='input_DQ'),
           h.make_node('Identity',['dq'],['a'],name='/model.1/Identity'),
           h.make_node('Identity',['dq'],['b'],name='/model.2/Identity'),
           h.make_node('Add',['a','b'],['out'],name='/model.3/Add')]
    init=[nh.from_array(np.array(.1,np.float32),'scale_q'),nh.from_array(np.array(.1,np.float32),'scale_dq'),
          nh.from_array(np.array(0,np.int8),'zero_q'),nh.from_array(np.array(0,np.int8),'zero_dq')]
    graph=h.make_graph(nodes,'shared',[h.make_tensor_value_info('images_cast_to_fp16',T.FLOAT,[1])],
          [h.make_tensor_value_info('out',T.FLOAT,[1])],init)
    return h.make_model(graph,opset_imports=[h.make_opsetid('',19)])


class FrozenAblationTests(unittest.TestCase):
    def test_shared_consumer_bypass_is_explicit_and_source_is_unchanged(self):
        model=fixture();before=model.SerializeToString()
        candidate,change=bypass(model,{'input_Q'})
        self.assertEqual(model.SerializeToString(),before)
        self.assertEqual(len(change['removed_pairs'][0]['consumers']),2)
        self.assertEqual([n.input[0] for n in candidate.graph.node[:2]],['images_cast_to_fp16']*2)
        self.assertEqual(change['remaining_q_pairs'],0)

    def test_unequal_q_dq_scales_are_rejected_even_with_matching_shapes(self):
        model=fixture();model.graph.initializer[1].CopyFrom(nh.from_array(np.array(.2,np.float32),'scale_dq'))
        with self.assertRaisesRegex(ValueError,'values differ'):pair_index(model)

    def test_zero_intervention_preserves_retained_parameters(self):
        model=fixture();candidate,change=bypass(model,set())
        self.assertEqual(candidate.SerializeToString(),model.SerializeToString())
        self.assertFalse(change['recalibrated'])

    def test_unknown_selection_is_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError,'Unknown Q'):bypass(fixture(),{'typo'})

    def test_exposed_quantized_outputs_cannot_be_silently_rewired(self):
        model=fixture();model.graph.output.append(h.make_tensor_value_info('dq',T.FLOAT,[1]))
        with self.assertRaisesRegex(ValueError,'externally exposed'):bypass(model,{'input_Q'})


if __name__=='__main__':unittest.main(verbosity=2)
