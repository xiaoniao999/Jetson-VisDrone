"""Budget accounting guards: no node-count, prefix or opaque-region shortcuts."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from modelopt_precision_budget import native_budget, pareto, quality, summarize


class PrecisionBudgetTests(unittest.TestCase):
    def test_macs_are_weighted_instead_of_layers(self):
        s = summarize([dict(macs=99, state='int8'), dict(macs=1, state='fp16')], 'state')
        self.assertEqual(s['fraction_by_status']['int8'], .99)
        self.assertEqual(s['counts_by_status']['int8'], 1)

    def test_metadata_prefix_does_not_attribute_a_different_conv(self):
        layer = dict(Name='fused', LayerType='CaskConvolution',
                     Metadata='[ONNX Layer: /model.1/Conv_1]',
                     Inputs=[{'Format/Datatype': 'Int8'}], Weights={'Type': 'Int8'})
        result = native_budget([layer], [dict(name='/model.1/Conv', operator='Conv', macs=10)])
        self.assertEqual(result['summary']['macs_by_status'], {'unattributed': 10})

    def test_opaque_fusion_and_duplicate_mapping_do_not_become_int8(self):
        layer = dict(Name='opaque', LayerType='ForeignNode', Metadata='[ONNX Layer: c]',
                     Inputs=[{'Format/Datatype': 'Int8'}], Weights={'Type': 'Int8'})
        rows = [dict(name='c', operator='Conv', macs=10)]
        self.assertEqual(native_budget([layer], rows)['compute'][0]['native_status'], 'opaque_or_mixed')
        self.assertEqual(native_budget([layer, layer], rows)['compute'][0]['native_status'], 'ambiguous_multiple_layers')

    def test_output_int8_alone_does_not_claim_int8_compute(self):
        layer = dict(Name='conv', LayerType='CaskConvolution', Metadata='[ONNX Layer: c]',
                     Inputs=[{'Format/Datatype': 'Half'}], Outputs=[{'Format/Datatype': 'Int8'}],
                     Weights={'Type': 'Half'})
        result = native_budget([layer], [dict(name='c', operator='Conv', macs=10)])
        self.assertEqual(result['summary']['macs_by_status'], {'fp16_input_weight_formats': 10})

    def test_quality_gate_cannot_be_replaced_by_aggregate_ap(self):
        ref = dict(AP=.285, AP50=.48, per_class={'1': dict(name='person', AP=.3)})
        candidate = dict(AP=.284, AP50=.479, per_class={'1': dict(name='person', AP=.27)})
        self.assertFalse(quality(candidate, ref)['all_quality_targets_pass'])

    def test_pareto_retains_quality_cost_tradeoffs(self):
        rows = [dict(label='a', AP=.281, lost_eligible_macs=100),
                dict(label='b', AP=.280, lost_eligible_macs=10),
                dict(label='c', AP=.279, lost_eligible_macs=100)]
        self.assertEqual(pareto(rows), ['a', 'b'])

    def test_weight_qdq_alone_is_not_full_int8_eligibility(self):
        import numpy as np
        from onnx import helper as h, numpy_helper as nh, TensorProto as T
        from modelopt_precision_budget import static_budget
        graph = h.make_graph([
            h.make_node('DequantizeLinear', ['w8', 's', 'z'], ['w']),
            h.make_node('Conv', ['x', 'w'], ['y'], name='conv')], 'weight_only',
            [h.make_tensor_value_info('x', T.FLOAT, [1, 1, 1, 1])],
            [h.make_tensor_value_info('y', T.FLOAT, [1, 1, 1, 1])],
            [nh.from_array(np.ones((1, 1, 1, 1), np.int8), 'w8'),
             nh.from_array(np.array(.1, np.float32), 's'),
             nh.from_array(np.array(0, np.int8), 'z')])
        result = static_budget(h.make_model(graph), [dict(name='conv', operator='Conv', macs=1)])
        self.assertEqual(result['summary']['macs_by_status'], {'not_explicit_two_input_int8': 1})


if __name__ == '__main__':
    unittest.main(verbosity=2)
