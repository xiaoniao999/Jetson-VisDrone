#!/usr/bin/env python3
"""Guard the one selected Concat, its scales, and the unchanged model compute."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import modelopt_concat as c


class ConcatGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = onnx.load(str(Path(__file__).resolve().parents[1] /
            'outputs/modelopt_stem_20261027_v1/candidate_graph/model.onnx'))
        assert c.sha(Path(__file__).resolve().parents[1] /
            'outputs/modelopt_stem_20261027_v1/candidate_graph/model.onnx') == c.PARENT_SHA

    def changed(self):
        m = deepcopy(self.original)
        return m, {n.name: n for n in m.graph.node}

    def test_both_variants_keep_all_initializers_and_other_nodes(self):
        before = {n.name: n.SerializeToString() for n in self.original.graph.node}
        for kind in ['commuted', 'packed']:
            m = c.rewrite(self.original, kind)
            onnx.checker.check_model(m)
            self.assertEqual([v.SerializeToString() for v in m.graph.initializer],
                             [v.SerializeToString() for v in self.original.graph.initializer])
            for n in m.graph.node:
                if n.name in before:
                    self.assertEqual(n.SerializeToString(), before[n.name])
            self.assertEqual({n.name for n in self.original.graph.node} - {n.name for n in m.graph.node}, {c.CONCAT, c.QUANT})

    def test_equal_concat_scale_used_without_sibling_scale_sharing(self):
        _, q, scale = c.boundary(self.original)
        self.assertEqual(scale, 0.07818603515625)
        m = c.rewrite(self.original, 'commuted')
        branch = [n for n in m.graph.node if 'concat_branch_' in n.name]
        self.assertEqual(len(branch), 2)
        self.assertTrue(all(list(n.input[1:]) == list(q.input[1:]) for n in branch))

    def test_packed_keeps_conv_quantization_and_original_residual_math(self):
        m = c.rewrite(self.original, 'packed')
        plugin = next(n for n in m.graph.node if n.op_type == c.PLUGIN)
        self.assertEqual(list(plugin.input), [c.BASE + 'm/m.1/Add_output_0', c.BASE + 'concat_branch_conv_q'])
        self.assertEqual(plugin.domain, c.DOMAIN)
        self.assertEqual(next(n for n in m.graph.node if n.name == c.BASE + 'concat_branch_conv_QuantizeLinear').op_type, 'QuantizeLinear')

    def test_channel_order_is_required(self):
        m, n = self.changed(); a, b = n[c.CONCAT].input; n[c.CONCAT].input[:] = [b, a]
        with self.assertRaisesRegex(ValueError, 'branch/order'):c.boundary(m)

    def test_concat_axis_is_required(self):
        m, n = self.changed(); n[c.CONCAT].attribute[0].i = 2
        with self.assertRaisesRegex(ValueError, 'axis'):c.boundary(m)

    def test_extra_float_concat_consumer_rejected(self):
        m, n = self.changed(); m.graph.node.append(h.make_node('Identity', list(n[c.CONCAT].output), ['extra'], name='extra'))
        with self.assertRaisesRegex(ValueError, 'consumer'):c.boundary(m)

    def test_extra_quantized_consumer_rejected(self):
        m, n = self.changed(); m.graph.node.append(h.make_node('Identity', list(n[c.QUANT].output), ['extra'], name='extra'))
        with self.assertRaisesRegex(ValueError, 'consumer'):c.boundary(m)

    def test_zero_scale_rejected(self):
        m, n = self.changed(); v = next(v for v in m.graph.initializer if v.name == n[c.QUANT].input[1]); v.CopyFrom(nh.from_array(np.array(0, np.float16), name=v.name))
        with self.assertRaisesRegex(ValueError, 'scale'):c.boundary(m)

    def test_asymmetric_zero_rejected(self):
        m, n = self.changed(); v = next(v for v in m.graph.initializer if v.name == n[c.QUANT].input[2]); v.CopyFrom(nh.from_array(np.array(1, np.int8), name=v.name))
        with self.assertRaisesRegex(ValueError, 'zero'):c.boundary(m)

    def test_downstream_scale_mismatch_rejected(self):
        m, n = self.changed(); dq = n[c.BASE + 'Concat_output_0_DequantizeLinear']; v = next(v for v in m.graph.initializer if v.name == dq.input[1]); v.CopyFrom(nh.from_array(np.array(.125, np.float16), name=v.name))
        with self.assertRaisesRegex(ValueError, 'DQ scale'):c.boundary(m)

    def test_shape_change_rejected(self):
        m, n = self.changed(); v = next(v for v in m.graph.value_info if v.name == n[c.CONCAT].input[0]); v.type.tensor_type.shape.dim[1].dim_value = 64
        with self.assertRaisesRegex(ValueError, 'type/shape'):c.boundary(m)

    def test_commutation_preserves_per_element_quantization_on_finite_halves(self):
        bits = np.arange(65536, dtype=np.uint16); a = bits.view(np.float16); a = a[np.isfinite(a)]
        a = np.tile(a, 2).reshape(2, -1); b = a[:, ::-1]
        scale = np.float32(c.boundary(self.original)[2])
        def quant(x):return np.rint(np.clip(x.astype(np.float32) / scale, -128, 127)).astype(np.int8)
        np.testing.assert_array_equal(quant(np.concatenate([a, b], axis=1)), np.concatenate([quant(a), quant(b)], axis=1))


if __name__ == '__main__':unittest.main()
