#!/usr/bin/env python3
"""Static artifact guards; synthetic graphs are not GPU or quantizer acceptance."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_int8_prepare import inspect_graph, new_directory, restore_class_metadata
from visdrone_contract import CLASSES


def fixture(path, *, zero_dtype=np.int8, scale=0.1, axis=0, output_shape=(1, 15, 8400)):
    tensors = [nh.from_array(np.array(scale, dtype=np.float32), 's'),
               nh.from_array(np.array(0, dtype=zero_dtype), 'z'),
               nh.from_array(np.full((2, 3, 1, 1), 1, dtype=np.int8), 'w'),
               nh.from_array(np.array([.1, .2], dtype=np.float32), 'ws'),
               nh.from_array(np.zeros(2, dtype=np.int8), 'wz')]
    nodes = [h.make_node('QuantizeLinear', ['images', 's', 'z'], ['qi'], name='input_q'),
             h.make_node('DequantizeLinear', ['qi', 's', 'z'], ['di'], name='input_dq'),
             h.make_node('DequantizeLinear', ['w', 'ws', 'wz'], ['dw'], axis=axis, name='weight_dq'),
             h.make_node('Conv', ['di', 'dw'], ['unused_conv'], name='conv'),
             h.make_node('Constant', [], ['output0'], value=nh.from_array(np.zeros(output_shape, np.float32)))]
    graph = h.make_graph(nodes, 'synthetic',
                         [h.make_tensor_value_info('images', onnx.TensorProto.FLOAT, [1, 3, 640, 640])],
                         [h.make_tensor_value_info('output0', onnx.TensorProto.FLOAT, output_shape)],
                         initializer=tensors)
    model = h.make_model(graph, opset_imports=[h.make_opsetid('', 19)])
    h.set_model_props(model, {'names': str(dict(enumerate(CLASSES)))})
    onnx.save(model, path)


class ArtifactGuards(unittest.TestCase):
    def check_fixture(self, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.onnx'
            fixture(path, **kwargs)
            return inspect_graph(path)

    def test_valid_static_qdq_is_not_engine_or_quality_acceptance(self):
        report = self.check_fixture()
        self.assertEqual(report['quantized_conv_weights'], ['conv'])
        self.assertFalse(report['engine_built'])
        self.assertFalse(report['quality_accepted'])
        self.assertFalse(report['performance_measured'])

    def test_unsigned_activation_zero_point_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'signed INT8'):
            self.check_fixture(zero_dtype=np.uint8)

    def test_bad_scales_are_rejected(self):
        for scale in [0., -1., float('nan'), float('inf')]:
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, 'Invalid quantization scale'):
                self.check_fixture(scale=scale)

    def test_wrong_weight_channel_axis_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'per-output-channel'):
            self.check_fixture(axis=1)

    def test_wrong_head_contract_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Expected FP32'):
            self.check_fixture(output_shape=(1, 300, 6))

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            marker = path/'old.log'
            marker.write_text('old evidence')
            with self.assertRaises(FileExistsError):
                new_directory(path)
            self.assertEqual(list(path.iterdir()), [marker])
            self.assertEqual(marker.read_text(), 'old evidence')

    def test_missing_class_metadata_restored_without_graph_or_scale_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); base=root/'base.onnx'; raw=root/'raw.onnx'; final=root/'final.onnx'
            fixture(base)
            model=onnx.load(base)
            model.ClearField('metadata_props')
            before=model.graph.SerializeToString()
            onnx.save(model,raw)
            raw_bytes=raw.read_bytes(); base_bytes=base.read_bytes()
            result=restore_class_metadata(raw,base,final)
            self.assertEqual(onnx.load(final).graph.SerializeToString(),before)
            self.assertEqual(raw.read_bytes(),raw_bytes)
            self.assertEqual(base.read_bytes(),base_bytes)
            self.assertFalse(result['computation_and_scales_changed'])
            inspect_graph(final)


if __name__ == '__main__':
    unittest.main(verbosity=2)
