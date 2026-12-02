#!/usr/bin/env python3
"""Synthetic schema tests, not a model/accuracy/GPU test."""
import ast
from pathlib import Path
import sys
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from visdrone_contract import CLASSES, INPUT_SHAPE, OUTPUT_SHAPE, check_names, check_onnx
from image_detection_reference import compare_detections


class ContractTests(unittest.TestCase):
    def test_names_and_cpp_contract(self):
        check_names(dict(enumerate(CLASSES)))
        check_names({str(i): name for i, name in enumerate(CLASSES)})
        for names in [list(reversed(CLASSES)), ['person'] * 80, CLASSES[:-1]]:
            with self.assertRaises(ValueError):
                check_names(names)
        text = (Path(__file__).resolve().parents[1] / 'src/yolo_postprocess.hpp').read_text()
        import re
        body = re.search(r'kClassNames = \{(.*?)\};', text, re.S).group(1)
        self.assertEqual(ast.literal_eval('[' + body + ']'), list(CLASSES))
        self.assertIn('kClassCount = 11;', text)

    def test_onnx_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'synthetic.onnx'

            def write(shape=OUTPUT_SHAPE, names=CLASSES, dtype=TensorProto.FLOAT):
                # A schema-only stub; never submitted to an inference backend.
                graph = helper.make_graph([helper.make_node('Identity', ['images'], ['output0'])],
                                          'schema_test',
                                          [helper.make_tensor_value_info('images', TensorProto.FLOAT, INPUT_SHAPE)],
                                          [helper.make_tensor_value_info('output0', dtype, shape)])
                model = helper.make_model(graph)
                helper.set_model_props(model, {'names': repr(dict(enumerate(names)))})
                onnx.save(model, path)

            write()
            self.assertEqual(check_onnx(path)['output'], list(OUTPUT_SHAPE))
            for shape in [(1, 84, 8400), (1, 14, 8400), (1, 300, 6),
                          (1, 8400, 15), (2, 15, 8400)]:
                write(shape)
                with self.assertRaises(ValueError):
                    check_onnx(path)
            write(names=list(reversed(CLASSES)))
            with self.assertRaises(ValueError):
                check_onnx(path)
            write(dtype=TensorProto.FLOAT16)
            with self.assertRaises(ValueError):
                check_onnx(path)

    def test_comparator_rejects_non_visdrone_class(self):
        reference = dict(width=640, height=640, resized=[640, 640], padding=[0]*4,
                         scale=1, detections=[])
        actual = dict(reference, detections=[dict(class_id=11, confidence=.9, box=[0, 0, 10, 10])])
        with self.assertRaises(ValueError):
            compare_detections(reference, actual)


if __name__ == '__main__':
    unittest.main()
