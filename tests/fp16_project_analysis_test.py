"""Guard analysis units, counter formulas and evidence integrity; no GPU timings."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from analyze_fp16_project import extended_telemetry, onnx_analysis, sha256, verify_manifest
from analyze_cuda_benchmark import parse_telemetry_line, parse_timezone


class AnalysisTests(unittest.TestCase):
    def test_offline_cores_are_zero_and_power_uses_instantaneous_field(self):
        line = ('10-19-2026 21:09:22 RAM 2000/7485MB CPU [100%@729,50%@1344,off] '
                'EMC_FREQ 25%@3199 GR3D_FREQ 90%@[917] cpu@56C/50C gpu@59C/51C '
                'VDD_IN 15000mW/10000mW/20000mW')
        extra = extended_telemetry(line)
        self.assertEqual(extra['cpu_util_percent'], 50.)
        self.assertEqual(extra['gpu_util_percent'], 90.)
        self.assertEqual(extra['ram_used_mb'], 2000.)
        observed = parse_telemetry_line(line, parse_timezone('+0800'))['values']
        self.assertEqual(observed['board_power_w'], 15.)
        self.assertEqual(observed['cpu_temperature_c'], 56.)
        self.assertEqual(observed['gpu_temperature_c'], 59.)

    def test_missing_or_impossible_utilization_fails(self):
        good = 'RAM 1/8MB CPU [1%@729] EMC_FREQ 25%@3199 GR3D_FREQ 90%@[917]'
        for bad in [good.replace('90%', '101%'), good.replace('1/8MB', '9/8MB'),
                    good.replace('1%@729', 'unknown'), good.replace('RAM', 'absent')]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                extended_telemetry(bad)

    def test_manifest_detects_modified_data_and_path_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / 'timings.csv'
            data.write_text('measured\n')
            manifest = root / 'artifact_sha256.json'
            manifest.write_text(json.dumps({'timings.csv': sha256(data)}))
            self.assertEqual(verify_manifest(root)['verified_files'], 1)
            data.write_text('changed\n')
            with self.assertRaisesRegex(ValueError, 'changed'):
                verify_manifest(root)
            manifest.write_text(json.dumps({'../outside': '0' * 64}))
            with self.assertRaisesRegex(ValueError, 'escapes'):
                verify_manifest(root)

    def test_onnx_grouped_conv_and_batched_matmul_count_two_flops_per_mac(self):
        import onnx
        from onnx import TensorProto, helper
        with tempfile.TemporaryDirectory() as temporary:
            # 1x4x5x5 -> grouped 3x3 convolution -> 1x6x3x3
            conv = helper.make_node('Conv', ['x', 'w'], ['y'], name='grouped', group=2, kernel_shape=[3, 3])
            matrix = helper.make_node('MatMul', ['a', 'b'], ['c'], name='batched')
            value = lambda n, s: helper.make_tensor_value_info(n, TensorProto.FLOAT, s)
            graph = helper.make_graph([conv, matrix], 'formulas',
                [value('x', [1, 4, 5, 5]), value('a', [2, 3, 4]), value('b', [2, 4, 5])],
                [value('y', [1, 6, 3, 3]), value('c', [2, 3, 5])],
                [helper.make_tensor('w', TensorProto.FLOAT, [6, 2, 3, 3], [0.] * 108)])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
            path = Path(temporary) / 'test.onnx'
            onnx.save(model, path)
            result = onnx_analysis(path)
            self.assertEqual(result['conv_matmul_flops'], 2 * 6 * 3 * 3 * 2 * 3 * 3 + 2 * 2 * 3 * 5 * 4)
            self.assertEqual(result['initializer_elements'], 108)
            self.assertEqual(result['initializer_bytes'], 432)


if __name__ == '__main__':
    unittest.main()
