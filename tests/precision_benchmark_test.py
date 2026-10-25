"""Synthetic ABBA evidence only; these tests provide no TensorRT/GPU evidence."""
import argparse
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cuda_benchmark_analysis_test as fixture
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import precision_benchmark as benchmark
from trt_quality import layer_summary, read_json
from visdrone_contract import sha256, write_json


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'result'
        with patch.object(fixture, 'ORDER', ('cuda',) * 4):
            fixture.fixture(self.root)
        device = read_json(self.root / 'device.json')
        gate = dict(version=1, full_quality_passed=True, splits=['val', 'test-dev'],
            engine_sha256={'fp32': 'a'*64, 'fp16': 'b'*64}, runner_sha256='c'*64,
            onnx_sha256='d'*64, device=device)
        write_json(self.root / 'quality_gate.json', gate)
        (self.root / 'CMakeCache.txt').write_text((self.root / 'build_configuration.txt').read_text())
        write_json(self.root / 'reference.json', dict(cases=[dict(name=n, image_sha256='e'*64) for n in benchmark.CASES]))
        write_json(self.root / 'input_checks.json', dict(passed=True,
            max_abs_difference={p: {n: 0.0 for n in benchmark.CASES} for p in ('fp32', 'fp16')}))
        plan = read_json(self.root / 'plan.json')
        plan.update(order=list(benchmark.ORDER), preprocess_backend='cuda')
        plan['rounds'] = [dict(id=f'{i:02}_{p}', path=f'{i:02}_{p}', backend='cuda', precision=p)
                          for i, p in enumerate(benchmark.ORDER, 1)]
        write_json(self.root / 'plan.json', plan)
        assets = {'/board/runner': 'c'*64, '/board/fp32.engine': 'a'*64, '/board/fp16.engine': 'b'*64,
                  **{f'/board/{n}.png': 'e'*64 for n in benchmark.CASES}}
        for name in ('assets_before.json', 'assets_after.json'):
            write_json(self.root / name, assets)
        for i, p in enumerate(benchmark.ORDER, 1):
            directory = self.root / f'{i:02}_{p}'
            (self.root / f'{i:02}_cuda').rename(directory)
            write_json(directory / 'command.json', ['/board/runner', f'/board/{p}.engine', '/board/output/session',
                *[f'/board/{n}.png' for n in benchmark.CASES], '--preprocess', 'cuda', '--warmup', '50', '--repeat', '100', '--benchmark'])
        for p in ('fp32', 'fp16'):
            root = self.root / 'engines' / p
            root.mkdir(parents=True)
            command = ['trtexec', '--noTF32', '--profilingVerbosity=detailed']
            if p == 'fp16':
                command += ['--fp16', '--inputIOFormats=fp32:chw', '--outputIOFormats=fp32:chw']
            write_json(root / 'command.json', command)
            write_json(root / 'layers.json', {'Layers': [dict(Inputs=[{'Format/Datatype': 'Half' if p == 'fp16' else 'Float'}])]})
            (root / 'build.log').write_text('SIMULATED; not a GPU build')
            record = dict(engine_file='model.engine', engine_sha256=gate['engine_sha256'][p],
                onnx_sha256=gate['onnx_sha256'], device=device, command=command,
                build_profile=benchmark.PROFILES[p], tf32_enabled=False,
                inspection=layer_summary(root / 'layers.json'), evidence_sha256={
                    n: sha256(root / n) for n in ('command.json', 'layers.json', 'build.log')})
            write_json(root / 'engine.json', record)
            (root / 'ENGINE_COMPLETE.txt').write_text('PASS: simulated fixture')
        self.seal()

    def seal(self):
        write_json(self.root / 'artifact_sha256.json', {str(p.relative_to(self.root)): sha256(p)
            for p in self.root.rglob('*') if p.is_file() and p.name != 'artifact_sha256.json'})

    def audit(self):
        benchmark.audit(argparse.Namespace(result=self.root))

    def test_1600_cuda_requests_grouped_by_precision_and_replayable(self):
        self.audit()
        summary = read_json(self.root / 'performance_summary.json')
        self.assertEqual(summary['request_mean_reduction_percent'], 0)
        self.assertEqual(sum(p['requests'] for p in summary['precisions'].values()), 1600)
        self.assertTrue(all(r['backend'] == 'cuda' for r in summary['rounds']))
        self.assertEqual([r['precision'] for r in summary['rounds']], list(benchmark.ORDER))
        self.assertEqual(list(summary['measured_environment']['groups']),['fp32','fp16'])
        report=(self.root/'performance_report.md').read_text()
        for field in ('CPU °C min/mean/max','GPU °C min/mean/max','Board W min/mean/max','Power mode'):
            self.assertIn(field,report)
        self.audit()  # Portable host re-audit also works after completion.

    def test_changed_raw_timing_bytes_are_rejected(self):
        path = self.root / '01_fp32/session/timings.csv'
        path.write_text(path.read_text().replace('9.4', '8.4'))
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            self.audit()
        self.assertFalse((self.root / 'PERFORMANCE_COMPLETE.txt').exists())

    def test_wrong_engine_command_even_with_resealed_files_is_rejected(self):
        path = self.root / '02_fp16/command.json'
        command = read_json(path)
        command[1] = '/board/fp32.engine'
        write_json(path, command)
        self.seal()
        with self.assertRaisesRegex(ValueError, 'wrong runner or engine'):
            self.audit()

    def test_input_failure_is_rejected(self):
        path = self.root / 'input_checks.json'
        value = read_json(path)
        value['max_abs_difference']['fp16']['scene'] = 0.2
        write_json(path, value)
        self.seal()
        with self.assertRaisesRegex(ValueError, 'GPU input'):
            self.audit()

    def test_wrong_order_is_rejected(self):
        path = self.root / 'plan.json'
        value = read_json(path)
        value['order'] = ['fp32', 'fp32', 'fp16', 'fp16']
        write_json(path, value)
        self.seal()
        with self.assertRaisesRegex(ValueError, 'ABBA plan'):
            self.audit()

    def test_wrong_build_architecture_is_rejected(self):
        path = self.root / 'CMakeCache.txt'
        path.write_text(path.read_text().replace('STRING=87', 'STRING=86'))
        self.seal()
        with self.assertRaisesRegex(ValueError, 'exact device architecture'):
            self.audit()

    def test_unsynchronized_board_clock_rejected_before_execution(self):
        path = self.root / 'quality_gate.json'
        value = read_json(path)
        value['created_utc'] = '2026-10-19T00:00:00+00:00'
        write_json(path, value)
        with patch.object(benchmark.time, 'time', return_value=10), self.assertRaisesRegex(ValueError, 'Board clock'):
            benchmark.collect(argparse.Namespace(quality_gate=path))


if __name__ == '__main__':
    unittest.main()
