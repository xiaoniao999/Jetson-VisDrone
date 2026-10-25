#!/usr/bin/env python3
"""Offline safety checks; these do not constitute Jetson GPU acceptance."""
import importlib.util
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('gpu_check', ROOT / 'tools/check_jetson_gpu_python.py')
gpu_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu_check)
support_spec = importlib.util.spec_from_file_location('install_support', ROOT / 'tools/jetson_gpu_install_support.py')
install_support = importlib.util.module_from_spec(support_spec)
support_spec.loader.exec_module(install_support)
CONTRACT = json.loads((ROOT / 'tools/jetson_gpu_python.json').read_text())


class GpuEnvironmentTest(unittest.TestCase):
    def test_default_plan_is_read_only_without_python_packages(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / 'uncreated'
            result = subprocess.run(['bash', str(ROOT / 'tools/setup_jetson_gpu_python.sh')],
                env=dict(os.environ, JETSON_GPU_VENV_DIR=str(target)),
                text=True, capture_output=True, check=True)
            self.assertIn('four_image_validated_configuration_performance_pending', result.stdout)
            self.assertIn(str(target), result.stdout)
            self.assertEqual(list(Path(temporary).iterdir()), [])

    @unittest.skipIf(platform.machine() == 'aarch64', 'Host rejection applies to non-ARM hosts')
    def test_install_on_wrong_host_stops_before_creating_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / 'uncreated'
            result = subprocess.run(['bash', str(ROOT / 'tools/setup_jetson_gpu_python.sh'), '--install'],
                env=dict(os.environ, JETSON_GPU_VENV_DIR=str(target)), text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_cpu_fallback_is_rejected(self):
        fake_torch = SimpleNamespace(__version__=CONTRACT['packages']['torch'],
            version=SimpleNamespace(cuda='13.0'),
            backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 90000)),
            cuda=SimpleNamespace(is_available=lambda: False))
        fake_vision = SimpleNamespace(__version__=CONTRACT['packages']['torchvision'])
        report = dict(passed=False, checks=[])
        with patch.dict(sys.modules, torch=fake_torch, torchvision=fake_vision):
            with self.assertRaisesRegex(RuntimeError, 'CPU fallback cannot pass'):
                gpu_check.run(report, CONTRACT)
        self.assertFalse(report['passed'])
        self.assertEqual(report['checks'], [])

    def test_failed_kernel_keeps_failed_report_and_nonzero_status(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'result.json'
            with patch.object(sys, 'argv', ['check', '--output', str(output)]), \
                 patch.object(gpu_check, 'run', side_effect=RuntimeError('no kernel image')), \
                 redirect_stderr(io.StringIO()):
                self.assertEqual(gpu_check.main(), 1)
            report = json.loads(output.read_text())
            self.assertFalse(report['passed'])
            self.assertIn('no kernel image', report['error'])

    def test_prior_evidence_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'result.json'
            output.write_text('prior evidence')
            with patch.object(sys, 'argv', ['check', '--output', str(output)]), \
                 patch.object(gpu_check, 'run') as run, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    gpu_check.main()
            self.assertEqual(error.exception.code, 2)
            run.assert_not_called()
            self.assertEqual(output.read_text(), 'prior evidence')


class MirrorTest(unittest.TestCase):
    def response(self, content):
        response = io.BytesIO(content)
        response.status = 206
        return response

    def index(self, sha=install_support.PROBE_SHA256):
        return self.response(f'<a href="../packages/{install_support.PROBE_FILENAME}#sha256={sha}">wheel</a>'.encode())

    def test_unmatched_official_hash_is_rejected_before_download(self):
        with patch.object(install_support, 'urlopen', return_value=self.index('0'*64)) as request:
            result = install_support.probe('fake', 'https://example.test/simple')
        self.assertFalse(result['passed'])
        self.assertIn('official SHA256', result['error'])
        self.assertEqual(request.call_count, 1)

    def test_ignored_range_response_is_still_bounded(self):
        body = self.response(b'PK\x03\x04' + b'x'*(3*install_support.PROBE_BYTES))
        with patch.object(install_support, 'urlopen', side_effect=[self.index(), body]):
            result = install_support.probe('fake', 'https://example.test/simple')
        self.assertTrue(result['passed'])
        self.assertEqual(result['sample_bytes'], install_support.PROBE_BYTES)
        self.assertEqual(result['index_sha256'], install_support.PROBE_SHA256)

    def test_non_wheel_response_is_rejected(self):
        with patch.object(install_support, 'urlopen', side_effect=[self.index(), self.response(b'html' * 20000)]):
            result = install_support.probe('fake', 'https://example.test/simple')
        self.assertFalse(result['passed'])

    def test_fastest_valid_source_and_all_failed(self):
        results = [dict(passed=False, bytes_per_second=999999999),
                   dict(passed=True, bytes_per_second=100), dict(passed=True, bytes_per_second=10000)]
        self.assertIs(install_support.fastest(results), results[2])
        with self.assertRaisesRegex(RuntimeError, 'All download routes failed'):
            install_support.fastest(results[:1])


class ResumeTest(unittest.TestCase):
    def fixture(self, temporary, make_venv=False):
        root = Path(temporary) / 'project'
        tools = root / 'tools'
        tools.mkdir(parents=True)
        (tools / 'jetson_gpu_python.json').write_text(json.dumps(CONTRACT))
        previous = root / 'outputs/jetson_gpu_python_original'
        previous.mkdir(parents=True)
        (previous / 'jetson_gpu_python.json').write_text(json.dumps(CONTRACT))
        for name in ('setup_jetson_gpu_python.sh', 'constraints.txt', 'gpu_wheels.txt'):
            (previous / name).write_text('original evidence')
        venv = Path(temporary) / 'venv'
        if make_venv:
            subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(venv)], check=True,
                           capture_output=True, text=True)
        return root, venv, previous

    def test_changed_contract_and_completed_install_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, venv, previous = self.fixture(temporary)
            changed = json.loads(json.dumps(CONTRACT))
            changed['packages']['torch'] = '2.14.0+cpu'
            (previous / 'jetson_gpu_python.json').write_text(json.dumps(changed))
            with self.assertRaisesRegex(RuntimeError, 'changed installation contract'):
                install_support.validate_resume(root, venv, previous)
            (previous / 'ENVIRONMENT_READY.txt').write_text('PASS')
            with self.assertRaisesRegex(RuntimeError, 'already completed'):
                install_support.validate_resume(root, venv, previous)

    @unittest.skipUnless(sys.version_info[:2] == (3, 12), 'Target interpreter is Python 3.12')
    def test_reuse_real_isolated_venv_and_reject_concurrent_pip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, venv, previous = self.fixture(temporary, make_venv=True)
            result = install_support.validate_resume(root, venv, previous)
            self.assertTrue(result['contract_unchanged'])
            self.assertEqual(result['venv'], str(venv))
            command = Path(temporary) / 'fake_cmdline'
            command.write_bytes(str(venv / 'bin/python').encode() + b'\0-m\0pip\0install\0')
            with patch.object(Path, 'glob', return_value=[command]):
                with self.assertRaisesRegex(RuntimeError, 'old pip install is still running'):
                    install_support.validate_resume(root, venv, previous)


if __name__ == '__main__':
    unittest.main()
