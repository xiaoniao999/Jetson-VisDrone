"""Host shell orchestration simulation; no SSH connection or GPU execution."""
import json
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import trt_quality_full_runner_test as full_fixture

PROJECT = full_fixture.PROJECT


class SmokeRunnerTests(unittest.TestCase):
    def setUp(self):
        fixture = full_fixture.FullRunnerTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root, self.env, self.calls = fixture.root, fixture.env, fixture.calls
        self.script = self.root / 'tools/run_trt_fp16_smoke.sh'
        shutil.copy2(PROJECT / 'tools/run_trt_fp16_smoke.sh', self.script)
        python = self.root / 'bin/host-python'
        python.write_text('#!/bin/sh\nif [ "$1" = - ]; then cat >/dev/null; fi\necho "MOCK host validation"\n')
        python.chmod(0o755)
        self.env['PYTHON'] = str(python)
        self.env['JETSON_QUALITY_IMAGES_BATCH'] = 'old-images'

    def invoke(self, reuse_engine=False, **updates):
        return subprocess.run(['bash', str(self.script)] + (['--reuse-engine'] if reuse_engine else []) + ['fixture@board', 'test-batch'],
            env=dict(self.env, **updates), text=True, capture_output=True)

    def build_command(self, reuse_engine=False):
        run = self.invoke(reuse_engine=reuse_engine)
        self.assertEqual(run.returncode, 0, run.stderr)
        calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
        command = next(c[-1] for c in reversed(calls) if c[0] == 'ssh' and '--precision fp16' in c[-1])
        return command.replace("cd '/tmp/board-project'", f"cd '{self.root}'")

    def test_single_connection_and_parent_stdin_survives(self):
        run = subprocess.run(['bash'], input=f'bash "{self.script}" fixture@board test-batch\necho PARENT_ALIVE\n',
            env=self.env, text=True, capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('PARENT_ALIVE', run.stdout)
        for i in range(1, 6):
            self.assertIn(f'[{i}/5]', run.stdout)
        calls = [json.loads(line) for line in self.calls.read_text().splitlines()]
        ssh = [c for c in calls if c[0] == 'ssh']
        copies = [c for c in calls if c[0] == 'rsync']
        self.assertEqual(len(ssh), 4)
        self.assertEqual(len(copies), 3)
        self.assertTrue(all('-n' in c for c in ssh))
        self.assertEqual(sum('-M' in c for c in ssh), 1)
        master = next(c for c in ssh if '-M' in c)
        socket = master[master.index('-S') + 1]
        self.assertTrue(all(socket in c for c in ssh))
        self.assertTrue(all(any(socket in arg for arg in c) for c in copies))
        self.assertTrue(all(not any('ssh -n' in arg for arg in c) for c in copies))
        build = next(c[-1] for c in ssh if '--precision fp16' in c[-1])
        self.assertIn('outputs/old-images/images/', build)
        self.assertIn('--limit 8', build)
        self.assertIn('-DCMAKE_CUDA_ARCHITECTURES:STRING="$architecture"', build)
        self.assertNotIn('--smoke-gate', build)
        self.assertEqual(subprocess.run(['bash', '-n'], input=build, text=True, capture_output=True).returncode, 0)
        probe = self.root / 'build-jetson/cuda_device_info'
        probe.parent.mkdir()
        probe.write_text('#!/bin/sh\necho \'{"cuda_architecture":"87"}\'\n')
        probe.chmod(0o755)
        line = next(line for line in build.splitlines() if line.startswith('architecture='))
        check = subprocess.run(['bash', '-c', line + '\n[[ "$architecture" == 87 ]]'],
            cwd=self.root, text=True, capture_output=True)
        self.assertEqual(check.returncode, 0, check.stderr)

    def test_existing_remote_outputs_stop_before_upload(self):
        run = self.invoke(REMOTE_EXISTS='1')
        self.assertEqual(run.returncode, 3)
        self.assertFalse(any(json.loads(line)[0] == 'rsync' for line in self.calls.read_text().splitlines()))

    def test_master_failure_stops_before_upload(self):
        run = self.invoke(MASTER_FAIL='1')
        self.assertEqual(run.returncode, 255)
        self.assertIn('FAIL at line', run.stderr)
        self.assertFalse(any(json.loads(line)[0] == 'rsync' for line in self.calls.read_text().splitlines()))

    @unittest.skipUnless(shutil.which('cmake'), 'CMake is needed for the actual cache-type regression')
    def test_real_cmake_typed_argument_repairs_uninitialized_cache(self):
        (self.root / 'CMakeLists.txt').write_text('cmake_minimum_required(VERSION 3.18)\nproject(CacheFixture NONE)\n')
        build = self.root / 'build-jetson'
        subprocess.run(['cmake', '-S', str(self.root), '-B', str(build),
            '-DCMAKE_CUDA_ARCHITECTURES:STRING=87'], check=True, capture_output=True)
        subprocess.run(['cmake', '-S', str(self.root), '-B', str(build),
            '-DCMAKE_CUDA_ARCHITECTURES=87'], check=True, capture_output=True)
        self.assertIn('CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=87\n', (build/'CMakeCache.txt').read_text())
        payload = self.build_command()
        configure = re.search(r'cmake -S .*?(?=\ncmake --build)', payload, re.S).group()
        run = subprocess.run(['bash', '-c', 'architecture=87\n' + configure], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn('CMAKE_CUDA_ARCHITECTURES:STRING=87\n', (build/'CMakeCache.txt').read_text())

    def execute_recovery_fixture(self, reject_engine=False):
        payload = self.build_command(reuse_engine=True)
        build = self.root / 'build-jetson'; build.mkdir()
        (build/'CMakeCache.txt').write_text('CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=87\n')
        probe = build/'cuda_device_info'
        probe.write_text('#!/bin/sh\necho \'{"cuda_architecture":"87"}\'\n');probe.chmod(0o755)
        cmake = self.root/'bin/cmake'
        cmake.write_text('#!/bin/sh\nif [ "$1" != --build ]; then printf "CMAKE_CUDA_ARCHITECTURES:STRING=87\\n" > build-jetson/CMakeCache.txt; fi\n')
        cmake.chmod(0o755)
        python = self.root/'bin/python3'
        python.write_text(f'''#!{sys.executable}
import os,sys
from pathlib import Path
if sys.argv[1] == '-c':
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
if sys.argv[1] == '-':
    sys.stdin.read()
    Path('engine_checked.txt').write_text('fixture validation only')
    raise SystemExit(1 if os.environ.get('REJECT_REUSE') == '1' else 0)
if 'build' in sys.argv:
    Path('unexpected_engine_build.txt').write_text('FAIL')
    raise SystemExit(99)
with Path('fixture_exports.txt').open('a') as stream:
    stream.write(' '.join(sys.argv[1:])+'\\n')
''')
        python.chmod(0o755)
        return subprocess.run(['bash','-c',payload],cwd=self.root,
            env=dict(self.env,REJECT_REUSE='1' if reject_engine else '0'),text=True,capture_output=True)

    def test_recovery_reuses_engine_and_exports_two_subsets_without_rebuilding_it(self):
        run = self.execute_recovery_fixture()
        self.assertEqual(run.returncode,0,run.stderr)
        self.assertTrue((self.root/'engine_checked.txt').exists())
        self.assertFalse((self.root/'unexpected_engine_build.txt').exists())
        exports = (self.root/'fixture_exports.txt').read_text().splitlines()
        self.assertEqual(len(exports),2)
        self.assertIn('val_smoke',exports[0]);self.assertIn('test-dev_smoke',exports[1])
        self.assertIn('CMAKE_CUDA_ARCHITECTURES:STRING=87',run.stdout)

    def test_recovery_validation_failure_stops_before_smoke_export(self):
        run = self.execute_recovery_fixture(reject_engine=True)
        self.assertNotEqual(run.returncode,0)
        self.assertFalse((self.root/'fixture_exports.txt').exists())
        self.assertFalse((self.root/'unexpected_engine_build.txt').exists())

    def test_recovery_validation_requires_matching_profile_source_model_device_and_bytes(self):
        payload = self.build_command(reuse_engine=True)
        code = payload.split("<<'PY'\n",1)[1].split('\nPY',1)[0]
        job = dict(source_sha256={'core':'pinned'},model_contract={'onnx_sha256':'model'})
        valid = dict(build_profile='fp16_mixed_fp32_io_no_tf32',source_sha256=job['source_sha256'],
            onnx_sha256='model',device={'cuda_architecture':'87'},engine_file='model.engine',engine_sha256='engine')
        def require(condition,message):
            if not condition:raise RuntimeError(message)
        for change in ({}, {'build_profile':'fp32_io_no_tf32'},{'source_sha256':{}},
                       {'onnx_sha256':'other'},{'device':{'cuda_architecture':'80'}},{'engine_sha256':'other'}):
            with self.subTest(change=change):
                quality = SimpleNamespace(validate_job=lambda p:job,verify_sources=lambda d:None,
                    load_engine_record=lambda p:(self.root,dict(valid,**change)),
                    device_info=lambda p:valid['device'],require=require)
                with patch.dict(sys.modules,trt_quality=quality,visdrone_contract=SimpleNamespace(sha256=lambda p:'engine')), \
                     patch.object(sys,'argv',['-','test-batch']),redirect_stdout(io.StringIO()):
                    if change:
                        with self.assertRaises(RuntimeError):exec(compile(code,'<reuse-engine-check>','exec'),{})
                    else:exec(compile(code,'<reuse-engine-check>','exec'),{})

    def test_recovery_does_not_accept_existing_export_directories(self):
        run = self.invoke(reuse_engine=True,REMOTE_EXISTS='1')
        self.assertEqual(run.returncode,3)
        self.assertFalse(any(json.loads(line)[0]=='rsync' for line in self.calls.read_text().splitlines()))


if __name__ == '__main__':
    unittest.main()
