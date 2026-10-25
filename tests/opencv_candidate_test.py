"""Offline staging safety tests; no real Jetson execution or package install."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import validate_opencv_candidate as candidate
from trt_quality import read_json


class CandidateTests(unittest.TestCase):
    def test_activation_plan_cannot_invoke_package_installer(self):
        with patch.object(candidate.sys,'argv',['validate','activation-plan']), \
             patch.object(candidate.subprocess,'run') as run, redirect_stdout(io.StringIO()):
            self.assertEqual(candidate.main(),0)
        run.assert_not_called()

    def test_failed_candidate_cannot_reach_installer_or_create_activation_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);trial=root/'trial';trial.mkdir()
            (trial/'candidate.json').write_text('{"passed":false,"environment_modified":false}')
            args=argparse.Namespace(candidate=trial,wheel=root/'unused.whl',output=root/'activation')
            with patch.object(candidate.platform,'machine',return_value='aarch64'), \
                 patch.object(candidate.sys,'prefix','/test/venv'), patch.object(candidate,'wheel_check'), \
                 patch.object(candidate,'installed_environment',return_value={}), \
                 patch.object(candidate.subprocess,'run') as run:
                with self.assertRaisesRegex(ValueError,'not passed staged acceptance'):
                    candidate.activate(args)
            run.assert_not_called()
            self.assertFalse(args.output.exists())

    def test_tampered_wheel_is_rejected_before_unpack(self):
        with tempfile.TemporaryDirectory() as temporary:
            wheel=Path(temporary)/'test.whl'
            wheel.write_bytes(b'original')
            contract=dict(filename=wheel.name,bytes=8,sha256=hashlib.sha256(b'original').hexdigest())
            candidate.wheel_check(wheel,contract)
            wheel.write_bytes(b'modified')
            with self.assertRaisesRegex(ValueError,'SHA256'):
                candidate.wheel_check(wheel,contract)

    def test_archive_cannot_escape_candidate_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);wheel=root/'test.whl'
            with zipfile.ZipFile(wheel,'w') as archive:
                archive.writestr('../outside.txt','unsafe')
            with self.assertRaisesRegex(ValueError,'Unsafe candidate archive'):
                candidate.unpack(wheel,root/'stage')
            self.assertFalse((root/'outside.txt').exists())

    def test_pixel_failure_stops_before_gpu_smoke_and_rechecks_installed_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'result'
            args=argparse.Namespace(wheel=Path('unused.whl'),output=output,bundle=Path('bundle'),
                                    weights=Path('best.pt'),upstream_source=Path('inference.py'))
            before=dict(opencv='5.0.0',cv2_path='/existing/cv2/__init__.py',packages={'torch':'pinned'})
            with patch.object(candidate.platform,'machine',return_value='aarch64'), \
                 patch.object(candidate.sys,'prefix','/a/test/venv'), \
                 patch.object(candidate,'wheel_check'), patch.object(candidate,'unpack'), \
                 patch.object(candidate,'installed_environment',return_value=before) as environment, \
                 patch.object(candidate.subprocess,'run',return_value=SimpleNamespace(returncode=1)) as run, \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(candidate.stage(args),1)
            self.assertEqual(run.call_count,1)
            self.assertIn('check',run.call_args.args[0])
            self.assertEqual(environment.call_count,2)
            report=read_json(output/'candidate.json')
            self.assertFalse(report['passed'])
            self.assertFalse(report['environment_modified'])
            self.assertFalse((output/'CANDIDATE_VALIDATED.txt').exists())
            self.assertFalse((output/'gpu_smoke').exists())

    def test_host_launcher_rejects_noninteractive_board_execution(self):
        script=Path(__file__).resolve().parents[1]/'tools/run_opencv_candidate.sh'
        result=subprocess.run(['bash',str(script)],stdin=subprocess.DEVNULL,capture_output=True,text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn('interactive terminal',result.stderr)


if __name__ == '__main__':
    unittest.main()
