#!/usr/bin/env python3
"""Offline package/transport guards; no SSH or GPU execution."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import modelopt_int8_board as board
import run_modelopt_int8_board as launcher


def package(path):
    path.mkdir()
    (path/'QDQ_COMPLETE.txt').write_text('synthetic')
    (path/'model.onnx').write_bytes(b'synthetic; not an ONNX model')
    config = dict(count=256, versions={'nvidia-modelopt': '0.47.0'}, parameters=dict(
        quantize_mode='int8', calibration_eps=['cuda:0'], autotune=False))
    board.write(path/'configuration.json', config)
    board.write(path/'session_audit.json', [dict(output_count=100, profiled_ops=[dict(
        provider='CUDAExecutionProvider', op='Conv', events=1)])])
    inspection = dict(status='host_modelopt_qdq_prepared_board_validation_pending',
        calibration_count=256, unique_calibration_indices=list(range(256)),
        identity=dict(onnx_sha256=board.sha(path/'model.onnx'), input=[1, 3, 640, 640], output=[1, 15, 8400]),
        configuration_sha256=board.sha(path/'configuration.json'),
        calibration_session_audit_sha256=board.sha(path/'session_audit.json'))
    board.write(path/'inspection.json', inspection)


class BoardGuards(unittest.TestCase):
    def test_changed_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'package'; package(p)
            (p/'model.onnx').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'ONNX changed'):
                board.verify_package(p)

    def test_one_image_package_cannot_be_relabelled_as_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'package'; package(p)
            value=board.read(p/'inspection.json'); value['unique_calibration_indices']=[0]
            board.write(p/'inspection.json', value)
            with self.assertRaisesRegex(ValueError, 'Incomplete calibration'):
                board.verify_package(p)

    def test_changed_gpu_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'package'; package(p)
            board.write(p/'session_audit.json', [])
            with self.assertRaisesRegex(ValueError, 'GPU execution evidence changed'):
                board.verify_package(p)

    def test_source_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); board.write(p/'sources.json', {'../secret': 'bad'})
            with self.assertRaisesRegex(ValueError, 'Unsafe source path'):
                board.verify_sources(p, p/'sources.json')

    def test_failed_build_still_retrieves_logs_and_stays_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=root/'package'; package(p)
            (root/'core.txt').write_text('accepted')
            gate=root/'outputs/fp16_profile_20261022_142237_depsfix/measurement/quality_gate.json'
            gate.parent.mkdir(parents=True)
            board.write(gate, {'source_sha256': {'core.txt':board.sha(root/'core.txt')}})
            calls=[]
            def fake_execute(command, log):
                calls.append((command,log.name)); log.write_text('synthetic transport log')
                return 1 if log.name=='build_ssh.log' else 0
            with patch.object(launcher,'ROOT',root), patch.object(launcher,'execute',fake_execute), \
                 patch.object(sys,'argv',['launcher','--package',str(p),'--batch','new_test_batch']):
                with self.assertRaisesRegex(RuntimeError,'build_ssh.log'):
                    launcher.main()
            status=board.read(root/'outputs/new_test_batch/status.json')
            self.assertEqual(status['native_build_and_smoke_exit'],1)
            self.assertEqual(status['retrieval_exit'],0)
            self.assertFalse(status['full_quality_accepted'])
            self.assertEqual(calls[-1][1],'retrieve.log')
            self.assertTrue((root/'outputs/new_test_batch/build_ssh.log').exists())
            self.assertFalse(any(log=='smoke_ssh.log' for _,log in calls))


if __name__=='__main__':
    unittest.main(verbosity=2)
