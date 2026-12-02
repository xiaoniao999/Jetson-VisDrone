"""Host checks for Jetson delivery identity and process sampling."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from run_video_uvc_stability import delivery_identity, process_memory


class DeliveryIdentityTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.engine = root / 'model.engine'
        self.library = root / 'plugin.so'
        self.reference = root / 'launch.json'
        self.engine.write_bytes(b'engine')
        self.library.write_bytes(b'plugin')
        self.delivery = {
            'engine': 'model.engine', 'board_engine_already_present': str(self.engine),
            'original_verified_board_LD_PRELOAD': str(self.library),
            'library_preload_order_relative_to_bundle': ['libraries/plugin.so'],
            'files_sha256': {'model.engine': hashlib.sha256(b'engine').hexdigest(),
                             'libraries/plugin.so': hashlib.sha256(b'plugin').hexdigest()},
        }

    def test_first_run_hashes_both_files_and_reference_reuses_checks(self):
        first = delivery_identity(self.delivery)
        self.assertTrue(first['artifact_identity_verified'])
        self.assertTrue(first['artifact_identity_rehashed'])
        self.assertEqual([entry['path'] for entry in first['artifact_checks']], [str(self.engine), str(self.library)])
        self.reference.write_text(json.dumps(first))
        with patch('run_video_uvc_stability.sha256') as hash_file:
            replay = delivery_identity(self.delivery, self.reference)
            hash_file.assert_not_called()
        self.assertFalse(replay['artifact_identity_rehashed'])
        self.assertEqual(replay['artifact_checks'], first['artifact_checks'])
        self.assertEqual(replay['artifact_identity_reference'], str(self.reference))

    def test_first_run_rejects_changed_engine_or_plugin(self):
        for path in (self.engine, self.library):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                    delivery_identity(self.delivery)
                path.write_bytes(original)

    def test_reference_must_agree_with_delivery(self):
        first = delivery_identity(self.delivery)
        for field, value in (('artifact_identity_verified', False), ('engine', 'other.engine'),
                             ('libraries', []), ('engine_sha256_expected', 'changed')):
            with self.subTest(field=field):
                self.reference.write_text(json.dumps({**first, field: value}))
                with self.assertRaisesRegex(ValueError, 'reference mismatch'):
                    delivery_identity(self.delivery, self.reference)
        self.reference.write_text(json.dumps(first))
        self.delivery['files_sha256']['libraries/plugin.so'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'hashes differ'):
            delivery_identity(self.delivery, self.reference)

    def test_legacy_reference_without_checks_rehashes_files(self):
        previous = delivery_identity(self.delivery)
        del previous['artifact_checks']
        self.reference.write_text(json.dumps(previous))
        self.assertTrue(delivery_identity(self.delivery, self.reference)['artifact_identity_rehashed'])
        self.library.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            delivery_identity(self.delivery, self.reference)


class ProcessSamplingTest(unittest.TestCase):
    status = 'VmRSS:\t1024 kB\nThreads:\t2\n'

    def test_exit_time_sampling_failure_is_recorded(self):
        missing = {}
        with patch.object(Path, 'read_text', return_value=self.status), \
             patch.object(Path, 'iterdir', side_effect=PermissionError('process exiting')):
            self.assertIsNone(process_memory(123, missing))
        self.assertEqual(missing, {'PermissionError': 1})

    def test_process_cpu_ticks_and_memory(self):
        stat = '123 (worker ) 1) S 1 1 1 0 0 0 0 0 0 0 125 50 0 0\n'
        with patch.object(Path, 'read_text', side_effect=[self.status, stat]), \
             patch('run_video_uvc_stability.CPU_CLOCK_TICKS_PER_SECOND', 100), \
             patch.object(Path, 'iterdir', return_value=iter([Path('0'), Path('1')])):
            self.assertEqual(process_memory(123), {
                'VmRSS': 1024, 'Threads': 2, 'fds': 2,
                'cpu_user_seconds': 1.25, 'cpu_system_seconds': 0.5, 'cpu_total_seconds': 1.75,
            })


if __name__ == '__main__':
    unittest.main()
