"""CPU/offline diagnostic tests; no Jetson GPU acceptance or speed evidence."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from benchmark_python import smoke
from diagnose_python_pipeline import compare_raw, cpu_nms, difference
from trt_quality import geometry
from visdrone_contract import write_json


def detection(x, confidence=.9):
    return dict(class_id=0, confidence=confidence, box=[x,0.,x+10.,10.])


class DiagnosisTests(unittest.TestCase):
    def test_host_launcher_rejects_noninteractive_gpu_execution(self):
        script = Path(__file__).resolve().parents[1]/'tools/run_python_diagnosis.sh'
        result = subprocess.run(['bash', str(script)], stdin=subprocess.DEVNULL,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode,2)
        self.assertIn('interactive terminal',result.stderr)

    def test_extra_box_is_reported_without_relaxing_the_gate(self):
        reference = dict(geometry(640,640), detections=[detection(0.)])
        actual = dict(geometry(640,640), detections=[detection(0.), detection(20.,.251)])
        result = difference(reference, actual)
        self.assertFalse(result['passed'])
        self.assertEqual(result['matched_count'], 1)
        self.assertEqual(result['unmatched_actual'][0]['index'], 1)
        self.assertAlmostEqual(result['unmatched_actual'][0]['distance_above_conf_threshold'], .001)
        self.assertEqual(result['unmatched_reference'], [])

    def test_failed_smoke_preserves_actual_case_and_cannot_write_pass_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bundle, output = root/'bundle', root/'output'
            bundle.mkdir(); output.mkdir()
            reference = dict(geometry(640,640), detections=[detection(0.)])
            actual = dict(geometry(640,640), detections=[detection(0.), detection(20.)])
            tensor = np.zeros((1,3,640,640), np.float32)
            tensor.tofile(bundle/'wide_odd.input.bin')
            write_json(bundle/'manifest.json', dict(cases=[dict(name='wide_odd', reference=reference)]))
            pipeline = SimpleNamespace(np=np, settings={'synthetic_test':True},
                process=lambda *args, **kwargs: ({}, actual, tensor))
            with self.assertRaisesRegex(ValueError, 'wide_odd: Detection count: expected 1, actual 2'):
                smoke(pipeline, bundle, output)
            self.assertEqual(json.loads((output/'wide_odd/detections.json').read_text()), actual)
            self.assertTrue((output/'wide_odd/input.bin').is_file())
            self.assertFalse(json.loads((output/'correctness.json').read_text())['passed'])
            self.assertFalse((output/'SMOKE_COMPLETE.txt').exists())

    def test_raw_threshold_crossing_is_localized(self):
        cpu = np.zeros((1,15,8400),np.float32)
        gpu = cpu.copy()
        cpu[0,4,23], gpu[0,4,23] = .24999, .25001
        result = compare_raw(cpu,gpu)
        self.assertEqual(result['cpu_candidates_above_threshold'],0)
        self.assertEqual(result['gpu_candidates_above_threshold'],1)
        self.assertEqual(result['confidence_threshold_crossings'][0]['candidate_index'],23)

    def test_cpu_replay_reuses_library_nms_and_original_image_geometry(self):
        raw = np.zeros((1,15,8400),np.float32)
        raw[0,:4,0] = [10,10,10,10]
        raw[0,:4,1] = [30,30,10,10]
        raw[0,4,0], raw[0,4,1] = .9,.8
        untouched = raw.copy()
        result = cpu_nms(raw, dict(width=1280,height=1280))
        self.assertEqual(len(result['detections']),2)
        self.assertEqual(result['detections'][0]['box'],[10.,10.,30.,30.])
        np.testing.assert_array_equal(raw,untouched)


if __name__ == '__main__':
    unittest.main()
