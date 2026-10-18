#!/usr/bin/env python3
"""Synthetic evaluator workflow checks; no ONNX model or GPU inference is run."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'tools'))
import evaluate_visdrone as quality
from visdrone_contract import CLASSES, INPUT_SHAPE, OUTPUT_SHAPE, sha256


def dataset_fixture(assets, count, *, encode=False):
    root = Path(assets) / 'data/DET/VisDrone2019-DET-val'
    (root / 'images').mkdir(parents=True)
    (root / 'annotations').mkdir()
    image_bytes = b'discovery-only image fixture'
    if encode:
        ok, encoded = cv2.imencode('.jpg', np.full((8, 12, 3), 114, dtype=np.uint8))
        if not ok:
            raise AssertionError('Could not encode the synthetic JPEG fixture')
        image_bytes = encoded.tobytes()
    for index in range(count):
        name = f'{index:04d}'
        (root / 'images' / f'{name}.jpg').write_bytes(image_bytes)
        (root / 'annotations' / f'{name}.txt').write_text('1,1,3,4,1,1,0,0\n')
    return root


def raw_fixture(candidates=()):
    raw = np.zeros(OUTPUT_SHAPE, dtype=np.float32)
    for index, (xywh, scores) in enumerate(candidates):
        raw[0, :4, index] = xywh
        for category, confidence in scores.items():
            raw[0, 4 + category, index] = confidence
    return raw


def decode(raw, *, params=None, max_detections=8400):
    return quality.decode_prediction(
        raw, 640, 640, params or {'ratio': (1, 1), 'left': 0, 'top': 0},
        confidence=.25, nms_iou=.7, max_detections=max_detections,
    )


class DatasetDiscoveryTests(unittest.TestCase):
    def test_missing_images_or_ground_truth_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            assets = Path(directory)
            with self.assertRaisesRegex(ValueError, 'No DET images'):
                quality.discover_dataset(assets, 'val', limit=1)
            root = dataset_fixture(assets, 2)
            (root / 'annotations/0001.txt').unlink()
            with self.assertRaisesRegex(ValueError, 'missing GT'):
                quality.discover_dataset(assets, 'val', limit=1)
            (root / 'annotations/0001.txt').write_text('')
            (root / 'annotations/extra.txt').write_text('')
            with self.assertRaisesRegex(ValueError, 'match exactly'):
                quality.discover_dataset(assets, 'val', limit=1)

    def test_full_split_requires_the_expected_count(self):
        with tempfile.TemporaryDirectory() as directory:
            assets = Path(directory)
            dataset_fixture(assets, 2)
            with self.assertRaisesRegex(ValueError, 'Expected 548 val images, found 2'):
                quality.discover_dataset(assets, 'val')
            _, items, available = quality.discover_dataset(assets, 'val', limit=1)
            self.assertEqual((len(items), available), (1, 2))

    def test_complete_val_count_and_sorted_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            assets = Path(directory)
            root = dataset_fixture(assets, quality.SPLIT_COUNTS['val'])
            actual_root, items, available = quality.discover_dataset(assets, 'val')
            self.assertEqual(actual_root, root)
            self.assertEqual((len(items), available), (548, 548))
            _, subset, available = quality.discover_dataset(assets, 'val', limit=2)
            self.assertEqual([image.name for image, _ in subset], ['0000.jpg', '0001.jpg'])
            self.assertEqual(available, 548)


class PredictionDecoderTests(unittest.TestCase):
    def test_all_eleven_classes_map_to_annotation_categories(self):
        raw = raw_fixture([((20 + 50 * index, 20, 10, 10), {index: .95 - .01 * index})
                           for index in range(len(CLASSES))])
        boxes, truncated = decode(raw)
        self.assertFalse(truncated)
        self.assertEqual(boxes.dtype, np.float64)
        self.assertEqual(boxes[:, 5].tolist(), list(range(1, 12)))
        np.testing.assert_array_equal(boxes[:, 2:4], np.full((11, 2), 10))

    def test_best_class_only_and_class_aware_nms(self):
        boxes, _ = decode(raw_fixture([((50, 50, 20, 20), {0: .6, 2: .9})]))
        self.assertEqual(boxes.shape, (1, 6))
        self.assertEqual(boxes[0, 5], 3)
        boxes, _ = decode(raw_fixture([
            ((50, 50, 20, 20), {0: .9}),
            ((50, 50, 20, 20), {0: .8}),
            ((50, 50, 20, 20), {1: .7}),
        ]))
        self.assertEqual(boxes[:, 5].tolist(), [1, 2])
        np.testing.assert_allclose(boxes[:, 4], [.9, .7], rtol=0, atol=1e-7)

    def test_inverse_letterbox_clipping_and_empty_boxes(self):
        raw = raw_fixture([
            ((10, 20, 40, 60), {0: .9}),
            ((2000, 2000, 10, 10), {1: .8}),
        ])
        boxes, truncated = quality.decode_prediction(
            raw, 100, 80, {'ratio': (2, 2), 'left': 10, 'top': 20}, .25, .7, 8400,
        )
        self.assertFalse(truncated)
        self.assertEqual(boxes.shape, (1, 6))
        np.testing.assert_array_equal(boxes[0, :4], [0, 0, 10, 15])

    def test_empty_prediction_and_candidate_cap_detection(self):
        boxes, truncated = decode(raw_fixture())
        self.assertEqual(boxes.shape, (0, 6))
        self.assertEqual(boxes.dtype, np.float64)
        self.assertFalse(truncated)
        candidates = [((20 + 50 * index, 20, 10, 10), {0: .9 - .1 * index})
                      for index in range(4)]
        boxes, truncated = decode(raw_fixture(candidates), max_detections=2)
        self.assertTrue(truncated)
        self.assertEqual(len(boxes), 2)
        np.testing.assert_allclose(boxes[:, 4], [.9, .8], rtol=0, atol=1e-7)

    def test_invalid_shape_dtype_and_nonfinite_output(self):
        fixtures = [np.zeros((1, 8400, 15), np.float32),
                    np.zeros(OUTPUT_SHAPE, np.float16),
                    np.zeros(OUTPUT_SHAPE, np.float64)]
        for channel, value in [(0, np.nan), (4, np.inf), (14, -np.inf)]:
            raw = raw_fixture()
            raw[0, channel, 0] = value
            fixtures.append(raw)
        for raw in fixtures:
            with self.subTest(shape=raw.shape, dtype=raw.dtype):
                with self.assertRaisesRegex(ValueError, 'finite FP32 raw output'):
                    decode(raw)

    def test_invalid_scores(self):
        for channel, value in [(4, -.1), (14, 1.1)]:
            raw = raw_fixture()
            raw[0, channel, 0] = value
            with self.subTest(channel=channel, value=value):
                with self.assertRaisesRegex(ValueError, 'Invalid class scores'):
                    decode(raw)

    def test_nonpositive_dimensions_are_filtered_before_nms(self):
        for width, height in [(-.35742188, 20), (20, -1), (0, 20), (20, 0)]:
            raw = raw_fixture([((50, 50, width, height), {0: .99}),
                               ((50, 50, 20, 20), {1: .8})])
            with self.subTest(width=width, height=height):
                boxes, truncated = decode(raw)
                self.assertFalse(truncated)
                self.assertEqual(boxes.shape, (1, 6))
                self.assertEqual(boxes[0, 5], 2)


class _SyntheticSession:
    """ORT interface fixture; never reads or executes the fake model bytes."""
    def get_inputs(self):
        return [SimpleNamespace(name='images', shape=list(INPUT_SHAPE), type='tensor(float)')]

    def get_outputs(self):
        return [SimpleNamespace(name='output0', shape=list(OUTPUT_SHAPE), type='tensor(float)')]

    def run(self, names, feeds):
        if names != ['output0'] or feeds['images'].shape != INPUT_SHAPE:
            raise AssertionError('Unexpected synthetic session request')
        return [raw_fixture()]


class EvaluationWorkflowTests(unittest.TestCase):
    def test_cli_rejects_invalid_arguments_before_running(self):
        invalid = [('--limit', '0'), ('--limit', '-1'), ('--confidence', '-.1'),
                   ('--confidence', '1'), ('--confidence', 'nan'), ('--nms-iou', '0'),
                   ('--nms-iou', '1.1'), ('--nms-iou', 'nan'), ('--max-detections', '499'),
                   ('--max-detections', '8401'), ('--threads', '0'), ('--split', 'train')]
        for arguments in invalid:
            with self.subTest(arguments=arguments), patch.object(sys, 'argv', ['evaluate_visdrone.py', *arguments]), \
                    patch.object(quality, 'run') as runner, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    quality.main()
                self.assertEqual(error.exception.code, 2)
                runner.assert_not_called()

    def test_cli_entrypoint_rejects_invalid_limit_without_loading_model(self):
        result = subprocess.run([sys.executable, str(PROJECT / 'tools/evaluate_visdrone.py'),
                                 '--limit', '0', '--model', '/missing/no-model.onnx'],
                                capture_output=True, text=True, timeout=30, cwd=PROJECT)
        self.assertEqual(result.returncode, 2)
        self.assertIn('--limit must be positive', result.stderr)
        self.assertNotIn('Output:', result.stdout)

    def test_existing_output_is_preserved_before_session_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            dataset_fixture(base / 'assets', 1)
            output = base / 'existing'
            output.mkdir()
            marker = output / 'keep.txt'
            marker.write_text('do not replace\n')
            args = quality.parser().parse_args(['--assets', str(base / 'assets'), '--limit', '1',
                                                '--output', str(output)])
            with patch.object(quality, 'check_onnx', return_value={}), \
                    patch.object(quality, 'parse_annotations', return_value=np.empty((0, 8))), \
                    patch.object(quality.ort, 'InferenceSession') as session:
                with self.assertRaises(FileExistsError):
                    quality.run(args)
                session.assert_not_called()
            self.assertEqual(marker.read_text(), 'do not replace\n')
            self.assertEqual(list(output.iterdir()), [marker])

    def test_full_and_smoke_markers_are_distinct_even_when_limit_selects_all(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            dataset_fixture(base / 'assets', 2, encode=True)
            model = base / 'synthetic-model-bytes.onnx'
            model.write_bytes(b'not an ONNX model: InferenceSession is replaced by a test fixture')
            contract = {'onnx_sha256': sha256(model)}
            metric_row = {key: None for key in ('AP', 'AP50', 'AP75', 'AR500')}
            metrics = {key: None for key in ('AP', 'AP50', 'AP75', 'AR1', 'AR10', 'AR100', 'AR500')}
            metrics.update(protocol='synthetic_workflow_fixture',
                           per_class={str(category): dict(metric_row) for category in range(1, 11)})
            for limit, count in [(None, 2), (1, 1), (99, 2)]:
                output = base / f'result_{limit}'
                arguments = ['--assets', str(base / 'assets'), '--model', str(model), '--output', str(output)]
                if limit is not None:
                    arguments += ['--limit', str(limit)]
                args = quality.parser().parse_args(arguments)
                with self.subTest(limit=limit), patch.dict(quality.SPLIT_COUNTS, {'val': 2}), \
                        patch.object(quality, 'check_onnx', return_value=contract), \
                        patch.object(quality, 'parse_annotations', return_value=np.empty((0, 8))), \
                        patch.object(quality, 'filter_ignored_regions', side_effect=lambda gt, det, *_: (gt, det, {})), \
                        patch.object(quality, 'evaluate', return_value=metrics), \
                        patch.object(quality.ort, 'InferenceSession', return_value=_SyntheticSession()) as session, \
                        patch.object(quality.torch, 'set_num_threads'), redirect_stdout(io.StringIO()):
                    self.assertEqual(quality.run(args), output.resolve())
                    session.assert_called_once()
                settings = json.loads((output / 'run.json').read_text())
                self.assertEqual(settings['scope'], 'full_split' if limit is None else 'smoke_subset')
                self.assertEqual(settings['image_count'], count)
                self.assertEqual(settings['available_images'], 2)
                self.assertEqual((output / 'COMPLETE.txt').exists(), limit is None)
                self.assertEqual((output / 'SMOKE_COMPLETE.txt').exists(), limit is not None)
                self.assertEqual(len((output / 'images.jsonl').read_text().splitlines()), count)
                self.assertEqual(len(list((output / 'predictions').glob('*.txt'))), count)


if __name__ == '__main__':
    unittest.main()
