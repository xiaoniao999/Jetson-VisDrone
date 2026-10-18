#!/usr/bin/env python3
"""Official rescoring provenance checks; reuse TXT predictions without inference."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'tools'))
import score_visdrone_official as scoring


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value) + '\n')


def source_fixture(base):
    """Two annotated JPEGs and existing predictions, with no readable model."""
    base = Path(base)
    assets = base / 'assets'
    dataset = assets / 'data/DET/VisDrone2019-DET-val'
    (dataset / 'images').mkdir(parents=True)
    (dataset / 'annotations').mkdir()
    source = base / 'source'
    (source / 'predictions').mkdir(parents=True)
    settings = {
        'scope': 'full_split', 'split': 'val', 'image_count': 2, 'available_images': 2,
        'dataset': str(dataset), 'candidate_cap_hit_images': 0,
        'model': str(base / 'deliberately-absent-model.onnx'),
        'contract': {'onnx_sha256': 'a' * 64},
        'head': 'raw_one_to_many_external_class_aware_nms',
        'confidence': .001, 'nms_iou': .7, 'max_detections': 8400,
        'source_sha256': {}, 'versions': {},
    }
    records = []
    for index in range(2):
        stem = f'{index:04d}'
        image = dataset / 'images' / f'{stem}.jpg'
        annotation = dataset / 'annotations' / f'{stem}.txt'
        prediction = source / 'predictions' / f'{stem}.txt'
        Image.new('RGB', (12, 8), (114, 114, 114)).save(image)
        annotation.write_text('0,0,10,6,1,1,0,0\n')
        # Preserve others at rank one: official global maxDets consumes it.
        prediction.write_text('0,0,2,2,0.99,11,-1,-1\n0,0,10,6,0.9,1,-1,-1\n')
        records.append(dict(image=image.name, annotation=annotation.name, width=12, height=8,
                            image_sha256=digest(image), annotation_sha256=digest(annotation),
                            prediction_count=2, candidate_cap_hit=False))
    write_json(source / 'run.json', settings)
    (source / 'images.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))
    (source / 'COMPLETE.txt').write_text('PASS: full_split ONNX CPU quality evaluation; 2 images.\n')
    return source, assets, dataset, settings, records


def write_records(source, records):
    (source / 'images.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))


class PredictionFileTests(unittest.TestCase):
    def test_eight_columns_parse_to_six_without_sorting_or_removing_others(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'prediction.txt'
            path.write_text('1,2,3,4,0.4,11,-1,-1\n2,3,4,5,0.9,1,-1,-1\n')
            before = path.read_bytes()
            actual = scoring.parse_predictions(path)
            self.assertEqual(actual.dtype, np.float64)
            np.testing.assert_array_equal(actual, [[1, 2, 3, 4, .4, 11], [2, 3, 4, 5, .9, 1]])
            self.assertEqual(path.read_bytes(), before)

    def test_empty_file_is_valid_but_missing_file_is_not(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'empty.txt'
            path.write_text('')
            actual = scoring.parse_predictions(path)
            self.assertEqual(actual.shape, (0, 6))
            self.assertEqual(actual.dtype, np.float64)
            with self.assertRaises((OSError, ValueError)):
                scoring.parse_predictions(Path(directory) / 'missing.txt')

    def test_malformed_prediction_schema_is_rejected(self):
        invalid = [
            '0,0,10,10,.9,1,-1', '0,0,10,10,.9,1,-1,-1,7',
            '0,0,0,10,.9,1,-1,-1', '0,0,10,-1,.9,1,-1,-1',
            '0,0,10,10,-.1,1,-1,-1', '0,0,10,10,1.1,1,-1,-1',
            '0,0,10,10,nan,1,-1,-1', 'inf,0,10,10,.9,1,-1,-1',
            '0,0,10,10,.9,0,-1,-1', '0,0,10,10,.9,12,-1,-1',
            '0,0,10,10,.9,1.5,-1,-1', '0,0,10,10,.9,1,0,-1',
            '0,0,10,10,.9,1,-1,0', '0,0,10,10,.9,1,,-1',
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.txt'
            for text in invalid:
                with self.subTest(text=text):
                    path.write_text(text + '\n')
                    with self.assertRaises(ValueError):
                        scoring.parse_predictions(path)


class SourceManifestTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.source, self.assets, self.dataset, self.settings, self.records = source_fixture(self.base)
        self.counts = patch.dict(scoring.SPLIT_COUNTS, {'val': 2})
        self.counts.start()
        self.addCleanup(self.counts.stop)

    def test_valid_run_and_manifest_order(self):
        write_records(self.source, self.records[::-1])
        actual = scoring.load_source_run(self.source)
        self.assertEqual(actual['source_run'], self.source)
        self.assertEqual(actual['dataset'], self.dataset)
        self.assertEqual(actual['settings']['image_count'], 2)
        self.assertEqual([item['annotation'] for item in actual['records']], ['0000.txt', '0001.txt'])

    def test_completion_scope_and_cap_are_required(self):
        marker = self.source / 'COMPLETE.txt'
        marker.unlink()
        (self.source / 'SMOKE_COMPLETE.txt').write_text('PASS: smoke only\n')
        with self.assertRaises((ValueError, OSError)):
            scoring.load_source_run(self.source)
        marker.write_text('PASS: full_split ONNX CPU quality evaluation; 2 images.\n')
        for field, value in [('scope', 'smoke_subset'), ('candidate_cap_hit_images', 1),
                             ('image_count', 1), ('available_images', 3)]:
            with self.subTest(field=field):
                changed = dict(self.settings, **{field: value})
                write_json(self.source / 'run.json', changed)
                with self.assertRaises(ValueError):
                    scoring.load_source_run(self.source)
        write_json(self.source / 'run.json', self.settings)

    def test_missing_and_extra_predictions_are_rejected(self):
        path = self.source / 'predictions/0000.txt'
        original = path.read_bytes()
        path.unlink()
        with self.assertRaises(ValueError):
            scoring.load_source_run(self.source)
        path.write_bytes(original)
        (path.parent / 'extra.txt').write_text('')
        with self.assertRaises(ValueError):
            scoring.load_source_run(self.source)

    def test_images_and_annotations_must_match_manifest(self):
        for folder, suffix in [('images', 'jpg'), ('annotations', 'txt')]:
            path = self.dataset / folder / f'0000.{suffix}'
            original = path.read_bytes()
            path.unlink()
            with self.subTest(folder=folder), self.assertRaises(ValueError):
                scoring.load_source_run(self.source)
            path.write_bytes(original)
        (self.dataset / 'annotations/extra.txt').write_text('')
        with self.assertRaises(ValueError):
            scoring.load_source_run(self.source)

    def test_duplicate_or_missing_records_and_invalid_dimensions_are_rejected(self):
        variants = [self.records[:1], [self.records[0], self.records[0]],
                    [dict(self.records[0], annotation='wrong.txt'), self.records[1]]]
        for dimension in (0, -1, True, 12.5):
            variants.append([dict(self.records[0], width=dimension), self.records[1]])
        for records in variants:
            with self.subTest(records=records):
                write_records(self.source, records)
                with self.assertRaises(ValueError):
                    scoring.load_source_run(self.source)


class RescoringWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.source, self.assets, self.dataset, self.settings, self.records = source_fixture(self.base)
        self.counts = patch.dict(scoring.SPLIT_COUNTS, {'val': 2})
        self.counts.start()
        self.addCleanup(self.counts.stop)
        self.toolkit = patch.object(scoring, 'verify_toolkit', return_value={})
        self.toolkit.start()
        self.addCleanup(self.toolkit.stop)

    def arguments(self, name='score'):
        return scoring.parser().parse_args(['--source-run', str(self.source),
                                             '--output', str(self.base / name)])

    def test_image_and_gt_hash_changes_are_rejected(self):
        for index, path in enumerate([self.dataset / 'images/0000.jpg',
                                      self.dataset / 'annotations/0000.txt']):
            original = path.read_bytes()
            path.write_bytes(original + b'\n')
            with self.subTest(path=path), patch.object(scoring, 'evaluate') as evaluator:
                with self.assertRaises(ValueError):
                    scoring.run(self.arguments(f'changed_{index}'))
                evaluator.assert_not_called()
            path.write_bytes(original)

    def test_header_dimensions_and_prediction_count_must_match_manifest(self):
        write_records(self.source, [dict(self.records[0], width=13), self.records[1]])
        with patch.object(scoring, 'evaluate') as evaluator:
            with self.assertRaises(ValueError):
                scoring.run(self.arguments('bad_dimensions'))
            evaluator.assert_not_called()
        write_records(self.source, [dict(self.records[0], prediction_count=1), self.records[1]])
        with patch.object(scoring, 'evaluate') as evaluator:
            with self.assertRaises(ValueError):
                scoring.run(self.arguments('bad_count'))
            evaluator.assert_not_called()

    def test_existing_output_is_preserved(self):
        output = self.base / 'score'
        output.mkdir()
        sentinel = output / 'keep.txt'
        sentinel.write_text('existing result\n')
        with self.assertRaises(FileExistsError):
            scoring.run(self.arguments())
        self.assertEqual(sentinel.read_text(), 'existing result\n')
        self.assertEqual(list(output.iterdir()), [sentinel])

    def test_prediction_change_during_scoring_cannot_complete(self):
        actual_evaluate = scoring.evaluate

        def change_predictions(images):
            path = self.source / 'predictions/0000.txt'
            path.write_text(path.read_text().replace('0.99', '0.98'))
            return actual_evaluate(images)

        with patch.object(scoring, 'evaluate', side_effect=change_predictions):
            with self.assertRaises(ValueError):
                scoring.run(self.arguments())
        self.assertFalse((self.base / 'score/COMPLETE.txt').exists())

    def test_same_predictions_are_scored_without_inference_imports(self):
        original = {path.name: path.read_bytes() for path in (self.source / 'predictions').glob('*.txt')}
        script = '''
import builtins
import sys
original_import = builtins.__import__
def reject_inference(name, *args, **kwargs):
    if name.split('.')[0] in {'onnxruntime', 'onnx', 'torch', 'ultralytics'}:
        raise AssertionError('Rescoring imported inference dependency: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = reject_inference
import score_visdrone_official as scoring
scoring.SPLIT_COUNTS['val'] = 2
scoring.verify_toolkit = lambda path: {}
args = scoring.parser().parse_args(sys.argv[1:])
scoring.run(args)
'''
        environment = dict(os.environ, PYTHONPATH=str(PROJECT / 'tools'), PYTHONDONTWRITEBYTECODE='1')
        result = subprocess.run([sys.executable, '-c', script, '--source-run', str(self.source),
                                 '--output', str(self.base / 'independent')],
                                capture_output=True, text=True, env=environment, cwd=PROJECT, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        output = self.base / 'independent'
        for name in ('metrics.json', 'run.json', 'images.jsonl', 'report.md', 'COMPLETE.txt'):
            self.assertTrue((output / name).is_file(), name)
        self.assertFalse(Path(self.settings['model']).exists())
        for path in (self.source / 'predictions').glob('*.txt'):
            self.assertEqual(path.read_bytes(), original[path.name])


if __name__ == '__main__':
    unittest.main()
