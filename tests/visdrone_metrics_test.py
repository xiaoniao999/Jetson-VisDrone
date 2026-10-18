#!/usr/bin/env python3
"""Synthetic protocol goldens; these do not establish MATLAB evaluator parity."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from visdrone_metrics import (MAX_DETS, PROTOCOL, evaluate,
                              filter_ignored_regions, parse_annotations)


def gt(*rows):
    return np.asarray(rows, dtype=np.float64).reshape(-1, 8)


def dt(*rows):
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6)


def truth(x=0, y=0, w=10, h=10, category=1, score=1):
    return (x, y, w, h, score, category, 0, 0)


class MetricsTests(unittest.TestCase):
    def test_annotation_schema_and_empty_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'annotation.txt'
            path.write_text('0,1,10,12,1,1,0,2\n1,2,3,4,0,11,1,0\n')
            parsed = parse_annotations(path)
            self.assertEqual(parsed.shape, (2, 8))
            self.assertEqual(parsed.dtype, np.float64)
            path.write_text('')
            self.assertEqual(parse_annotations(path).shape, (0, 8))
            for invalid in ('0,1,10,12,1,1,0', '0,1,10,12,1,1,0,0,',
                            '0,1,0,12,1,1,0,0', '-1,1,10,12,1,1,0,0',
                            '0,1,10,12,2,1,0,0', '0,1,10,12,1,12,0,0',
                            '0,1,10,12,1,1,2,0', '0,1,10,12,1,1,0,3',
                            '0,1,10,12,1,1,0,nan', '0,1,10,12,1,1,0,inf',
                            '0.5,1,10,12,1,1,0,0', '0,1,10,12,1,1,,0'):
                path.write_text(invalid)
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    parse_annotations(path)

    def test_ignore_union_and_exact_half(self):
        annotations = gt(truth(1, 1, 3, 4, category=0, score=0),
                         truth(3, 1, 3, 4, category=0, score=0),
                         truth(1, 1, 10, 4), truth(1, 1, 12, 4))
        detections = dt((1, 1, 10, 4, .9, 1), (1, 1, 12, 4, .8, 1))
        filtered_gt, filtered_dt, stats = filter_ignored_regions(annotations, detections, 10, 15)
        # Union coverage is 20/40=.5 and 20/48<.5. Summing both masks would
        # incorrectly remove the second box as well.
        self.assertEqual(filtered_gt[:, 2].tolist(), [12])
        self.assertEqual(filtered_dt[:, 2].tolist(), [12])
        self.assertEqual(stats['ignored_region_count'], 2)
        self.assertEqual(stats['gt_removed_in_regions'], 1)
        self.assertEqual(stats['det_removed_in_regions'], 1)

    def test_ignore_one_based_boundaries_and_unclipped_denominator(self):
        annotations = gt(truth(0, 0, 1, 1, category=0, score=0),
                         truth(0, 0, 1, 1), truth(2, 2, 1, 1))
        actual, _, _ = filter_ignored_regions(annotations, dt(), 10, 10)
        self.assertEqual(actual[:, :2].tolist(), [[2, 2]])
        all_ignored = gt(truth(1, 1, 9, 9, category=0, score=0))
        _, actual_dt, _ = filter_ignored_regions(all_ignored, dt((8, 8, 4, 4, .9, 1)), 10, 10)
        self.assertEqual(len(actual_dt), 1)  # 4 covered / 16 original area

    def test_ignore_rounds_half_away(self):
        annotations = gt(truth(1, 1, 1, 3, category=0, score=0))
        _, actual, _ = filter_ignored_regions(annotations, dt((1, 1, 2.5, 3, .9, 1)), 10, 10)
        self.assertEqual(len(actual), 1)  # round(2.5)=3 gives coverage 3/9

    def test_no_regions_preserves_score0_others_and_order(self):
        annotations = gt(truth(score=0), truth(category=11))
        detections = dt((20, 20, 2, 2, .2, 11), (0, 0, 10, 10, .9, 1))
        actual_gt, actual_dt, stats = filter_ignored_regions(annotations, detections, 20, 20)
        np.testing.assert_array_equal(actual_gt, annotations)
        np.testing.assert_array_equal(actual_dt, detections)
        self.assertEqual(stats['score0_objects_remaining'], 1)
        self.assertEqual(stats['others_det_remaining'], 1)

    def test_score0_absorbs_many_detections_without_gt_denominator(self):
        annotations = gt(truth(), truth(20, 0, 20, 20, score=0))
        detections = dt((20, 0, 2, 2, .99, 1), (21, 1, 2, 2, .98, 1),
                        (0, 0, 10, 10, .9, 1))
        metrics = evaluate([(annotations, detections)])
        self.assertEqual(metrics['AP'], 1)
        self.assertEqual(metrics['AR1'], 0)
        self.assertEqual(metrics['AR10'], 1)
        self.assertEqual(metrics['per_class']['1']['gt_count'], 1)
        self.assertEqual(metrics['per_class']['1']['ignored_gt_count'], 1)

    def test_ordinary_gt_preferred_over_ignore(self):
        metrics = evaluate([(gt(truth(score=0), truth()), dt((0, 0, 10, 10, .9, 1)))])
        self.assertEqual(metrics['AP'], 1)

    def test_others_and_other_classes_consume_global_budget(self):
        metrics = evaluate([(gt(truth()), dt((20, 20, 2, 2, .99, 11),
                                            (0, 0, 10, 10, .9, 1)))])
        self.assertEqual(metrics['AR1'], 0)
        self.assertEqual(metrics['AR10'], 1)
        self.assertEqual(metrics['AP'], 1)
        metrics = evaluate([(gt(truth(), truth(category=2)),
                             dt((0, 0, 10, 10, .9, 1), (0, 0, 10, 10, .8, 2)))])
        self.assertEqual(metrics['AR1'], .5)
        self.assertEqual(metrics['AR10'], 1)

    def test_classes_receive_equal_macro_weights(self):
        images = [(gt(truth(), truth(category=2), truth(category=3, score=0)),
                   dt((0, 0, 10, 10, .9, 1)))]
        images += [(gt(truth()), dt((0, 0, 10, 10, .9, 1)))] * 2
        metrics = evaluate(images)
        self.assertEqual(metrics['AP'], .5)
        self.assertEqual(metrics['AR500'], .5)
        self.assertEqual(metrics['evaluated_categories'], [1, 2])
        self.assertIsNone(metrics['per_class']['3']['AP'])
        self.assertEqual(metrics['protocol'], PROTOCOL)

    def test_iou_threshold_inclusive_and_no_pixel_plus_one(self):
        metrics = evaluate([(gt(truth()), dt((0, 0, 5, 10, .9, 1)))])
        self.assertAlmostEqual(metrics['AP'], .1)
        self.assertEqual(metrics['AP50'], 1)
        self.assertEqual(metrics['AP75'], 0)

    def test_voc_integral_precision_envelope(self):
        metrics = evaluate([(gt(truth(), truth(20, 0)),
                             dt((0, 0, 10, 10, .9, 1), (50, 50, 10, 10, .8, 1),
                                (20, 0, 10, 10, .7, 1)))])
        self.assertAlmostEqual(metrics['AP'], 5 / 6)

    def test_tied_scores_stable_and_tied_gt_last_wins(self):
        wrong = (50, 50, 10, 10, .9, 1)
        right = (0, 0, 10, 10, .9, 1)
        self.assertEqual(evaluate([(gt(truth()), dt(wrong, right))])['AP'], .5)
        self.assertEqual(evaluate([(gt(truth()), dt(right, wrong))])['AP'], 1)
        metrics = evaluate([(gt(truth(), truth(2, 0)),
                             dt((1, 0, 10, 10, .9, 1), (0, 0, 10, 10, .8, 1)))])
        self.assertEqual(metrics['AP75'], 1)

    def test_max500_cap_is_global(self):
        detections = [(30, 30, 1, 1, 1 - index / 1000, 11) for index in range(500)]
        detections.append((0, 0, 10, 10, 0, 1))
        metrics = evaluate([(gt(truth()), dt(*detections))])
        self.assertEqual(metrics['AP'], 0)
        self.assertEqual(metrics['AR500'], 0)
        self.assertEqual(metrics['max_dets'], list(MAX_DETS))

    def test_no_valid_gt_returns_null_and_empty_predictions_zero(self):
        for images in ([], [(gt(), dt())], [(gt(truth(score=0)), dt())],
                       [(gt(truth(category=11)), dt((0, 0, 10, 10, .9, 11)))]):
            with self.subTest(images=images):
                metrics = evaluate(images)
                self.assertIsNone(metrics['AP'])
                self.assertIsNone(metrics['AR500'])
        metrics = evaluate([(gt(truth()), dt())])
        self.assertEqual(metrics['AP'], 0)
        self.assertEqual(metrics['AR500'], 0)

    def test_rejects_unfiltered_regions_and_invalid_detections(self):
        with self.assertRaises(ValueError):
            evaluate([(gt(truth(category=0, score=0)), dt())])
        for invalid in ((0, 0, 10, 10, .5, 0), (0, 0, 10, 10, .5, 12),
                        (0, 0, 10, 10, 1.1, 1), (0, 0, -1, 10, .5, 1),
                        (0, 0, 10, 10, float('nan'), 1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                evaluate([(gt(truth()), dt(invalid))])


if __name__ == '__main__':
    unittest.main()
