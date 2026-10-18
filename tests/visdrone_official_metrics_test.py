#!/usr/bin/env python3
"""Source-derived goldens for the pinned official protocol Python port.

These checks exercise known diagnostic/official differences. They do not claim
that MATLAB ran, and deliberately require matlab_parity_verified to stay false.
"""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from visdrone_official_metrics import (MAX_DETS, PROTOCOL, SOURCE_COMMIT, THRESHOLDS,
                                       comp_oas, drop_objects_in_igr, eval_res,
                                       evaluate, save_anno_res, voc_ap)
from official_matlab_reference import (reference_accuracy, reference_eval_res,
                                        reference_filter_ignored_regions)


def gt(*rows):
    return np.asarray(rows, dtype=np.float64).reshape(-1, 8)


def dt(*rows):
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6)


def truth(x=0, y=0, w=10, h=10, score=1, category=1):
    return (x, y, w, h, score, category, 0, 0)


class OfficialMetricsTests(unittest.TestCase):
    def test_metadata_and_complete_tensor_shapes(self):
        metrics = evaluate([(gt(truth()), dt((0, 0, 10, 10, .9, 1)))])
        self.assertEqual(metrics['protocol'], PROTOCOL)
        self.assertEqual(metrics['source_commit'], SOURCE_COMMIT)
        self.assertFalse(metrics['matlab_parity_verified'])
        self.assertEqual(np.shape(metrics['ap_by_class_iou']), (10, 10))
        self.assertEqual(np.shape(metrics['ar_by_class_iou_max_dets']), (10, 10, 4))
        self.assertEqual(metrics['metric_units'], 'fraction')
        self.assertEqual(metrics['matrix_units']['ap_percent_by_class_iou'], 'percent')
        self.assertEqual(metrics['ap_percent_by_class_iou'][0], [100] * 10)
        self.assertEqual(metrics['max_dets'], list(MAX_DETS))
        self.assertEqual(metrics['AP'], 1)
        self.assertEqual(metrics['AP50'], 1)
        self.assertEqual(metrics['AP75'], 1)
        self.assertEqual(metrics['AR1'], 1)
        json.dumps(metrics, allow_nan=False)

    def test_repeated_eval_class_weights_include_ignored_only_classes(self):
        images = [(gt(truth(), truth(category=2), truth(category=3, score=0)),
                   dt((0, 0, 10, 10, .9, 1)))]
        images += [(gt(truth()), dt((0, 0, 10, 10, .9, 1)))] * 2
        metrics = evaluate(images)
        self.assertEqual(metrics['eval_class'], [1, 1, 1, 2, 3])
        self.assertEqual(metrics['evaluated_categories'], [1, 2, 3])
        self.assertEqual(metrics['class_occurrence_counts']['1'], 3)
        self.assertEqual(metrics['class_weights']['1'], .6)
        self.assertEqual(metrics['class_weights']['2'], .2)
        self.assertEqual(metrics['class_weights']['3'], .2)
        self.assertEqual(metrics['AP'], .6)  # diagnostic protocol gives .5
        self.assertEqual(metrics['AR500'], .6)
        self.assertEqual(metrics['per_class']['3']['AP'], 0)

    def test_image_occurrences_are_not_object_counts(self):
        images = [(gt(truth(), truth(20, 0), truth(category=2)),
                   dt((0, 0, 10, 10, .9, 1), (20, 0, 10, 10, .8, 1)))]
        metrics = evaluate(images)
        self.assertEqual(metrics['eval_class'], [1, 2])
        self.assertEqual(metrics['AP'], .5)
        self.assertEqual(metrics['per_class']['1']['gt_count'], 2)

    def test_score0_repeated_absorption_and_included_denominator(self):
        annotations = gt(truth(), truth(20, 0, 20, 20, score=0))
        detections = dt((20, 0, 2, 2, .99, 1), (21, 1, 2, 2, .98, 1),
                        (0, 0, 10, 10, .9, 1))
        metrics = evaluate([(annotations, detections)])
        self.assertEqual(metrics['AP'], .5)  # diagnostic protocol gives 1
        self.assertEqual(metrics['AR1'], 0)
        self.assertEqual(metrics['AR10'], .5)
        self.assertEqual(metrics['per_class']['1']['gt_count'], 2)
        self.assertEqual(metrics['per_class']['1']['ordinary_gt_count'], 1)
        self.assertEqual(metrics['per_class']['1']['ignored_gt_count'], 1)
        self.assertEqual(metrics['per_class']['1']['recall_denominator'], 2)

    def test_prefix_budget_precedes_sort_and_class_filter(self):
        annotations = gt(truth())
        # A lower-score correct detection is first in the result file.
        detections = dt((0, 0, 10, 10, .2, 1), (30, 30, 10, 10, .9, 1))
        metrics = evaluate([(annotations, detections)])
        self.assertEqual(metrics['AR1'], 1)  # sorting the full image gives 0
        self.assertEqual(metrics['AP'], .5)  # within-class sorting still applies
        metrics = evaluate([(annotations, dt((30, 30, 10, 10, .1, 11),
                                            (0, 0, 10, 10, .9, 1)))])
        self.assertEqual(metrics['AR1'], 0)  # others consumes the first row
        self.assertEqual(metrics['AR10'], 1)

    def test_max500_uses_original_rows_even_when_last_score_is_highest(self):
        detections = [(30, 30, 1, 1, .01, 11)] * 500
        detections.append((0, 0, 10, 10, 1, 1))
        metrics = evaluate([(gt(truth()), dt(*detections))])
        self.assertEqual(metrics['AP'], 0)
        self.assertEqual(metrics['AR500'], 0)

    def test_normal_gt_preferred_even_if_ignore_overlap_is_higher(self):
        # IoU=.5 for ordinary GT; IoD=1 for the larger ignored region.
        gt_input = np.array([[0, 0, 20, 20, 1], [0, 0, 10, 10, 0]], dtype=float)
        dt_input = np.array([[0, 0, 5, 10, .9]], dtype=float)
        matched_gt, matched_dt = eval_res(gt_input, dt_input, .5)
        self.assertEqual(matched_gt[:, 4].tolist(), [1, -1])
        self.assertEqual(matched_dt[:, 5].tolist(), [1])

    def test_ignore_can_absorb_multiple_detections_using_iod(self):
        matched_gt, matched_dt = eval_res([[0, 0, 100, 100, 1]],
                                          [[0, 0, 2, 2, .9], [1, 1, 2, 2, .8]], .95)
        self.assertEqual(matched_gt[:, 4].tolist(), [-1])
        self.assertEqual(matched_dt[:, 5].tolist(), [-1, -1])
        overlap = comp_oas([[0, 0, 2, 2]], [[0, 0, 100, 100]], [False])
        self.assertEqual(overlap[0, 0], .0004)

    def test_tied_iou_chooses_last_gt_and_stable_gt_order(self):
        matched_gt, matched_dt = eval_res([[0, 0, 10, 10, 0], [2, 0, 10, 10, 0]],
                                          [[1, 0, 10, 10, .9]], .75)
        self.assertEqual(matched_gt[:, 4].tolist(), [0, 1])
        self.assertEqual(matched_dt[:, 5].tolist(), [1])
        metrics = evaluate([(gt(truth(), truth(2, 0)),
                             dt((1, 0, 10, 10, .9, 1), (0, 0, 10, 10, .8, 1)))])
        self.assertEqual(metrics['AP75'], 1)

    def test_score_ties_stable_within_image(self):
        wrong = (50, 50, 10, 10, .9, 1)
        right = (0, 0, 10, 10, .9, 1)
        self.assertEqual(evaluate([(gt(truth()), dt(wrong, right))])['AP'], .5)
        self.assertEqual(evaluate([(gt(truth()), dt(right, wrong))])['AP'], 1)

    def test_score_ties_stable_across_images(self):
        false_positive = (gt(), dt((50, 50, 10, 10, .9, 1)))
        true_positive = (gt(truth()), dt((0, 0, 10, 10, .9, 1)))
        self.assertEqual(evaluate([false_positive, true_positive])['AP'], .5)
        self.assertEqual(evaluate([true_positive, false_positive])['AP'], 1)

    def test_voc_integral_uses_precision_envelope_not_101_point_grid(self):
        self.assertAlmostEqual(voc_ap([.5, .5, 1], [1, .5, 2 / 3]), 5 / 6)
        self.assertEqual(voc_ap([], []), 0)
        self.assertEqual(voc_ap([.5], [1]), .5)
        metrics = evaluate([(gt(truth(), truth(20, 0)),
                             dt((0, 0, 10, 10, .9, 1), (50, 50, 10, 10, .8, 1),
                                (20, 0, 10, 10, .7, 1)))])
        self.assertAlmostEqual(metrics['AP'], 5 / 6)

    def test_thresholds_preserve_matlab_colon_double_boundaries(self):
        self.assertEqual(len(THRESHOLDS), 10)
        self.assertEqual(THRESHOLDS[6], .95 - 3 * .05)
        self.assertEqual(THRESHOLDS[8], .95 - .05)
        self.assertLess(THRESHOLDS[6], .8)
        self.assertLess(THRESHOLDS[8], .9)
        metrics = evaluate([(gt(truth()), dt((0, 0, 5, 10, .9, 1)))])
        self.assertEqual(metrics['AP50'], 1)  # inclusive threshold, xywh no +1
        self.assertAlmostEqual(metrics['AP'], .1)

    def test_allignored_classes_zero_but_present_in_eval_class(self):
        metrics = evaluate([(gt(truth(score=0)), dt((0, 0, 10, 10, .9, 1)))])
        self.assertEqual(metrics['eval_class'], [1])
        self.assertEqual(metrics['AP'], 0)
        self.assertEqual(metrics['AR500'], 0)
        self.assertEqual(metrics['per_class']['1']['AP'], 0)

    def test_empty_evalclass_overall_null_perclass_zero(self):
        cases = [[], [(gt(), dt())], [(gt(), dt((0, 0, 10, 10, .9, 1)))],
                 [(gt(truth(category=11)), dt((0, 0, 10, 10, .9, 11)))]]
        for images in cases:
            with self.subTest(images=images):
                metrics = evaluate(images)
                self.assertIsNone(metrics['AP'])
                self.assertIsNone(metrics['AR500'])
                self.assertEqual(metrics['eval_class'], [])
                self.assertEqual(metrics['per_class']['1']['AP'], 0)
                self.assertEqual(metrics['class_weights']['1'], 0)
                json.dumps(metrics, allow_nan=False)

    def test_no_detections_with_gt_is_zero(self):
        metrics = evaluate([(gt(truth()), dt())])
        self.assertEqual(metrics['AP'], 0)
        self.assertEqual(metrics['AR500'], 0)

    def test_preprocessing_removes_union_at_half_and_preserves_row_order(self):
        annotations = gt(truth(1, 1, 3, 4, category=0, score=0),
                         truth(3, 1, 3, 4, category=0, score=0),
                         truth(1, 1, 10, 4), truth(1, 1, 12, 4))
        detections = dt((1, 1, 10, 4, .9, 1), (1, 1, 12, 4, .1, 1),
                        (30, 1, 2, 2, .8, 11))
        filtered_gt, filtered_dt = drop_objects_in_igr(annotations, detections, 10, 40)
        self.assertEqual(filtered_gt[:, 2].tolist(), [12])
        self.assertEqual(filtered_dt[:, 4].tolist(), [.1, .8])

    def test_save_anno_res_flips_score_without_mutating_input(self):
        annotations = gt(truth(score=0), truth(20, 0, score=1))
        detections = dt((0, 0, 10, 10, .2, 1), (20, 0, 10, 10, .9, 1))
        original_gt, original_dt = annotations.copy(), detections.copy()
        official_gt, official_dt = save_anno_res(annotations, detections, 40, 40)
        self.assertEqual(official_gt[:, 4].tolist(), [1, 0])
        np.testing.assert_array_equal(official_dt, detections)
        evaluate([(annotations, detections)])
        np.testing.assert_array_equal(annotations, original_gt)
        np.testing.assert_array_equal(detections, original_dt)

    def test_eval_res_mul_branch_preserves_source_behavior(self):
        # The source marks a second match as -1 when mul=true, although its
        # documentation suggests ordinary GT can produce multiple TP matches.
        _, matched = eval_res([[0, 0, 10, 10, 0]],
                              [[0, 0, 10, 10, .9], [0, 0, 10, 10, .8]], .5, mul=True)
        self.assertEqual(matched[:, 5].tolist(), [1, -1])

    def test_rejects_unfiltered_regions_and_malformed_inputs(self):
        with self.assertRaises(ValueError):
            evaluate([(gt(truth(score=0, category=0)), dt())])
        for bad in ((0, 0, 10, 10, .5, 0), (0, 0, -1, 10, .5, 1),
                    (0, 0, 10, 10, float('nan'), 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evaluate([(gt(truth()), dt(bad))])
        with self.assertRaises(ValueError):
            eval_res([[0, 0, 10, 10, -1]], [])

    def test_randomized_literal_reference_including_masks_and_unsorted_rows(self):
        # This independent reference retains MATLAB's loops and percentage
        # intermediates. It is a source translation, not a MATLAB runtime oracle.
        rng = np.random.default_rng(386783)
        for fixture in range(24):
            images = []
            for image_index in range(int(rng.integers(1, 5))):
                annotations = []
                for _ in range(int(rng.integers(0, 9))):
                    x, y = rng.integers(0, 20, size=2)
                    w, h = rng.integers(1, 11, size=2)
                    category = int(rng.choice([0, 1, 2, 3, 4, 11]))
                    score = int(rng.integers(0, 2))
                    annotations.append(truth(x, y, w, h, score, category))
                # Make ignored-mask fixtures deterministic as well as random.
                if fixture % 3 == 0:
                    annotations.append(truth(1, 1, 5, 5, score=0, category=0))
                detections = []
                for _ in range(int(rng.integers(0, 18))):
                    x, y = rng.integers(-3, 24, size=2)
                    w, h = rng.integers(1, 11, size=2)
                    score = float(rng.choice([0, .2, .8, .8, 1]))
                    category = int(rng.choice([1, 2, 3, 4, 11]))
                    detections.append((x, y, w, h, score, category))
                # Include true matches and score-zero absorption opportunities.
                for annotation in annotations:
                    if annotation[5] != 0 and rng.random() < .8:
                        detections.append((*annotation[:4],
                                           float(rng.choice([.2, .8])), annotation[5]))
                rng.shuffle(detections)
                annotations, detections = gt(*annotations), dt(*detections)
                filtered = drop_objects_in_igr(annotations, detections, 24, 24)
                reference_filtered = reference_filter_ignored_regions(
                    annotations, detections, 24, 24)
                with self.subTest(fixture=fixture, image=image_index):
                    np.testing.assert_array_equal(filtered[0], reference_filtered[0])
                    np.testing.assert_array_equal(filtered[1], reference_filtered[1])
                images.append(filtered)
            actual, expected = evaluate(images), reference_accuracy(images)
            with self.subTest(fixture=fixture):
                self.assertEqual(actual['eval_class'], expected['eval_class'])
                np.testing.assert_allclose(actual['ap_by_class_iou'],
                                           expected['AP'] / 100, rtol=0, atol=1e-12)
                np.testing.assert_allclose(actual['ar_by_class_iou_max_dets'],
                                           expected['AR'] / 100, rtol=0, atol=1e-12)
                np.testing.assert_allclose(actual['ap_percent_by_class_iou'],
                                           expected['AP'], rtol=0, atol=1e-12)
                np.testing.assert_allclose(actual['ar_percent_by_class_iou_max_dets'],
                                           expected['AR'], rtol=0, atol=1e-12)
                for key, metric in expected['metrics'].items():
                    if np.isnan(metric):
                        self.assertIsNone(actual[key])
                    else:
                        self.assertAlmostEqual(actual[key], metric, delta=1e-12)

    def test_randomized_literal_eval_res_including_mul(self):
        rng = np.random.default_rng(102018)
        for fixture in range(40):
            annotations, detections = [], []
            for _ in range(int(rng.integers(0, 10))):
                annotations.append((*rng.integers(0, 10, 2), *rng.integers(1, 12, 2),
                                    int(rng.integers(0, 2))))
            for _ in range(int(rng.integers(0, 18))):
                detections.append((*rng.integers(-2, 12, 2), *rng.integers(1, 12, 2),
                                   float(rng.choice([.2, .8, .8, 1]))))
            threshold = float(rng.choice(THRESHOLDS))
            multiple = bool(fixture % 2)
            actual = eval_res(annotations, detections, threshold, mul=multiple)
            expected = reference_eval_res(annotations, detections, threshold,
                                          multiple=multiple)
            with self.subTest(fixture=fixture, multiple=multiple):
                np.testing.assert_array_equal(actual[0], expected[0])
                np.testing.assert_array_equal(actual[1], expected[1])


if __name__ == '__main__':
    unittest.main()
