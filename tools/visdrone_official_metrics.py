"""Python port of the pinned VisDrone2018 DET MATLAB evaluator.

Source: https://github.com/VisDrone/VisDrone2018-DET-toolkit/tree/
005445782213e20cb91bc50a597db3dd949e749a

This preserves the source's repeated ``evalClass`` entries, score-zero GT in
recall denominators, and detection-file row budgets. It does not claim numerical
parity against a MATLAB execution: ``matlab_parity_verified`` remains false.
Input validation and the separately tested ignored-region raster implementation
are shared with ``visdrone_metrics``; matching and metric aggregation below are
independent of the diagnostic evaluator. All exposed metric values use 0..1,
whereas the MATLAB entry point displays percentages.
"""

import numpy as np

from visdrone_metrics import (CLASS_NAMES, MAX_DETS,
                              _detections, _ground_truth,
                              filter_ignored_regions, parse_annotations)


PROTOCOL = 'visdrone-det-toolkit-0054457-python-port'
# MATLAB's colon operator constructs finite floating-point ranges from both
# endpoints toward the middle, rather than rounding decimal percentages or
# repeatedly adding the step. Preserve those doubles at threshold boundaries.
THRESHOLDS = tuple([0.5 + index * 0.05 for index in range(5)]
                   + [0.95 - index * 0.05 for index in range(4, -1, -1)])
SOURCE_COMMIT = '005445782213e20cb91bc50a597db3dd949e749a'
SOURCE_URL = ('https://github.com/VisDrone/VisDrone2018-DET-toolkit/tree/'
              + SOURCE_COMMIT)
NOTES = (
    'Python port of the pinned official DET MATLAB source; MATLAB execution '
    'parity has not been verified. Values are fractions, not percentages.',
    'evalClass repeats a class once per image containing that class, including '
    'score-zero GT; aggregate metrics therefore weight classes by those image '
    'occurrence counts, exactly as calcAccuracy.m indexes AP and AR.',
    'Recall denominators count every GT row for the category, including '
    'score-zero ignored objects. These objects can absorb detections multiple '
    'times using intersection/detection area without contributing true positives.',
    'Per-image budgets take the first 1/10/100/500 detection-file rows before '
    'class filtering. There is no initial whole-image confidence sort. Category '
    '11 consumes this budget but receives no class metric.',
    'Within each class and image, detections sort by descending score and GT '
    'sort ordinary before ignored. Equal-score order is stable; an equal-overlap '
    'candidate replaces the previous best GT. Ordinary GT take priority.',
    'Category-zero ignored regions follow the official union raster, MATLAB '
    'half-away rounding and one-based integral queries; coverage >= 0.5 removes '
    'both GT and detections. GT score is then inverted for matching.',
    'AP is the VOC precision-envelope integral from the 500-row budget; AR is '
    'evaluated at each budget and IoU 0.50:0.05:0.95. Absent or all-ignored '
    'classes have zero per-class metrics; an empty evalClass makes overall '
    'metrics undefined (JSON null rather than MATLAB NaN).',
)


def _five_columns(value, label):
    rows = np.asarray(value, dtype=np.float64)
    if not rows.size:
        if rows.ndim == 2 and rows.shape[1] != 5:
            raise ValueError(f'{label}: expected five columns')
        return np.empty((0, 5), dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 5 or not np.isfinite(rows).all():
        raise ValueError(f'{label}: expected a finite N x 5 array')
    if np.any(rows[:, 2:4] <= 0):
        raise ValueError(f'{label}: box dimensions must be positive')
    return rows


def comp_oas(det, gt, ignored=None):
    """Port of compOas.m: continuous xywh IoU or IoD for ignored GT.

    No inclusive-coordinate ``+1`` is used here. The ignored-region raster
    preprocessing is a distinct operation with its own one-based semantics.
    """
    det = np.asarray(det, dtype=np.float64).reshape(-1, 4)
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
    if ignored is None:
        ignored = np.zeros(len(gt), dtype=bool)
    ignored = np.asarray(ignored, dtype=bool)
    if ignored.shape != (len(gt),):
        raise ValueError('ignored: expected one flag per GT')
    if not len(det) or not len(gt):
        return np.zeros((len(det), len(gt)), dtype=np.float64)
    extent = (np.minimum(det[:, None, :2] + det[:, None, 2:4],
                         gt[None, :, :2] + gt[None, :, 2:4])
              - np.maximum(det[:, None, :2], gt[None, :, :2]))
    intersection = np.maximum(extent, 0).prod(axis=2)
    det_area = det[:, 2] * det[:, 3]
    gt_area = gt[:, 2] * gt[:, 3]
    denominator = det_area[:, None] + gt_area[None, :] - intersection
    denominator[:, ignored] = det_area[:, None]
    return intersection / denominator


def _match_sorted(overlaps, ordinary_count, threshold):
    """Equivalent greedy matcher for sorted GT, with mul=0 as in calcAccuracy.

    Keeping overlaps cached across thresholds changes no source decisions.
    Selecting the last maximum implements the source's ``oa < bstOa`` test.
    """
    flags = np.zeros(len(overlaps), dtype=np.int8)
    matched = np.zeros(ordinary_count, dtype=bool)
    for index, row in enumerate(overlaps):
        if ordinary_count:
            candidates = np.where(matched, -1.0, row[:ordinary_count])
            best = ordinary_count - 1 - int(np.argmax(candidates[::-1]))
            if candidates[best] >= threshold:
                matched[best] = True
                flags[index] = 1
                continue
        if np.any(row[ordinary_count:] >= threshold):
            flags[index] = -1
    return matched, flags


def eval_res(gt0, dt0, threshold=0.7, mul=False):
    """Port of evalRes.m, accepting xywh-ignore and xywh-score matrices.

    The GT fifth column here is an *ignore flag*, not the raw annotation score.
    The high-level evaluate() accepts raw annotation scores and inverts them.
    Returns sorted GT xywh-match and DT xywh-score-match matrices.
    """
    gt0, dt0 = _five_columns(gt0, 'gt0'), _five_columns(dt0, 'dt0')
    if not np.isin(gt0[:, 4], (0, 1)).all():
        raise ValueError('gt0: fifth column must be an ignore flag in {0,1}')
    gt = gt0[np.argsort(gt0[:, 4], kind='stable')].copy()
    dt = dt0[np.argsort(-dt0[:, 4], kind='stable')]
    dt = np.column_stack((dt, np.zeros(len(dt))))
    gt[:, 4] = -gt[:, 4]
    overlaps = comp_oas(dt[:, :4], gt[:, :4], gt[:, 4] == -1)
    if not mul:
        ordinary_count = int(np.count_nonzero(gt[:, 4] == 0))
        matched, flags = _match_sorted(overlaps, ordinary_count, threshold)
        gt[:ordinary_count, 4] = matched.astype(np.int8)
        dt[:, 5] = flags
        return gt, dt
    # Preserve even the source's rarely used mul branch literally: a match to
    # an already-matched GT sets bstm=-1. calcAccuracy always uses mul=0.
    for d in range(len(dt)):
        best_overlap, best_gt, best_match = threshold, -1, 0
        for g in range(len(gt)):
            match = gt[g, 4]
            if best_match != 0 and match == -1:
                break
            if overlaps[d, g] < best_overlap:
                continue
            best_overlap, best_gt = overlaps[d, g], g
            best_match = 1 if match == 0 else -1
        if best_match == -1:
            dt[d, 5] = -1
        elif best_match == 1:
            gt[best_gt, 4] = 1
            dt[d, 5] = 1
    return gt, dt


def voc_ap(recall, precision):
    """Port of VOCap.m's continuous precision-envelope integral."""
    recall = np.asarray(recall, dtype=np.float64).reshape(-1)
    precision = np.asarray(precision, dtype=np.float64).reshape(-1)
    if recall.shape != precision.shape:
        raise ValueError('recall and precision must have equal lengths')
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    changes = np.flatnonzero(mrec[1:] != mrec[:-1]) + 1
    return float(np.sum((mrec[changes] - mrec[changes - 1]) * mpre[changes]))


def drop_objects_in_igr(gt, det, image_height, image_width):
    """Port of dropObjectsInIgr.m; returns GT/DT in unchanged source row order."""
    gt, det, _ = filter_ignored_regions(gt, det, image_height, image_width)
    return gt, det


def save_anno_res(gt, det, image_height, image_width):
    """Port of saveAnnoRes.m's per-image transformation, including score flip.

    Unlike evaluate(), the returned GT fifth column is the *ignore flag*.
    File loading is handled by the CLI; this function performs its per-image
    array transformation without needing MATLAB or an image-decoding library.
    """
    gt, det = drop_objects_in_igr(gt, det, image_height, image_width)
    gt[:, 4] = 1 - gt[:, 4]
    return gt, det


def evaluate(images):
    """Port of calcAccuracy.m over region-filtered (raw GT, DT) image tuples.

    GT is N x 8 (raw score 1=ordinary, 0=ignored); DT is N x 6. Detection
    input order is the result-file order and must be preserved by callers.
    Returns 0..1 metrics, per-class details, occurrence weights, and full AP/AR
    matrices for source comparison. No category-zero regions may remain.
    """
    prepared = []
    for gt, det in images:
        gt, det = _ground_truth(gt), _detections(det)
        if np.any(gt[:, 5] == 0):
            raise ValueError('evaluate requires category-zero regions to be filtered first')
        prepared.append((gt, det))
    # Keep the official percentage representation through calcAccuracy's
    # accumulation and mean2 aggregation. Convert only exposed fraction fields.
    ap = np.zeros((10, 10), dtype=np.float64)
    ar = np.zeros((10, 10, 4), dtype=np.float64)
    occurrences = np.zeros(10, dtype=np.int64)
    per_class = {}
    for class_index, name in enumerate(CLASS_NAMES):
        category = class_index + 1
        cache = []
        total_gt = ignored_gt = 0
        for gt, det in prepared:
            selected_gt = gt[gt[:, 5] == category]
            occurrences[class_index] += int(len(selected_gt) > 0)
            total_gt += len(selected_gt)
            # saveAnnoRes.m flips raw score, then evalRes.m sorts ignore last.
            selected_gt = selected_gt[np.argsort(1 - selected_gt[:, 4], kind='stable')]
            ignored = selected_gt[:, 4] == 0
            ordinary_count = int(np.count_nonzero(~ignored))
            ignored_gt += int(np.count_nonzero(ignored))
            # calcAccuracy.m applies maxDets to ORIGINAL rows, before class
            # selection. Sort only this class, retaining original row indices.
            prefix = det[:MAX_DETS[-1]]
            positions = np.flatnonzero(prefix[:, 5] == category)
            order = np.argsort(-prefix[positions, 4], kind='stable')
            positions = positions[order]
            selected_det = prefix[positions]
            cache.append((selected_det[:, 4], positions,
                          comp_oas(selected_det[:, :4], selected_gt[:, :4], ignored),
                          ordinary_count))
        for threshold_index, threshold in enumerate(THRESHOLDS):
            for budget_index, budget in enumerate(MAX_DETS):
                all_scores, all_flags = [], []
                for confidence, positions, overlaps, ordinary_count in cache:
                    eligible = positions < budget
                    _, flags = _match_sorted(overlaps[eligible], ordinary_count, threshold)
                    all_scores.append(confidence[eligible])
                    all_flags.append(flags)
                scores = np.concatenate(all_scores) if all_scores else np.empty(0)
                flags = np.concatenate(all_flags) if all_flags else np.empty(0, dtype=np.int8)
                flags = flags[np.argsort(-scores, kind='stable')]
                tp = np.cumsum(flags == 1)
                recall = tp / max(1, total_gt)
                if len(recall):
                    ar[class_index, threshold_index, budget_index] = float(np.max(recall)) * 100
                if budget == MAX_DETS[-1]:
                    fp = np.cumsum(flags == 0)
                    precision = tp / np.maximum(1, tp + fp)
                    ap[class_index, threshold_index] = voc_ap(recall, precision) * 100
        result = dict(name=name, gt_count=total_gt, ordinary_gt_count=total_gt - ignored_gt,
                      ignored_gt_count=ignored_gt, recall_denominator=max(1, total_gt),
                      image_occurrence_count=int(occurrences[class_index]),
                      AP=float(np.mean(ap[class_index])) / 100,
                      AP50=float(ap[class_index, 0]) / 100,
                      AP75=float(ap[class_index, 5]) / 100)
        result.update({f'AR{budget}': float(np.mean(ar[class_index, :, index])) / 100
                       for index, budget in enumerate(MAX_DETS)})
        per_class[str(category)] = result
    eval_class = [category for category, count in enumerate(occurrences, 1)
                  for _ in range(int(count))]
    total_occurrences = int(occurrences.sum())
    weights = occurrences / total_occurrences if total_occurrences else np.zeros(10)
    for category, weight in enumerate(weights, 1):
        per_class[str(category)]['aggregation_weight'] = float(weight)
    indices = np.asarray(eval_class, dtype=np.intp) - 1

    def mean2_fraction(values):
        # MATLAB mean2 consumes all entries of the repeated class selection.
        # Match its column-major element order before converting percentages.
        return (float(np.mean(values.ravel(order='F'))) / 100
                if values.size else None)

    overall = dict(AP=mean2_fraction(ap[indices, :]),
                   AP50=mean2_fraction(ap[indices, 0]),
                   AP75=mean2_fraction(ap[indices, 5]))
    overall.update({f'AR{budget}': mean2_fraction(ar[indices, :, index])
                    for index, budget in enumerate(MAX_DETS)})
    return dict(protocol=PROTOCOL, source_commit=SOURCE_COMMIT, source_url=SOURCE_URL,
                matlab_parity_verified=False, notes=list(NOTES), image_count=len(prepared),
                evaluated_categories=[index + 1 for index in range(10) if occurrences[index]],
                eval_class=eval_class,
                class_occurrence_counts={str(index + 1): int(count)
                                         for index, count in enumerate(occurrences)},
                class_weights={str(index + 1): float(weight)
                               for index, weight in enumerate(weights)},
                iou_thresholds=list(THRESHOLDS), max_dets=list(MAX_DETS),
                metric_units='fraction', per_class=per_class,
                ap_by_class_iou=(ap / 100).tolist(),
                ar_by_class_iou_max_dets=(ar / 100).tolist(),
                ap_percent_by_class_iou=ap.tolist(),
                ar_percent_by_class_iou_max_dets=ar.tolist(),
                matrix_units=dict(ap_by_class_iou='fraction',
                                  ar_by_class_iou_max_dets='fraction',
                                  ap_percent_by_class_iou='percent',
                                  ar_percent_by_class_iou_max_dets='percent'), **overall)
