"""Explicit VisDrone DET diagnostic metrics; NumPy is the only dependency.

``visdrone-det-python-macro-v1`` follows the local VisDrone2018 DET toolkit's
ignored-region raster/integral queries, greedy matching and VOC integral AP.
It intentionally uses equal class weights and excludes score-zero GT from the
recall denominator. These fix two behaviours in the local MATLAB code, so this
protocol is neither COCO AP nor a claim of official MATLAB numerical parity.
"""
from pathlib import Path

import numpy as np


PROTOCOL = 'visdrone-det-python-macro-v1'
THRESHOLDS = tuple((50 + 5 * index) / 100 for index in range(10))
MAX_DETS = (1, 10, 100, 500)
CLASS_NAMES = ('pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
               'tricycle', 'awning-tricycle', 'bus', 'motor')
METRICS = ('AP', 'AP50', 'AP75', 'AR1', 'AR10', 'AR100', 'AR500')
NOTES = (
    'Diagnostic Python protocol; official MATLAB parity has not been established.',
    'Classes 1..10 with at least one score-one GT receive equal macro weights; '
    'score-zero GT are excluded from recall denominators. This intentionally '
    'differs from the local MATLAB repeated evalClass weights and GT denominator.',
    'Category-zero ignored regions use the local toolkit union raster, MATLAB '
    'half-away rounding and one-based integral query; coverage >= 0.5 removes '
    'both GT and detections before evaluation.',
    'All eleven detection classes are stably sorted by descending confidence; '
    'per-image budgets 1/10/100/500 apply before class filtering, so others '
    '(category 11) consumes the budget without receiving a class metric.',
    'Greedy matching prefers ordinary GT; score-zero GT absorb multiple '
    'detections using intersection/detection-area. AP uses the VOC precision '
    'envelope integral at IoU 0.50:0.05:0.95, not COCO 101-point sampling.',
)


def _matrix(value, columns, label):
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        if array.ndim == 2 and array.shape[1] != columns:
            raise ValueError(f'{label}: expected {columns} columns')
        return np.empty((0, columns), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f'{label}: expected an N x {columns} array')
    if not np.isfinite(array).all():
        raise ValueError(f'{label}: all values must be finite')
    if np.any(np.abs(array[:, :4]) > 2**53 - 1):
        raise ValueError(f'{label}: coordinates exceed exact integer range')
    if np.any(array[:, 2:4] <= 0):
        raise ValueError(f'{label}: width and height must be positive')
    return array


def _ground_truth(value):
    array = _matrix(value, 8, 'annotations')
    if np.any(array != np.rint(array)):
        raise ValueError('annotations: all eight fields must be integers')
    if np.any(array[:, :2] < 0):
        raise ValueError('annotations: left and top must be nonnegative')
    for column, allowed, label in ((4, (0, 1), 'score'),
                                    (5, tuple(range(12)), 'category'),
                                    (6, (0, 1), 'truncation'),
                                    (7, (0, 1, 2), 'occlusion')):
        if not np.isin(array[:, column], allowed).all():
            raise ValueError(f'annotations: invalid {label}')
    return array


def _detections(value):
    array = _matrix(value, 6, 'detections')
    if np.any((array[:, 4] < 0) | (array[:, 4] > 1)):
        raise ValueError('detections: confidence must be in [0, 1]')
    if not np.isin(array[:, 5], tuple(range(1, 12))).all():
        raise ValueError('detections: category must be an integer in 1..11')
    return array


def parse_annotations(path):
    """Read GT CSV as float64 N x 8, rejecting invalid schema and field values.

    Empty files are valid. Blank lines are skipped; every nonblank line must
    have exactly eight finite integer fields with positive box dimensions.
    """
    path = Path(path)
    rows = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split(',')
        if len(fields) != 8 or any(not field.strip() for field in fields):
            raise ValueError(f'{path}:{number}: expected eight nonempty CSV fields')
        try:
            row = np.asarray([[float(field) for field in fields]], dtype=np.float64)
            _ground_truth(row)
        except (ValueError, OverflowError) as error:
            raise ValueError(f'{path}:{number}: {error}') from error
        rows.append(row[0])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 8)


def _round_half_away(value):
    return np.copysign(np.floor(np.abs(value) + 0.5), value)


def filter_ignored_regions(gt, det, height, width):
    """Remove category-zero regions and GT/DT with union coverage >= one half.

    GT has eight annotation fields; DT has x,y,w,h,confidence,category. Match
    coordinates remain untouched: rounding applies only to the ignore query.
    The one-based closed mask and integral corner offsets deliberately preserve
    the local MATLAB toolkit, including its unclipped denominator at boundaries.
    """
    gt, det = _ground_truth(gt), _detections(det)
    if (isinstance(height, (bool, np.bool_)) or isinstance(width, (bool, np.bool_))
            or not isinstance(height, (int, np.integer))
            or not isinstance(width, (int, np.integer)) or min(height, width) < 1):
        raise ValueError('image height and width must be positive integers')
    regions = gt[gt[:, 5] == 0]
    objects = gt[gt[:, 5] != 0]
    gt_count, det_count = len(objects), len(det)
    if len(regions):
        mask = np.zeros((height, width), dtype=np.uint8)
        for region in regions:
            x, y, w, h = (max(1, int(value)) for value in region[:4])
            # MATLAB x:x+w is inclusive and starts at one.
            mask[y - 1:min(height, y + h), x - 1:min(width, x + w)] = 1
        integral = np.zeros((height + 1, width + 1), dtype=np.int64)
        integral[1:, 1:] = mask.cumsum(axis=0, dtype=np.int64).cumsum(axis=1)

        def keep(rows):
            positions = np.maximum(1, _round_half_away(rows[:, :4]))
            x = np.clip(positions[:, 0], 1, width).astype(np.intp)
            y = np.clip(positions[:, 1], 1, height).astype(np.intp)
            right = np.minimum(width, x + positions[:, 2]).astype(np.intp)
            bottom = np.minimum(height, y + positions[:, 3]).astype(np.intp)
            covered = (integral[y, x] + integral[bottom, right]
                       - integral[y, right] - integral[bottom, x])
            fraction = covered / (positions[:, 2] * positions[:, 3])
            return rows[fraction < 0.5]

        objects, det = keep(objects), keep(det)
    stats = dict(ignored_region_count=len(regions), gt_input=len(gt), det_input=det_count,
                 gt_removed_in_regions=gt_count - len(objects),
                 det_removed_in_regions=det_count - len(det),
                 gt_remaining=len(objects), det_remaining=len(det),
                 score0_objects_remaining=int(np.count_nonzero(objects[:, 4] == 0)),
                 others_gt_remaining=int(np.count_nonzero(objects[:, 5] == 11)),
                 others_det_remaining=int(np.count_nonzero(det[:, 5] == 11)))
    return objects.copy(), det.copy(), stats


def _overlaps(det, gt, ignored):
    if not len(det) or not len(gt):
        return np.zeros((len(det), len(gt)), dtype=np.float64)
    lower = np.maximum(det[:, None, :2], gt[None, :, :2])
    upper = np.minimum(det[:, None, :2] + det[:, None, 2:4],
                       gt[None, :, :2] + gt[None, :, 2:4])
    intersection = np.maximum(0, upper - lower).prod(axis=2)
    dt_area = det[:, 2] * det[:, 3]
    gt_area = gt[:, 2] * gt[:, 3]
    denominator = dt_area[:, None] + gt_area[None, :] - intersection
    denominator[:, ignored] = dt_area[:, None]
    return intersection / denominator


def _match(overlaps, ordinary_count, threshold):
    """Return DT flags: 1 true positive, 0 false positive, -1 ignored."""
    flags = np.zeros(len(overlaps), dtype=np.int8)
    available = np.ones(ordinary_count, dtype=bool)
    for index, row in enumerate(overlaps):
        if ordinary_count:
            scores = np.where(available, row[:ordinary_count], -1)
            # MATLAB updates on equality, so the last tied GT wins.
            best = ordinary_count - 1 - int(np.argmax(scores[::-1]))
            if scores[best] >= threshold:
                available[best] = False
                flags[index] = 1
                continue
        if np.any(row[ordinary_count:] >= threshold):
            flags[index] = -1
    return flags


def _voc_ap(recall, precision):
    r = np.concatenate(([0.0], recall, [1.0]))
    p = np.concatenate(([0.0], precision, [0.0]))
    p = np.maximum.accumulate(p[::-1])[::-1]
    changes = np.flatnonzero(r[1:] != r[:-1]) + 1
    return float(np.sum((r[changes] - r[changes - 1]) * p[changes]))


def evaluate(images):
    """Evaluate an iterable of already-region-filtered (GT, DT) image tuples.

    All returned metrics lie in [0,1]; metrics without ordinary GT are None.
    Per-class metrics are keyed by the one-based annotation category as text.
    The input order breaks equal-confidence ties between images deterministically.
    """
    prepared = []
    for gt, det in images:
        gt, det = _ground_truth(gt), _detections(det)
        if np.any(gt[:, 5] == 0):
            raise ValueError('evaluate requires category-zero regions to be filtered first')
        det = det[np.argsort(-det[:, 4], kind='stable')]
        prepared.append((gt, det))
    per_class = {}
    for category, name in enumerate(CLASS_NAMES, 1):
        cache = []
        gt_count = ignored_count = 0
        for gt, det in prepared:
            selected_gt = gt[gt[:, 5] == category]
            selected_gt = selected_gt[np.argsort(selected_gt[:, 4] == 0, kind='stable')]
            ignored = selected_gt[:, 4] == 0
            ordinary = int(np.count_nonzero(~ignored))
            gt_count += ordinary
            ignored_count += int(np.count_nonzero(ignored))
            top_det = det[:MAX_DETS[-1]]
            positions = np.flatnonzero(top_det[:, 5] == category)
            selected_det = top_det[positions]
            cache.append((selected_det[:, 4], positions,
                          _overlaps(selected_det, selected_gt, ignored), ordinary))
        result = dict(name=name, gt_count=gt_count, ignored_gt_count=ignored_count,
                      **{key: None for key in METRICS})
        if gt_count:
            ap = []
            recalls = {budget: [] for budget in MAX_DETS}
            for threshold in THRESHOLDS:
                for budget in MAX_DETS:
                    scores, flags = [], []
                    for confidence, positions, overlaps, ordinary in cache:
                        selected = positions < budget
                        scores.append(confidence[selected])
                        flags.append(_match(overlaps[selected], ordinary, threshold))
                    scores = np.concatenate(scores) if scores else np.empty(0)
                    flags = np.concatenate(flags) if flags else np.empty(0, dtype=np.int8)
                    order = np.argsort(-scores, kind='stable')
                    flags = flags[order]
                    tp = np.cumsum(flags == 1)
                    fp = np.cumsum(flags == 0)
                    recall = tp / gt_count
                    recalls[budget].append(float(recall[-1]) if len(recall) else 0.0)
                    if budget == MAX_DETS[-1]:
                        precision = tp / np.maximum(1, tp + fp)
                        ap.append(_voc_ap(recall, precision))
            result.update(AP=float(np.mean(ap)), AP50=ap[0], AP75=ap[5])
            result.update({f'AR{budget}': float(np.mean(values))
                           for budget, values in recalls.items()})
        per_class[str(category)] = result
    present = [item for item in per_class.values() if item['gt_count']]
    return dict(protocol=PROTOCOL, notes=list(NOTES), image_count=len(prepared),
                evaluated_categories=[int(key) for key, item in per_class.items() if item['gt_count']],
                iou_thresholds=list(THRESHOLDS), max_dets=list(MAX_DETS), per_class=per_class,
                **{key: float(np.mean([item[key] for item in present])) if present else None
                   for key in METRICS})
