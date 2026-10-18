"""Slow, independent literal reference for the pinned official DET MATLAB code.

Source: VisDrone/VisDrone2018-DET-toolkit at
005445782213e20cb91bc50a597db3dd949e749a.  This is a Python translation of
the source, NOT an oracle captured by executing MATLAB or Octave.  It imports
no production evaluator code and deliberately keeps the original nested loops.

``reference_accuracy`` receives region-filtered original annotation GT (N x 8,
or N x 6) and result DT (N x 6), in image and file row order. AP/AR arrays use
the official percentage units; the seven aggregate ``metrics`` use [0, 1].
"""

import numpy as np


# MATLAB colon fills the first half from the left endpoint and the second
# half from the right endpoint. In particular, 0.8/0.9 are one ULP below their
# decimal-literal values for 0.5:0.05:0.95. See MathWorks Support's explanation:
# https://www.mathworks.com/matlabcentral/answers/53912-floating-point-accurarcy-and-colon
REFERENCE_THRESHOLDS = tuple(
    [0.5 + k * 0.05 for k in range(5)]
    + [0.95 - k * 0.05 for k in range(4, -1, -1)]
)
REFERENCE_MAX_DETS = (1, 10, 100, 500)


def _rows(value, columns):
    array = np.asarray(value, dtype=np.float64)
    if array.size == 0:
        return np.empty((0, columns), dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < columns:
        raise ValueError(f'Expected at least {columns} columns')
    return array.copy()


def reference_filter_ignored_regions(gt, det, height, width):
    """Literal dropObjectsInIgr/createIntImg; returns (GT, DT), no score flip."""
    gt = _rows(gt, 8)
    det = _rows(det, 6)
    curgt = gt[gt[:, 5] != 0].copy()
    regions = np.maximum(1, gt[gt[:, 5] == 0, :4])
    if len(regions) == 0:
        return curgt, det

    mask = np.zeros((height, width), dtype=np.float64)
    for region in regions:
        x, y, w, h = (int(number) for number in region)
        for row in range(y, min(height, y + h) + 1):
            for column in range(x, min(width, x + w) + 1):
                mask[row - 1, column - 1] = 1

    integral = mask.copy()
    for row in range(1, height):
        integral[row, 0] += integral[row - 1, 0]
    for column in range(1, width):
        integral[0, column] += integral[0, column - 1]
    for row in range(1, height):
        for column in range(1, width):
            integral[row, column] = (
                integral[row, column] + integral[row - 1, column]
                + integral[row, column - 1] - integral[row - 1, column - 1])

    kept = []
    for objects in (curgt, det):
        selected = []
        for index, obj in enumerate(objects):
            # MATLAB round uses half-away-from-zero, not numpy's half-even.
            rounded = np.sign(obj[:4]) * np.floor(np.abs(obj[:4]) + 0.5)
            pos = np.maximum(1, rounded)
            x = int(max(1, min(width, pos[0])))
            y = int(max(1, min(height, pos[1])))
            w, h = pos[2], pos[3]
            right = int(min(width, x + w))
            bottom = int(max(1, min(height, y + h)))
            tl = integral[y - 1, x - 1]
            tr = integral[y - 1, right - 1]
            bl = integral[bottom - 1, x - 1]
            br = integral[bottom - 1, right - 1]
            if (tl + br - tr - bl) / (h * w) < 0.5:
                selected.append(index)
        kept.append(objects[selected].copy())
    return tuple(kept)


def reference_eval_res(gt0, dt0, threshold, multiple=False):
    """Literal evalRes/compOas: GT's fifth field is the *ignore* flag."""
    gt0, dt0 = _rows(gt0, 5)[:, :5], _rows(dt0, 5)[:, :5]
    gt = gt0[np.argsort(gt0[:, 4], kind='stable')].copy()
    dt = dt0[np.argsort(-dt0[:, 4], kind='stable')].copy()
    dt = np.column_stack((dt, np.zeros(len(dt))))
    gt[:, 4] = -gt[:, 4]
    overlaps = np.zeros((len(dt), len(gt)), dtype=np.float64)
    for d in range(len(dt)):
        for g in range(len(gt)):
            w = (min(dt[d, 0] + dt[d, 2], gt[g, 0] + gt[g, 2])
                 - max(dt[d, 0], gt[g, 0]))
            if w <= 0:
                continue
            h = (min(dt[d, 1] + dt[d, 3], gt[g, 1] + gt[g, 3])
                 - max(dt[d, 1], gt[g, 1]))
            if h <= 0:
                continue
            intersection = w * h
            union = dt[d, 2] * dt[d, 3]
            if gt[g, 4] != -1:
                union = union + gt[g, 2] * gt[g, 3] - intersection
            overlaps[d, g] = intersection / union

    for d in range(len(dt)):
        best_overlap, best_gt, best_match = threshold, None, 0
        for g in range(len(gt)):
            match = gt[g, 4]
            if match == 1 and not multiple:
                continue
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


def _reference_voc_ap(recall, precision):
    rec = [0.0] + list(recall) + [1.0]
    pre = [0.0] + list(precision) + [0.0]
    for index in range(len(pre) - 2, -1, -1):
        pre[index] = max(pre[index], pre[index + 1])
    area = 0.0
    for index in range(1, len(rec)):
        if rec[index] != rec[index - 1]:
            area += (rec[index] - rec[index - 1]) * pre[index]
    return area


def reference_accuracy(images):
    """Literal saveAnnoRes score flip and calcAccuracy (already region-filtered)."""
    prepared = []
    for gt, det in images:
        original_gt = _rows(gt, 6)
        gt = original_gt[:, :6].copy()
        gt[original_gt[:, 4] == 0, 4] = 1
        gt[original_gt[:, 4] == 1, 4] = 0
        prepared.append((gt, _rows(det, 6)[:, :6]))

    ap = np.zeros((10, 10), dtype=np.float64)
    ar = np.zeros((10, 10, 4), dtype=np.float64)
    eval_class = []
    for category in range(1, 11):
        for gt, _ in prepared:
            if np.count_nonzero(gt[:, 5] == category):
                eval_class.append(category)
        for x, threshold in enumerate(REFERENCE_THRESHOLDS):
            for y, budget in enumerate(REFERENCE_MAX_DETS):
                gt_match, det_match = [], []
                for gt, det in prepared:
                    selected_gt = gt[gt[:, 5] == category, :5]
                    # calcAccuracy takes the first maxDets FILE ROWS before
                    # selecting the category; evalRes then sorts class scores.
                    limited = det[:min(len(det), budget)]
                    selected_dt = limited[limited[:, 5] == category, :5]
                    gt1, dt1 = reference_eval_res(selected_gt, selected_dt, threshold)
                    gt_match.extend(gt1[:, 4])
                    det_match.extend(dt1[:, 4:6])
                det_match = np.asarray(det_match).reshape(-1, 2)
                order = np.argsort(-det_match[:, 0], kind='stable')
                tp, fp, recall, precision = 0, 0, [], []
                for rank in order:
                    tp += int(det_match[rank, 1] == 1)
                    fp += int(det_match[rank, 1] == 0)
                    recall.append(tp / max(1, len(gt_match)))
                    precision.append(tp / max(1, fp + tp))
                if recall:
                    ar[category - 1, x, y] = max(recall) * 100
            ap[category - 1, x] = _reference_voc_ap(recall, precision) * 100

    indices = np.asarray(eval_class, dtype=int) - 1

    def mean(values):
        # mean2 of an empty selection yields NaN in the official MATLAB code.
        return float(np.mean(values)) / 100 if values.size else float('nan')

    metrics = {'AP': mean(ap[indices, :]),
               'AP50': mean(ap[indices, 0]), 'AP75': mean(ap[indices, 5])}
    for y, budget in enumerate(REFERENCE_MAX_DETS):
        metrics[f'AR{budget}'] = mean(ar[indices, :, y])
    return {'AP': ap, 'AR': ar, 'eval_class': eval_class, 'metrics': metrics}
