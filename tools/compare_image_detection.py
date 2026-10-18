#!/usr/bin/env python3
"""Compare C++ preprocessing and detections with a prepared host reference (stdlib only)."""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import sys


INPUT_ATOL = 1 / 255 + 1e-7  # At most one 8-bit intensity level across OpenCV builds.
BOX_ATOL = 1.0             # Original image pixels, not normalized coordinates.
CONFIDENCE_ATOL = 0.01
MIN_IOU = 0.98


def read_floats(path):
    data = path.read_bytes()
    if len(data) != 3 * 640 * 640 * 4:
        raise ValueError(f'Unexpected input byte count: {path}: {len(data)}')
    values = array('f')
    if values.itemsize != 4:
        raise ValueError('This comparison requires 32-bit native float')
    values.frombytes(data)
    if sys.byteorder != 'little':
        values.byteswap()
    return values


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0


def compare_detections(reference, actual):
    for key in ('width', 'height', 'resized', 'padding'):
        if actual[key] != reference[key]:
            raise ValueError(f'{key}: expected {reference[key]}, actual {actual[key]}')
    if not math.isclose(actual['scale'], reference['scale'], rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('Letterbox scale mismatch')
    expected, found = reference['detections'], actual['detections']
    if len(found) != len(expected):
        raise ValueError(f'Detection count: expected {len(expected)}, actual {len(found)}')
    for detection in found:
        box = detection['box']
        if (len(box) != 4 or not all(math.isfinite(v) for v in box)
                or not math.isfinite(detection['confidence']) or not 0 <= detection['confidence'] <= 1
                or not isinstance(detection['class_id'], int) or not 0 <= detection['class_id'] < 11
                or not 0 <= box[0] <= box[2] <= actual['width']
                or not 0 <= box[1] <= box[3] <= actual['height']):
            raise ValueError(f'Invalid detection: {detection}')
    # Full matching avoids assuming a stable confidence order for nearby scores.
    matches = {}
    candidates = []
    for wanted in expected:
        choices = []
        for j, detection in enumerate(found):
            overlap = iou(wanted['box'], detection['box'])
            if (wanted['class_id'] == detection['class_id'] and overlap >= MIN_IOU
                    and abs(wanted['confidence'] - detection['confidence']) <= CONFIDENCE_ATOL
                    and max(abs(a - b) for a, b in zip(wanted['box'], detection['box'])) <= BOX_ATOL):
                choices.append(j)
        candidates.append(choices)

    def assign(index, visited):
        for choice in candidates[index]:
            if choice in visited:
                continue
            visited.add(choice)
            if choice not in matches or assign(matches[choice], visited):
                matches[choice] = index
                return True
        return False

    for index in range(len(expected)):
        if not assign(index, set()):
            raise ValueError(f'No matching detection within tolerances: {expected[index]}')
    return len(found)


def compare_case(bundle, name, result, diagnostic_input):
    manifest = json.loads((bundle / 'manifest.json').read_text())
    if manifest['version'] != 1:
        raise ValueError('Unsupported manifest version')
    case = next(c for c in manifest['cases'] if c['name'] == name)
    for path, key in [(bundle / f'{name}.png', 'image_sha256'),
                      (bundle / f'{name}.input.bin', 'input_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != case[key]:
            raise ValueError(f'Validation asset hash mismatch: {path}')
    actual = json.loads(result.read_text())
    for key in ('confidence_threshold', 'iou_threshold', 'max_detections'):
        if actual[key] != manifest[key]:
            raise ValueError(f'Detection setting mismatch: {key}')
    reference_input = read_floats(bundle / f'{name}.input.bin')
    cpp_input = read_floats(diagnostic_input)
    worst = 0.0
    different = 0
    for index, (wanted, found) in enumerate(zip(reference_input, cpp_input)):
        if not math.isfinite(found) or not math.isfinite(wanted) or not 0 <= found <= 1:
            raise ValueError(f'Invalid input value at {index}')
        difference = abs(wanted - found)
        worst = max(worst, difference)
        different += wanted != found
        if difference > INPUT_ATOL:
            raise ValueError(f'Preprocessing mismatch at {index}: {wanted} vs {found}')
    count = compare_detections(case['reference'], actual)
    print(f'PASS: {name}: input max_abs={worst:.8g}, differing={different}/{len(cpp_input)}, '
          f'{count} matched detections')
    print(f'Tolerances: input_atol={INPUT_ATOL:.8g}, box_atol={BOX_ATOL} pixel, '
          f'confidence_atol={CONFIDENCE_ATOL}, min_IoU={MIN_IOU}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('case', choices=['scene', 'wide_odd', 'tall_odd', 'blank'])
    parser.add_argument('detections', type=Path)
    parser.add_argument('diagnostic_input', type=Path)
    args = parser.parse_args()
    try:
        compare_case(args.bundle, args.case, args.detections, args.diagnostic_input)
    except (ValueError, KeyError, StopIteration, OSError, TypeError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(1)
