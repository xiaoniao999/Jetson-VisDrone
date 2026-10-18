#!/usr/bin/env python3
"""Validate persistent image-session outputs and timing statistics using stdlib only."""
import argparse
import csv
import json
import math
from pathlib import Path
import struct
import sys

from compare_image_detection import compare_case


CASES = ('scene', 'wide_odd', 'tall_odd', 'blank')
METRICS = ('decode_ms', 'preprocess_ms', 'prepare_ms', 'h2d_ms', 'inference_ms',
           'd2h_ms', 'transfer_inference_ms', 'postprocess_ms', 'request_ms')
COLUMNS = ('request_index', 'repeat_index', 'image_index', 'image_path', *METRICS)


def require_count(document, key, expected):
    value = document[key]
    if type(value) is not int or value != expected:
        raise ValueError(f'{key}: expected {expected}, actual {value!r}')


def finite_nonnegative(value, label):
    if isinstance(value, bool):
        raise ValueError(f'{label}: boolean is not a timing')
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f'{label}: expected a finite nonnegative timing, actual {value!r}')
    return number


def nearest_rank(values, fraction):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * fraction) - 1]


def check_annotation(path, width, height):
    # PNG's IHDR records dimensions without requiring OpenCV or Pillow on Jetson.
    with path.open('rb') as stream:
        header = stream.read(24)
    if (len(header) != 24 or header[:8] != b'\x89PNG\r\n\x1a\n'
            or header[8:16] != b'\x00\x00\x00\rIHDR'
            or struct.unpack('>II', header[16:24]) != (width, height)):
        raise ValueError(f'Annotated PNG missing, malformed or wrong dimensions: {path}')


def compare_session(bundle, session, warmup=8, repeat=2, recorded_input_dir=None):
    if warmup < 0 or repeat < 1:
        raise ValueError('warmup must be nonnegative and repeat must be positive')
    # CSV paths describe the machine that ran detect_images. A pulled session can
    # explicitly name that original directory while reading reference files locally.
    recorded_input_dir = bundle.resolve() if recorded_input_dir is None else Path(recorded_input_dir)
    if not recorded_input_dir.is_absolute():
        raise ValueError('recorded_input_dir must be an absolute path from the inference machine')
    summary = json.loads((session / 'summary.json').read_text())
    count = len(CASES) * repeat
    for key, expected in [('version', 1), ('executor_load_count', 1),
                          ('warmup_iterations', warmup), ('repeat', repeat),
                          ('image_count', len(CASES)), ('measured_requests', count)]:
        require_count(summary, key, expected)
    if summary['host_memory'] != 'pinned':
        raise ValueError('Expected pinned host memory')
    if summary['percentile_method'] != 'nearest-rank':
        raise ValueError('Expected nearest-rank P50/P95')
    finite_nonnegative(summary['engine_load_ms'], 'engine_load_ms')

    with (session / 'timings.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f'Unexpected CSV columns: {reader.fieldnames}')
        rows = list(reader)
    if len(rows) != count:
        raise ValueError(f'Expected {count} measured requests, actual {len(rows)}')
    values = {metric: [] for metric in METRICS}
    for index, row in enumerate(rows):
        if set(row) != set(COLUMNS) or any(value is None for value in row.values()):
            raise ValueError(f'Incomplete or extra CSV fields for request {index}')
        for key, expected in [('request_index', index), ('repeat_index', index // len(CASES)),
                              ('image_index', index % len(CASES))]:
            if row[key] != str(expected):
                raise ValueError(f'Request {index}: wrong {key}: {row[key]!r}, expected {expected}')
        name = CASES[index % len(CASES)]
        if Path(row['image_path']) != recorded_input_dir / f'{name}.png':
            raise ValueError(f'Request {index}: wrong input image: {row["image_path"]}')
        for metric in METRICS:
            values[metric].append(finite_nonnegative(row[metric], f'request {index}: {metric}'))
        # request_ms includes these CPU wall intervals and the host inference interval.
        parts = sum(values[metric][-1] for metric in
                    ('decode_ms', 'preprocess_ms', 'prepare_ms',
                     'transfer_inference_ms', 'postprocess_ms'))
        if values['request_ms'][-1] + 0.01 < parts:
            raise ValueError(f'Request {index}: request_ms omits measured processing stages')

    for metric, samples in values.items():
        expected = {'mean_ms': math.fsum(samples) / len(samples),
                    'p50_ms': nearest_rank(samples, 0.50),
                    'p95_ms': nearest_rank(samples, 0.95)}
        actual = summary['metrics'][metric]
        for statistic, wanted in expected.items():
            found = finite_nonnegative(actual[statistic], f'{metric}.{statistic}')
            # Allow formatting roundoff between CSV and JSON, never whole-ms rounding.
            if not math.isclose(found, wanted, rel_tol=1e-6, abs_tol=0.001):
                raise ValueError(f'{metric}.{statistic}: expected {wanted:.9g}, actual {found:.9g}')

    directories = {path.name for path in session.iterdir() if path.is_dir()}
    if directories != {f'{index:04d}' for index in range(count)}:
        raise ValueError(f'Unexpected or missing request directories: {sorted(directories)}')
    manifest = json.loads((bundle / 'manifest.json').read_text())
    reference = {case['name']: case['reference'] for case in manifest['cases']}
    for index in range(count):
        name = CASES[index % len(CASES)]
        request = session / f'{index:04d}'
        compare_case(bundle, name, request / 'detections.json', request / 'input.bin')
        image = reference[name]
        check_annotation(request / 'annotated.png', image['width'], image['height'])
    print(f'PASS: one Executor, {warmup} unmeasured warmup requests, {count} measured requests; '
          'image order, reference tensors/detections, annotations and CSV statistics match')
    print('NOTE: these few requests validate reuse and measurement boundaries; '
          'they do not establish a stable performance improvement.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('session', type=Path)
    parser.add_argument('--warmup', type=int, default=8)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--recorded-input-dir', type=Path,
                        help='Original absolute image_inputs directory recorded on Jetson; '
                             'reference assets are still read from the local bundle')
    args = parser.parse_args()
    try:
        compare_session(args.bundle, args.session, args.warmup, args.repeat, args.recorded_input_dir)
    except (ValueError, KeyError, StopIteration, OSError, TypeError, OverflowError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(1)
