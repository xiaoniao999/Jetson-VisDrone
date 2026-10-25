#!/usr/bin/env python3
"""Validate CPU/CUDA image sessions against unchanged host references (stdlib only)."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from compare_multi_image import CASES, compare_session, finite_nonnegative, nearest_rank


CUDA_METRICS = ('upload_ms', 'kernel_ms', 'input_stage_ms')
CUDA_COLUMNS = ('request_index', *CUDA_METRICS)


def read_csv(path, columns=None):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if columns is not None and tuple(reader.fieldnames or ()) != columns:
            raise ValueError(f'Unexpected CSV columns in {path}: {reader.fieldnames}')
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f'Incomplete or extra CSV fields in {path}')
    return rows


def check_cuda_timings(session, summary, repeat=2, image_count=None):
    if repeat < 1:
        raise ValueError('repeat must be positive')
    rows = read_csv(session / 'cuda_timings.csv', CUDA_COLUMNS)
    base = read_csv(session / 'timings.csv')
    count = (len(CASES) if image_count is None else image_count) * repeat
    if len(rows) != count or len(base) != count:
        raise ValueError(f'CUDA/base CSV must each contain {count} measured requests')
    values = {metric: [] for metric in CUDA_METRICS}
    for index, (row, request) in enumerate(zip(rows, base)):
        if row['request_index'] != str(index) or request['request_index'] != str(index):
            raise ValueError(f'CUDA/base request_index mismatch at request {index}')
        for metric in CUDA_METRICS:
            values[metric].append(finite_nonnegative(row[metric], f'request {index}: {metric}'))
        upload, kernel, stage = (values[metric][-1] for metric in CUDA_METRICS)
        if stage + 0.01 < upload + kernel:
            raise ValueError(f'Request {index}: input_stage_ms omits upload or preprocessing kernel')
        h2d = finite_nonnegative(request['h2d_ms'], f'request {index}: h2d_ms')
        if not math.isclose(upload, h2d, rel_tol=1e-6, abs_tol=0.001):
            raise ValueError(f'Request {index}: h2d_ms differs from raw-image upload_ms')
        wall = finite_nonnegative(request['transfer_inference_ms'], f'request {index}: transfer_inference_ms')
        inference = finite_nonnegative(request['inference_ms'], f'request {index}: inference_ms')
        d2h = finite_nonnegative(request['d2h_ms'], f'request {index}: d2h_ms')
        if wall + 0.01 < stage + inference + d2h:
            raise ValueError(f'Request {index}: transfer_inference_ms omits CUDA input processing')
    for metric, samples in values.items():
        expected = {'mean_ms': math.fsum(samples) / len(samples),
                    'p50_ms': nearest_rank(samples, .50),
                    'p95_ms': nearest_rank(samples, .95)}
        for statistic, wanted in expected.items():
            found = finite_nonnegative(summary['cuda_metrics'][metric][statistic],
                                       f'cuda_metrics.{metric}.{statistic}')
            if not math.isclose(found, wanted, rel_tol=1e-6, abs_tol=0.001):
                raise ValueError(f'cuda_metrics.{metric}.{statistic}: expected {wanted:.9g}, actual {found:.9g}')


def compare_preprocess_sessions(bundle, cpu, cuda, warmup=8, repeat=2, recorded_input_dir=None):
    if warmup < 0 or repeat < 1:
        raise ValueError('warmup must be nonnegative and repeat must be positive')
    cpu_summary = json.loads((cpu / 'summary.json').read_text())
    cuda_summary = json.loads((cuda / 'summary.json').read_text())
    if cpu_summary['preprocess_backend'] != 'cpu':
        raise ValueError('CPU session must record preprocess_backend=cpu')
    if cuda_summary['preprocess_backend'] != 'cuda':
        raise ValueError('CUDA session must record preprocess_backend=cuda')
    cpu_setup = finite_nonnegative(cpu_summary['preprocess_setup_ms'], 'CPU preprocess_setup_ms')
    finite_nonnegative(cuda_summary['preprocess_setup_ms'], 'CUDA preprocess_setup_ms')
    if cpu_setup != 0:
        raise ValueError('CPU session must record preprocess_setup_ms=0')
    check_cuda_timings(cuda, cuda_summary, repeat)
    # Use exactly the existing input/box/confidence/IoU tolerances on both paths.
    # Each session must match the independent reference, not just the other session.
    compare_session(bundle, cpu, warmup, repeat, recorded_input_dir)
    compare_session(bundle, cuda, warmup, repeat, recorded_input_dir)
    cpu_metrics, cuda_metrics = cpu_summary['metrics'], cuda_summary['metrics']
    gpu_metrics = cuda_summary['cuda_metrics']
    print('PASS: CPU and CUDA preprocessing sessions each match the unchanged reference; '
          'CUDA request rows, timing boundaries and summary statistics match')
    print('Short correctness-run observations (means, milliseconds):')
    print(f'  CPU: preprocess={cpu_metrics["preprocess_ms"]["mean_ms"]:.6f}, '
          f'prepare={cpu_metrics["prepare_ms"]["mean_ms"]:.6f}, '
          f'tensor_H2D={cpu_metrics["h2d_ms"]["mean_ms"]:.6f}, '
          f'full_request={cpu_metrics["request_ms"]["mean_ms"]:.6f}')
    print(f'  CUDA: CPU_geometry={cuda_metrics["preprocess_ms"]["mean_ms"]:.6f}, '
          f'CPU_pinned_staging={cuda_metrics["prepare_ms"]["mean_ms"]:.6f}, '
          f'raw_upload={gpu_metrics["upload_ms"]["mean_ms"]:.6f}, '
          f'kernel={gpu_metrics["kernel_ms"]["mean_ms"]:.6f}, '
          f'GPU_input_stage={gpu_metrics["input_stage_ms"]["mean_ms"]:.6f}, '
          f'full_request={cuda_metrics["request_ms"]["mean_ms"]:.6f}')
    print(f'NOTE: {len(CASES) * repeat} mixed-image requests per path, diagnostic downloads and file/logging gaps, '
          'and no power/clock/temperature monitoring: these observations do not establish a formal speedup.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('cpu_session', type=Path)
    parser.add_argument('cuda_session', type=Path)
    parser.add_argument('--warmup', type=int, default=8)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--recorded-input-dir', type=Path,
                        help='Original absolute image_inputs directory on Jetson for pulled sessions')
    args = parser.parse_args()
    try:
        compare_preprocess_sessions(args.bundle, args.cpu_session, args.cuda_session,
                                    args.warmup, args.repeat, args.recorded_input_dir)
    except (ValueError, KeyError, StopIteration, OSError, TypeError, OverflowError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(1)
