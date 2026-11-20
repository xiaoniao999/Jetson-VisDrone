#!/usr/bin/env python3
"""Join sample-aware decisions to actual GPU kernels in one Systems capture."""

import argparse
from collections import Counter
import json
from pathlib import Path

from review_preparation_trace import analyze, plot
from review_video_uvc_stability import csv_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()

    # Reuse the existing NVTX batch-ID and CUDA Graph correlation audit. Never
    # align the two clocks by guessing an absolute offset from wall-clock time.
    trace = analyze(args.run)
    records = {int(row['batch_id']): row
               for row in csv_records(args.run / 'result/batches.csv')}
    aligned = []
    for previous, current in zip(trace['batches'], trace['batches'][1:]):
        row = records[current['batch']]
        if not int(row['align_sample_target_ns']) or current['preparation'] is None:
            continue
        if current['batch'] != previous['batch'] + 1:
            continue

        # Both endpoints below are Nsight timestamps. The CSV supplies identity
        # and decision status only; CUDA event/CPU spans are not called kernels.
        last_kernel = max(end for start, end in previous['kernels'])
        selected = current['preparation'][0]
        aligned.append({
            'batch': current['batch'],
            'sample_observed': bool(int(row['align_sample_observed'])),
            'preparation_start_before_previous_last_kernel_ms': (last_kernel - selected) / 1e6,
            'extra_wait_ms_from_csv': (int(row['pace_end_ns']) - max(
                int(row['pace_begin_ns']), int(row['pace_deadline_ns']))) / 1e6,
        })

    # Retain per-batch kernel counts so a partial capture cannot silently look
    # like the frozen engine's complete 353-kernel execution.
    kernel_counts = dict(Counter(len(batch['kernels']) for batch in trace['batches']))
    result = {'experiment': 'V017', 'diagnostic_only': True,
              'trace': trace, 'kernel_counts_per_batch': kernel_counts,
              'sample_aware_batches': aligned}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    if args.plot:
        plot([('V017 sample-aware / compact', trace)], args.plot)
    print(json.dumps({
        'complete_batches': trace['complete_inference_ranges'],
        'kernel_counts_per_batch': kernel_counts,
        'kernel_coverage_percent': trace['kernel_coverage_percent'],
        'sample_aware_batches': aligned,
    }))


if __name__ == '__main__':
    main()
