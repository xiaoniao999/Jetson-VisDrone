#!/usr/bin/env python3
"""Audit admission decisions, held-result freshness and page-table memory."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics

from review_video_latency import analyze, distribution
from review_video_uvc_stability import csv_records


def held_result_age(frames, start, end):
    """AoI for a consumer holding the latest published result; excludes startup.

    Between publications the known source timestamp is fixed and its age rises
    linearly. This is derived from actual delivery times, not an observed GUI.
    """
    frames = sorted((row for row in frames if int(row['result_available_ns']) < end),
                    key=lambda row: int(row['result_available_ns']))
    if not frames:
        return {'startup_without_result_ms': (end - start) / 1e6}
    segments = []
    gaps = []
    for index, row in enumerate(frames):
        delivered = int(row['result_available_ns'])
        next_delivery = int(frames[index + 1]['result_available_ns']) if index + 1 < len(frames) else end
        age_ms = (delivered - int(row['scheduled_release_ns'])) / 1e6
        duration_ms = (next_delivery - delivered) / 1e6
        segments.append((age_ms, duration_ms))
        if index + 1 < len(frames):
            gaps.append(duration_ms)
    total = sum(duration for _, duration in segments)
    area = sum((age + duration / 2) * duration for age, duration in segments)
    lo, hi = 0., max(age + duration for age, duration in segments)
    for _ in range(60):
        mid = (lo + hi) / 2
        below = sum(max(0., min(duration, mid - age)) for age, duration in segments)
        if below < .99 * total:
            lo = mid
        else:
            hi = mid
    return {'scope': 'first delivered result to input-window end; hold latest result',
            'startup_without_result_ms': (int(frames[0]['result_available_ns']) - start) / 1e6,
            'mean_ms': area / total, 'time_weighted_p99_ms': hi,
            'max_ms': max(age + duration for age, duration in segments),
            'delivery_intervals_ms': distribution(gaps)}


def review(run):
    result = analyze(run)  # Includes complete retained frame/counter checks.
    launch = json.loads((run / 'launch.json').read_text())
    start = int((run / 'result/start_raw_ns.txt').read_text())
    end = start + launch['seconds'] * 1_000_000_000
    frames = csv_records(run / 'result/frames.csv')
    by_stream, by_batch = defaultdict(list), defaultdict(list)
    for row in frames:
        by_stream[int(row['stream_id'])].append(row)
        by_batch[int(row['batch_id'])].append(row)
    result['held_result_age'] = {str(stream): held_result_age(rows, start, end)
                               for stream, rows in by_stream.items()}
    result['memory_policy'] = launch['memory_policy']
    summaries = [json.loads((run / f'result/capture_summary{s}.json').read_text()) for s in range(4)]
    result['allocation_and_copy_counters'] = {
        key: sum(row[key] for row in summaries)
        for key in ('jpeg_packet_capacity_growths', 'bgr_copy_bytes', 'direct_owned_decodes')}
    result['owned_host_input_bytes'] = json.loads((run / 'result/summary.json').read_text())['owned_host_input_bytes']

    maps = csv_records(run / 'memory_maps.csv')
    result['page_table_memory_after_first_10s'] = {}
    for process in ('detector', 'sender'):
        kept = [row for row in maps if row['process'] == process and
                start + 10_000_000_000 <= int(row['raw_ns']) < end]
        result['page_table_memory_after_first_10s'][process] = {
            key.removesuffix('_kib') + '_mib': distribution([int(row[key]) / 1024 for row in kept])
            for key in ('rss_kib', 'pss_kib', 'private_kib', 'shared_kib')}
        result['page_table_memory_after_first_10s'][process]['observer_read_ms'] = distribution(
            [float(row['read_ms']) for row in kept if row.get('read_ms')])
    temperatures = [float(value) for value in re.findall(
        r'gpu@([0-9.]+)C', (run / 'tegrastats.log').read_text())]
    result['gpu_temperature_c'] = {'min': min(temperatures), 'median': statistics.median(temperatures),
                                   'max': max(temperatures)}

    samples = {int(row['scheduled_ns']): row for row in csv_records(run / 'result/sampling.csv')}
    decisions = []
    batches = csv_records(run / 'result/batches.csv')
    for previous, batch in zip(batches, batches[1:]):
        target = int(batch['align_sample_target_ns'])
        if not target:
            continue
        sample = samples[target]
        observed = bool(int(batch['align_sample_observed']))
        checked, updated = 0, 0
        for frame in by_batch[int(batch['batch_id'])]:
            if observed and int(sample['selected_mask']) & (1 << int(frame['slot'])):
                checked += 1
                updated += int(frame['sampling_tick']) >= int(sample['tick'])
        if updated != checked:
            raise ValueError('Admission observed a completed sample but used its replaced candidate')
        decisions.append({
            'batch': int(batch['batch_id']), 'target_tick': int(sample['tick']), 'observed': observed,
            'checked_updated_slots': checked,
            'extra_wait_ms': (int(batch['pace_end_ns']) - max(int(batch['pace_begin_ns']),
                              int(batch['pace_deadline_ns']))) / 1e6,
            'ready_after_previous_ms': (int(batch['cpu_prepare_end_ns']) -
                                        int(previous['inference_complete_ns'])) / 1e6})
    result['alignment'] = {
        'attempted_batches': len(decisions), 'observed_samples': sum(row['observed'] for row in decisions),
        'updated_slots_checked': sum(row['checked_updated_slots'] for row in decisions),
        'extra_wait_ms': distribution([row['extra_wait_ms'] for row in decisions]),
        'late_ready_batches': sum(row['ready_after_previous_ms'] > 0 for row in decisions),
        'decisions': decisions}
    result['measurement_limits'] = [
        'AoI is a derived hold-latest consumer metric, not measured rendering latency.',
        'Allocation counters cover packet capacity growth and explicit BGR copies only.',
        'smaps RSS/PSS do not fully attribute all GPU/DMA memory.']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {'experiment': 'V017', 'runs': [review(run) for run in args.runs]}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for row in result['runs']:
        print(json.dumps({key: row[key] for key in ('name', 'fresh_input_window_fps', 'age_ms',
                         'candidate_loss_or_late', 'allocation_and_copy_counters')}))


if __name__ == '__main__':
    main()
