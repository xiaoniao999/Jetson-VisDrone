#!/usr/bin/env python3
"""Capacity and stage report from full aggregates and retained timing records."""
import argparse
import json
import math
from pathlib import Path
import statistics

from review_video_uvc_stability import csv_records, json_records, require


def review(run):
    launch = json.loads((run / 'launch.json').read_text())
    result = run / 'result'
    summary = json.loads((result / 'summary.json').read_text())
    totals = json.loads((result / 'metrics_total.json').read_text())
    stages = json.loads((result / 'stage_timing.json').read_text())['stages']
    require(launch['exit_code'] == 0 and summary['completed'], 'Incomplete capacity run')
    require(totals['pending_records_end'] == 0, 'Undrained frame ledger')
    require(summary['launch'] == launch.get('execution', 'enqueue'), 'Execution mode mismatch')
    hz, seconds = launch['detection_fps'], launch['seconds']
    require(summary['detection_fps'] == hz and summary['sampling_ticks'] == hz * seconds,
            'Sampling grid differs from requested rate')
    windows = json_records(result / 'windows.jsonl')
    full = [w for w in windows if w['complete_input_window']]
    require(len(full) == seconds // 60, 'Missing complete minute windows')
    source_counts, source_gaps = [], []
    for slot, row in enumerate(totals['streams']):
        sender = json.loads((run / f'sender/summary{slot}.json').read_text())
        capture = json.loads((result / f'capture_summary{slot}.json').read_text())
        require(sender['planned_frames'] == seconds * 24 and
                sum(sender['status_counts'].values()) == seconds * 24, 'Sender accounting mismatch')
        require(row['decoded'] == capture['status_counts'].get('published', 0), 'Capture ledger mismatch')
        require(row['sampling_slots'] == hz * seconds and
                row['selected'] + row['empty_slots'] == hz * seconds, 'Sampling slot mismatch')
        require(row['decoded'] == row['planned_skip'] + row['selected'], 'Source ledger mismatch')
        require(row['selected'] == sum(row[k] for k in
                ('fresh', 'late', 'overload', 'expired_prepare', 'expired_inference')),
                'Candidate ledger mismatch')
        source_counts.append(dict(sender=sender, capture=capture))
        source_gaps.append(capture['source_id_gaps'])
    batches = csv_records(result / 'batches.csv')
    frames = csv_records(result / 'frames.csv')
    # These short runs fit in the retained timing CSVs. Fail rather than silently
    # reporting tail-only percentiles as full-run statistics after rotation.
    require(len(frames) == summary['delivered'], 'Frame CSV no longer covers full run')
    require(len(batches) == summary['inferred_batches'] + summary['empty_batches'],
            'Batch CSV no longer covers full run')
    require(stages['inference_call']['count'] == summary['inferred_batches'], 'Inference timing count mismatch')
    require(stages['nms_slot']['count'] == summary['delivered'], 'Slot timing count mismatch')
    require(stages['jpeg_decode']['count'] == sum(r['decoded'] for r in totals['streams']),
            'Decode timing count mismatch')
    ages = sorted((int(r['result_available_ns']) - int(r['scheduled_release_ns'])) / 1e6 for r in frames)
    def percentile(fraction):
        return ages[math.ceil(len(ages) * fraction) - 1]
    t0 = summary['t0_raw_ns']
    end = summary['input_window_end_raw_ns']
    fresh_in_window = sum(int(r['late_result']) == 0 and int(r['result_available_ns']) < end for r in frames)
    counters = {key: sum(r[key] for r in totals['streams']) for key in
                ('decoded', 'selected', 'fresh', 'late', 'planned_skip', 'overload',
                 'expired_prepare', 'expired_inference', 'empty_slots', 'missed_ticks')}
    resources = csv_records(run / 'resources.csv')
    memory = {}
    for process in ('detector', 'sender'):
        rss = [int(r['rss_kib']) / 1024 for r in resources if r['process'] == process and
               t0 + 10 * 10**9 <= int(r['raw_ns']) < end]
        memory[process] = dict(min_mib=min(rss), median_mib=statistics.median(rss), max_mib=max(rss))
    valid_slots = sum(int(r['submitted_mask']).bit_count() for r in batches)
    inferred = summary['inferred_batches']
    return dict(run=str(run), execution=summary["launch"], detection_hz_per_stream=hz, seconds=seconds,
                offered_fps=4 * hz, fresh_input_window_fps=fresh_in_window / seconds,
                fresh_including_drain=counters['fresh'], counters=counters,
                candidate_loss_or_late=sum(counters[k] for k in
                    ('late', 'overload', 'expired_prepare', 'expired_inference')),
                candidate_loss_or_late_percent=100 * sum(counters[k] for k in
                    ('late', 'overload', 'expired_prepare', 'expired_inference')) / counters['selected'],
                age_ms=dict(mean=statistics.mean(ages), p95=percentile(.95), p99=percentile(.99), max=max(ages)),
                per_stream=totals['streams'], source_id_gaps=source_gaps, sources=source_counts,
                minute_fresh_fps=[sum(s['fresh'] for s in w['streams']) / 60 for w in full],
                mean_valid_slots=valid_slots / inferred,
                inference_call_occupancy=stages['inference_call']['sum_ms'] / (seconds * 1000),
                service_rate_estimate_fps=(valid_slots / inferred) * 1000 / stages['inference_call']['mean_ms'],
                stage_timing=stages, rss_after_first_10s=memory,
                limitations=['Short capacity run is not a long-run stability qualification',
                             'Stage sums overlap across workers; event span is not a kernel-only trace',
                             'Fixed 24 Hz virtual MJPEG source, not physical USB acceptance'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = [review(run) for run in args.runs]
    args.output.write_text(json.dumps(dict(model_changed=False, steps=rows), indent=2) + '\n')
    for row in rows:
        print(json.dumps({key: row[key] for key in ('detection_hz_per_stream', 'fresh_input_window_fps',
              'age_ms', 'counters', 'mean_valid_slots', 'inference_call_occupancy')}))


if __name__ == '__main__':
    main()
