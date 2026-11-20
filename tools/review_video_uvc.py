#!/usr/bin/env python3
"""Reconcile four V4L2 capture ledgers with tagged senders and realtime results."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def num(row, key):
    return int(row[key])


def stats(values):
    ordered = sorted(values)
    if not ordered:
        return None

    def percentile(q):
        position = (len(ordered) - 1) * q
        low = int(position)
        return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (position - low)

    return dict(count=len(ordered), mean=sum(ordered) / len(ordered),
                p95=percentile(.95), p99=percentile(.99), maximum=ordered[-1])


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def review(run):
    launch = json.loads((run / 'launch.json').read_text())
    summary = json.loads((run / 'result/summary.json').read_text())
    require(launch['exit_code'] == 0 and summary['completed'], 'Run did not complete')
    require(summary['age_origin'] == 'same_host_tagged_source_schedule', 'This review requires tagged simulation')
    t0, end = summary['t0_raw_ns'], summary['input_window_end_raw_ns']
    duration = (end - t0) / 1e9
    source = rows(run / 'result/source_frames.csv')
    frames = rows(run / 'result/frames.csv')
    batches = rows(run / 'result/batches.csv')
    sampling = rows(run / 'result/sampling.csv')
    detections = [json.loads(line) for line in (run / 'result/detections.jsonl').read_text().splitlines()]
    require(len(frames) == len(detections) == summary['delivered'], 'Delivery accounting mismatch')
    source_index = {(num(row, 'stream_id'), num(row, 'frame_id')): row for row in source}
    require(len(source_index) == len(source), 'Duplicate captured identity')
    batch_index = {num(row, 'batch_id'): row for row in batches}
    frame_index = {(num(row, 'stream_id'), num(row, 'frame_id')): row for row in frames}
    require(len(frame_index) == len(frames), 'Repeated delivery')
    for frame, boxes in zip(frames, detections):
        identity = (num(frame, 'stream_id'), num(frame, 'frame_id'))
        require(identity == (boxes['stream_id'], boxes['frame_id']), 'Cross-stream output association')
        origin = num(frame, 'scheduled_release_ns')
        require(num(frame, 'preprocess_begin_ns') - origin <= 150_000_000, 'Preparation expiry bypassed')
        require(num(frame, 'expiry_check_ns') - origin <= 200_000_000, 'Inference expiry bypassed')
        age = num(frame, 'result_available_ns') - origin
        require(bool(num(frame, 'late_result')) == (age > 300_000_000), 'Late result classification mismatch')
        require(source_index[identity]['outcome'] == ('late_result' if age > 300_000_000 else 'fresh_result'),
                'Delivery terminal mismatch')
        batch = batch_index[num(frame, 'batch_id')]
        require(num(batch, 'submitted_mask') & (1 << num(frame, 'slot')), 'Gray slot counted as a result')

    for row in source:
        selected = bool(num(row, 'selected'))
        outcome = row['outcome']
        require(outcome in {'planned_skip', 'overload_drop', 'expired_before_prepare',
                            'expired_before_inference', 'late_result', 'fresh_result'}, 'Unfinished candidate')
        require(selected == (outcome != 'planned_skip'), 'Candidate terminal/selection mismatch')
        identity = (num(row, 'stream_id'), num(row, 'frame_id'))
        require((identity in frame_index) == (outcome in {'late_result', 'fresh_result'}), 'Missing/unexpected result')
        if outcome == 'expired_before_prepare':
            require(num(row, 'terminal_ns') - num(row, 'scheduled_release_ns') > 150_000_000, 'Early prepare expiry')
        if outcome == 'expired_before_inference':
            require(num(row, 'terminal_ns') - num(row, 'scheduled_release_ns') > 200_000_000, 'Early inference expiry')

    require(len(sampling) == round(duration * 12), 'Sampling grid length mismatch')
    for tick, row in enumerate(sampling):
        require(num(row, 'tick') == tick and num(row, 'scheduled_ns') == t0 + tick * 1_000_000_000 // 12,
                'Sampling grid shifted')
        selected = [item for item in source if num(item, 'sampling_tick') == tick]
        mask = sum(1 << num(item, 'slot') for item in selected)
        require(len({num(item, 'slot') for item in selected}) == len(selected) and mask == num(row, 'selected_mask'),
                'Sampling mask/identity mismatch')
        for item in selected:
            at = num(item, 'sampled_ns')
            available = [r for r in source if r['stream_id'] == item['stream_id'] and num(r, 'published_ns') <= at]
            require(max(available, key=lambda r: num(r, 'published_ns')) is item,
                    'Sampler did not choose latest published frame')

    per_stream = []
    all_ages, all_receive_ages = [], []
    for stream in range(4):
        sent = rows(run / f'sender/stream{stream}.csv')
        captured = rows(run / f'result/capture{stream}.csv')
        observed = [row for row in captured if row['status'] == 'published']
        expected = launch['frames_per_stream']
        require(len(sent) == expected, 'Missing source plan entries')
        for i, row in enumerate(sent):
            require(num(row, 'source_frame_id') == i and num(row, 'scheduled_raw_ns') == t0 + i * 1_000_000_000 // 24,
                    'Source schedule shifted')
            require(num(row, 'write_begin_raw_ns') >= num(row, 'scheduled_raw_ns'), 'Source released early')
        require(len({num(row, 'source_frame_id') for row in observed}) == len(observed), 'Repeated source counted as new')
        capture_index = {num(row, 'capture_id'): row for row in observed}
        own_source = [row for row in source if num(row, 'stream_id') == stream]
        require(set(capture_index) == {num(row, 'frame_id') for row in own_source}, 'Capture/publisher ledger mismatch')
        for row in observed:
            original = sent[num(row, 'source_frame_id')]
            require(original['status'] == 'written' and num(row, 'source_scheduled_raw_ns') == num(original, 'scheduled_raw_ns'),
                    'Captured frame has no matching sender write')
            require(num(row, 'received_raw_ns') >= num(original, 'write_begin_raw_ns'), 'Receive predates write')
        own_frames = [row for row in frames if num(row, 'stream_id') == stream]
        fresh = [row for row in own_frames if not num(row, 'late_result')]
        ages = [(num(row, 'result_available_ns') - num(row, 'scheduled_release_ns')) / 1e6 for row in own_frames]
        receive_ages = [(num(row, 'result_available_ns') - num(capture_index[num(row, 'frame_id')], 'received_raw_ns')) / 1e6
                       for row in own_frames]
        all_ages.extend(ages)
        all_receive_ages.extend(receive_ages)
        fresh_times = sorted(num(row, 'result_available_ns') for row in fresh)
        in_window = [value for value in fresh_times if t0 <= value < end]
        gaps = [(b - a) / 1e6 for a, b in zip(fresh_times, fresh_times[1:])]
        boundaries = [t0] + in_window + [end]
        counts = Counter(row['outcome'] for row in own_source)
        selected = sum(num(row, 'selected') for row in own_source)
        per_stream.append(dict(
            stream_id=stream, planned_source_frames=len(sent), sender_status=dict(Counter(r['status'] for r in sent)),
            capture_buffers=len(captured), capture_status=dict(Counter(r['status'] for r in captured)),
            unique_source_frames_published=len(observed),
            written_source_ids_not_published=sorted({num(r, 'source_frame_id') for r in sent if r['status'] == 'written'} -
                                                  {num(r, 'source_frame_id') for r in observed}),
            terminal_counts=dict(counts), selected=selected, delivered=len(own_frames),
            fresh_within_window=len(in_window), fresh_fps_within_window=len(in_window) / duration,
            all_completed_source_age_ms=stats(ages), all_completed_receive_age_ms=stats(receive_ages),
            fresh_interval_ms=stats(gaps), first_fresh_from_t0_ms=(fresh_times[0] - t0) / 1e6 if fresh_times else None,
            max_silence_including_window_boundaries_ms=max(b - a for a, b in zip(boundaries, boundaries[1:])) / 1e6,
            sender_lateness_ms=stats([(num(r, 'write_begin_raw_ns') - num(r, 'scheduled_raw_ns')) / 1e6 for r in sent]),
            source_to_receive_ms=stats([(num(r, 'received_raw_ns') - num(r, 'source_scheduled_raw_ns')) / 1e6 for r in observed]),
            jpeg_decode_ms=stats([(num(r, 'decode_end_ns') - num(r, 'decode_begin_ns')) / 1e6 for r in observed]),
            driver_timestamp_flags=sorted({num(r, 'driver_flags') & 0xe000 for r in captured})))
    return dict(status='finite_short_test_reconciled', seconds=duration, stall_ms=launch['stall_ms'],
                model_changed=False, format=rows(run / 'result/capture_format.csv'),
                source_frames=sum(s['planned_source_frames'] for s in per_stream),
                unique_frames_published=len(source), delivered=len(frames),
                terminal_counts=dict(Counter(r['outcome'] for r in source)),
                selected=sum(num(r, 'selected') for r in source),
                fresh_fps_within_window=sum(s['fresh_fps_within_window'] for s in per_stream),
                all_completed_source_age_ms=stats(all_ages), all_completed_receive_age_ms=stats(all_receive_ages),
                sampling_missed_ticks=sum(num(r, 'missed_tick') for r in sampling),
                empty_sampling_slots=4 * len(sampling) - sum(num(r, 'selected') for r in source),
                submitted_masks=dict(Counter(r['submitted_mask'] for r in batches)), per_stream=per_stream,
                limitations=['virtual devices do not measure USB transport, ISP or physical UVC timing',
                             'short test only; not long-run, disconnect/recovery or sampling accuracy acceptance'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.run)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in {'per_stream', 'format', 'limitations'}}))


if __name__ == '__main__':
    main()
