#!/usr/bin/env python3
"""Measure per-stream supply recovery without counting planned silence as runtime loss."""
import argparse
from collections import Counter
import json
from pathlib import Path

from review_video_uvc import num, require, review, rows, stats


def recovery_review(run):
    # Reuse V007's source/capture/candidate/delivery reconciliation. Recovery adds
    # phase-specific denominators and state transitions rather than hiding gaps.
    result = review(run)
    launch = json.loads((run / 'launch.json').read_text())
    summary = json.loads((run / 'result/summary.json').read_text())
    t0, end = summary['t0_raw_ns'], summary['input_window_end_raw_ns']
    source = rows(run / 'result/source_frames.csv')
    deliveries = rows(run / 'result/frames.csv')
    require(len(launch['supply_pauses']) == 4, 'Expected an explicit pause for every stream')
    recoveries = []

    for pause in launch['supply_pauses']:
        stream = pause['stream_id']
        begin_id, resume_id = pause['start_frame'], pause['end_frame']
        begin_ns = t0 + begin_id * 1_000_000_000 // 24
        resume_ns = t0 + resume_id * 1_000_000_000 // 24
        sent = rows(run / f'sender/stream{stream}.csv')
        events = rows(run / f'sender/events{stream}.csv')
        captured = rows(run / f'result/capture{stream}.csv')
        states = rows(run / f'result/capture_state{stream}.csv')
        published = {num(row, 'capture_id'): row for row in captured if row['status'] == 'published'}
        own_source = [row for row in source if num(row, 'stream_id') == stream]
        own_deliveries = [row for row in deliveries if num(row, 'stream_id') == stream]

        unavailable = {num(row, 'source_frame_id') for row in sent if row['status'] == 'supply_paused'}
        require(unavailable == set(range(begin_id, resume_id)), 'Pause scope or source plan changed')
        require(all(num(sent[i], 'bytes') == 0 for i in unavailable), 'Paused source still wrote video bytes')
        require([row['event'] for row in events] == ['supply_paused', 'supply_resumed'], 'Missing source boundary event')
        require([num(row, 'scheduled_raw_ns') for row in events] == [begin_ns, resume_ns], 'Source event grid mismatch')

        transitions = [(row['from_state'], row['to_state'], num(row, 'recovery_epoch')) for row in states]
        require(transitions == [('waiting', 'streaming', 0), ('streaming', 'starved', 0),
                                ('starved', 'streaming', 1)], 'Unexpected or repeated capture state transitions')
        starved, recovered = states[1], states[2]
        require(begin_ns < num(starved, 'event_raw_ns') < resume_ns, 'No starvation state during pause')
        first_capture = published[num(recovered, 'capture_id')]
        require(num(first_capture, 'source_frame_id') >= resume_id, 'Old frame announced recovery')
        require(num(recovered, 'source_frame_id') == num(first_capture, 'source_frame_id'), 'Recovery identity mismatch')
        require(num(first_capture, 'recovery_epoch') == 1, 'Recovered packet has wrong epoch')
        require(all(num(row, 'recovery_epoch') == (num(row, 'source_frame_id') >= resume_id)
                    for row in published.values()), 'Frame identity reset across the supply pause')

        # Pair detection capture IDs with the sender's original source IDs. The
        # driver sequence is diagnostic only and never used for this mapping.
        def source_id(row):
            return num(published[num(row, 'frame_id')], 'source_frame_id')

        after_source = [row for row in own_source if source_id(row) >= resume_id]
        after_delivery = [row for row in own_deliveries if source_id(row) >= resume_id]
        fresh = [row for row in after_delivery if not num(row, 'late_result')]
        require(bool(fresh), 'No fresh detection after supply resumed')
        first = min(fresh, key=lambda row: num(row, 'result_available_ns'))
        # Already in-flight work may finish briefly after supply stops. Beyond
        # the existing 300ms freshness budget, it cannot be called fresh again.
        false_fresh = [row for row in own_deliveries if not num(row, 'late_result') and
                       begin_ns + 300_000_000 <= num(row, 'result_available_ns') < resume_ns]
        require(not false_fresh, 'Old image was counted as fresh during deep supply silence')
        require(not [row for row in own_deliveries if source_id(row) < resume_id and
                     num(row, 'result_available_ns') >= resume_ns], 'Old result leaked across recovery')

        written_after = {num(row, 'source_frame_id') for row in sent
                         if row['status'] == 'written' and num(row, 'source_frame_id') >= resume_id}
        published_after = {num(row, 'source_frame_id') for row in published.values()
                           if num(row, 'source_frame_id') >= resume_id}
        outcomes = Counter(row['outcome'] for row in after_source)
        selected = sum(num(row, 'selected') for row in after_source)
        faults = sum(count for name, count in outcomes.items() if name not in {'planned_skip', 'fresh_result'})
        within = [row for row in fresh if num(row, 'result_available_ns') < end]
        ages = [(num(row, 'result_available_ns') - num(row, 'scheduled_release_ns')) / 1e6
                for row in after_delivery]
        fresh_times = sorted(num(row, 'result_available_ns') for row in fresh)
        before = [row for row in own_deliveries if source_id(row) < begin_id and not num(row, 'late_result')]
        last_before = max(num(row, 'result_available_ns') for row in before)
        resume_actual = num(events[1], 'actual_raw_ns')
        first_actual_written = min(num(row, 'write_begin_raw_ns') for row in sent
                                   if row['status'] == 'written' and num(row, 'source_frame_id') >= resume_id)
        recoveries.append(dict(
            stream_id=stream, pause_start_seconds=begin_id / 24, resume_seconds=resume_id / 24,
            planned_unavailable_frames=len(unavailable),
            starvation_detection_from_pause_ms=(num(starved, 'event_raw_ns') - begin_ns) / 1e6,
            resume_to_first_capture_ms=(num(first_capture, 'received_raw_ns') - resume_ns) / 1e6,
            resume_to_usable_frame_ms=(num(recovered, 'event_raw_ns') - resume_ns) / 1e6,
            resume_to_first_fresh_result_ms=(num(first, 'result_available_ns') - resume_ns) / 1e6,
            actual_resume_event_to_first_fresh_ms=(num(first, 'result_available_ns') - resume_actual) / 1e6,
            actual_first_write_to_first_fresh_ms=(num(first, 'result_available_ns') - first_actual_written) / 1e6,
            first_fresh_source_frame_id=source_id(first),
            first_fresh_source_age_ms=(num(first, 'result_available_ns') - num(first, 'scheduled_release_ns')) / 1e6,
            full_fresh_result_gap_across_pause_ms=(num(first, 'result_available_ns') - last_before) / 1e6,
            post_resume_frames_written=len(written_after), post_resume_frames_published=len(published_after),
            post_resume_written_not_published=sorted(written_after - published_after),
            post_resume_terminal_counts=dict(outcomes), post_resume_selected=selected,
            post_resume_candidate_loss_or_late=faults,
            post_resume_candidate_loss_or_late_percent=100 * faults / selected if selected else None,
            post_resume_source_age_ms=stats(ages),
            post_resume_fresh_interval_ms=stats([(b - a) / 1e6 for a, b in zip(fresh_times, fresh_times[1:])]),
            post_resume_window_seconds=(end - resume_ns) / 1e9,
            post_resume_fresh_within_window=len(within),
            post_resume_fresh_fps_within_window=len(within) / ((end - resume_ns) / 1e9),
            post_resume_fresh_including_drain=len(fresh), false_fresh_during_deep_pause=len(false_fresh),
            state_transitions=states))

    result['status'] = 'four_stream_supply_pause_recovery_short_test_reconciled'
    result['recovery'] = recoveries
    result['planned_unavailable_source_frames'] = sum(r['planned_unavailable_frames'] for r in recoveries)
    result['post_resume_candidate_loss_or_late'] = sum(r['post_resume_candidate_loss_or_late'] for r in recoveries)
    result['limitations'] = [
        'Source write pause with device handles open; not USB unplug/replug or handle reopen',
        'Per-stream recovered observation windows are 3.5..5 seconds; not long-run acceptance',
        'Same-host reconstructed source clock; not sensor exposure or physical USB transport latency',
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = recovery_review(args.run)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for row in result['recovery']:
        print(json.dumps({key: row[key] for key in (
            'stream_id', 'resume_to_first_fresh_result_ms', 'post_resume_written_not_published',
            'post_resume_candidate_loss_or_late', 'post_resume_source_age_ms')}))


if __name__ == '__main__':
    main()
