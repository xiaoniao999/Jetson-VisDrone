#!/usr/bin/env python3
"""Review bounded long-run aggregates and retained log tails, with memory trends."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def parts(path):
    return [p for p in (Path(str(path) + '.2'), Path(str(path) + '.1'), path) if p.exists()]


def json_records(path):
    return [json.loads(line) for part in parts(path) for line in part.read_text().splitlines() if line]


def csv_records(path):
    return [row for part in parts(path) for row in csv.DictReader(part.open())]


def memory_trend(rows, t0, seconds, process):
    # Exclude setup and first two minutes from the drift estimate, but keep their
    # observations in the raw file. RSS changes during model loading are expected.
    samples = [row for row in rows if row['process'] == process and
               t0 + 120 * 10**9 <= int(row['raw_ns']) < t0 + seconds * 10**9]
    require(len(samples) >= 60, 'Insufficient steady memory samples')
    times = [(int(row['raw_ns']) - t0) / 1e9 for row in samples]
    rss = [int(row['rss_kib']) / 1024 for row in samples]
    mean_t, mean_r = statistics.mean(times), statistics.mean(rss)
    slope = sum((t - mean_t) * (r - mean_r) for t, r in zip(times, rss)) / sum((t - mean_t)**2 for t in times)
    early = [r for t, r in zip(times, rss) if t < 300]
    late = [r for t, r in zip(times, rss) if t >= seconds - 180]
    tail_samples = [(t, r) for t, r in zip(times, rss) if t >= seconds - 600]
    tail_t = statistics.mean(t for t, _ in tail_samples)
    tail_r = statistics.mean(r for _, r in tail_samples)
    tail_slope = sum((t-tail_t)*(r-tail_r) for t, r in tail_samples) / sum((t-tail_t)**2 for t, _ in tail_samples)
    medians = []
    for start in range(0, seconds, 300):
        values = [r for t, r in zip(times, rss) if start <= t < start + 300]
        if values:
            medians.append(dict(start_seconds=start, median_rss_mib=statistics.median(values)))
    return dict(samples=len(samples), scope='t0+120s to input end', min_rss_mib=min(rss),
                max_rss_mib=max(rss), early_2_to_5min_median_rss_mib=statistics.median(early),
                final_3min_median_rss_mib=statistics.median(late),
                final_minus_early_mib=statistics.median(late) - statistics.median(early),
                least_squares_rss_mib_per_minute=slope * 60,
                five_minute_medians=medians,
                final_10min_rss_mib_range=[min(r for _, r in tail_samples), max(r for _, r in tail_samples)],
                final_10min_rss_mib_per_minute=tail_slope*60,
                anon_mib_range=[min(int(r['anon_kib'])/1024 for r in samples), max(int(r['anon_kib'])/1024 for r in samples)],
                early_anon_median_mib=statistics.median(int(r['anon_kib'])/1024 for r in samples if (int(r['raw_ns'])-t0)/1e9<300),
                late_anon_median_mib=statistics.median(int(r['anon_kib'])/1024 for r in samples if (int(r['raw_ns'])-t0)/1e9>=seconds-180),
                thread_range=[min(int(r['threads']) for r in samples), max(int(r['threads']) for r in samples)],
                fd_range=[min(int(r['fds']) for r in samples), max(int(r['fds']) for r in samples)])


def review(run):
    launch = json.loads((run / 'launch.json').read_text())
    summary = json.loads((run / 'result/summary.json').read_text())
    totals = json.loads((run / 'result/metrics_total.json').read_text())
    require(launch['exit_code'] == 0 and summary['completed'], 'Run did not complete successfully')
    require(summary['bounded_logs'], 'Expected bounded runtime mode')
    require(totals['pending_records_end'] == 0 and totals['pending_records_peak'] <= 256,
            'Pending frame metadata did not drain or exceeded the fixed bound')
    windows = json_records(run / 'result/windows.jsonl')
    full = [window for window in windows if window['complete_input_window']]
    seconds = launch['seconds']
    detection_fps = launch['detection_fps']
    require(seconds >= 180, 'Memory trend review needs at least three minutes of input')
    require([window['window'] for window in full] == list(range(seconds // 60)), 'Missing complete minute windows')
    t0 = summary['t0_raw_ns']
    require(summary['input_window_end_raw_ns'] - t0 == seconds * 10**9, 'Input schedule duration changed')
    streams = []
    for slot, total in enumerate(totals['streams']):
        sender = json.loads((run / f'sender/summary{slot}.json').read_text())
        capture = json.loads((run / f'result/capture_summary{slot}.json').read_text())
        counts = sender['status_counts']
        captured = capture['status_counts']
        require(sender['planned_frames'] == seconds * 24 and sum(counts.values()) == sender['planned_frames'],
                'Sender frame accounting mismatch')
        require(sender['last_global_id'] == seconds * 24 - 1 and sender['clip_frames'] == launch['clip_frames'],
                'Global source identity or clip length changed')
        require(total['decoded'] == captured.get('published', 0), 'Captured/published counter mismatch')
        terminal_sum = sum(total[key] for key in ('fresh', 'late', 'planned_skip', 'overload',
                                                  'expired_prepare', 'expired_inference'))
        require(terminal_sum == total['decoded'], 'Completed frame accounting mismatch')
        require(total['selected'] == terminal_sum - total['planned_skip'], 'Selected candidate accounting mismatch')
        require(total['fresh'] + total['late'] == total['all_completed_age']['count'], 'Latency counts lost late results')
        require(total['sampling_slots'] == seconds * detection_fps and
                total['selected'] + total['empty_slots'] == total['sampling_slots'], 'Sampling slots mismatch')
        for key in ('decoded','selected','fresh','late','planned_skip','overload','expired_prepare','expired_inference'):
            require(sum(w['streams'][slot][key] for w in windows) == total[key], f'Window total mismatch: {key}')
        if capture['last_source_id'] is not None:
            require(capture['last_source_id'] - capture['first_source_id'] + 1 ==
                    capture['status_counts'].get('published', 0) + capture['source_id_gaps'],
                    'Source identity continuity counters disagree')
        # Full logs deliberately rotate. Validate the surviving contiguous tail
        # against global ID modulo the fixed clip size; do not claim a full-frame archive.
        tail = csv_records(run / f'sender/stream{slot}.csv')
        previous = None
        for row in tail:
            identifier = int(row['source_frame_id'])
            require(previous is None or identifier == previous + 1, 'Retained sender tail is discontinuous')
            require(int(row['asset_frame_id']) == identifier % launch['clip_frames'] and
                    int(row['cycle']) == identifier // launch['clip_frames'], 'Loop identity reset or incorrect asset index')
            require(int(row['scheduled_raw_ns']) == t0 + identifier * 10**9 // 24, 'Loop shifted source clock')
            previous = identifier
        require(previous == seconds * 24 - 1, 'Final source frame not retained')
        minute = [window['streams'][slot] for window in full]
        candidate_faults = sum(total[key] for key in ('late','overload','expired_prepare','expired_inference'))
        streams.append(dict(slot=slot, sender=sender, capture=capture, totals=total,
            complete_windows=len(minute), min_minute_fresh_fps=min(r['fresh_fps'] for r in minute),
            max_minute_fresh_fps=max(r['fresh_fps'] for r in minute),
            first_5min_fresh_fps=sum(r['fresh'] for r in minute[:5]) / (60 * len(minute[:5])),
            last_5min_fresh_fps=sum(r['fresh'] for r in minute[-5:]) / (60 * len(minute[-5:])),
            minute_p99_ms_upper=[r['all_completed_age']['p99_ms_upper'] for r in minute],
            minute_p95_ms_upper=[r['all_completed_age']['p95_ms_upper'] for r in minute],
            source_written_not_published=counts.get('written', 0) - total['decoded'],
            candidate_loss_or_late=candidate_faults,
            candidate_loss_or_late_percent=100 * candidate_faults / total['selected'] if total['selected'] else None,
            retained_sender_tail_rows=len(tail)))

    rotation = []
    for meta in run.rglob('*.rotation.json'):
        information = json.loads(meta.read_text())
        base = Path(str(meta)[:-len('.rotation.json')])
        retained = parts(base)
        require(len(retained) <= 3 and not Path(str(base)+'.3').exists(), 'More than three log segments')
        sizes = [part.stat().st_size for part in retained]
        require(all(size <= information['segment_limit_bytes'] for size in sizes), 'Log segment exceeds byte cap')
        rotation.append(dict(file=str(base.relative_to(run)), rotations=information['rotations'],
                             retained_bytes=sum(sizes), segments=len(sizes),
                             data_records_written=information.get('data_records_written')))
    require(any(item['rotations'] > 0 for item in rotation), 'Long run did not exercise log rotation')
    require(sum(item['data_records_written'] or 0 for item in rotation if item['file']=='result/source_frames.csv') ==
            sum(s['totals']['decoded'] for s in streams), 'Source terminal log counter mismatch')
    log_counts = {item['file']: item['data_records_written'] for item in rotation}
    delivered = sum(s['totals']['fresh'] + s['totals']['late'] for s in streams)
    for name in ('result/frames.csv', 'result/detections.jsonl'):
        require(log_counts[name] == delivered, 'Delivery log record count mismatch: ' + name)
    require(log_counts['result/sampling.csv'] == seconds * detection_fps, 'Sampling log record count mismatch')
    for slot, stream in enumerate(streams):
        require(log_counts[f'sender/stream{slot}.csv'] == seconds * 24, 'Sender log record count mismatch')
        require(log_counts[f'result/capture{slot}.csv'] == sum(stream['capture']['status_counts'].values()),
                'Capture log record count mismatch')
    memory = csv_records(run / 'resources.csv')
    memory_results = {name: memory_trend(memory, t0, seconds, name) for name in ('detector','sender')}
    system_available = [int(row['mem_available_kib'])/1024 for row in memory if int(row['raw_ns'])>=t0+120*10**9]
    disk_tail = [row for row in memory if int(row['raw_ns']) >= t0 + (seconds-180)*10**9]
    return dict(status='configured_long_run_reconciled', seconds=seconds, input_t0_raw_ns=t0,
                model_changed=False, model_accuracy_retested=False, histogram_resolution_ms=1,
                streams=streams, full_minute_windows=full,
                total_planned_source_frames=4 * seconds * 24,
                total_published_frames=sum(s['totals']['decoded'] for s in streams),
                total_delivered=sum(s['totals']['fresh'] + s['totals']['late'] for s in streams),
                fresh_fps_within_full_input_windows=sum(r['fresh'] for w in full for r in w['streams']) / (len(full)*60),
                pending_metadata_peak=totals['pending_records_peak'], pending_metadata_end=totals['pending_records_end'],
                memory=memory_results, system_mem_available_mib_range=[min(system_available),max(system_available)],
                rotation=rotation, retained_rotating_log_bytes=sum(item['retained_bytes'] for item in rotation),
                final_3min_log_bytes_range=[min(int(r['retained_log_bytes']) for r in disk_tail),max(int(r['retained_log_bytes']) for r in disk_tail)],
                limitations=['One controlled same-host virtual-camera run, not physical USB/ISP or 24-hour acceptance',
                             'Repeated clip content; no new model accuracy or temporal sampling coverage evaluation',
                             'Latency quantiles are fixed-histogram upper bounds with 1ms bins; no tail values removed',
                             'Full totals and minute summaries retained; per-frame detail is a rotating recent tail',
                             'RSS is process-resident memory, not a complete measurement of all CUDA/system allocations'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = review(args.run)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('seconds','total_planned_source_frames','total_published_frames',
        'total_delivered','fresh_fps_within_full_input_windows','pending_metadata_peak','pending_metadata_end','memory')}))


if __name__ == '__main__':
    main()
