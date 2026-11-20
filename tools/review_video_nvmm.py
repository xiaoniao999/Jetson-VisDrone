#!/usr/bin/env python3
"""Review the CPU/NVMM four-stream comparison without launching new measurements."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from review_video_freshness import review as review_freshness
from review_video_latency import distribution
from review_video_uvc_stability import csv_records, require


def read_json(path):
    return json.loads(path.read_text())


def cpu_usage(rows, process, start, end):
    # Exclude loading and the first ten input seconds, matching the existing
    # memory observation scope. Divide by the actual sampled interval, not by
    # the configured run duration or the number of CPU cores in the machine.
    kept = [row for row in rows if row['process'] == process
            and start + 10_000_000_000 <= int(row['raw_ns']) < end]
    require(len(kept) >= 2, f'Insufficient cumulative CPU samples for {process}')
    require(len({row['pid'] for row in kept}) == 1, f'{process} PID changed inside the CPU interval')
    times = [int(row['raw_ns']) for row in kept]
    require(all(b > a for a, b in zip(times, times[1:])), 'CPU sample timestamps are not increasing')
    first, last = kept[0], kept[-1]
    elapsed = (times[-1] - times[0]) / 1e9
    deltas = {key: float(last[key]) - float(first[key]) for key in
              ('cpu_user_seconds', 'cpu_system_seconds', 'cpu_total_seconds')}
    require(all(value >= 0 for value in deltas.values()), 'Cumulative CPU counters went backwards')
    require(abs(deltas['cpu_total_seconds'] - deltas['cpu_user_seconds'] -
                deltas['cpu_system_seconds']) < 1e-6, 'CPU total differs from user plus system time')
    return dict(samples=len(kept), start_offset_seconds=(times[0] - start) / 1e9,
                end_offset_seconds=(times[-1] - start) / 1e9, observed_wall_seconds=elapsed,
                **deltas, equivalent_cores=deltas['cpu_total_seconds'] / elapsed,
                scope='process threads; excludes child processes; t0+10s to input end')


def memory_observations(resources, maps, start, end):
    # Compare bounded early/late windows instead of interpreting a run-wide
    # average as evidence against memory growth. Short runs use disjoint halves.
    observed_start = start + 10_000_000_000
    segment = min(30_000_000_000, (end - observed_start) // 2)
    intervals = {'first': (observed_start, observed_start + segment),
                 'last': (end - segment, end)}
    trends = {}
    for process in ('detector', 'sender'):
        windows = {}
        for name, (begin, finish) in intervals.items():
            samples = [row for row in maps if row['process'] == process
                       and begin <= int(row['raw_ns']) < finish]
            require(bool(samples), f'No {process} PSS samples in the {name} observation window')
            values = [int(row['pss_kib']) / 1024 for row in samples]
            windows[name] = dict(
                start_offset_seconds=(begin - start) / 1e9,
                end_offset_seconds=(finish - start) / 1e9,
                first_sample_offset_seconds=(int(samples[0]['raw_ns']) - start) / 1e9,
                last_sample_offset_seconds=(int(samples[-1]['raw_ns']) - start) / 1e9,
                pss_mib=dict(distribution(values), min=min(values)))
        trends[process] = dict(
            **windows,
            last_minus_first_mean_mib=windows['last']['pss_mib']['mean'] - windows['first']['pss_mib']['mean'],
            last_minus_first_median_mib=windows['last']['pss_mib']['p50'] - windows['first']['pss_mib']['p50'])

    # The observer writes the same machine-wide sample for both processes.
    # Use detector rows once; MemAvailable is context, not process attribution.
    available = [int(row['mem_available_kib']) / 1024 for row in resources
                 if row['process'] == 'detector' and observed_start <= int(row['raw_ns']) < end]
    require(bool(available), 'No system MemAvailable samples after the first 10 seconds')
    system = dict(count=len(available), min_mib=min(available), median_mib=statistics.median(available),
                  max_mib=max(available), scope='system /proc/meminfo MemAvailable; detector resource rows once; t0+10s to input end',
                  attribution='Machine-wide context only; differences are not attributed to the detector or NVMM')
    return trends, system


def audit_frames(run, summary, launch, frames, batches, result):
    """Check the associations newly crossing native surfaces and prepared slots.

    Capacity/freshness review already checks aggregate ledgers. These joins
    additionally catch duplicated delivery, wrong slots and a stale prepared
    batch whose plausible latency numbers would otherwise pass those totals.
    """
    ids = [int(row['batch_id']) for row in batches]
    require(ids == list(range(len(ids))), 'Full batch records are duplicated, missing or out of order')
    batch_index = {int(row['batch_id']): row for row in batches}
    slot_streams = {int(row['slot']): int(row['stream_id']) for row in summary['streams']}
    source = csv_records(run / 'result/source_frames.csv')
    require(len(source) == result['counters']['decoded'],
            'Source terminal CSV no longer covers the full run; cannot audit only its tail')
    source_index = {(int(row['stream_id']), int(row['frame_id'])): row for row in source}
    require(len(source_index) == len(source), 'Duplicate source terminal identity')

    source_coverage = []
    published = {}
    start = summary['t0_raw_ns']
    planned_per_stream = launch['seconds'] * 24
    for slot, stream in slot_streams.items():
        sent = csv_records(run / f'sender/stream{stream}.csv')
        captured = csv_records(run / f'result/capture{stream}.csv')
        observed = [row for row in captured if row['status'] == 'published']
        total = result['per_stream'][slot]
        require(len(sent) == planned_per_stream, 'Sender CSV no longer covers its entire source plan')
        require(len(observed) == total['decoded'], 'Capture CSV no longer covers every published source')
        for identifier, row in enumerate(sent):
            require(int(row['source_frame_id']) == identifier and
                    int(row['scheduled_raw_ns']) == start + identifier * 1_000_000_000 // 24,
                    'Sender source identity or fixed release clock changed')
        source_ids = [int(row['source_frame_id']) for row in observed]
        require(all(b > a for a, b in zip(source_ids, source_ids[1:])),
                'A repeated or out-of-order source was published')
        capture_ids = [int(row['capture_id']) for row in observed]
        require(len(set(capture_ids)) == len(capture_ids), 'Capture ID reused for a published frame')
        for row in observed:
            source_id = int(row['source_frame_id'])
            require(0 <= source_id < len(sent), 'Captured source ID is outside its offered window')
            origin = int(row['source_scheduled_raw_ns'])
            require(sent[source_id]['status'] == 'written' and
                    origin == int(sent[source_id]['scheduled_raw_ns']),
                    'Published capture has no matching source write')
            identity = (stream, int(row['capture_id']))
            require(identity in source_index and
                    int(source_index[identity]['scheduled_release_ns']) == origin,
                    'Capture ID/source time differs from the terminal ledger')
            published[identity] = row
        source_coverage.append(dict(
            stream_id=stream, planned=planned_per_stream,
            written=sum(row['status'] == 'written' for row in sent),
            published=len(observed), published_fraction=len(observed) / planned_per_stream,
            source_id_gaps=result['source_id_gaps'][slot],
            capture_status_counts=dict(Counter(row['status'] for row in captured))))
    require(set(published) == set(source_index), 'Published/terminal source identities differ')

    sampling = csv_records(run / 'result/sampling.csv')
    require(len(sampling) == launch['seconds'] * launch['detection_fps'],
            'Sampling records do not cover the whole fixed schedule')
    selected_masks = defaultdict(int)
    for row in source:
        if int(row['selected']):
            tick, bit = int(row['sampling_tick']), 1 << int(row['slot'])
            require(not (selected_masks[tick] & bit), 'Sampling tick selected one slot twice')
            selected_masks[tick] |= bit
    for tick, row in enumerate(sampling):
        require(int(row['tick']) == tick and
                int(row['scheduled_ns']) == start + tick * 1_000_000_000 // launch['detection_fps'],
                'Fixed sampling schedule changed')
        require(selected_masks[tick] == int(row['selected_mask']), 'Sample mask differs from selected frames')

    delivered, batch_masks = set(), defaultdict(int)
    last_frame = {}
    previous_batch = -1
    for frame in frames:
        stream, slot = int(frame['stream_id']), int(frame['slot'])
        batch_id, capture_id = int(frame['batch_id']), int(frame['frame_id'])
        identity = (stream, capture_id)
        require(slot_streams.get(slot) == stream, 'Frame routed to the wrong stream/slot')
        require(identity in published and identity not in delivered, 'Unknown or duplicate delivered identity')
        require(capture_id > last_frame.get(stream, -1), 'Stream delivered an older captured frame')
        require(batch_id >= previous_batch and batch_id in batch_index, 'Results are out of batch order')
        batch = batch_index[batch_id]
        bit, submitted = 1 << slot, int(batch['submitted_mask'])
        require(int(frame['valid_mask']) == submitted and submitted & bit,
                'Result is from a gray/unsubmitted slot or the wrong submitted mask')
        require(not (batch_masks[batch_id] & bit), 'One batch delivered the same slot twice')
        for key in ('preparation_buffer_id', 'result_buffer_id', 'inference_submit_ns', 'inference_complete_ns'):
            require(frame[key] == batch[key], f'Frame/batch association differs: {key}')
        terminal = source_index[identity]
        require(int(terminal['batch_id']) == batch_id and
                int(terminal['sampling_tick']) == int(frame['sampling_tick']) and
                terminal['outcome'] == ('late_result' if int(frame['late_result']) else 'fresh_result'),
                'Delivered result differs from its terminal source outcome')
        require(int(frame['scheduled_release_ns']) == int(published[identity]['source_scheduled_raw_ns']),
                'Delivered result uses a different source-age origin')
        delivered.add(identity)
        batch_masks[batch_id] |= bit
        last_frame[stream] = capture_id
        previous_batch = batch_id

    for batch_id, batch in batch_index.items():
        initial, prepared, submitted = (int(batch[key]) for key in
                                        ('initial_mask', 'prepared_mask', 'submitted_mask'))
        require(0 <= initial <= 15 and prepared & ~initial == 0 and submitted & ~prepared == 0,
                'Preparation/submission introduced an invalid slot')
        require(batch_masks[batch_id] == submitted, 'Submitted batch slots and delivered results differ')
    return dict(passed=True, complete_source_rows=len(source), complete_frame_rows=len(frames),
                complete_batch_rows=len(batches), sampling_rows=len(sampling),
                duplicate_deliveries=0, duplicated_batch_slots=0,
                submitted_masks=dict(Counter(row['submitted_mask'] for row in batches)),
                source_coverage=source_coverage)


def review_run(run):
    result = review_freshness(run)
    launch, summary = read_json(run / 'launch.json'), read_json(run / 'result/summary.json')
    require(summary['video_path'] == launch.get('video_path', 'cpu'), 'Recorded video path differs')
    frames, batches = csv_records(run / 'result/frames.csv'), csv_records(run / 'result/batches.csv')
    result['video_path'] = summary['video_path']
    result['frame_association_audit'] = audit_frames(run, summary, launch, frames, batches, result)
    resources = csv_records(run / 'resources.csv')
    start, end = summary['t0_raw_ns'], summary['input_window_end_raw_ns']
    result['cpu'] = {process: cpu_usage(resources, process, start, end) for process in ('detector', 'sender')}
    result['pss_short_run_trend'], result['system_mem_available'] = memory_observations(
        resources, csv_records(run / 'memory_maps.csv'), start, end)
    result['memory_and_worker_configuration'] = {key: summary[key] for key in
        ('prepared_host_input_bytes', 'prepared_device_input_bytes', 'effective_cpu_prepare_workers',
         'owned_host_input_bytes', 'contexts', 'max_inflight_inference')}
    result['hardware_decodes'] = sum(source['capture']['hardware_decodes'] for source in result['sources'])
    inferred = [batch for batch in batches if int(batch['submitted_mask'])]
    device_times = [float(batch['device_input_ms']) for batch in inferred]
    require(all(value >= 0 for value in device_times), 'Negative device input event span')
    device_stage = result['stage_timing']['device_input_event']
    if result['video_path'] == 'nvmm':
        require(device_stage['count'] == len(inferred), 'Missing NVMM device input timing records')
        require(abs(device_stage['sum_ms'] - sum(device_times)) < 1e-4,
                'Device input CSV and aggregate timing differ')
    else:
        require(device_stage['count'] == 0 and not any(device_times), 'CPU run reported NVMM device input work')
    result['device_input_stage_ms'] = distribution(device_times) if result['video_path'] == 'nvmm' else None
    result['device_input_timing_scope'] = 'Ready-event dependency plus D2D into the fixed Graph input; not a pure kernel duration'
    result['identities'] = {key: launch[key] for key in
                            ('engine_sha256_reference', 'libraries', 'detector_sha256', 'sender_sha256', 'inputs_sha256')}
    result['additional_measurement_limits'] = [
        'Hardware JPEG/VIC pixels differ from OpenCV; this experiment does not remeasure video AP.',
        'JPEG decode and VIC host intervals include waiting; they are not CPU utilization.',
        'CPU equivalent cores use process CPU counter deltas, including threads and excluding children.',
        'PSS measures process page residency; it does not attribute all CUDA/NVMM/DMA memory.',
        'Early/late PSS windows show only this short measurement interval, not long-run stability.',
        'System MemAvailable is machine-wide supporting evidence, not detector/NVMM allocation accounting.',
    ]
    return result, frames


def aggregate(cases, frame_sets):
    groups = {}
    for path in ('cpu', 'nvmm'):
        indices = [i for i, row in enumerate(cases) if row['video_path'] == path]
        if not indices:
            continue
        rows = [cases[i] for i in indices]
        ages = [(int(frame['result_available_ns']) - int(frame['scheduled_release_ns'])) / 1e6
                for i in indices for frame in frame_sets[i]]
        seconds = sum(row['seconds'] for row in rows)
        counts = {key: sum(row['counters'][key] for row in rows) for key in rows[0]['counters']}
        cpu = {}
        for process in ('detector', 'sender'):
            work = sum(row['cpu'][process]['cpu_total_seconds'] for row in rows)
            elapsed = sum(row['cpu'][process]['observed_wall_seconds'] for row in rows)
            cpu[process] = dict(equivalent_cores=work / elapsed, cpu_seconds=work, observed_wall_seconds=elapsed)
        pss = {}
        for process in ('detector', 'sender'):
            distributions = [row['page_table_memory_after_first_10s'][process]['pss_mib'] for row in rows]
            pss[process] = dict(
                pooled_sample_mean_mib=sum(d['mean'] * d['count'] for d in distributions) / sum(d['count'] for d in distributions),
                mean_of_run_medians_mib=statistics.mean(d['p50'] for d in distributions))
        stage_means = {}
        for key in ('jpeg_decode', 'prepare_batch', 'vic_transform_host', 'device_pack_event',
                    'h2d_event', 'device_input_event', 'gpu_inference_event', 'd2h_event', 'inference_call'):
            values = [row['stage_timing'][key] for row in rows]
            count = sum(value['count'] for value in values)
            stage_means[key] = sum(value['sum_ms'] for value in values) / count if count else None
        groups[path] = dict(
            runs=[row['name'] for row in rows], run_count=len(rows), total_input_seconds=seconds,
            fps=sum(row['fresh_input_window_fps'] * row['seconds'] for row in rows) / seconds,
            run_fps=[row['fresh_input_window_fps'] for row in rows],
            age_ms=distribution(ages), mean_of_run_p99_ms=statistics.mean(row['age_ms']['p99'] for row in rows),
            counters=counts, candidate_loss_percent=100 * sum(counts[key] for key in
                ('overload', 'expired_prepare', 'expired_inference', 'late')) / counts['selected'],
            cpu=cpu, pss=pss,
            combined_process_pss_mean_mib=sum(value['pooled_sample_mean_mib'] for value in pss.values()),
            pss_short_run_trend_by_run={row['name']: row['pss_short_run_trend'] for row in rows},
            system_mem_available_by_run={row['name']: row['system_mem_available'] for row in rows},
            stage_mean_ms=stage_means,
            latency_stage_mean_ms={key: sum(row['latency_stages_ms'][key]['mean'] * row['latency_stages_ms'][key]['count']
                for row in rows) / sum(row['latency_stages_ms'][key]['count'] for row in rows)
                for key in rows[0]['latency_stages_ms']})
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reviewed = [review_run(run) for run in args.runs]
    cases, frames = [item[0] for item in reviewed], [item[1] for item in reviewed]
    require(all(row['identities'] == cases[0]['identities'] for row in cases),
            'The compared runs changed Engine/plugins, executable, sender or input manifest')
    fixed = ('seconds', 'execution', 'detection_hz_per_stream', 'prepare_policy',
             'prepare_margin_ms', 'memory_policy', 'normalize_mode', 'h2d_mode')
    require(all(all(row[key] == cases[0][key] for key in fixed) for row in cases),
            'A comparison setting other than the requested video path changed')
    groups = aggregate(cases, frames)
    comparison = None
    if 'cpu' in groups and 'nvmm' in groups:
        baseline, candidate = groups['cpu'], groups['nvmm']
        comparison = dict(
            fps_change_percent=100 * (candidate['fps'] / baseline['fps'] - 1),
            mean_age_change_ms=candidate['age_ms']['mean'] - baseline['age_ms']['mean'],
            pooled_p99_change_ms=candidate['age_ms']['p99'] - baseline['age_ms']['p99'],
            detector_cpu_change_cores=candidate['cpu']['detector']['equivalent_cores'] - baseline['cpu']['detector']['equivalent_cores'],
            combined_process_pss_change_mib=candidate['combined_process_pss_mean_mib'] - baseline['combined_process_pss_mean_mib'])
    result = dict(experiment='V020', ordered_runs=[row['name'] for row in cases],
                  sequence_matches_abba=[row['video_path'] for row in cases] == ['cpu', 'nvmm', 'nvmm', 'cpu'],
                  model_and_common_artifacts_unchanged=True, accuracy_retested=False,
                  runs=cases, groups=groups, nvmm_minus_cpu=comparison,
                  limits=['Unprofiled video measurements only; no profiler-derived FPS ranking.',
                          'ABBA reduces ordering bias but does not remove temperature or session drift.',
                          'Pooled frame P99 is computed from all retained frames; per-run P99 mean is separately labeled.'])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(groups=groups, nvmm_minus_cpu=comparison), indent=2))


if __name__ == '__main__':
    main()
