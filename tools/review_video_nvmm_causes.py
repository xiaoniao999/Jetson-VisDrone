#!/usr/bin/env python3
"""Compare adjacent CPU/NVMM Nsight diagnostics without treating them as performance trials."""

import argparse
import collections
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import statistics

from review_video_nvmm_trace import contains_api, distribution, enclosed, intervals, review
from trace_intervals import duration


def load_json(path):
    return json.loads(path.read_text())


def thermal_context(run, capture_start, bounds):
    """Match target-local tegrastats seconds using the export's capture epoch."""
    path = run / 'tegrastats.log'
    if not path.exists() or not capture_start:
        return dict(available=False)
    start = capture_start[0]
    local_offset = datetime.fromisoformat(start['localTime']) - datetime.fromisoformat(start['utcTime'])
    local_epoch = datetime.fromtimestamp(start['utcEpochNs'] / 1e9, timezone.utc).replace(tzinfo=None)
    local_epoch += local_offset
    begin = local_epoch + timedelta(seconds=bounds[0] / 1e9)
    end = local_epoch + timedelta(seconds=bounds[1] / 1e9)
    samples = []
    for line in path.read_text().splitlines():
        timestamp = datetime.strptime(line[:19], '%m-%d-%Y %H:%M:%S')
        gpu = re.search(r'\bgpu@([\d.]+)C', line)
        cpu = re.search(r'\bcpu@([\d.]+)C', line)
        if not gpu or not cpu:
            continue
        cpus = re.search(r'CPU \[([^]]+)\]', line)
        samples.append(dict(
            local_second=timestamp.isoformat(), gpu_c=float(gpu[1]), cpu_c=float(cpu[1]),
            cpu_frequency_mhz=sorted({int(x) for x in re.findall(r'@(\d+)', cpus[1])}) if cpus else [],
            # The text timestamp has one-second precision. Admit only seconds
            # entirely inside the trace, excluding ambiguous boundary samples.
            whole_timestamp_second_inside_trace=begin <= timestamp and timestamp + timedelta(seconds=1) <= end))
    selected = [r for r in samples if r['whole_timestamp_second_inside_trace']]

    def summary(rows):
        return dict(samples=len(rows),
                    gpu_c=dict(min=min(r['gpu_c'] for r in rows), max=max(r['gpu_c'] for r in rows),
                               mean=statistics.mean(r['gpu_c'] for r in rows)) if rows else None,
                    cpu_c=dict(min=min(r['cpu_c'] for r in rows), max=max(r['cpu_c'] for r in rows),
                               mean=statistics.mean(r['cpu_c'] for r in rows)) if rows else None)

    return dict(available=True, trace_local_begin=begin.isoformat(), trace_local_end=end.isoformat(),
                trace_window_samples=selected, trace_window_summary=summary(selected),
                full_retained_tegrastats_log_summary=summary(samples),
                capture_start_metadata=start,
                note='Window samples use Nsight UTC capture epoch plus target local offset; only whole timestamp seconds inside NVTX bounds qualify. Full-log summary includes startup and shutdown.')


def analyze(run):
    audit = review(run)
    bounds = tuple(audit['trace_window_ns'])
    with sqlite3.connect(f'file:{run / "execution.sqlite"}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

        def rows(table):
            return [dict(r) for r in db.execute(f'SELECT * FROM {table}')] if table in tables else []

        strings = dict(db.execute('SELECT id,value FROM StringIds'))
        kernels = rows('CUPTI_ACTIVITY_KIND_KERNEL')
        apis = rows('CUPTI_ACTIVITY_KIND_RUNTIME')
        ranges = rows('NVTX_EVENTS')
        events = rows('CUPTI_ACTIVITY_KIND_CUDA_EVENT')
        capture_start = rows('TARGET_INFO_SESSION_START_TIME')

    for row in ranges:
        row['label'] = row.get('text') or strings.get(row.get('textId'), '')
    complete = [r for r in ranges if r['end'] and r['end'] > r['start'] and enclosed(r, bounds)]
    preparations = [r for r in complete if r['label'] == 'Video/PrepareBatch']
    for row in apis:
        row['name'] = strings.get(row['nameId'], '')
    for row in kernels:
        row['name'] = strings.get(row['demangledName'], '')
    api_by_correlation = collections.defaultdict(list)
    for api in apis:
        api_by_correlation[api['correlationId']].append(api)

    def api_for(row):
        candidates = api_by_correlation[row['correlationId']]
        return candidates[0] if len(candidates) == 1 else None

    batch_rows = []
    model = []
    signatures = set()
    for graph in audit['graph_batches']:
        batch = graph['batch_id']
        nodes = sorted([r for r in kernels if r['correlationId'] == graph['correlation_id']
                        and 'packRgba' not in r['name']], key=lambda r: (r['start'], r['end']))
        model.extend(nodes)
        signatures.add(hashlib.sha256(json.dumps([r['name'] for r in nodes]).encode()).hexdigest())
        owned = [r for r in audit['cuda_memcpy_activities'] if r.get('batch_id') == batch]
        inputs = [r for r in owned if r['copy_kind'] in (1, 8)]
        outputs = [r for r in owned if r['copy_kind'] == 2]
        copy_intervals = [(r['start_ns'], r['end_ns']) for r in owned]
        wall_ns = graph['scope_end_ns'] - graph['scope_start_ns']
        critical_gpu_ns = duration(intervals(nodes) + copy_intervals)
        batch_rows.append(dict(
            **graph, inference_scope_ms=wall_ns / 1e6,
            input_copy_ms=sum(r['duration_ms'] for r in inputs),
            output_copy_ms=sum(r['duration_ms'] for r in outputs),
            input_directions=sorted({r['direction'] for r in inputs}),
            input_copy_count=len(inputs), output_copy_count=len(outputs),
            scope_start_to_graph_api_ms=(graph['graph_api_start_ns'] - graph['scope_start_ns']) / 1e6,
            first_kernel_after_input_copy_end_ms=(graph['first_kernel_ns'] -
                max(r['end_ns'] for r in inputs)) / 1e6 if inputs and nodes else None,
            last_kernel_to_output_copy_start_ms=(min(r['start_ns'] for r in outputs) -
                graph['last_kernel_ns']) / 1e6 if outputs and nodes else None,
            output_copy_end_to_scope_end_ms=(graph['scope_end_ns'] -
                max(r['end_ns'] for r in outputs)) / 1e6 if outputs else None,
            input_model_output_gpu_union_ms=critical_gpu_ns / 1e6,
            scope_without_input_model_output_gpu_activity_ms=(wall_ns - critical_gpu_ns) / 1e6))

    name_rows = collections.defaultdict(list)
    for row in model:
        name_rows[row['name']].append((row['end'] - row['start']) / 1e6)
    summed_model_ms = sum(sum(v) for v in name_rows.values())
    kernel_names = sorted([dict(
        name=name, count=len(values), count_per_batch=len(values) / len(batch_rows),
        summed_ms=sum(values), mean_kernel_ms=statistics.mean(values),
        mean_summed_ms_per_batch=sum(values) / len(batch_rows),
        percent_summed_model_time=100 * sum(values) / summed_model_ms)
        for name, values in name_rows.items()], key=lambda r: -r['summed_ms'])

    # NVTX retains thread identity but not each scope's CLOCK_THREAD_CPUTIME_ID.
    # The application stores those CPU durations aggregated by stage only.
    cpu = load_json(run / 'result/trace_cpu.json')
    cpu_span_ms = (cpu['end_raw_ns'] - cpu['begin_raw_ns']) / 1e6
    cpu_stages = {}
    for name, row in cpu['stages'].items():
        by_thread = collections.defaultdict(list)
        for scope in complete:
            if scope['label'] == name:
                by_thread[scope['globalTid']].append((scope['end'] - scope['start']) / 1e6)
        cpu_stages[name] = dict(
            **row, mean_calling_thread_cpu_ms=row['cpu_ms'] / row['count'] if row['count'] else None,
            mean_wall_ms=row['wall_ms'] / row['count'] if row['count'] else None,
            calling_thread_cpu_to_wall_percent=100 * row['cpu_ms'] / row['wall_ms']
                if row['wall_ms'] else None,
            equivalent_cpu_cores=row['cpu_ms'] / cpu_span_ms,
            complete_nvtx_threads=[dict(global_tid=tid, scope_wall_ms=distribution(values))
                                   for tid, values in sorted(by_thread.items())])

    parent = cpu_stages['Video/PrepareBatch']
    children = cpu_stages['Video/PreprocessSlot']
    parent_threads = {r['global_tid'] for r in parent['complete_nvtx_threads']}
    child_threads = {r['global_tid'] for r in children['complete_nvtx_threads']}
    separate_workers = bool(child_threads) and parent_threads.isdisjoint(child_threads)
    # Four CPU slot workers consume CPU while the preparation parent waits.
    # Their CPU times may be added only when they run on distinct threads.
    prep_cpu = parent['cpu_ms'] + (children['cpu_ms'] if separate_workers else 0)
    preparation_cpu = dict(
        parent_threads=sorted(parent_threads), child_threads=sorted(child_threads),
        child_workers_are_separate_threads=separate_workers,
        included_child_cpu_ms=children['cpu_ms'] if separate_workers else 0,
        parent_cpu_ms=parent['cpu_ms'], accounted_cpu_ms=prep_cpu,
        mean_cpu_ms_per_parent_batch=prep_cpu / parent['count'] if parent['count'] else None,
        parent_wall_ms_per_batch=parent['mean_wall_ms'],
        note='Sum parent and distinct slot-worker CPU; never add nested same-thread scopes. Not whole-process CPU.')

    # packRgba launch delay is measurable, unlike the device timestamps of the
    # surrounding events on exports where CUDA_EVENT.timestamp is zero.
    packs = []
    for kernel in kernels:
        if 'packRgba' not in kernel['name']:
            continue
        api = api_for(kernel)
        scopes = [s for s in preparations if api and contains_api(s, api)]
        if len(scopes) != 1:
            continue
        packs.append(dict(
            batch_id=scopes[0]['uint64Value'], stream_id=kernel['streamId'],
            kernel_ms=(kernel['end'] - kernel['start']) / 1e6,
            launch_api_wall_ms=(api['end'] - api['start']) / 1e6,
            launch_start_to_kernel_start_ms=(kernel['start'] - api['start']) / 1e6,
            launch_end_to_kernel_start_ms=(kernel['start'] - api['end']) / 1e6))

    pack_batches = []
    for batch in sorted({r['batch_id'] for r in packs}):
        members = [r for r in packs if r['batch_id'] == batch]
        pack_batches.append(dict(batch_id=batch, count=len(members),
            actual_kernel_ms=sum(r['kernel_ms'] for r in members),
            summed_launch_start_to_kernel_start_ms=sum(r['launch_start_to_kernel_start_ms'] for r in members),
            summed_launch_end_to_kernel_start_ms=sum(r['launch_end_to_kernel_start_ms'] for r in members)))

    gaps = [dict(previous_batch=a['batch_id'], next_batch=b['batch_id'],
                 consecutive_batch_ids=b['batch_id'] == a['batch_id'] + 1,
                 inference_scope_gap_ms=(b['scope_start_ns'] - a['scope_end_ns']) / 1e6,
                 model_kernel_gap_ms=(b['first_kernel_ns'] - a['last_kernel_ns']) / 1e6)
            for a, b in zip(batch_rows, batch_rows[1:])]
    runtime = collections.defaultdict(list)
    for api in apis:
        scopes = [scope for scope in complete if scope['label'] == 'Video/InferenceCall'
                  and contains_api(scope, api)]
        if len(scopes) == 1:
            runtime[api['name']].append((api['end'] - api['start']) / 1e6)

    clocks_path = run / 'trace_hardware.jsonl'
    clocks = [json.loads(line) for line in clocks_path.read_text().splitlines()] if clocks_path.exists() else []
    clocks = [r for r in clocks if cpu['begin_raw_ns'] <= r['raw_ns'] <= cpu['end_raw_ns']]
    app_batches = {int(r['batch_id']): r for r in csv.DictReader((run / 'result/batches.csv').open())}
    app_event_metrics = {}
    for key in ('gpu_inference_ms', 'h2d_ms', 'device_input_ms', 'd2h_ms'):
        app_event_metrics[key] = distribution([float(app_batches[r['batch_id']][key])
            for r in batch_rows if r['batch_id'] in app_batches and key in app_batches[r['batch_id']]])
    metric_keys = ('inference_scope_ms', 'kernel_union_ms', 'kernel_span_ms', 'internal_kernel_gaps_ms',
                   'graph_api_ms', 'launch_to_first_kernel_ms', 'input_copy_ms', 'output_copy_ms',
                   'scope_start_to_graph_api_ms', 'first_kernel_after_input_copy_end_ms',
                   'last_kernel_to_output_copy_start_ms', 'output_copy_end_to_scope_end_ms',
                   'scope_without_input_model_output_gpu_activity_ms')
    return dict(
        run_dir=str(run), diagnostic_only=True, trace_seconds=audit['trace_seconds'],
        launch=load_json(run / 'launch.json'),
        graph_kernel_coverage_passed=audit['graph_kernel_coverage_passed'],
        coverage_issues=audit['coverage_issues'], complete_graph_batches=len(batch_rows),
        model_ordered_kernel_name_sha256=sorted(signatures), kernel_names=kernel_names,
        mean_summed_model_kernel_ms_per_batch=summed_model_ms / len(batch_rows) if batch_rows else None,
        per_batch=batch_rows,
        batch_metrics={key: distribution([r[key] for r in batch_rows if r[key] is not None])
                       for key in metric_keys},
        inter_batch_gaps=gaps,
        gap_metrics={key: distribution([r[key] for r in gaps])
                     for key in ('inference_scope_gap_ms', 'model_kernel_gap_ms')},
        cuda_memcpy_by_direction=audit['cuda_memcpy_by_direction'],
        inference_runtime_api_wall_ms={key: distribution(values) for key, values in runtime.items()},
        calling_thread_cpu_by_stage=cpu_stages, preparation_cpu_accounting=preparation_cpu,
        pack_launch_metrics={key: distribution([r[key] for r in packs]) for key in
                             ('kernel_ms', 'launch_api_wall_ms', 'launch_start_to_kernel_start_ms',
                              'launch_end_to_kernel_start_ms')},
        pack_batch_metrics={key: distribution([r[key] for r in pack_batches]) for key in
                            ('actual_kernel_ms', 'summed_launch_start_to_kernel_start_ms',
                             'summed_launch_end_to_kernel_start_ms')},
        pack_batches=pack_batches, next_batch_overlap=audit['next_batch_overlap'],
        cuda_event_records=len(events), cuda_events_with_device_timestamp=sum(bool(r['timestamp']) for r in events),
        application_event_metrics_for_matched_graph_batches=app_event_metrics,
        full_run_stage_timing=load_json(run / 'result/stage_timing.json'),
        gpu_clock_samples_during_trace=clocks,
        temperature_context=thermal_context(run, capture_start, bounds),
        unassigned_gpu_activity_summary=audit['unassigned_gpu_activity_summary'],
        unassigned_gpu_activities=audit['unassigned_gpu_activities'],
        collection_limitations=audit['collection_limitations'])


def compare(cpu, nvmm):
    cpu_names = {r['name']: r for r in cpu['kernel_names']}
    nvmm_names = {r['name']: r for r in nvmm['kernel_names']}
    contributions = []
    for name in cpu_names.keys() | nvmm_names.keys():
        before = cpu_names.get(name, {}).get('mean_summed_ms_per_batch', 0)
        after = nvmm_names.get(name, {}).get('mean_summed_ms_per_batch', 0)
        contributions.append(dict(name=name, cpu_mean_ms_per_batch=before,
                                  nvmm_mean_ms_per_batch=after, cpu_minus_nvmm_ms=before - after,
                                  present_in_both=name in cpu_names and name in nvmm_names))
    contributions.sort(key=lambda r: -r['cpu_minus_nvmm_ms'])
    changes = {}
    for key, before in cpu['batch_metrics'].items():
        after = nvmm['batch_metrics'][key]
        changes[key] = dict(cpu_mean_ms=before['mean'] if before else None,
                           nvmm_mean_ms=after['mean'] if after else None,
                           cpu_minus_nvmm_ms=before['mean'] - after['mean'] if before and after else None)
    component_keys = ('kernel_union_ms', 'input_copy_ms', 'output_copy_ms',
                      'scope_without_input_model_output_gpu_activity_ms')
    scope_difference = changes['inference_scope_ms']['cpu_minus_nvmm_ms']
    components = [dict(component=key, cpu_minus_nvmm_ms=changes[key]['cpu_minus_nvmm_ms'],
                       percent_observed_scope_difference=100 * changes[key]['cpu_minus_nvmm_ms'] / scope_difference
                           if scope_difference else None) for key in component_keys]
    return dict(
        ordered_model_kernel_names_match=cpu['model_ordered_kernel_name_sha256'] == nvmm['model_ordered_kernel_name_sha256'],
        batch_metric_changes=changes, kernel_name_contributions=contributions,
        top_five_kernel_name_timing_differences=contributions[:5],
        kernel_difference_interpretation=(
            f"The {changes['kernel_union_ms']['cpu_minus_nvmm_ms']:.6f} ms CPU-minus-NVMM model-active difference "
            'in this pair is not explained by a controlled ablation. '
            'Kernel-name differences are distributions of summed execution time, not proof of specific bandwidth causes; '
            'input pixels, selected frames and temperature differ. Summed kernel times may overlap, unlike union active time.'),
        observed_scope_difference_accounting=dict(
            inference_scope_cpu_minus_nvmm_ms=scope_difference, components=components,
            component_sum_ms=sum(r['cpu_minus_nvmm_ms'] for r in components),
            causal=False, note='A timing decomposition for this profiled pair, not causal attribution of the unprofiled gain.'),
        attribution_limits=[
            'These adjacent profiled runs are diagnostic observations, not the unprofiled ABBA performance result.',
            'Identical engine/kernel topology does not imply identical pixels: hardware JPEG and VIC resize differ from CPU preprocessing.',
            'Adjacent runs reduce long-term separation but do not eliminate temperature, power, scheduling, or content effects.',
            'A shorter model kernel duration is observed execution timing, not proof of reduced DRAM contention or bandwidth causality.',
            'Inference CUDA API durations are wall time, including waits; calling-thread CPU comes from CLOCK_THREAD_CPUTIME_ID.',
            'CPU counters aggregate calling-thread time by stage, including four capture threads; per-thread CPU totals were not retained.',
            'Nested stages must not be summed as disjoint process CPU time; GStreamer and driver helper threads are outside these counters.',
            'Full-run stage_timing includes time outside the bounded trace; compare its CUDA event spans to kernel timing only qualitatively.',
            'pack begin/end CUDA events enclose scheduling and submission gaps as well as execution; zero CUDA_EVENT timestamps prevent exact interval decomposition.',
            'vic_transform_host is synchronous NvBufSurfTransform host wall time, including submission/waits; no VIC hardware execution timeline was captured.',
            'Recorded Graph node counts and exported-record accounting do not negate Nsight collection warnings.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-run', type=Path, required=True)
    parser.add_argument('--nvmm-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cpu = analyze(args.cpu_run.resolve())
    nvmm = analyze(args.nvmm_run.resolve())
    comparison = compare(cpu, nvmm)
    args.output.write_text(json.dumps(dict(cpu=cpu, nvmm=nvmm, comparison=comparison), indent=2) + '\n')
    print(json.dumps(dict(
        diagnostic_only=True,
        complete_graph_batches=dict(cpu=cpu['complete_graph_batches'], nvmm=nvmm['complete_graph_batches']),
        ordered_model_kernel_names_match=comparison['ordered_model_kernel_names_match'],
        batch_metric_changes=comparison['batch_metric_changes'],
        top_kernel_time_differences=comparison['kernel_name_contributions'][:10],
        cpu_calling_thread_jpeg=cpu['calling_thread_cpu_by_stage']['Video/JpegDecode'],
        nvmm_calling_thread_jpeg=nvmm['calling_thread_cpu_by_stage']['Video/JpegDecode'],
        nvmm_pack_batch_metrics=nvmm['pack_batch_metrics']), indent=2))


if __name__ == '__main__':
    main()
