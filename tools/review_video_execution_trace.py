#!/usr/bin/env python3
"""Analyze one bounded CUDA/NVTX trace; never treat profiler throughput as a benchmark."""
import argparse
import collections
import csv
import json
import math
from pathlib import Path
import sqlite3
import statistics

from trace_intervals import duration, merged, overlap


def distribution(values):
    values = sorted(values)
    return dict(count=len(values), mean=statistics.mean(values),
                p95=values[math.ceil(.95 * len(values)) - 1], max=max(values)) if values else None


def review(run):
    connection = sqlite3.connect(f'file:{run / "execution.sqlite"}?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    strings = dict(connection.execute('SELECT id,value FROM StringIds'))
    ranges = [dict(row) for row in connection.execute('SELECT * FROM NVTX_EVENTS')]
    for row in ranges:
        row['label'] = row['text'] or strings.get(row['textId'], '')
    window, = [row for row in ranges if row['label'] == 'Video/TraceWindow' and row['end']]
    bounds = window['start'], window['end']
    span = bounds[1] - bounds[0]
    ranges = [row for row in ranges if row['end'] is not None and row['end'] > row['start']]
    complete = [row for row in ranges if bounds[0] <= row['start'] and row['end'] <= bounds[1]]
    inference = [row for row in complete if row['label'] == 'Video/InferenceCall']
    kernels = [dict(row) for row in connection.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL')]
    copies = [dict(row) for row in connection.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY')]
    apis = [dict(row) for row in connection.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')]
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    memsets = [dict(row) for row in connection.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_MEMSET')] if 'CUPTI_ACTIVITY_KIND_MEMSET' in tables else []
    gpu_rows = kernels + copies + memsets
    intervals = lambda rows: [(r['start'], r['end']) for r in rows]
    gpu_union = merged(intervals(gpu_rows), bounds)
    kernel_union = merged(intervals(kernels), bounds)
    jpeg_union = merged([(r['start'], r['end']) for r in ranges if r['label'] == 'Video/JpegDecode'], bounds)

    # Join kernels to the actual Graph API by CUPTI correlation, not by name or
    # approximate timestamps. CPU NVTX payload carries the application's batch ID.
    graph_apis = [r for r in apis if 'cudaGraphLaunch' in strings[r['nameId']]]
    kernel_by_correlation = collections.defaultdict(list)
    for row in kernels:
        kernel_by_correlation[row['correlationId']].append(row)
    batch_rows = []
    for scope in inference:
        scope_bounds = scope['start'], scope['end']
        calls = [r for r in graph_apis if scope_bounds[0] <= r['start'] and r['end'] <= scope_bounds[1]]
        if len(calls) != 1:
            raise ValueError('Expected exactly one Graph launch per inference scope')
        api = calls[0]
        nodes = kernel_by_correlation[api['correlationId']]
        if not nodes:
            raise ValueError('Graph launch has no correlated kernel activity')
        first, last = min(r['start'] for r in nodes), max(r['end'] for r in nodes)
        work = duration(intervals(nodes))
        batch_gpu = [r for r in gpu_rows if scope_bounds[0] <= r['start'] and r['end'] <= scope_bounds[1]]
        batch_copies = [r for r in copies if scope_bounds[0] <= r['start'] and r['end'] <= scope_bounds[1]]
        batch_rows.append(dict(batch_id=scope['uint64Value'], scope_start=scope['start'], scope_end=scope['end'],
            kernel_count=len(nodes), copy_count=len(batch_copies), kernel_union_ms=work / 1e6,
            kernel_span_ms=(last - first) / 1e6, internal_kernel_gaps_ms=(last - first - work) / 1e6,
            graph_api_ms=(api['end'] - api['start']) / 1e6,
            launch_start_to_first_kernel_ms=(first - api['start']) / 1e6,
            first_kernel_relative_to_api_end_ms=(first - api['end']) / 1e6,
            graph_api_overlapping_kernel_ms=overlap(intervals(nodes), [(api['start'], api['end'])]) / 1e6,
            gpu_union_ms=duration(intervals(batch_gpu)) / 1e6,
            gpu_begin=min(r['start'] for r in batch_gpu), gpu_end=max(r['end'] for r in batch_gpu)))
    batch_rows.sort(key=lambda r: r['scope_start'])
    # Coverage checks address exporter warnings: document exactly what is present,
    # without claiming that warnings prove nothing else was dropped.
    if len(graph_apis) != len(inference) or len(copies) != 2 * len(inference):
        raise ValueError('Graph/API/copy counts do not cover the measured inference scopes')
    if sum(r['kernel_count'] for r in batch_rows) != len(kernels):
        raise ValueError('Unattributed kernel activity')
    node_counts = sorted(set(r['kernel_count'] for r in batch_rows))

    cpu = json.loads((run / 'result/trace_cpu.json').read_text())
    cpu_summary = {}
    for name, row in cpu['stages'].items():
        cpu_summary[name] = dict(**row, mean_cpu_ms=row['cpu_ms'] / row['count'] if row['count'] else 0,
            mean_wall_ms=row['wall_ms'] / row['count'] if row['count'] else 0,
            equivalent_cpu_cores=row['cpu_ms'] / ((cpu['end_raw_ns'] - cpu['begin_raw_ns']) / 1e6),
            gpu_overlap_ms=overlap(gpu_union, [(r['start'], r['end']) for r in ranges if r['label'] == name]) / 1e6)

    top = collections.defaultdict(lambda: [0, 0])
    for row in kernels:
        name = strings[row['demangledName']]
        top[name][0] += 1
        top[name][1] += row['end'] - row['start']
    top_kernels = [dict(name=name, count=value[0], total_ms=value[1] / 1e6,
                        share_of_summed_kernel_time=value[1] / sum(v[1] for v in top.values()))
                   for name, value in sorted(top.items(), key=lambda item: -item[1][1])[:12]]

    # Observational association only: compare each fixed graph node with itself
    # when mostly overlapped by JPEG work versus mostly not. This is not an A/B
    # intervention and does not measure DRAM bandwidth or establish causality.
    node_groups = collections.defaultdict(lambda: [[], []])
    for row in kernels:
        ns = row['end'] - row['start']
        fraction = overlap(jpeg_union, [(row['start'], row['end'])]) / ns
        if fraction >= .8:
            node_groups[row['graphNodeId']][1].append(ns)
        elif fraction <= .2:
            node_groups[row['graphNodeId']][0].append(ns)
    paired = [(statistics.mean(low), statistics.mean(high)) for low, high in node_groups.values()
              if len(low) >= 10 and len(high) >= 10]
    association = dict(eligible_nodes=len(paired), minimum_samples_per_group=10,
        low_overlap_threshold=.2, high_overlap_threshold=.8,
        weighted_high_over_low_ratio=sum(b for a,b in paired) / sum(a for a,b in paired) if paired else None,
        median_node_high_over_low_ratio=statistics.median(b/a for a,b in paired) if paired else None,
        causal=False)

    app_summary = json.loads((run / 'result/summary.json').read_text())
    totals = json.loads((run / 'result/metrics_total.json').read_text())
    counters = {key:sum(row[key] for row in totals['streams']) for key in
                ('decoded','selected','fresh','late','planned_skip','overload','expired_prepare','expired_inference')}
    if counters['decoded'] != counters['selected'] + counters['planned_skip'] or counters['selected'] != sum(
            counters[k] for k in ('fresh','late','overload','expired_prepare','expired_inference')):
        raise ValueError('Application accounting mismatch')
    app_batches = list(csv.DictReader((run / 'result/batches.csv').open()))
    valid = [r for r in app_batches if int(r['submitted_mask'])]
    start_raw, end_raw = cpu['begin_raw_ns'], cpu['end_raw_ns']
    t0 = app_summary['t0_raw_ns']
    phases = {}
    for name, lo, hi in [('before',t0+2*10**9,t0+9*10**9),('capture',start_raw,end_raw),
                          ('after',end_raw+4*10**9,app_summary['input_window_end_raw_ns'])]:
        rows = [r for r in valid if lo <= int(r['inference_submit_ns']) and int(r['inference_complete_ns']) <= hi]
        phases[name] = dict(batches=len(rows), inference_ms=distribution(
            [(int(r['inference_complete_ns'])-int(r['inference_submit_ns']))/1e6 for r in rows]))
    gaps = sorted([dict(previous_batch=int(a['batch_id']), next_batch=int(b['batch_id']),
        gap_ms=(int(b['inference_submit_ns'])-int(a['inference_complete_ns']))/1e6,
        next_submit_after_t0_s=(int(b['inference_submit_ns'])-t0)/1e9)
        for a,b in zip(valid,valid[1:])], key=lambda r:-r['gap_ms'])[:4]
    clocks = [json.loads(line) for line in (run / 'trace_hardware.jsonl').read_text().splitlines()]
    clocks = [r for r in clocks if start_raw <= r['raw_ns'] <= end_raw]
    result = dict(experiment='V012', diagnostic_only=True, model_changed=False,
        trace_window_ns=list(bounds), trace_seconds=span/1e9, raw_window=cpu,
        complete_inference_batches=len(inference), graph_api_count=len(graph_apis),
        kernel_count=len(kernels), kernels_per_graph=node_counts, copy_count=len(copies),
        kernel_union_ms=duration(kernel_union)/1e6,
        gpu_activity_union_ms=duration(gpu_union)/1e6,
        kernel_coverage_percent=100*duration(kernel_union)/span,
        gpu_activity_coverage_percent=100*duration(gpu_union)/span,
        device_uncovered_ms=(span-duration(gpu_union))/1e6,
        gpu_work_overlapping_jpeg_percent=100*overlap(gpu_union,jpeg_union)/duration(gpu_union),
        batch_metrics={key:distribution([r[key] for r in batch_rows]) for key in
            ('kernel_union_ms','kernel_span_ms','internal_kernel_gaps_ms','graph_api_ms',
             'launch_start_to_first_kernel_ms','first_kernel_relative_to_api_end_ms',
             'graph_api_overlapping_kernel_ms','gpu_union_ms')},
        inter_batch_device_gap_ms=distribution([(b['gpu_begin']-a['gpu_end'])/1e6 for a,b in zip(batch_rows,batch_rows[1:])]),
        cpu_stages=cpu_summary, top_kernels=top_kernels, jpeg_overlap_association=association,
        application_counters=counters, phases=phases, largest_application_gaps=gaps,
        clock_samples=clocks,
        diagnostics=[dict(r) for r in connection.execute('SELECT severity,text FROM DIAGNOSTIC_EVENT')],
        scope_notes=['Node tracing can distort host API and capture-boundary durations',
                     'CPU sums include full scopes entered before stop; NVTX/GPU joins use enclosed scopes',
                     'No hardware bandwidth counters or OS scheduling data; overlap is not causal contention evidence'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.run_dir.resolve())
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key: result[key] for key in ('trace_seconds','complete_inference_batches',
        'kernel_count','gpu_activity_coverage_percent','kernel_coverage_percent','batch_metrics',
        'inter_batch_device_gap_ms','jpeg_overlap_association','phases','largest_application_gaps')},indent=2))


if __name__ == '__main__':
    main()
