#!/usr/bin/env python3
"""Audit NVMM preparation/Graph overlap in Nsight Systems; profiling is diagnostic only."""

import argparse
import collections
import json
import math
from pathlib import Path
import sqlite3
import statistics

from trace_intervals import duration, overlap


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return dict(count=len(values), mean=statistics.mean(values),
                p95=values[math.ceil(.95 * len(values)) - 1], max=values[-1])


def intervals(rows):
    return [(row['start'], row['end']) for row in rows]


def enclosed(row, bounds):
    return bounds[0] <= row['start'] and row['end'] <= bounds[1]


def contains_api(scope, api):
    # A preparation thread can issue CUDA calls while inference runs on another
    # thread. Timestamp containment alone would assign those calls to the model.
    return (scope['globalTid'] == api['globalTid'] and
            enclosed(api, (scope['start'], scope['end'])))


def review(run, expected_kernels=337):
    path = run / 'execution.sqlite'
    with sqlite3.connect(f'file:{path}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        tables = {row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}

        def rows(table):
            if table not in tables:
                return []
            return [dict(row) for row in db.execute(f'SELECT rowid AS trace_rowid,* FROM {table}')]

        strings = dict(db.execute('SELECT id,value FROM StringIds'))
        ranges = rows('NVTX_EVENTS')
        for row in ranges:
            row['label'] = row.get('text') or strings.get(row.get('textId'), '')
        windows = [r for r in ranges if r['label'] == 'Video/TraceWindow' and r['end']]
        if len(windows) != 1:
            raise ValueError(f'Expected one completed Video/TraceWindow, found {len(windows)}')
        bounds = windows[0]['start'], windows[0]['end']
        span = bounds[1] - bounds[0]
        complete = [r for r in ranges if r['end'] and r['end'] > r['start'] and enclosed(r, bounds)]
        inference = [r for r in complete if r['label'] == 'Video/InferenceCall']
        preparations = [r for r in complete if r['label'] == 'Video/PrepareBatch']
        kernels = rows('CUPTI_ACTIVITY_KIND_KERNEL')
        copies = rows('CUPTI_ACTIVITY_KIND_MEMCPY')
        memsets = rows('CUPTI_ACTIVITY_KIND_MEMSET')
        apis = rows('CUPTI_ACTIVITY_KIND_RUNTIME')
        diagnostics = rows('DIAGNOSTIC_EVENT')
        copy_kinds = {r['id']: r['label'] for r in rows('ENUM_CUDA_MEMCPY_OPER')}
        memory_kinds = {r['id']: r['label'] for r in rows('ENUM_CUDA_MEM_KIND')}

    for api in apis:
        api['name'] = strings.get(api['nameId'], '')
    for row in kernels:
        row['name'] = strings.get(row['demangledName'], '')

    api_by_correlation = collections.defaultdict(list)
    kernels_by_correlation = collections.defaultdict(list)
    for api in apis:
        api_by_correlation[api['correlationId']].append(api)
    for row in kernels:
        kernels_by_correlation[row['correlationId']].append(row)

    def unique_api(row):
        candidates = api_by_correlation[row['correlationId']]
        # Do not guess when multiple processes reuse a correlation ID.
        return candidates[0] if len(candidates) == 1 else None

    def scope_for(api, scopes):
        candidates = [scope for scope in scopes if contains_api(scope, api)] if api else []
        return candidates[0] if len(candidates) == 1 else None

    graph_apis = [api for api in apis if 'cudaGraphLaunch' in api['name']]
    graph_batches = []
    model_ids = set()
    graph_by_correlation = {}
    graph_api_ids = set()
    issues = []
    for scope in sorted(inference, key=lambda row: row['start']):
        matched = [api for api in graph_apis if contains_api(scope, api)]
        batch = scope['uint64Value']
        if len(matched) != 1:
            issues.append(dict(kind='graph_api_count', batch=batch, count=len(matched)))
            continue
        api = matched[0]
        graph_api_ids.add(api['trace_rowid'])
        correlated = kernels_by_correlation[api['correlationId']]
        # The kernel name is only a guard against false model attribution. The
        # positive model attribution comes from the actual Graph correlation ID.
        nodes = [r for r in correlated if 'packRgba' not in r['name']]
        if len(nodes) != expected_kernels:
            issues.append(dict(kind='graph_kernel_count', batch=batch,
                               expected=expected_kernels, observed=len(nodes)))
        if len(nodes) != len(correlated):
            issues.append(dict(kind='pack_correlated_to_graph', batch=batch))
        if len(api_by_correlation[api['correlationId']]) != 1:
            issues.append(dict(kind='ambiguous_graph_correlation', batch=batch))
            continue
        model_ids.update(r['trace_rowid'] for r in nodes)
        graph_by_correlation[api['correlationId']] = batch
        first = min((r['start'] for r in nodes), default=None)
        last = max((r['end'] for r in nodes), default=None)
        work = duration(intervals(nodes))
        graph_batches.append(dict(
            batch_id=batch, correlation_id=api['correlationId'],
            scope_start_ns=scope['start'], scope_end_ns=scope['end'],
            graph_api_start_ns=api['start'], graph_api_end_ns=api['end'],
            kernel_count=len(nodes), expected_kernel_count=expected_kernels,
            expected_kernel_count_matches=len(nodes) == expected_kernels,
            unique_graph_node_count=len({r.get('graphNodeId') for r in nodes if r.get('graphNodeId')}),
            kernels_enclosed_in_scope=all(enclosed(r, (scope['start'], scope['end'])) for r in nodes),
            kernels_enclosed_in_trace_window=all(enclosed(r, bounds) for r in nodes),
            first_kernel_ns=first, last_kernel_ns=last,
            kernel_union_ms=work / 1e6,
            kernel_span_ms=(last - first) / 1e6 if nodes else None,
            internal_kernel_gaps_ms=(last - first - work) / 1e6 if nodes else None,
            graph_api_ms=(api['end'] - api['start']) / 1e6,
            launch_to_first_kernel_ms=(first - api['start']) / 1e6 if nodes else None,
            stream_ids=sorted({r['streamId'] for r in nodes})))

    packs_by_batch = collections.defaultdict(list)
    preparation_pack_ids = set()
    for row in kernels:
        if 'packRgba' not in row['name']:
            continue
        scope = scope_for(unique_api(row), preparations)
        if scope:
            packs_by_batch[scope['uint64Value']].append(row)
            preparation_pack_ids.add(row['trace_rowid'])

    preparation_batches = [dict(
        batch_id=scope['uint64Value'], scope_start_ns=scope['start'], scope_end_ns=scope['end'],
        pack_kernel_count=len(packs_by_batch[scope['uint64Value']]),
        pack_gpu_union_ms=duration(intervals(packs_by_batch[scope['uint64Value']])) / 1e6,
        pack_stream_ids=sorted({r['streamId'] for r in packs_by_batch[scope['uint64Value']]}))
        for scope in sorted(preparations, key=lambda row: row['start'])]

    # Match b+1 to b by the application's NVTX payload, not by adjacent trace
    # records. Empty/expired batches may leave real gaps in inferred batch IDs.
    pairs = []
    for graph in graph_batches:
        next_batch = graph['batch_id'] + 1
        packs = packs_by_batch.get(next_batch, [])
        if not packs:
            continue
        nodes = kernels_by_correlation[graph['correlation_id']]
        nodes = [r for r in nodes if r['trace_rowid'] in model_ids]
        ns = overlap(intervals(packs), intervals(nodes))
        pack_work = duration(intervals(packs))
        pairs.append(dict(
            inference_batch=graph['batch_id'], preparation_batch=next_batch,
            pack_kernel_count=len(packs), pack_gpu_union_ms=pack_work / 1e6,
            model_kernel_union_ms=graph['kernel_union_ms'], actual_gpu_overlap_ms=ns / 1e6,
            actual_gpu_overlap=ns > 0,
            percent_pack_time_overlapping_previous_graph=100 * ns / pack_work if pack_work else None,
            pack_stream_ids=sorted({r['streamId'] for r in packs}),
            model_stream_ids=graph['stream_ids'],
            # This comparison is deliberately separate: starting CPU preparation
            # early is not evidence that the GPU preparation actually overlapped.
            cpu_prepare_scope_overlaps_graph_kernels=any(
                overlap([(s['start'], s['end'])], intervals(nodes)) > 0
                for s in preparations if s['uint64Value'] == next_batch)))

    def activity_record(row, kind, reason=None):
        api = unique_api(row)
        record = dict(kind=kind, trace_rowid=row['trace_rowid'],
                      start_ns=row['start'], end_ns=row['end'],
                      duration_ms=(row['end'] - row['start']) / 1e6,
                      enclosed_in_trace_window=enclosed(row, bounds),
                      correlation_id=row['correlationId'], stream_id=row.get('streamId'),
                      graph_node_id=row.get('graphNodeId'),
                      runtime_api=api['name'] if api else None,
                      runtime_thread_id=api['globalTid'] if api else None,
                      runtime_api_start_ns=api['start'] if api else None,
                      runtime_api_end_ns=api['end'] if api else None)
        if kind == 'kernel':
            record['name'] = row['name']
        if 'bytes' in row:
            record['bytes'] = row['bytes']
        if kind == 'memcpy':
            record.update(copy_kind=row['copyKind'],
                          direction=copy_kinds.get(row['copyKind'], f"Unknown kind {row['copyKind']}"),
                          source_memory=memory_kinds.get(row.get('srcKind')),
                          destination_memory=memory_kinds.get(row.get('dstKind')))
        if reason:
            record['reason'] = reason
        return record

    unassigned = []
    for row in kernels:
        if row['trace_rowid'] in model_ids or row['trace_rowid'] in preparation_pack_ids:
            continue
        reason = ('pack_launch_outside_complete_PrepareBatch_or_missing_correlation'
                  if 'packRgba' in row['name'] else 'not_correlated_to_complete_Graph_inference')
        unassigned.append(activity_record(row, 'kernel', reason))

    transfer_rows = []
    assigned_copy_ids = set()
    assigned_memset_ids = set()
    for kind, activities, assigned_ids in [('memcpy', copies, assigned_copy_ids),
                                           ('memset', memsets, assigned_memset_ids)]:
        for row in activities:
            record = activity_record(row, kind)
            api = unique_api(row)
            scope = scope_for(api, inference) or scope_for(api, preparations)
            graph_batch = graph_by_correlation.get(row['correlationId'])
            if scope or graph_batch is not None:
                record['batch_id'] = scope['uint64Value'] if scope else graph_batch
                record['owner_scope'] = scope['label'] if scope else 'correlated_Graph'
                assigned_ids.add(row['trace_rowid'])
            else:
                record['reason'] = 'no_unique_launch_API_in_complete_inference_or_preparation_scope'
                unassigned.append(record)
            if kind == 'memcpy':
                transfer_rows.append(record)

    transfer_summary = []
    for copy_kind in sorted({r['copyKind'] for r in copies}):
        selected = [r for r in copies if r['copyKind'] == copy_kind]
        transfer_summary.append(dict(
            copy_kind=copy_kind, direction=copy_kinds.get(copy_kind, f'Unknown kind {copy_kind}'),
            count=len(selected), bytes=sum(r['bytes'] for r in selected),
            sizes_bytes=sorted({r['bytes'] for r in selected}),
            summed_activity_ms=sum(r['end'] - r['start'] for r in selected) / 1e6,
            union_within_trace_window_ms=duration(intervals(selected), bounds) / 1e6,
            assigned_count=sum(r['trace_rowid'] in assigned_copy_ids for r in selected)))

    model = [r for r in kernels if r['trace_rowid'] in model_ids]
    pack = [r for r in kernels if r['trace_rowid'] in preparation_pack_ids]
    all_gpu = kernels + copies + memsets
    gpu_ns = duration(intervals(all_gpu), bounds)
    overlapping = [r for r in pairs if r['actual_gpu_overlap']]
    paired_pack_ms = sum(r['pack_gpu_union_ms'] for r in pairs)
    pair_overlap_ms = sum(r['actual_gpu_overlap_ms'] for r in pairs)
    unassigned_graph_apis = [dict(batch_id=None, **{
        key: api[key] for key in ('trace_rowid', 'start', 'end', 'globalTid', 'correlationId', 'name')})
        for api in graph_apis if api['trace_rowid'] not in graph_api_ids]
    unmatched_scopes = [dict(label=r['label'], batch_id=r['uint64Value'],
                             start_ns=r['start'], end_ns=r['end']) for r in ranges
                        if r['label'] in ('Video/InferenceCall', 'Video/PrepareBatch') and
                        (not r['end'] or not enclosed(r, bounds))]
    return dict(
        diagnostic_only=True, model_changed=False, sqlite=str(path),
        trace_window_ns=list(bounds), trace_seconds=span / 1e9,
        expected_kernels_per_graph=expected_kernels,
        complete_inference_scopes=len(inference), complete_preparation_scopes=len(preparations),
        graph_api_count=len(graph_apis), attributed_graph_batches=len(graph_batches),
        graph_kernel_count_matches=sum(r['expected_kernel_count_matches'] for r in graph_batches),
        graph_kernel_coverage_passed=bool(graph_batches) and not issues and
            len(graph_batches) == len(inference),
        graph_batches=graph_batches, preparation_batches=preparation_batches, coverage_issues=issues,
        gpu_activities=dict(kernels=len(kernels), graph_model_kernels=len(model),
                            preparation_pack_kernels=len(pack), memcpy=len(copies), memsets=len(memsets),
                            assigned_memcpy=len(assigned_copy_ids), assigned_memsets=len(assigned_memset_ids),
                            unassigned=len(unassigned),
                            all_records_accounted_for=(len(model) + len(pack) + len(assigned_copy_ids) +
                                                       len(assigned_memset_ids) + len(unassigned) == len(all_gpu)),
                            graph_model_union_ms=duration(intervals(model), bounds) / 1e6,
                            preparation_pack_union_ms=duration(intervals(pack), bounds) / 1e6,
                            gpu_union_ms=gpu_ns / 1e6,
                            gpu_coverage_percent=100 * gpu_ns / span,
                            uncovered_ms=(span - gpu_ns) / 1e6),
        next_batch_overlap=dict(
            eligible_pairs=len(pairs), pairs_with_actual_gpu_overlap=len(overlapping),
            pair_overlap_percent=100 * len(overlapping) / len(pairs) if pairs else None,
            graphs_without_next_batch_pack=len(graph_batches) - len(pairs),
            total_eligible_pack_gpu_ms=paired_pack_ms, total_actual_gpu_overlap_ms=pair_overlap_ms,
            percent_eligible_pack_gpu_time_overlapping=100 * pair_overlap_ms / paired_pack_ms
                if paired_pack_ms else None,
            overlap_ms_per_eligible_pair=distribution([r['actual_gpu_overlap_ms'] for r in pairs]),
            pairs=pairs),
        cuda_memcpy_by_direction=transfer_summary, cuda_memcpy_activities=transfer_rows,
        unassigned_gpu_activities=sorted(unassigned, key=lambda r: r['start_ns']),
        unassigned_gpu_activity_summary=dict(
            count=len(unassigned),
            enclosed_in_window=sum(r['enclosed_in_trace_window'] for r in unassigned),
            outside_or_crossing_window=sum(not r['enclosed_in_trace_window'] for r in unassigned),
            summed_duration_ms=sum(r['duration_ms'] for r in unassigned)),
        unassigned_graph_apis=unassigned_graph_apis, boundary_or_incomplete_scopes=unmatched_scopes,
        diagnostics=diagnostics,
        collection_limitations=[r['text'] for r in diagnostics
                                if r.get('severity', 0) >= 2 or 'events might be missing' in r['text']],
        scope_notes=[
            'Graph kernels require cudaGraphLaunch correlation and a same-thread InferenceCall NVTX scope.',
            'packRgba kernels require launch correlation and a same-thread PrepareBatch NVTX scope.',
            'Overlap is the union intersection of real GPU kernel intervals, excluding internal Graph gaps.',
            'Eligible pairs require model batch b and preparation batch b+1; boundary pairs are excluded.',
            'Memcpy directions use exported CUDA enums; Device-to-Device is not Host-to-Device.',
            'Transfer bytes count complete exported activity records; window time is clipped separately.',
            'All GPU records are retained in attribution totals or the unassigned activity list.',
            'Attribution covers exported records only; exact node counts in complete Graph scopes do not disprove collection warnings.',
            'CUDA activity excludes JPEG hardware/VIC execution; CPU scope overlap does not measure those engines.',
            'Nsight Systems node tracing perturbs timing; use unprofiled runs for throughput/latency comparisons.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-kernels', type=int, default=337)
    args = parser.parse_args()
    result = review(args.run_dir.resolve(), args.expected_kernels)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    brief = {key: result[key] for key in ('trace_seconds', 'complete_inference_scopes',
             'attributed_graph_batches', 'graph_kernel_coverage_passed', 'coverage_issues',
             'gpu_activities', 'cuda_memcpy_by_direction')}
    brief['next_batch_overlap'] = {key: value for key, value in result['next_batch_overlap'].items()
                                    if key != 'pairs'}
    brief['unassigned_graph_apis'] = len(result['unassigned_graph_apis'])
    print(json.dumps(brief, indent=2))


if __name__ == '__main__':
    main()
