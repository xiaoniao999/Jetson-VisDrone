#!/usr/bin/env python3
"""Prove next-batch H2D/device-kernel overlap using CUDA correlation and NVTX batch IDs."""
import argparse
import collections
import json
from pathlib import Path
import sqlite3

from trace_intervals import duration, overlap


def review(run):
    db = sqlite3.connect(f'file:{run / "execution.sqlite"}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    strings = dict(db.execute('SELECT id,value FROM StringIds'))
    ranges = [dict(r) for r in db.execute('SELECT * FROM NVTX_EVENTS WHERE end>start')]
    window, = [r for r in ranges if r['text'] == 'Video/TraceWindow']
    ranges = [r for r in ranges if window['start'] <= r['start'] and r['end'] <= window['end']]
    apis = [dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME')]
    kernels = collections.defaultdict(list)
    kernel_streams = set()
    for row in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL'):
        kernels[row['correlationId']].append((row['start'],row['end']))
        kernel_streams.add(row['streamId'])
    copies = {r['correlationId']:dict(r) for r in db.execute('SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1')}
    launches, transfers = [], []
    for scope in ranges:
        if scope['text'] not in ('Video/InferenceCall','Video/InputUpload'):
            continue
        needle = 'cudaGraphLaunch' if scope['text'] == 'Video/InferenceCall' else 'cudaMemcpyAsync'
        matched = [a for a in apis if needle in strings[a['nameId']] and a['globalTid'] == scope['globalTid']
                   and scope['start'] <= a['start'] and a['end'] <= scope['end']]
        if len(matched) != 1:
            raise ValueError('Trace scope did not contain exactly one expected CUDA API')
        api = matched[0]
        if needle == 'cudaGraphLaunch':
            nodes = kernels[api['correlationId']]
            if not nodes:
                raise ValueError('Graph call has no correlated kernels')
            launches.append(dict(batch=scope['uint64Value'], kernels=nodes))
        else:
            copy = copies.get(api['correlationId'])
            if copy and window['start'] <= copy['start'] and copy['end'] <= window['end']:
                transfers.append(dict(batch=scope['uint64Value'], **copy))
    pairs = []
    for copy in transfers:
        for launch in launches:
            # Same-batch copy is a dependency, not the requested overlap.
            if copy['batch'] != launch['batch'] + 1:
                continue
            ns = overlap([(copy['start'],copy['end'])], launch['kernels'])
            if ns:
                pairs.append(dict(copy_batch=copy['batch'], inference_batch=launch['batch'],
                    copy_ms=(copy['end']-copy['start'])/1e6, overlap_ms=ns/1e6,
                    copy_stream=copy['streamId']))
    if not pairs:
        raise ValueError('No next-batch H2D overlap was observed; do not start performance comparison')
    if any(pair['copy_stream'] in kernel_streams for pair in pairs):
        raise ValueError('Copy and inference unexpectedly share a stream')
    total = sum(c['end']-c['start'] for c in transfers)/1e6
    return dict(passed=True, trace_seconds=(window['end']-window['start'])/1e9,
        complete_graph_ranges=len(launches), mapped_h2d_transfers=len(transfers),
        next_batch_overlapping_transfers=len(pairs), total_mapped_h2d_ms=total,
        overlap_ms=sum(p['overlap_ms'] for p in pairs),
        percent_mapped_h2d_overlapping_previous_batch=100*sum(p['overlap_ms'] for p in pairs)/total,
        compute_stream_ids=sorted(kernel_streams), copy_stream_ids=sorted({c['streamId'] for c in transfers}),
        pairs=pairs, diagnostic_only=True,
        diagnostics=[dict(r) for r in db.execute('SELECT severity,text FROM DIAGNOSTIC_EVENT')])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=review(args.run_dir.resolve())
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('pairs','diagnostics')}))


if __name__ == '__main__':
    main()
