#!/usr/bin/env python3
"""Extract canonical CSV/JSON through NVIDIA's binary report API, offline.

This avoids raw/details CLI CSV fields containing unescaped rich NVTX JSON.
IDs are action indices in the single report range, bound to the report SHA256.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def extract(report, metrics):
    if report.num_ranges() != 1: raise ValueError('Expected one report range')
    rng = report.range_by_idx(0)
    if rng.num_actions() <= 0: raise ValueError('No actual profiled actions')
    records = []
    for i in range(rng.num_actions()):
        action = rng.action_by_idx(i)
        if action.workload_type() != action.WorkloadType_KERNEL: raise ValueError('Not a kernel action')
        name = action.name(action.NameBase_DEMANGLED)
        state = action.nvtx_state(); domains = []
        for did in state.domains():
            domain = state.domain_by_id(did)
            ranges = list(domain.push_pop_ranges())
            if ranges: domains.append(dict(domain_id=did, name=domain.name(), ranges=ranges))
        trt = [n for d in domains if d['name'] == 'TensorRT' for n in d['ranges'] if n != 'ExecutionContext::enqueueV3']
        # No arbitrary choice between multiple layer ranges. Unverified actions
        # remain unmapped and cannot qualify a requested target.
        layer = trt[0] if len(trt) == 1 else ''
        renamed = layer + '/' + name if layer else name
        values = {}; missing = []
        for key in metrics:
            metric = action.metric_by_name(key)
            if metric is None or not metric.has_value(): missing.append(key); continue
            value = metric.value()
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('Invalid actual metric: ' + key)
            values[key] = dict(value=value, unit=metric.unit(), raw_value=str(value))
        records.append(dict(id=str(i), kernel_name=name, nvtx_layer=layer, nvtx_renamed_name=renamed,
                            nvtx_domains=domains, metrics=values, missing_requested_metrics=missing))
    return records

def export(report_path, output, module_dir, metrics):
    before = sha(report_path)
    sys.path.insert(0, str(module_dir))
    import ncu_report
    report = ncu_report.load_report(str(report_path))
    records = extract(report, metrics)
    output.mkdir(parents=True, exist_ok=False)
    fields = ['ID', 'Kernel Name', 'Metric Name', 'Metric Unit', 'Metric Value']
    for filename, key in [('metrics.csv', 'kernel_name'), ('nvtx_names.csv', 'nvtx_renamed_name')]:
        with (output / filename).open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_ALL)
            writer.writeheader()
            for row in records:
                for name, value in row['metrics'].items():
                    writer.writerow({'ID': row['id'], 'Kernel Name': row[key], 'Metric Name': name,
                                     'Metric Unit': value['unit'], 'Metric Value': value['raw_value']})
    if sha(report_path) != before: raise ValueError('Report changed during offline extraction')
    info = dict(scope='CPU-only extraction from immutable binary report; no GPU collection',
        report_sha256=before, report_file=str(report_path), report_ranges=1,
        id_scope='NVIDIA report API action index in range0', action_count=len(records), requested_metrics=metrics,
        api_module_sha256=sha(module_dir / 'ncu_report.py'), api_extension_sha256=sha(module_dir / '_ncu_report.so'),
        extractor_sha256=sha(Path(__file__)), records=records,
        missing_requested_metrics={x['id']: x['missing_requested_metrics'] for x in records if x['missing_requested_metrics']})
    (output / 'report_api.json').write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(action_count=len(records), missing_metric_actions=len(info['missing_requested_metrics']), report_sha256=before)))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--module-dir', type=Path, required=True)
    p.add_argument('--metrics', default='gpu__time_duration.sum')
    a = p.parse_args()
    export(a.report.resolve(), a.output.resolve(), a.module_dir.resolve(), a.metrics.split(','))
