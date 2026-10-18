#!/usr/bin/env python3
"""Synthetic audit fixtures only: no CUDA, TensorRT or real monitoring is run."""
import csv
from datetime import datetime, timedelta, timezone
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'tools'))
from analyze_cuda_benchmark import (COMPARABLE, ORDER, analyze, main, render_report, stats)  # noqa: E402
from compare_multi_image import CASES, COLUMNS, METRICS  # noqa: E402


def write_json(path, document):
    path.write_text(json.dumps(document))


def write_rows(path, columns, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def fixture(root):
    root.mkdir()
    plan = dict(version=1, warmup=50, repeat=100, image_count=4, requests_per_round=400,
                order=list(ORDER), tegrastats_interval_ms=100, timezone_offset='+0800',
                cache_policy='warm_file_cache_decode_each_request',
                rounds=[dict(id=f'{index:02d}_{backend}', backend=backend, path=f'{index:02d}_{backend}')
                        for index, backend in enumerate(ORDER, 1)])
    write_json(root / 'plan.json', plan)
    write_json(root / 'device.json', dict(device_index=0, name='Synthetic fixture GPU', compute_major=8,
                                        compute_minor=7, cuda_architecture='87', runtime_version=13020, driver_version=13020))
    (root / 'build_configuration.txt').write_text('CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_CUDA_ARCHITECTURES:STRING=87\nJETSON_VISDRONE_CUDA_PREPROCESS:BOOL=ON\n')
    reference = b'{"cases": [], "fixture": true}\n'
    reference_hash = hashlib.sha256(reference).hexdigest()
    (root / 'source.sha256').write_text('a' * 64 + '  src/source.cpp\n')
    assets = 'a' * 64 + '  /original/Jetson path/fixture.engine\n' + reference_hash + '  /original/Jetson path/image_inputs/manifest.json\n'
    for filename in ('assets.sha256', 'assets_after.sha256'):
        (root / filename).write_text(assets)
    write_json(root / 'correctness.json', dict(passed=True, directory='correctness', cpu_session='correctness/cpu/session',
                                             cuda_session='correctness/cuda/session', reference_manifest_sha256=reference_hash))
    gate = root / 'correctness'
    gate.mkdir()
    (gate / 'reference.json').write_bytes(reference)
    (gate / 'COMPLETE.txt').write_text('PASS: CPU and CUDA unchanged reference comparison\n')
    (gate / 'compare.txt').write_text('PASS: CPU and CUDA preprocessing sessions each match the unchanged reference; CUDA records match\n')
    for index, backend in enumerate(ORDER, 1):
        directory = root / f'{index:02d}_{backend}'
        session = directory / 'session'
        session.mkdir(parents=True)
        base = dict(decode_ms=2., preprocess_ms=3., prepare_ms=.5, h2d_ms=.2, inference_ms=5., d2h_ms=.1,
                    transfer_inference_ms=5.5, postprocess_ms=1., request_ms=12.1)
        if backend == 'cuda':
            base.update(preprocess_ms=.001, prepare_ms=.3, h2d_ms=.1, transfer_inference_ms=6., request_ms=9.4)
        rows = [dict(request_index=i, repeat_index=i // 4, image_index=i % 4,
                     image_path='/original/Jetson path/image_inputs/' + CASES[i % 4] + '.png', **base) for i in range(400)]
        write_rows(session / 'timings.csv', COLUMNS, rows)
        loop_ms = sum(row['request_ms'] for row in rows) + 40
        start_ns = (1792238400 + index * 20) * 10**9 + 230000000
        end_ns = start_ns + round(loop_ms * 1e6)
        summary = dict(version=1, executor_load_count=1, warmup_iterations=50, repeat=100, image_count=4,
                       measured_requests=400, preprocess_backend=backend, host_memory='pinned', benchmark_mode=True,
                       output_policy='timing_only', percentile_method='nearest-rank', engine_load_ms=100.,
                       preprocess_setup_ms=0. if backend == 'cpu' else 30., measured_loop_ms=loop_ms,
                       measured_loop_start_unix_ns=start_ns, measured_loop_end_unix_ns=end_ns,
                       throughput_requests_per_second=400000 / loop_ms,
                       metrics={metric: {stat: value for stat, value in stats([row[metric] for row in rows]).items() if stat != 'count'}
                                for metric in METRICS})
        if backend == 'cuda':
            cuda_rows = [dict(request_index=i, upload_ms=.1, kernel_ms=.5, input_stage_ms=.7) for i in range(400)]
            write_rows(session / 'cuda_timings.csv', tuple(cuda_rows[0]), cuda_rows)
            summary['cuda_metrics'] = {metric: {stat: value for stat, value in stats([row[metric] for row in cuda_rows]).items() if stat != 'count'}
                                       for metric in ('upload_ms', 'kernel_ms', 'input_stage_ms')}
        write_json(session / 'summary.json', summary)
        for filename in ('power_before.txt', 'power_after.txt'):
            (directory / filename).write_text('NV Power Mode: 25W\n1\n')
        (directory / 'start.txt').write_text('2026-10-17T20:00:00+08:00\n')
        (directory / 'end.txt').write_text('2026-10-17T20:00:15+08:00\n')
        (directory / 'command.txt').write_text('detect_images --benchmark --preprocess ' + backend + '\n')
        (directory / 'telemetry_timezone.txt').write_text('+0800\n')
        records = []
        for second in range(start_ns // 10**9 - 1, end_ns // 10**9 + 2):
            date = datetime.fromtimestamp(second, timezone.utc).astimezone(timezone(timedelta(hours=8))).strftime('%m-%d-%Y %H:%M:%S')
            records += [date + ' RAM 100/7485MB CPU [2%@729,off,1%@729] EMC_FREQ 4%@2133 GR3D_FREQ 3%@[1013,1014] cpu@54C/55C gpu@55.25C/56C VDD_IN 5537mW/5510mW/5600mW'] * 10
        (directory / 'tegrastats.txt').write_text('\n'.join(records) + '\n')
        (directory / 'run.txt').write_text('Using an engine plan file across different models of devices is not recommended.\n' if index == 2 else 'Completed.\n')
    return root


def reject(root, path, transform, expected):
    original = path.read_text()
    try:
        path.write_text(transform(original))
        try:
            analyze(root)
        except (ValueError, KeyError, OSError) as error:
            assert expected in str(error), (expected, str(error))
        else:
            raise AssertionError('Accepted malformed evidence: ' + expected)
    finally:
        path.write_text(original)


def json_change(key, value):
    def changed(text):
        data = json.loads(text)
        data[key] = value
        return json.dumps(data)
    return changed


def main_test():
    with tempfile.TemporaryDirectory(prefix='jetson_visdrone benchmark audit ') as temporary:
        root = fixture(Path(temporary) / 'pulled files')
        assert stats(list(range(1, 21))) == dict(count=20, mean_ms=10.5, p50_ms=10, p95_ms=19)
        report = analyze(root)
        assert report['status'] == 'complete' and report['formal_measurement_checks_passed'] is True
        assert report['warnings'] and 'compatibility' in report['warnings'][0]
        assert len(report['rounds']) == 4 and len(report['paired_abba_comparisons']) == 2
        assert report['backends']['cpu']['requests'] == 800
        assert abs(report['backends']['cpu']['metrics']['request_ms']['mean_ms'] - 12.1) < 1e-10
        assert abs(report['backends']['cuda']['metrics'][COMPARABLE]['mean_ms'] - 6.301) < 1e-10
        assert report['backends']['cuda']['per_image']['blank']['request_ms']['count'] == 200
        assert abs(report['backends']['cpu']['throughput_requests_per_second'] - 400000 / 4880) < 1e-9
        assert report['rounds'][0]['telemetry']['metrics']['gpu_mhz_max']['maximum'] == 1014
        assert report['rounds'][0]['telemetry']['metrics']['board_power_w']['mean'] == 5.537
        rendered = render_report(report)
        assert 'not paired independent requests' in rendered and 'input_prepare_and_execution_ms' in rendered
        # Paths recorded on another machine are labels: only basenames are used.
        assert not Path('/original/Jetson path').exists()
        assert main([str(root)]) == 0 and (root / 'analysis/report.md').is_file()
        assert not (root / 'COMPLETE.txt').exists()
        plan = root / 'plan.json'
        reject(root, plan, json_change('order', ['cuda', 'cpu', 'cuda', 'cpu']), 'ABBA round order')
        reject(root, plan, json_change('repeat', 99), 'Plan request count')
        reject(root, plan, json_change('warmup', 49), 'at least 50')
        reject(root, root / 'device.json', json_change('cuda_architecture', '75'), 'compute capability')
        reject(root, root / 'build_configuration.txt', lambda text: text.replace('=87', '=75'), 'differs from runtime')
        reject(root, root / 'build_configuration.txt', lambda text: text.replace('=Release', '=Debug'), 'Release build')
        reject(root, root / 'correctness.json', json_change('passed', False), 'not passed')
        reject(root, root / 'correctness.json', json_change('directory', '/tmp'), 'must stay below')
        reject(root, root / 'correctness/compare.txt', lambda text: 'failed comparison\n', 'success record missing')
        reject(root, root / 'correctness/reference.json', lambda text: text + ' ', 'does not match preserved reference')
        reject(root, root / 'assets_after.sha256', lambda text: text.replace('a' * 64, 'b' * 64), 'changed during benchmark')
        summary = root / '01_cpu/session/summary.json'
        for key, value, expected in [('measured_requests', 399, 'measured_requests'), ('benchmark_mode', False, 'benchmark_mode'),
                                     ('output_policy', 'save_images', 'output_policy'), ('measured_loop_ms', 1., 'shorter than sum'),
                                     ('throughput_requests_per_second', 1000., 'throughput_requests_per_second'),
                                     ('warmup_iterations', 49, 'warmup_iterations'),
                                     ('measured_loop_end_unix_ns', 1, 'timestamps are reversed')]:
            reject(root, summary, json_change(key, value), expected)
        def bad_statistics(text):
            value = json.loads(text)
            value['metrics']['request_ms']['p95_ms'] += 1
            return json.dumps(value)
        reject(root, summary, bad_statistics, 'request_ms.p95_ms')
        def changed_interval(text):
            value = json.loads(text)
            value['measured_loop_end_unix_ns'] += 1000000000
            return json.dumps(value)
        reject(root, summary, changed_interval, 'clock adjustment suspected')
        timing = root / '01_cpu/session/timings.csv'
        reject(root, timing, lambda text: '\n'.join(text.splitlines()[:-1]) + '\n', 'expected 400 request rows')
        reject(root, timing, lambda text: text.replace('/scene.png', '/other.png', 1), 'wrong image basename')
        reject(root, timing, lambda text: text.replace(',2.0,3.0,', ',nan,3.0,', 1), 'finite nonnegative')
        cuda_summary = root / '02_cuda/session/summary.json'
        def bad_cuda_statistics(text):
            value = json.loads(text)
            value['cuda_metrics']['kernel_ms']['mean_ms'] += 1
            return json.dumps(value)
        reject(root, cuda_summary, bad_cuda_statistics, 'cuda_metrics.kernel_ms.mean_ms')
        telemetry = root / '01_cpu/tegrastats.txt'
        reject(root, telemetry, lambda text: text.replace('GR3D_FREQ 3%@[1013,1014]', 'GR3D_FREQ 3%'), 'lacks gpu_mhz')
        reject(root, telemetry, lambda text: text.replace('EMC_FREQ 4%@2133', 'EMC_FREQ 4%'), 'lacks emc_mhz')
        reject(root, telemetry, lambda text: text.replace('CPU [2%@729,off,1%@729]', 'CPU [off,off]'), 'lacks cpu_mhz')
        reject(root, telemetry, lambda text: text.replace('gpu@55.25C/56C', ''), 'lacks gpu_temperature_c')
        reject(root, telemetry, lambda text: text.replace('VDD_IN', 'OTHER_RAIL'), 'lacks board_power_w')
        reject(root, telemetry, lambda text: '\n'.join(text.splitlines()[:3]), 'insufficient samples overlapping')
        reject(root, telemetry, lambda text: text.replace('2026 ', '2025 '), 'insufficient samples overlapping')
        reject(root, root / '01_cpu/power_after.txt', lambda text: text.replace('25W', '15W'), 'changed within round')
        reject(root, root / 'source.sha256', lambda text: 'bad hash\n', 'malformed SHA-256')
        # CLI replaces a stale success report with explicit incomplete status.
        original = telemetry.read_text()
        telemetry.write_text('no measurements\n')
        for marker in ('COMPLETE.txt', 'PERFORMANCE_COMPLETE.txt'):
            (root / marker).write_text('PASS: stale success\n')
        run = subprocess.run([sys.executable, str(PROJECT / 'tools/analyze_cuda_benchmark.py'), str(root)], capture_output=True, text=True)
        assert run.returncode == 1 and 'INCOMPLETE' in run.stderr
        incomplete = json.loads((root / 'analysis/summary.json').read_text())
        assert incomplete['status'] == 'incomplete' and incomplete['formal_measurement_checks_passed'] is False
        assert 'incomplete' in (root / 'analysis/report.md').read_text()
        assert not (root / 'COMPLETE.txt').exists() and not (root / 'PERFORMANCE_COMPLETE.txt').exists()
        telemetry.write_text(original)
        print('PASS: synthetic four-round CPU/CUDA statistics, actual-loop throughput, per-image distributions, portable image labels, nested GPU stages, device/build/correctness gates, measured-window telemetry and malformed-evidence rejection')
        print('NOTE: fixtures do not execute CUDA/TensorRT or establish a real performance improvement.')


if __name__ == '__main__':
    main_test()
