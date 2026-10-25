#!/usr/bin/env python3
"""Audit a collected CPU/CUDA ABBA image benchmark (Python standard library only).

Reads only files below RESULT_DIR; absolute image paths in CSVs are labels. Failed
or incomplete evidence produces analysis/summary.json and report.md with exit 1.
No completion marker is created here. Telemetry's one-second timestamp resolution
is retained explicitly instead of pretending its 100 ms samples have exact times.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from compare_cuda_preprocess import check_cuda_timings
from compare_multi_image import CASES, COLUMNS, METRICS, finite_nonnegative, nearest_rank

ORDER = ('cpu', 'cuda', 'cuda', 'cpu')
CUDA_METRICS = ('upload_ms', 'kernel_ms', 'input_stage_ms')
COMPARABLE = 'input_prepare_and_execution_ms'
STATISTICS = ('mean_ms', 'p50_ms', 'p95_ms')
LIMITATIONS = [
    'Four sequential rounds describe this run; no statistical significance or long-term stability is established.',
    'Four fixed images are a validation workload, not a dataset accuracy evaluation or a camera/video FPS measurement.',
    'Images are read and decoded on every request after warmup; the intended policy is a warm operating-system file cache.',
    'GPU event intervals are nested inside host wall intervals. Never add them again to full request or input preparation plus execution.',
    'Power samples are board telemetry; this report does not estimate per-request energy or attribute every timing difference to preprocessing.',
    'tegrastats timestamps have one-second resolution. Window statistics include samples whose timestamp second overlaps the measured loop; boundary samples can lie just outside it.',
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, f'{label}: expected integer >= {minimum}, got {value!r}')
    return value


def positive(value, label):
    number = finite_nonnegative(value, label)
    require(number > 0, f'{label}: expected positive value')
    return number


def stats(values):
    require(bool(values), 'Cannot calculate statistics for an empty sample set')
    return dict(count=len(values), mean_ms=math.fsum(values) / len(values),
                p50_ms=nearest_rank(values, .50), p95_ms=nearest_rank(values, .95))


def numeric_stats(values):
    return dict(count=len(values), minimum=min(values), mean=math.fsum(values) / len(values), maximum=max(values))


def read_json(path):
    value = json.loads(path.read_text())
    require(isinstance(value, dict), f'{path.name}: expected JSON object')
    return value


def local_path(root, value):
    require(isinstance(value, str), 'Recorded result path must be a string')
    path = Path(value)
    require(not path.is_absolute() and '..' not in path.parts, f'Result path must stay below result directory: {value!r}')
    resolved = (root / path).resolve()
    require(resolved.is_relative_to(root.resolve()), f'Result path escapes result directory: {value!r}')
    return resolved


def read_rows(path, columns):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ()) == columns, f'{path.name}: unexpected CSV columns {reader.fieldnames!r}')
        rows = list(reader)
    require(all(None not in row and all(value is not None for value in row.values()) for row in rows),
            f'{path.name}: incomplete or extra CSV fields')
    return rows


def close(found, wanted, label, absolute=.001):
    found = finite_nonnegative(found, label)
    require(math.isclose(found, wanted, rel_tol=1e-6, abs_tol=absolute),
            f'{label}: expected {wanted:.9g}, got {found:.9g}')


def read_power_mode(path):
    lines = path.read_text().splitlines()
    for index, line in enumerate(lines):
        match = re.search(r'NV Power Mode:\s*(\S.*)', line)
        if match:
            following = [item.strip() for item in lines[index + 1:] if item.strip()]
            mode_id = following[0] if following and re.fullmatch(r'\d+', following[0]) else None
            require(mode_id is not None, f'{path}: missing numeric power mode ID')
            return dict(name=match.group(1).strip(), id=int(mode_id))
    raise ValueError(f'{path}: missing NV Power Mode')


def parse_timezone(value):
    require(isinstance(value, str), 'Telemetry timezone offset is missing')
    match = re.fullmatch(r'([+-])(\d{2}):?(\d{2})', value.strip())
    require(match is not None, f'Invalid telemetry timezone offset: {value!r}')
    hours, minutes = int(match[2]), int(match[3])
    require(hours <= 23 and minutes <= 59, f'Invalid timezone offset: {value!r}')
    sign = 1 if match[1] == '+' else -1
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def parse_telemetry_line(line, zone):
    # Jetson output uses MM-DD-YYYY. ISO prefixes are accepted for exported logs.
    match = re.match(r'(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})\s+(.*)', line)
    if match:
        instant = datetime.strptime(match[1], '%m-%d-%Y %H:%M:%S').replace(tzinfo=zone)
        text = match[2]
    else:
        match = re.match(r'(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:Z|[+-]\d{2}:?\d{2})?)\s+(.*)', line)
        if not match:
            return None
        instant = datetime.fromisoformat(match[1].replace('Z', '+00:00'))
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=zone)
        text = match[2]
    values = {}
    gpu = re.search(r'GR3D_FREQ\s+(?:[\d.]+%\s*)?@(?:\[([^\]]+)\]|([\d.]+))', text)
    if gpu:
        mhz = [float(value) for value in re.findall(r'\d+(?:\.\d+)?', gpu[1] or gpu[2])]
        if mhz:
            values.update(gpu_mhz_min=min(mhz), gpu_mhz_max=max(mhz))
    cpu = re.search(r'CPU\s+\[([^\]]+)\]', text)
    if cpu:
        mhz = [float(value) for value in re.findall(r'@([\d.]+)', cpu[1])]
        if mhz:
            values.update(cpu_mhz_min=min(mhz), cpu_mhz_max=max(mhz))
    emc = re.search(r'EMC_FREQ\s+(?:[\d.]+%\s*)?@([\d.]+)', text)
    if emc:
        values['emc_mhz'] = float(emc[1])
    for name in ('cpu', 'gpu'):
        temperature = re.search(r'(?<![\w])' + name + r'@(-?[\d.]+)C', text, re.IGNORECASE)
        if temperature:
            values[name + '_temperature_c'] = float(temperature[1])
    power = re.search(r'\bVDD_IN\s+([\d.]+)(mW|W)\b', text)
    if power:
        values['board_power_w'] = float(power[1]) / (1000 if power[2] == 'mW' else 1)
    return dict(epoch_second=int(instant.timestamp()), values=values)


def analyze_telemetry(path, start_ns, end_ns, offset, interval_ms):
    zone = parse_timezone(offset)
    samples = [parsed for line in path.read_text().splitlines()
               if (parsed := parse_telemetry_line(line, zone)) is not None]
    require(samples, f'{path}: no timestamped telemetry samples')
    times = [sample['epoch_second'] for sample in samples]
    require(times == sorted(times), f'{path}: telemetry timestamps move backwards')
    start, end = start_ns / 1e9, end_ns / 1e9
    selected = [sample for sample in samples if sample['epoch_second'] < end
                and sample['epoch_second'] + 1 > start]
    duration = (end_ns - start_ns) / 1e9
    minimum = max(2, math.floor(duration * 1000 / interval_ms * .5))
    require(len(selected) >= minimum,
            f'{path}: insufficient samples overlapping measured interval: {len(selected)}, need at least {minimum}')
    seconds = sorted({sample['epoch_second'] for sample in selected})
    require(seconds[0] <= math.ceil(start) and seconds[-1] >= math.floor(end) - 1,
            f'{path}: telemetry does not cover both ends of measured interval')
    require(all(right - left <= 1 for left, right in zip(seconds, seconds[1:])),
            f'{path}: telemetry has a gap inside measured interval')
    required = ('gpu_mhz_min', 'gpu_mhz_max', 'cpu_mhz_min', 'cpu_mhz_max', 'emc_mhz',
                'cpu_temperature_c', 'gpu_temperature_c', 'board_power_w')
    collected = {key: [] for key in required}
    for sample in selected:
        for key in required:
            require(key in sample['values'], f'{path}: measured-window sample lacks {key}; monitoring is incomplete')
            value = sample['values'][key]
            require(math.isfinite(value), f'{path}: nonfinite {key}')
            if key.endswith('_c'):
                require(-50 <= value <= 150, f'{path}: implausible {key}: {value}')
            else:
                require(value > 0, f'{path}: invalid {key}: {value}')
            collected[key].append(value)
    return dict(timestamp_resolution_seconds=1, interval_ms=interval_ms,
                selection='timestamp second intersects measured loop; boundary uncertainty <= 1 second',
                measured_loop_start_unix_ns=start_ns, measured_loop_end_unix_ns=end_ns,
                selected_samples=len(selected), all_samples=len(samples),
                first_selected_epoch_second=seconds[0], last_selected_epoch_second=seconds[-1],
                metrics={key: numeric_stats(values) for key, values in collected.items()})


def analyze_round(root, entry, plan):
    name, backend = entry['id'], entry['backend']
    directory = local_path(root, entry['path'])
    require(directory.name == name, f'Round path/name mismatch: {name}')
    session = directory / 'session'
    summary = read_json(session / 'summary.json')
    count = plan['requests_per_round']
    filenames = plan.get('image_filenames', [name + '.png' for name in CASES])
    images = [Path(filename).stem for filename in filenames]
    image_count = plan['image_count']
    require(len(filenames) == image_count and len(set(images)) == image_count
            and all(Path(name).name == name for name in filenames), 'Invalid round image names')
    for key, expected in [('version', 1), ('executor_load_count', 1), ('warmup_iterations', plan['warmup']),
                          ('repeat', plan['repeat']), ('image_count', image_count), ('measured_requests', count)]:
        require(type(summary.get(key)) is int and summary[key] == expected,
                f'{name}: {key}: expected {expected}, got {summary.get(key)!r}')
    require(summary.get('preprocess_backend') == backend, f'{name}: backend mismatch')
    require(summary.get('host_memory') == 'pinned', f'{name}: pinned host memory required')
    require(summary.get('benchmark_mode') is True, f'{name}: benchmark_mode must be true')
    require(summary.get('output_policy') == 'timing_only', f'{name}: output_policy must be timing_only')
    require(summary.get('percentile_method') == 'nearest-rank', f'{name}: nearest-rank percentiles required')
    positive(summary['engine_load_ms'], f'{name}: engine_load_ms')
    setup = finite_nonnegative(summary['preprocess_setup_ms'], f'{name}: preprocess_setup_ms')
    require(backend != 'cpu' or setup == 0, f'{name}: CPU preprocess_setup_ms must be zero')
    rows = read_rows(session / 'timings.csv', COLUMNS)
    require(len(rows) == count, f'{name}: expected {count} request rows, got {len(rows)}')
    values = {metric: [] for metric in (*METRICS, COMPARABLE)}
    per_image = {image: {metric: [] for metric in values} for image in images}
    for index, row in enumerate(rows):
        for key, wanted in [('request_index', index), ('repeat_index', index // image_count), ('image_index', index % image_count)]:
            require(row[key] == str(wanted), f'{name}: request {index}: wrong {key}')
        image = images[index % image_count]
        # Paths belong to the inference machine. Do not open or resolve them.
        require(Path(row['image_path']).name == filenames[index % image_count], f'{name}: request {index}: wrong image basename')
        for metric in METRICS:
            value = finite_nonnegative(row[metric], f'{name}: request {index}: {metric}')
            values[metric].append(value)
            per_image[image][metric].append(value)
        parts = math.fsum(values[metric][-1] for metric in
                          ('decode_ms', 'preprocess_ms', 'prepare_ms', 'transfer_inference_ms', 'postprocess_ms'))
        require(values['request_ms'][-1] + .01 >= parts, f'{name}: request {index}: request_ms omits wall stages')
        events = math.fsum(values[metric][-1] for metric in ('h2d_ms', 'inference_ms', 'd2h_ms'))
        require(values['transfer_inference_ms'][-1] + .01 >= events,
                f'{name}: request {index}: transfer_inference_ms omits GPU stages')
        combined = math.fsum(values[metric][-1] for metric in ('preprocess_ms', 'prepare_ms', 'transfer_inference_ms'))
        values[COMPARABLE].append(combined)
        per_image[image][COMPARABLE].append(combined)
    for metric in METRICS:
        expected = stats(values[metric])
        for statistic in STATISTICS:
            close(summary['metrics'][metric][statistic], expected[statistic], f'{name}: {metric}.{statistic}')
    cuda_stats = None
    if backend == 'cuda':
        check_cuda_timings(session, summary, plan['repeat'], image_count=image_count)
        cuda_rows = read_rows(session / 'cuda_timings.csv', ('request_index', *CUDA_METRICS))
        for index, row in enumerate(cuda_rows):
            image = images[index % image_count]
            for metric in CUDA_METRICS:
                value = finite_nonnegative(row[metric], f'{name}: {metric}')
                values.setdefault(metric, []).append(value)
                per_image[image].setdefault(metric, []).append(value)
        cuda_stats = {metric: stats(values[metric]) for metric in CUDA_METRICS}
    loop_ms = positive(summary['measured_loop_ms'], f'{name}: measured_loop_ms')
    request_total = math.fsum(values['request_ms'])
    require(loop_ms + .01 >= request_total, f'{name}: measured loop is shorter than sum of request times')
    throughput = count * 1000 / loop_ms
    close(summary['throughput_requests_per_second'], throughput, f'{name}: throughput_requests_per_second')
    start_ns = integer(summary['measured_loop_start_unix_ns'], f'{name}: measured_loop_start_unix_ns', 1)
    end_ns = integer(summary['measured_loop_end_unix_ns'], f'{name}: measured_loop_end_unix_ns', 1)
    require(end_ns > start_ns, f'{name}: measured loop timestamps are reversed')
    epoch_ms = (end_ns - start_ns) / 1e6
    require(math.isclose(epoch_ms, loop_ms, rel_tol=.01, abs_tol=5),
            f'{name}: system-clock interval disagrees with steady measured loop; clock adjustment suspected')
    offset = (directory / 'telemetry_timezone.txt').read_text().strip() if (directory / 'telemetry_timezone.txt').is_file() else plan.get('timezone_offset')
    telemetry = analyze_telemetry(directory / 'tegrastats.txt', start_ns, end_ns,
                                 offset, plan['tegrastats_interval_ms'])
    before, after = (read_power_mode(directory / ('power_' + suffix + '.txt')) for suffix in ('before', 'after'))
    require(before == after, f'{name}: power mode changed within round')
    # Required audit trail; their absolute command paths remain recorded text.
    for filename in ('start.txt', 'end.txt', 'command.txt'):
        require((directory / filename).read_text().strip(), f'{name}: empty {filename}')
    logs = [directory / 'run.txt', directory / 'timing.txt']
    warnings = []
    for log in logs:
        if log.is_file() and re.search(r'(?:engine|plan).*?(?:across different|different device|device model|compatib)', log.read_text(), re.I):
            warnings.append('TensorRT engine/device compatibility warning is present; engine provenance or device match needs review.')
            break
    result = dict(id=name, backend=backend, requests=count, measured_loop_ms=loop_ms,
                  measured_loop_start_unix_ns=start_ns, measured_loop_end_unix_ns=end_ns,
                  throughput_requests_per_second=throughput,
                  engine_load_ms=summary['engine_load_ms'], preprocess_setup_ms=setup,
                  metrics={metric: stats(samples) for metric, samples in values.items()},
                  per_image={image: {metric: stats(samples) for metric, samples in metrics.items()}
                             for image, metrics in per_image.items()},
                  cuda_metrics=cuda_stats, telemetry=telemetry, power_mode=before, warnings=warnings)
    return result, values, per_image


def analyze(root):
    root = Path(root)
    plan = read_json(root / 'plan.json')
    require(plan.get('version') == 1, 'plan.version must be 1')
    order = plan.get('order', plan.get('round_order'))
    require(order == list(ORDER), 'Expected exactly CPU/CUDA/CUDA/CPU ABBA round order')
    for key, minimum in [('warmup', 1), ('repeat', 1), ('image_count', 1), ('requests_per_round', 1),
                         ('tegrastats_interval_ms', 1)]:
        integer(plan[key], f'plan.{key}', minimum)
    require(plan['image_count'] == 4 and plan['requests_per_round'] == 4 * plan['repeat'],
            'Plan request count must equal repeat * four fixed images')
    require(plan['warmup'] >= 50 and plan['requests_per_round'] >= 400,
            'Formal plan requires at least 50 warmups and 400 requests per round')
    require(plan['cache_policy'] == 'warm_file_cache_decode_each_request', 'Unexpected file cache policy')
    expected_rounds = [dict(id=f'{index:02d}_{backend}', backend=backend, path=f'{index:02d}_{backend}')
                       for index, backend in enumerate(ORDER, 1)]
    require(plan['rounds'] == expected_rounds, 'Round descriptors/order do not match the four ABBA directories')
    device = read_json(root / 'device.json')
    major, minor = (integer(device[key], 'device.' + key) for key in ('compute_major', 'compute_minor'))
    architecture = f'{major}{minor}'
    require(major > 0 and str(device['cuda_architecture']) == architecture, 'Device architecture disagrees with compute capability')
    config = (root / 'build_configuration.txt').read_text()
    build_type = re.search(r'^CMAKE_BUILD_TYPE:[^=]+=(.*)$', config, re.M)
    require(build_type is not None and build_type[1].strip() == 'Release', 'Release build is required')
    compiled = re.search(r'^CMAKE_CUDA_ARCHITECTURES:[^=]+=(.*)$', config, re.M)
    require(compiled is not None, 'Compiled CUDA architecture is missing')
    targets = compiled[1].strip().split(';')
    require(targets and all(re.fullmatch(re.escape(architecture) + r'(?:-real|-virtual)?', target) for target in targets),
            f'Compiled CUDA architecture {targets!r} differs from runtime architecture {architecture}; rebuild for this device')
    require(re.search(r'^JETSON_VISDRONE_CUDA_PREPROCESS:BOOL=ON$', config, re.M) is not None,
            'CUDA preprocessing must be enabled in build configuration')
    correctness = read_json(root / 'correctness.json')
    require(correctness.get('passed') is True, 'Correctness gate was not passed')
    gate = local_path(root, correctness['directory'])
    require((gate / 'COMPLETE.txt').read_text().startswith('PASS:'), 'Correctness gate completion record missing')
    require('PASS: CPU and CUDA preprocessing sessions each match the unchanged reference' in (gate / 'compare.txt').read_text(),
            'Correctness comparison success record missing')
    reference_hash = correctness.get('reference_manifest_sha256', '')
    require(re.fullmatch(r'[0-9a-f]{64}', reference_hash) is not None,
            'Correctness reference manifest hash missing or malformed')
    require(hashlib.sha256((gate / 'reference.json').read_bytes()).hexdigest() == reference_hash,
            'Correctness reference manifest hash does not match preserved reference.json')
    for key, expected in [('cpu_session', gate / 'cpu/session'), ('cuda_session', gate / 'cuda/session')]:
        require(local_path(root, correctness[key]) == expected, f'Correctness {key} path mismatch')
    # This is a recorded outcome from the independent correctness comparison, not
    # a second accuracy evaluation from timing-only sessions.
    rounds, value_sets, image_sets = [], [], []
    for entry in plan['rounds']:
        result, values, images = analyze_round(root, entry, plan)
        rounds.append(result)
        value_sets.append(values)
        image_sets.append(images)
    require(all(item['power_mode'] == rounds[0]['power_mode'] for item in rounds), 'Power mode differs between ABBA rounds')
    require(all(left['measured_loop_end_unix_ns'] <= right['measured_loop_start_unix_ns']
                for left, right in zip(rounds, rounds[1:])), 'ABBA round timestamps overlap or are out of order')
    backends = {}
    for backend in ('cpu', 'cuda'):
        positions = [index for index, item in enumerate(rounds) if item['backend'] == backend]
        metrics = {metric: stats([value for position in positions for value in value_sets[position][metric]])
                   for metric in value_sets[positions[0]]}
        by_image = {image: {metric: stats([value for position in positions for value in image_sets[position][image][metric]])
                           for metric in image_sets[positions[0]][image]} for image in CASES}
        loop_ms = math.fsum(rounds[position]['measured_loop_ms'] for position in positions)
        backends[backend] = dict(rounds=[rounds[position]['id'] for position in positions],
                                 requests=2 * plan['requests_per_round'], metrics=metrics, per_image=by_image,
                                 measured_loop_ms=loop_ms,
                                 throughput_requests_per_second=2 * plan['requests_per_round'] * 1000 / loop_ms,
                                 equal_weight_round_mean_request_ms=math.fsum(rounds[position]['metrics']['request_ms']['mean_ms'] for position in positions) / 2)
    paired = []
    for cpu_index, cuda_index in ((0, 1), (3, 2)):
        comparisons = {}
        for metric in (*METRICS, COMPARABLE):
            cpu, cuda = (rounds[position]['metrics'][metric]['mean_ms'] for position in (cpu_index, cuda_index))
            comparisons[metric] = dict(cpu_mean_ms=cpu, cuda_mean_ms=cuda, cuda_minus_cpu_ms=cuda - cpu,
                                       reduction_percent=(cpu - cuda) / cpu * 100 if cpu else None)
        paired.append(dict(cpu_round=rounds[cpu_index]['id'], cuda_round=rounds[cuda_index]['id'], metrics=comparisons))
    warnings = sorted({warning for item in rounds for warning in item['warnings']})
    hash_records = {}
    for filename in ('source.sha256', 'assets.sha256', 'assets_after.sha256'):
        hashes = (root / filename).read_text().splitlines()
        require(hashes and all(re.fullmatch(r'[0-9a-f]{64} [ *].+', line) for line in hashes),
                f'{filename}: empty or malformed SHA-256 record')
        records = [dict(sha256=line[:64], recorded_path=line[66:]) for line in hashes]
        require(len({record['recorded_path'] for record in records}) == len(records),
                f'{filename}: duplicate asset/source path')
        hash_records[filename] = records
    require(hash_records['assets.sha256'] == hash_records['assets_after.sha256'],
            'Engine, binary or input asset hash records changed during benchmark')
    require(any(record['sha256'] == reference_hash and Path(record['recorded_path']).name == 'manifest.json'
                for record in hash_records['assets.sha256']),
            'Root asset records do not contain the correctness reference manifest hash')
    audit_files = ('plan.json', 'device.json', 'build_configuration.txt', 'correctness.json', 'source.sha256', 'assets.sha256', 'assets_after.sha256')
    return dict(version=1, status='complete', formal_measurement_checks_passed=True,
                performance_scope='sequential warm-file-cache fixed-image requests including read/decode through postprocess',
                input_prepare_and_execution_definition='preprocess_ms + prepare_ms + transfer_inference_ms; includes inference, output D2H and synchronization on both backends',
                equality='Same image counts and order per round, same engine/program/input hash records, same power mode, exact runtime compile architecture; two equally sized rounds per backend',
                plan=plan, device=device, compiled_cuda_architectures=targets, correctness_record=correctness,
                power_mode=rounds[0]['power_mode'], rounds=rounds, backends=backends,
                paired_abba_comparisons=paired, warnings=warnings, limitations=LIMITATIONS,
                recorded_hashes=hash_records,
                audit_record_sha256={name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in audit_files})


def render_report(summary):
    if summary['status'] != 'complete':
        return '# CPU/CUDA benchmark: incomplete\n\n' + '\n'.join('- ' + error for error in summary['errors']) + '\n\nNo formal comparison was accepted. Preserve the raw files and resolve the recorded error.\n'
    lines = ['# CPU/CUDA ABBA image benchmark', '', 'Status: **measurement checks passed**. Four rounds provide observations for this run.', '',
             '## Full request and actual measured-loop throughput', '',
             '| Round | Requests | Request mean / P50 / P95 (ms) | Loop time (ms) | Actual requests/s |',
             '|---|---:|---:|---:|---:|']
    for item in summary['rounds']:
        metric = item['metrics']['request_ms']
        lines.append(f'| {item["id"]} | {item["requests"]} | {metric["mean_ms"]:.3f} / {metric["p50_ms"]:.3f} / {metric["p95_ms"]:.3f} | {item["measured_loop_ms"]:.3f} | {item["throughput_requests_per_second"]:.3f} |')
    lines += ['', 'Actual throughput is requests / the measured loop elapsed time, including loop bookkeeping; it is not the inverse of a latency percentile.', '',
              '## Backend totals', '',
              '| Backend | Requests | Pooled request mean (ms) | Actual combined-loop requests/s |',
              '|---|---:|---:|---:|']
    for backend in ('cpu', 'cuda'):
        item = summary['backends'][backend]
        lines.append(f'| {backend} | {item["requests"]} | {item["metrics"]["request_ms"]["mean_ms"]:.3f} | {item["throughput_requests_per_second"]:.3f} |')
    lines += ['',
              '## Equal-count pooled backend statistics', '',
              '| Metric (ms) | CPU mean / P50 / P95 | CUDA mean / P50 / P95 |', '|---|---:|---:|']
    cpu, cuda = (summary['backends'][backend] for backend in ('cpu', 'cuda'))
    for metric in (*METRICS, COMPARABLE):
        cells = [' / '.join(f'{item["metrics"][metric][stat]:.3f}' for stat in STATISTICS) for item in (cpu, cuda)]
        lines.append(f'| {metric} | {cells[0]} | {cells[1]} |')
    lines += ['', summary['input_prepare_and_execution_definition'] + '.', '',
              'CPU preprocess_ms is resize/letterbox/color/layout work; CUDA preprocess_ms is CPU geometry only. CUDA prepare_ms is pinned BGR staging. GPU upload, kernel and input-stage event intervals appear separately below.', '',
              '## Adjacent ABBA pair observations', '',
              '| CPU / CUDA round | Full request reduction (%) | CUDA minus CPU request (ms) | Input preparation + execution reduction (%) |',
              '|---|---:|---:|---:|']
    for pair in summary['paired_abba_comparisons']:
        request, preparation = (pair['metrics'][key] for key in ('request_ms', COMPARABLE))
        def percent(value):
            return 'undefined' if value is None else f'{value:.3f}'
        lines.append(f'| {pair["cpu_round"]} / {pair["cuda_round"]} | {percent(request["reduction_percent"])} | {request["cuda_minus_cpu_ms"]:.3f} | {percent(preparation["reduction_percent"])} |')
    lines += ['', 'Positive reduction means CUDA took less time. Pairs are adjacent-round observations, not paired independent requests or confidence intervals.', '',
              '## Per-image pooled full requests', '', '| Image | CPU mean / P50 / P95 (ms) | CUDA mean / P50 / P95 (ms) |', '|---|---:|---:|']
    for image in CASES:
        cells = [' / '.join(f'{item["per_image"][image]["request_ms"][stat]:.3f}' for stat in STATISTICS) for item in (cpu, cuda)]
        lines.append(f'| {image} | {cells[0]} | {cells[1]} |')
    lines += ['', 'All per-image stage distributions, counts, per-round summaries and CUDA substages are available in summary.json.', '',
              '## GPU event intervals (CUDA pooled)', '', '| Event | Mean / P50 / P95 (ms) |', '|---|---:|']
    for metric in CUDA_METRICS:
        cell = ' / '.join(f'{cuda["metrics"][metric][stat]:.3f}' for stat in STATISTICS)
        lines.append(f'| {metric} | {cell} |')
    lines += ['', '## Where measured time is spent', '']
    labels = {'decode_ms': 'file read and image decode',
              COMPARABLE: 'input preparation plus transfer/inference/output synchronization',
              'postprocess_ms': 'CPU detection postprocessing'}
    for backend in ('cpu', 'cuda'):
        metrics = summary['backends'][backend]['metrics']
        largest = max(labels, key=lambda key: metrics[key]['mean_ms'])
        mean, request = metrics[largest]['mean_ms'], metrics['request_ms']['mean_ms']
        share = f'{mean / request * 100:.1f}%' if request else 'undefined'
        lines.append(f'- {backend}: the largest of these non-overlapping measured groups is {labels[largest]}: {mean:.3f} ms, {share} of mean request time.')
        if largest == 'decode_ms':
            lines.append('  A separate predecoded-input experiment can quantify decode cost; retain this file-input experiment as its own baseline.')
        elif largest == COMPARABLE:
            lines.append('  Inspect the nested upload, preprocessing kernel, TensorRT and D2H intervals before selecting the next optimization; this group includes more than preprocessing.')
        else:
            lines.append('  Inspect candidate counts and CPU postprocessing in a separate profile before changing the detection path.')
    lines += ['', 'These groups describe this workload. GPU event intervals overlap the execution wall group and are not added to it.']
    lines += ['', '## Device and monitoring', '',
              f'- Device: {summary["device"].get("name", "unrecorded")}; runtime compute capability {summary["device"]["compute_major"]}.{summary["device"]["compute_minor"]}; compile targets {", ".join(summary["compiled_cuda_architectures"])}.',
              f'- Power mode: {summary["power_mode"]["name"]} (ID {summary["power_mode"]["id"]}), unchanged across before/after queries.', '',
              '| Round | Samples | GPU MHz range | CPU MHz range | EMC MHz range | GPU temperature range (C) | Board power mean (W) |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for item in summary['rounds']:
        metrics = item['telemetry']['metrics']
        def span(low, high=None):
            return f'{metrics[low]["minimum"]:.1f}–{metrics[high or low]["maximum"]:.1f}'
        lines.append(f'| {item["id"]} | {item["telemetry"]["selected_samples"]} | {span("gpu_mhz_min", "gpu_mhz_max")} | {span("cpu_mhz_min", "cpu_mhz_max")} | {span("emc_mhz")} | {span("gpu_temperature_c")} | {metrics["board_power_w"]["mean"]:.3f} |')
    lines += ['', 'These are observed clocks and temperatures, not evidence that frequencies were locked or that thermal throttling never occurred.', '', '## Warnings and limits', '']
    lines += ['- ' + warning for warning in summary['warnings']]
    lines += ['- ' + limitation for limitation in summary['limitations']]
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result_dir', type=Path)
    args = parser.parse_args(argv)
    output = args.result_dir / 'analysis'
    output.mkdir(parents=True, exist_ok=True)
    try:
        summary = analyze(args.result_dir)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, ZeroDivisionError) as error:
        summary = dict(version=1, status='incomplete', formal_measurement_checks_passed=False, errors=[str(error)])
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    (output / 'report.md').write_text(render_report(summary))
    if summary['status'] != 'complete':
        # Reanalysis can discover missing evidence after an earlier success.
        # Invalidate status markers only; keep every raw measurement intact.
        for marker in ('PERFORMANCE_COMPLETE.txt', 'COMPLETE.txt'):
            (args.result_dir / marker).unlink(missing_ok=True)
        print('INCOMPLETE: ' + '; '.join(summary['errors']), file=sys.stderr)
        return 1
    print(f'PASS: four ABBA rounds, counts/statistics/timing boundaries, exact device compile architecture and measured-window monitoring checked.\nReport: {output / "report.md"}')
    for warning in summary['warnings']:
        print('WARNING: ' + warning)
    return 0


if __name__ == '__main__':
    sys.exit(main())
