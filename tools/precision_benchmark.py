#!/usr/bin/env python3
"""Host accuracy gate; Jetson FP32/FP16 CUDA-only ABBA collection; portable audit.

Board execution uses only the standard library. No clock or power settings are
changed. The four fixed images measure sequential request latency, not video FPS.
"""
import argparse
from array import array
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from benchmark_environment import summarize_environment, environment_markdown

from trt_quality import (device_info, load_engine_record, new_output, read_json,
                         require, source_hashes, verify_sources)
from visdrone_contract import PROJECT, sha256, write_json

ORDER = ('fp32', 'fp16', 'fp16', 'fp32')
CASES = ('scene', 'wide_odd', 'tall_odd', 'blank')
PROFILES = dict(fp32='fp32_io_no_tf32', fp16='fp16_mixed_fp32_io_no_tf32')


def prepare(args):
    # Host-only: the official scoring/comparison imports are not board runtime dependencies.
    from compare_visdrone_quality import compare, load_quality
    output = new_output(args.output)
    identities = []
    for split in ('val', 'test-dev'):
        reference, candidate = args.fp32_scores / f'{split}_full', args.fp16_scores / f'{split}_full'
        result = compare(argparse.Namespace(reference=reference, candidate=candidate,
            max_ap_delta_pp=args.max_ap_delta_pp, output=output / split))
        comparison = read_json(result / 'summary.json')
        require(comparison['acceptance'] == 'pass', f'{split}: FP16 accuracy needs review; no performance gate created')
        rr, cr = load_quality(reference)[1], load_quality(candidate)[1]
        for label, run in (('fp32', rr), ('fp16', cr)):
            require(run['engine']['build_profile'] == PROFILES[label], f'{label}: wrong quality engine profile')
            require(run['engine']['engine_sha256'] == run['identity']['engine_sha256'], 'Quality engine identity differs')
            require(run['identity']['preprocess_backend'] == 'cuda', 'Both full scores must use CUDA preprocessing')
        require(rr['engine']['device'] == cr['engine']['device'], 'Full quality devices differ')
        verify_sources(cr['source_sha256'])
        identities.append(dict(engine_sha256={k: r['engine']['engine_sha256'] for k, r in (('fp32', rr), ('fp16', cr))},
            onnx_sha256=cr['engine']['onnx_sha256'], device=cr['engine']['device'],
            runner_sha256=cr['identity']['runner_sha256'], source_sha256=cr['source_sha256']))
    require(identities[0] == identities[1], 'Splits differ in engine, runner, source or device')
    gate = dict(identities[0], version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                splits=['val', 'test-dev'], max_abs_ap_delta_pp=args.max_ap_delta_pp,
                threshold_origin='explicit project engineering tolerance, not a VisDrone rule',
                full_quality_passed=True,
                comparison_sha256={s: sha256(output / s / 'summary.json') for s in ('val', 'test-dev')})
    write_json(output / 'quality_gate.json', gate)
    print(f'PASS: {output / "quality_gate.json"}')


def checked(command, log):
    with log.open('w') as stream:
        subprocess.run([str(x) for x in command], stdout=stream, stderr=subprocess.STDOUT, check=True)


def validate_cache(device, config):
    require('CMAKE_BUILD_TYPE:STRING=Release\n' in config
            and 'JETSON_VISDRONE_CUDA_PREPROCESS:BOOL=ON\n' in config
            and f'CMAKE_CUDA_ARCHITECTURES:STRING={device["cuda_architecture"]}\n' in config,
            'Release CUDA build for this exact device architecture required')


def input_gate(runner, engine, images, bundle, output):
    checked([runner, engine, output / 'session', *images, '--preprocess', 'cuda',
             '--warmup', '8', '--repeat', '1', '--dump-input'], output / 'run.txt')
    deltas = {}
    for i, name in enumerate(CASES):
        expected, actual = array('f'), array('f')
        expected.frombytes((bundle / f'{name}.input.bin').read_bytes())
        actual.frombytes((output / 'session' / f'{i:04d}' / 'input.bin').read_bytes())
        require(len(expected) == len(actual) == 3 * 640 * 640, 'Incorrect fixed-input byte count')
        require(all(math.isfinite(x) for x in actual), 'Nonfinite actual GPU input')
        delta = max(abs(a - b) for a, b in zip(actual, expected))
        require(delta <= 1 / 255 + 1e-7, f'{name}: GPU input differs from the unchanged reference')
        deltas[name] = delta
    return deltas


def collect(args):
    gate = read_json(args.quality_gate)
    require(gate.get('version') == 1 and gate.get('full_quality_passed') is True
            and gate.get('splits') == ['val', 'test-dev'], 'Two accepted full-quality splits are required')
    require(abs(time.time() - datetime.fromisoformat(gate['created_utc']).timestamp()) <= 86400,
            'Board clock differs from the recent host gate by over 24h; check date/time and prepare a fresh gate')
    require(sys.byteorder == 'little' and array('f').itemsize == 4, 'Little-endian FP32 host required')
    verify_sources(gate['source_sha256'])
    runner, probe = args.runner.resolve(), args.device_probe.resolve()
    require(sha256(runner) == gate['runner_sha256'], 'Runner differs from the accepted FP16 quality run')
    device = device_info(probe)
    require(device == gate['device'], 'Device/runtime differs from accepted full quality')
    cache = runner.parent / 'CMakeCache.txt'
    config = cache.read_text()
    validate_cache(device, config)
    records, engines = {}, {}
    for label in ('fp32', 'fp16'):
        root, record = load_engine_record(getattr(args, label + '_engine'))
        engine = root / record['engine_file']
        require(record['build_profile'] == PROFILES[label] and record['device'] == device
                and record['onnx_sha256'] == gate['onnx_sha256']
                and sha256(engine) == record['engine_sha256'] == gate['engine_sha256'][label],
                f'{label}: engine differs from accepted quality')
        records[label], engines[label] = (root, record), engine
    bundle = args.bundle.resolve()
    manifest = read_json(bundle / 'manifest.json')
    require(manifest['onnx_sha256'] == gate['onnx_sha256']
            and [c['name'] for c in manifest['cases']] == list(CASES)
            and manifest['confidence_threshold'] == .25 and manifest['iou_threshold'] == .7
            and manifest['max_detections'] == 300, 'Wrong fixed performance workload')
    images = [bundle / f'{n}.png' for n in CASES]
    for item in manifest['cases']:
        for suffix, key in (('png', 'image_sha256'), ('input.bin', 'input_sha256')):
            require(sha256(bundle / (item['name'] + '.' + suffix)) == item[key], 'Fixed asset hash changed')
    for command in ('sudo', 'nvpmodel', 'tegrastats'):
        require(shutil.which(command), f'Missing {command}')
    output = new_output(args.output)
    write_json(output / 'quality_gate.json', gate)
    write_json(output / 'device.json', device)
    (output / 'CMakeCache.txt').write_text(config)
    shutil.copy2(bundle / 'manifest.json', output / 'reference.json')
    assets = [runner, probe, cache, args.quality_gate.resolve(), bundle / 'manifest.json', *engines.values(),
              *images, *[bundle / f'{n}.input.bin' for n in CASES]]
    # Include Python/shell benchmark orchestration as well as inference sources.
    assets += sorted((PROJECT / 'tools').glob('*.py')) + sorted((PROJECT / 'tools').glob('*.sh'))
    assets += [PROJECT / p for p in source_hashes()]
    before = {str(p): sha256(p) for p in assets}
    write_json(output / 'assets_before.json', before)
    for label, (root, _) in records.items():
        evidence = output / 'engines' / label
        evidence.mkdir(parents=True)
        for name in ('engine.json', 'ENGINE_COMPLETE.txt', 'command.json', 'build.log', 'layers.json'):
            shutil.copy2(root / name, evidence / name)
    print('[1/3] Check actual CUDA inputs for both engines', flush=True)
    checks = {}
    for label in ('fp32', 'fp16'):
        directory = output / 'input_checks' / label
        directory.mkdir(parents=True)
        checks[label] = input_gate(runner, engines[label], images, bundle, directory)
    write_json(output / 'input_checks.json', dict(passed=True, max_abs_difference=checks))
    plan = dict(version=1, order=list(ORDER), warmup=50, repeat=100, image_count=4,
        requests_per_round=400, tegrastats_interval_ms=100, preprocess_backend='cuda',
        cache_policy='warm_file_cache_decode_each_request',
        rounds=[dict(id=f'{i:02}_{p}', path=f'{i:02}_{p}', backend='cuda', precision=p)
                for i, p in enumerate(ORDER, 1)])
    write_json(output / 'plan.json', plan)
    print('[2/3] Record 4 x 400 requests; sudo is used only for board telemetry', flush=True)
    subprocess.run(['sudo', '-v'], check=True)
    for entry in plan['rounds']:
        directory = output / entry['path']
        directory.mkdir()
        (directory / 'telemetry_timezone.txt').write_text(datetime.now().astimezone().strftime('%z'))
        checked(['nvpmodel', '-q'], directory / 'power_before.txt')
        pid_file = directory / 'monitor.pid'
        with (directory / 'monitor_errors.txt').open('w') as errors:
            monitor = subprocess.Popen(['sudo', '-n', '/bin/sh', '-c',
                'umask 022; printf "%s\\n" "$$" > "$1"; shift; exec "$@"', 'monitor', str(pid_file),
                shutil.which('tegrastats'), '--interval', '100', '--logfile', str(directory / 'tegrastats.txt')],
                stdout=errors, stderr=errors)
            try:
                time.sleep(.5)
                require(monitor.poll() is None, 'Telemetry exited before inference')
                command = [str(runner), str(engines[entry['precision']]), str(directory / 'session'),
                           *map(str, images), '--preprocess', 'cuda', '--warmup', '50', '--repeat', '100', '--benchmark']
                write_json(directory / 'command.json', command)
                (directory / 'command.txt').write_text(json.dumps(command))
                (directory / 'start.txt').write_text(datetime.now(timezone.utc).isoformat())
                print(f'Running {entry["id"]}', flush=True)
                checked(command, directory / 'run.txt')
                (directory / 'end.txt').write_text(datetime.now(timezone.utc).isoformat())
                checked(['nvpmodel', '-q'], directory / 'power_after.txt')
            finally:
                if pid_file.is_file() and pid_file.read_text().strip().isdigit():
                    subprocess.run(['sudo', '-n', '/bin/kill', '-TERM', pid_file.read_text().strip()], check=False)
                else:
                    monitor.terminate()
                try:
                    monitor.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()
    after = {str(p): sha256(p) for p in assets}
    write_json(output / 'assets_after.json', after)
    require(before == after, 'Source, engine, runner or inputs changed during measurement')
    require(device_info(probe) == device, 'Device/runtime changed during measurement')
    write_json(output / 'artifact_sha256.json', {str(p.relative_to(output)): sha256(p)
        for p in sorted(output.rglob('*')) if p.is_file()})
    print('[3/3] Audit CSV timings, telemetry, power mode and measurement windows', flush=True)
    audit(argparse.Namespace(result=output))


def audit(args):
    from analyze_cuda_benchmark import analyze_round, local_path, stats
    root = args.result.resolve()
    artifacts = read_json(root / 'artifact_sha256.json')
    required = {'quality_gate.json', 'plan.json', 'assets_before.json', 'assets_after.json',
                'input_checks.json', 'device.json', 'CMakeCache.txt', 'reference.json'}
    require(required <= artifacts.keys(), 'Missing benchmark audit evidence')
    for name, digest in artifacts.items():
        require(sha256(local_path(root, name)) == digest, f'Benchmark artifact changed: {name}')
    require(read_json(root / 'assets_before.json') == read_json(root / 'assets_after.json'), 'Assets changed')
    gate, plan = read_json(root / 'quality_gate.json'), read_json(root / 'plan.json')
    assets = read_json(root / 'assets_before.json')
    device = read_json(root / 'device.json')
    require(device == gate['device'], 'Archived device differs from quality gate')
    validate_cache(device, (root / 'CMakeCache.txt').read_text())
    require(gate['full_quality_passed'] is True and read_json(root / 'input_checks.json')['passed'] is True,
            'Missing quality or actual input checks')
    for label in ('fp32', 'fp16'):
        deltas = read_json(root / 'input_checks.json')['max_abs_difference'][label]
        require(set(deltas) == set(CASES) and all(math.isfinite(v) and 0 <= v <= 1/255+1e-7 for v in deltas.values()),
                'Actual GPU input comparison failed')
    require(plan['order'] == list(ORDER) and plan['warmup'] == 50 and plan['repeat'] == 100
            and plan['requests_per_round'] == 400 and plan['preprocess_backend'] == 'cuda', 'Wrong precision ABBA plan')
    expected = [dict(id=f'{i:02}_{p}', path=f'{i:02}_{p}', backend='cuda', precision=p) for i, p in enumerate(ORDER, 1)]
    require(plan['rounds'] == expected, 'Wrong ABBA rounds')
    rounds, samples = [], []
    for entry in expected:
        _, engine = load_engine_record(root / 'engines' / entry['precision'] / 'engine.json')
        require(engine['engine_sha256'] == gate['engine_sha256'][entry['precision']]
                and engine['build_profile'] == PROFILES[entry['precision']]
                and engine['device'] == device and engine['onnx_sha256'] == gate['onnx_sha256'], 'Wrong quality engine')
        result, values, _ = analyze_round(root, entry, plan)
        command = read_json(root / entry['path'] / 'command.json')
        require(len(command) == 14 and command[-7:] == ['--preprocess', 'cuda', '--warmup', '50', '--repeat', '100', '--benchmark'], 'Wrong benchmark command')
        require(assets.get(command[0]) == gate['runner_sha256']
                and assets.get(command[1]) == engine['engine_sha256'], 'Command uses wrong runner or engine')
        reference = read_json(root / 'reference.json')
        require([Path(p).name for p in command[3:7]] == [n + '.png' for n in CASES]
                and all(assets.get(p) == c['image_sha256'] for p, c in zip(command[3:7], reference['cases'])), 'Command image hashes differ')
        result['precision'] = entry['precision']
        rounds.append(result)
        samples.append(values)
    require(all(r['power_mode'] == rounds[0]['power_mode'] for r in rounds), 'Power mode changed between rounds')
    require(all(a['measured_loop_end_unix_ns'] <= b['measured_loop_start_unix_ns'] for a, b in zip(rounds, rounds[1:])), 'Round order/clock changed')
    grouped = {}
    for label in ('fp32', 'fp16'):
        positions = [i for i, r in enumerate(rounds) if r['precision'] == label]
        loop = math.fsum(rounds[i]['measured_loop_ms'] for i in positions)
        grouped[label] = dict(requests=800, measured_loop_ms=loop, throughput_requests_per_second=800000 / loop,
            metrics={k: stats([v for i in positions for v in samples[i][k]]) for k in samples[0]})
    a, b = (grouped[p]['metrics']['request_ms']['mean_ms'] for p in ('fp32', 'fp16'))
    summary = dict(status='complete', performance_scope='four fixed images; CUDA preprocessing; sequential warm-cache requests including decode and C++ NMS (.25/.7/300)',
        quality_gate=gate, rounds=rounds, precisions=grouped,
        measured_environment=summarize_environment(rounds,'precision'),
        request_mean_reduction_percent=(a-b)/a*100,
        limitations=['Four rounds do not establish long-term stability or statistical significance.',
            'These are fixed-image request rates, not video FPS or full-dataset throughput.',
            'Full quality uses host NMS .001/.7/8400; the timing workload uses C++ NMS .25/.7/300.',
            'FP16 permits FP32 fallback; layer tensor types do not prove every accumulator precision.',
            'Telemetry timestamps have one-second resolution; boundary samples can lie outside the measured loop.'])
    write_json(root / 'performance_summary.json', summary)
    lines = ['# TensorRT FP32 / mixed FP16 — CUDA preprocessing', '', summary['performance_scope'], '',
             '| Precision | Mean request (ms) | P50 (ms) | P95 (ms) | Requests/s |', '|---|---:|---:|---:|---:|']
    for label, value in grouped.items():
        m = value['metrics']['request_ms']
        lines.append(f'| {label} | {m["mean_ms"]:.3f} | {m["p50_ms"]:.3f} | {m["p95_ms"]:.3f} | {value["throughput_requests_per_second"]:.3f} |')
    lines += environment_markdown(summary['measured_environment'])
    lines += ['', f'FP16 mean request reduction: {summary["request_mean_reduction_percent"]:+.3f}%.', '', *summary['limitations']]
    (root / 'performance_report.md').write_text('\n'.join(lines) + '\n')
    (root / 'PERFORMANCE_COMPLETE.txt').write_text('PASS: four monitored precision ABBA rounds audited; see report limitations.\n')
    print(f'PASS: {root / "performance_report.md"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare', help='Host: compare accepted full scores and bind a performance gate')
    p.add_argument('--fp32-scores', type=Path, required=True)
    p.add_argument('--fp16-scores', type=Path, required=True)
    p.add_argument('--max-ap-delta-pp', type=float, required=True)
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('run', help='Jetson: validate input tensors then collect FP32/FP16/FP16/FP32')
    p.add_argument('--fp32-engine', type=Path, required=True)
    p.add_argument('--fp16-engine', type=Path, required=True)
    p.add_argument('--quality-gate', type=Path, required=True)
    p.add_argument('--runner', type=Path, default=PROJECT / 'build-jetson/detect_images')
    p.add_argument('--device-probe', type=Path, default=PROJECT / 'build-jetson/cuda_device_info')
    p.add_argument('--bundle', type=Path, default=PROJECT / 'outputs/image_inputs')
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('audit', help='Host: audit a pulled raw measurement directory')
    p.add_argument('result', type=Path)
    args = parser.parse_args()
    try:
        if args.action == 'prepare':
            require(math.isfinite(args.max_ap_delta_pp) and args.max_ap_delta_pp >= 0, 'Invalid AP tolerance')
        {'prepare': prepare, 'run': collect, 'audit': audit}[args.action](args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
