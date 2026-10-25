#!/usr/bin/env python3
"""Prepare a fixed DET job and export TensorRT raw outputs on Jetson.

The build/run commands use only Python's standard library. Scoring, shared NMS
and comparison run separately on the host. No downloads or SSH are performed.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import re
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from visdrone_contract import PROJECT, CLASSES, sha256, write_json

COUNTS = {'val': 548, 'test-dev': 1610}
RAW_BYTES = 15 * 8400 * 4
INPUT_BYTES = 3 * 640 * 640 * 4


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def new_output(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def safe_name(value, suffix):
    require(isinstance(value, str) and value and Path(value).name == value
            and Path(value).suffix == suffix and not any(c in value for c in '\r\n\\'),
            'Invalid manifest filename')
    return value


def geometry(width, height):
    scale = min(640 / width, 640 / height)
    rw, rh = round(width * scale), round(height * scale)
    require(rw > 0 and rh > 0, 'Unsupported image aspect ratio')
    left, top = (640 - rw) // 2, (640 - rh) // 2
    return dict(width=width, height=height, scale=scale, resized=[rw, rh],
                padding=[left, top, 640 - rw - left, 640 - rh - top])


def select_records(records, limit=None):
    """Smoke covers every available image geometry first, then spread-out scenes.

    Return original file order. A small limit may not cover every geometry;
    eight covers all 3 val / 6 test-dev geometries in the pinned datasets.
    """
    if limit is None:
        return records
    require(0 < limit <= len(records), 'Invalid subset size')
    selected, dimensions = set(), set()
    for index, record in enumerate(records):
        pair = (record['width'], record['height'])
        if pair not in dimensions:
            selected.add(index)
            dimensions.add(pair)
            if len(selected) == limit:
                break
    if len(selected) < limit:
        spread = [round(i * (len(records) - 1) / max(1, limit - 1)) for i in range(limit)]
        for index in spread + list(range(len(records))):
            selected.add(index)
            if len(selected) == limit:
                break
    return [records[index] for index in sorted(selected)]


def source_hashes():
    paths = [PROJECT / 'CMakeLists.txt']
    for folder, pattern in (('src', '*.*'), ('runtime', '*.*'), ('include/jetson_visdrone', '*.hpp')):
        paths += sorted((PROJECT / folder).glob(pattern))
    paths += [PROJECT / 'tools' / name for name in (
        'trt_quality.py', 'score_trt_quality.py', 'evaluate_visdrone.py',
        'visdrone_contract.py', 'visdrone_metrics.py', 'visdrone_official_metrics.py',
        'score_visdrone_official.py', 'compare_visdrone_quality.py')]
    return {str(p.relative_to(PROJECT)): sha256(p) for p in paths if p.is_file()}


def validate_job(path):
    job = read_json(path)
    count = COUNTS.get(job.get('split'))
    require(job.get('version') == 1 and count is not None and job.get('image_count') == count
            and len(job.get('records', [])) == count, 'Job must contain a complete DET split')
    names = set()
    for record in job['records']:
        name = safe_name(record['image'], '.jpg')
        annotation = safe_name(record['annotation'], '.txt')
        require(Path(name).stem == Path(annotation).stem and name not in names, 'Duplicate or mismatched names')
        names.add(name)
        require(all(type(record[k]) is int and record[k] > 0 for k in ('width', 'height')),
                'Invalid image dimensions')
        for key in ('image_sha256', 'annotation_sha256'):
            digest = record[key]
            require(isinstance(digest, str) and len(digest) == 64
                    and all(c in '0123456789abcdef' for c in digest), 'Invalid input digest')
    require([r['image'] for r in job['records']] == sorted(names), 'Job images must be sorted')
    require(job['model_contract']['input'] == [1, 3, 640, 640]
            and job['model_contract']['output'] == [1, 15, 8400]
            and job['model_contract']['class_names'] == list(CLASSES)
            and job['head'] == 'raw_one_to_many_external_class_aware_nms', 'Wrong model contract')
    require(job['confidence'] == 0.001 and job['nms_iou'] == 0.7
            and job['max_detections'] == 8400, 'Job differs from the fixed baseline candidate settings')
    return job


def verify_sources(expected):
    require(source_hashes() == expected, 'Source differs from the prepared job; prepare a new job and rebuild')


def prepare(args):
    # Host-only imports: the board does not need NumPy, Pillow, ORT or PyTorch.
    from PIL import Image
    from score_visdrone_official import load_source_run
    source = load_source_run(args.reference_export, args.assets)
    settings = source['settings']
    records = []
    for record in source['records']:
        image = source['dataset'] / 'images' / record['image']
        annotation = source['dataset'] / 'annotations' / record['annotation']
        require(sha256(image) == record['image_sha256'] and sha256(annotation) == record['annotation_sha256'],
                f'Original inputs differ: {image.name}')
        with Image.open(image) as pixels:
            require(pixels.size == (record['width'], record['height']), 'Image header dimensions differ')
        records.append({k: record[k] for k in ('image', 'annotation', 'width', 'height',
                                               'image_sha256', 'annotation_sha256')})
    job = dict(version=1, created_utc=datetime.now(timezone.utc).isoformat(), split=settings['split'],
               image_count=len(records), records=records, model_contract=settings['contract'],
               head=settings['head'], confidence=settings['confidence'], nms_iou=settings['nms_iou'],
               max_detections=settings['max_detections'], source_sha256=source_hashes(),
               reference_run_sha256=sha256(source['source_run'] / 'run.json'),
               reference_manifest_sha256=sha256(source['source_run'] / 'images.jsonl'))
    output = new_output(args.output)
    write_json(output / 'job.json', job)
    validate_job(output / 'job.json')
    (output / 'images.txt').write_text(''.join(r['image'] + '\n' for r in records))
    (output / 'JOB_READY.txt').write_text('PASS: exact full-split source image/GT hashes verified.\n')
    print(f'Prepared {len(records)} images: {output / "job.json"}')
    return output


def capture(command, log):
    with Path(log).open('w') as stream:
        subprocess.run([str(x) for x in command], stdout=stream, stderr=subprocess.STDOUT, check=True)


def device_info(probe):
    result = json.loads(subprocess.check_output([str(Path(probe).resolve())], text=True))
    require(result.get('cuda_architecture') and result.get('name'), 'Invalid CUDA device probe')
    return result


def layer_summary(path):
    value = read_json(path)
    layers = value.get('Layers') if isinstance(value, dict) else value
    require(isinstance(layers, list) and layers and all(isinstance(x, dict) for x in layers),
            'Missing detailed engine layers')
    formats, precisions = {}, {}
    for layer in layers:
        for tensor in layer.get('Inputs', []) + layer.get('Outputs', []):
            if 'Format/Datatype' in tensor:
                fmt = tensor['Format/Datatype']
                formats[fmt] = formats.get(fmt, 0) + 1
        if 'Precision' in layer:
            precision = str(layer['Precision'])
            precisions[precision] = precisions.get(precision, 0) + 1
    require(formats, 'Engine inspection lacks tensor format/datatype details')
    return dict(layer_count=len(layers), tensor_format_occurrences=formats,
                reported_layer_precisions=precisions,
                interpretation='Tensor formats and explicitly reported precisions; not a claim about every fused instruction or accumulator.')


def build(args):
    job = validate_job(args.job)
    verify_sources(job['source_sha256'])
    onnx = args.onnx.resolve()
    require(sha256(onnx) == job['model_contract']['onnx_sha256'], 'ONNX differs from CPU baseline')
    device = device_info(args.device_probe)
    builder_hash = sha256(args.trtexec.resolve())
    precision = getattr(args, 'precision', 'fp32')
    require(precision in ('fp32', 'fp16'), 'Unsupported build precision')
    output = new_output(args.output)
    engine, layers = output / 'model.engine', output / 'layers.json'
    command = [str(args.trtexec.resolve()), f'--onnx={onnx}', f'--saveEngine={engine}',
               '--noTF32', '--profilingVerbosity=detailed', '--skipInference',
               f'--exportLayerInfo={layers}']
    # Keep the executor's FP32 linear binding contract. FP16 is permission for
    # internal half tactics, with FP32 fallback; it is not an all-half claim.
    if precision == 'fp16':
        command += ['--fp16', '--inputIOFormats=fp32:chw', '--outputIOFormats=fp32:chw']
    write_json(output / 'command.json', command)
    capture(command, output / 'build.log')
    info = layer_summary(layers)
    require(engine.is_file() and engine.stat().st_size > 0, 'TensorRT did not save an engine')
    require(sha256(onnx) == job['model_contract']['onnx_sha256'], 'ONNX changed during build')
    require(sha256(args.trtexec.resolve()) == builder_hash and device_info(args.device_probe) == device,
            'TensorRT builder or device changed during build')
    verify_sources(job['source_sha256'])
    record = dict(version=1, engine_file='model.engine', engine_sha256=sha256(engine),
                  onnx_sha256=sha256(onnx), device=device, command=command,
                  trtexec_sha256=builder_hash,
                  build_profile='fp16_mixed_fp32_io_no_tf32' if precision == 'fp16' else 'fp32_io_no_tf32',
                  tf32_enabled=False,
                  inspection=info, source_sha256=job['source_sha256'],
                  evidence_sha256={name: sha256(output / name) for name in ('command.json', 'build.log', 'layers.json')})
    validate_build_profile(record)
    write_json(output / 'engine.json', record)
    (output / 'ENGINE_COMPLETE.txt').write_text(f'PASS: {record["build_profile"]}; controlled source ONNX; detailed layer information retained.\n')
    print(f'Built and recorded engine: {output / "engine.json"}')
    return output


def validate_build_profile(record):
    profile, command = record['build_profile'], record['command']
    require(profile in ('fp32_io_no_tf32', 'fp16_mixed_fp32_io_no_tf32')
            and record['tf32_enabled'] is False, 'Unrecognized controlled precision profile')
    require('--noTF32' in command and '--profilingVerbosity=detailed' in command,
            'Missing precision/build flags')
    require(not any(flag.split('=')[0] in ('--best', '--stronglyTyped', '--bf16', '--int8', '--fp8',
                    '--int4', '--layerPrecisions', '--layerOutputTypes', '--precisionConstraints')
                    for flag in command), 'Unexpected precision flags')
    fp16 = profile == 'fp16_mixed_fp32_io_no_tf32'
    require(('--fp16' in command) == fp16, 'FP16 flag differs from recorded profile')
    for option in ('--inputIOFormats', '--outputIOFormats'):
        flags = [flag for flag in command if flag.startswith(option + '=')]
        require(flags == [option + '=fp32:chw'] if fp16 else flags in ([], [option + '=fp32:chw']),
                'FP32 linear I/O flags are required')
    has_half = any(re.search(r'\b(?:Half|FP16)\b', fmt, re.I)
                   for fmt in record['inspection']['tensor_format_occurrences'])
    require(has_half == fp16, 'Detailed tensor formats do not match the requested FP16/FP32 profile')


def load_engine_record(path):
    root = Path(path).resolve().parent
    record = read_json(path)
    require((root / 'ENGINE_COMPLETE.txt').is_file() and record['engine_file'] == 'model.engine',
            'A completed controlled engine build is required')
    require(set(record['evidence_sha256']) == {'command.json', 'build.log', 'layers.json'}, 'Missing engine evidence')
    for name, digest in record['evidence_sha256'].items():
        require(sha256(root / name) == digest, f'Engine evidence changed: {name}')
    require(read_json(root / 'command.json') == record['command']
            and layer_summary(root / 'layers.json') == record['inspection'], 'Engine inspection or command differs')
    validate_build_profile(record)
    return root, record


def validate_smoke_gate(gate, expected):
    require(gate.get('version') == 1 and gate.get('scope') == 'smoke_subset'
            and gate.get('input_comparison_passed') is True and gate.get('image_count', 0) >= 4,
            'Full export requires a host-validated smoke gate with at least four input tensors')
    for key, value in expected.items():
        require(gate.get(key) == value, f'Smoke gate differs: {key}')


def validate_session(session, records, backend, dumped):
    summary = read_json(session / 'summary.json')
    require(summary.get('output_policy') == 'raw_outputs_for_quality'
            and summary.get('benchmark_mode') is False and summary.get('executor_load_count') == 1
            and summary.get('host_memory') == 'pinned' and summary.get('repeat') == 1
            and summary.get('preprocess_backend') == backend
            and summary.get('image_count') == summary.get('measured_requests') == len(records),
            'Runner summary differs from the raw export job')
    directories = {p.name for p in session.iterdir() if p.is_dir()}
    require(directories == {f'{i:04d}' for i in range(len(records))}, 'Missing/extra raw request directories')
    with (session / 'timings.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(records), 'Timing row count differs')
    saved = []
    for index, (record, timing) in enumerate(zip(records, rows)):
        require([int(timing[k]) for k in ('request_index', 'repeat_index', 'image_index')] == [index, 0, index]
                and Path(timing['image_path']).name == record['image'], 'Runner image order differs')
        for key, value in timing.items():
            if key.endswith('_ms'):
                require(math.isfinite(float(value)) and float(value) >= 0, 'Invalid timing value')
        directory = session / f'{index:04d}'
        metadata = read_json(directory / 'raw.json')
        require(metadata == dict(geometry(record['width'], record['height']), dtype='float32_le',
                                 shape=[1, 15, 8400], nms_applied=False), 'Raw shape or letterbox metadata differs')
        require((directory / 'raw.bin').stat().st_size == RAW_BYTES, 'Raw output byte count differs')
        result = dict(record, request_index=index, raw_sha256=sha256(directory / 'raw.bin'),
                      raw_metadata_sha256=sha256(directory / 'raw.json'))
        if dumped:
            require((directory / 'input.bin').stat().st_size == INPUT_BYTES, 'Diagnostic input byte count differs')
            result['input_sha256'] = sha256(directory / 'input.bin')
        saved.append(result)
    return saved


def export(args):
    job = validate_job(args.job)
    verify_sources(job['source_sha256'])
    engine_root, engine = load_engine_record(args.engine_record)
    require(engine['onnx_sha256'] == job['model_contract']['onnx_sha256']
            and engine['source_sha256'] == job['source_sha256'], 'Engine/job source or model differs')
    model = engine_root / engine['engine_file']
    require(sha256(model) == engine['engine_sha256'], 'Engine hash differs')
    device = device_info(args.device_probe)
    require(device == engine['device'], 'Engine build/run device differs')
    runner = args.runner.resolve()
    runner_hash = sha256(runner)
    identity = dict(job_sha256=sha256(args.job), engine_sha256=engine['engine_sha256'],
                    runner_sha256=runner_hash, preprocess_backend=args.preprocess,
                    source_sha256=job['source_sha256'])
    if args.limit is None:
        require(args.smoke_gate is not None, 'Full export requires --smoke-gate from host scoring')
        validate_smoke_gate(read_json(args.smoke_gate), identity)
    else:
        require(4 <= args.limit <= min(16, job['image_count']), '--limit must be 4..16 for the smoke gate')
    records = select_records(job['records'], args.limit)
    image_paths = [args.images.resolve() / r['image'] for r in records]
    for record, image in zip(records, image_paths):
        require(sha256(image) == record['image_sha256'], f'Image differs: {image.name}')
    cache = runner.parent / 'CMakeCache.txt'
    require(cache.is_file(), 'Keep the runner alongside its CMakeCache.txt')
    cache_text = cache.read_text()
    require('CMAKE_BUILD_TYPE:STRING=Release' in cache_text, 'Runner must use a Release CMake build')
    if args.preprocess == 'cuda':
        require('JETSON_VISDRONE_CUDA_PREPROCESS:BOOL=ON' in cache_text, 'CUDA preprocessing not configured')
        require(f'CMAKE_CUDA_ARCHITECTURES:STRING={device["cuda_architecture"]}\n' in cache_text,
                'CUDA compile architecture differs from the probed device')
    output = new_output(args.output)
    (output / 'engine_evidence').mkdir()
    for name in ('engine.json', 'ENGINE_COMPLETE.txt', 'command.json', 'build.log', 'layers.json'):
        shutil.copyfile(engine_root / name, output / 'engine_evidence' / name)
    shutil.copyfile(args.job, output / 'job.json')
    shutil.copyfile(cache, output / 'CMakeCache.txt')
    if args.smoke_gate:
        shutil.copyfile(args.smoke_gate, output / 'smoke_gate.json')
    command = [str(runner), str(model), str(output / 'session'), *map(str, image_paths),
               '--export-raw', '--preprocess', args.preprocess, '--warmup', '8', '--repeat', '1']
    if args.limit is not None:
        command.append('--dump-input')
    run = dict(version=1, scope='full_split' if args.limit is None else 'smoke_subset',
               split=job['split'], image_count=len(records), device=device, engine=engine,
               command=command, input_dumped=args.limit is not None, identity=identity,
               subset_selection='all_geometries_then_spread_in_original_order_v1',
               cmake_cache_sha256=sha256(cache), runtime='TensorRT C++ persistent Executor',
               versions={'python': platform.python_version(), 'platform': platform.platform()})
    require(sha256(output / 'job.json') == identity['job_sha256']
            and sha256(output / 'CMakeCache.txt') == run['cmake_cache_sha256'], 'Copied job/build record differs')
    write_json(output / 'run.json', run)
    print(f'Exporting {len(records)} raw outputs to {output}', flush=True)
    started = time.monotonic()
    capture(command, output / 'runner.log')
    saved = validate_session(output / 'session', records, args.preprocess, args.limit is not None)
    for record, image in zip(records, image_paths):
        require(sha256(image) == record['image_sha256'], 'Image changed during export')
    require(sha256(model) == engine['engine_sha256'] and sha256(runner) == runner_hash
            and sha256(cache) == run['cmake_cache_sha256'] and sha256(args.job) == identity['job_sha256'],
            'Model, binary, build configuration or job changed during export')
    verify_sources(job['source_sha256'])
    load_engine_record(args.engine_record)
    load_engine_record(output / 'engine_evidence/engine.json')
    run['elapsed_seconds'] = time.monotonic() - started
    run['evidence_sha256'] = {name: sha256(output / name) for name in (
        'runner.log', 'job.json', 'CMakeCache.txt', 'session/summary.json', 'session/timings.csv')}
    with (output / 'images.jsonl').open('w') as stream:
        for record in saved:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
    run['evidence_sha256']['images.jsonl'] = sha256(output / 'images.jsonl')
    write_json(output / 'run.json', run)
    marker = 'EXPORT_COMPLETE.txt' if args.limit is None else 'SMOKE_EXPORT_COMPLETE.txt'
    (output / marker).write_text(f'PASS: {run["scope"]} raw TensorRT export; NOT a scored quality result or benchmark.\n')
    print(f'PASS: {output / marker}')
    return output


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare', help='Host: freeze a full-split job from the existing ONNX prediction export')
    p.add_argument('--reference-export', type=Path, required=True)
    p.add_argument('--assets', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('build', help='Jetson: build a recorded FP32 or mixed FP16 engine, with FP32 I/O and noTF32')
    p.add_argument('--precision', choices=('fp32', 'fp16'), default='fp32')
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--onnx', type=Path, required=True)
    p.add_argument('--trtexec', type=Path, required=True)
    p.add_argument('--device-probe', type=Path, default=PROJECT / 'build-jetson/cuda_device_info')
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('run', help='Jetson: persistent-session raw export; full runs require a smoke gate')
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--engine-record', type=Path, required=True)
    p.add_argument('--runner', type=Path, default=PROJECT / 'build-jetson/detect_images')
    p.add_argument('--device-probe', type=Path, default=PROJECT / 'build-jetson/cuda_device_info')
    p.add_argument('--preprocess', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--limit', type=int)
    p.add_argument('--smoke-gate', type=Path)
    p.add_argument('--output', type=Path, required=True)
    return result


def main():
    args = parser().parse_args()
    try:
        {'prepare': prepare, 'build': build, 'run': export}[args.action](args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
