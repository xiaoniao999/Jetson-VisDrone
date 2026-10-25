#!/usr/bin/env python3
"""Jetson native build and real-image raw smoke for a host ModelOpt package.

Standard library only. No shared source/Engine replacement, installs or clock changes.
This proves native build/load/inference only; full quality and speed remain separate.
"""
import argparse
from array import array
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def capture(command, log):
    with Path(log).open('w') as stream:
        subprocess.run(list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT, check=True)


def verify_package(package):
    require((package/'QDQ_COMPLETE.txt').is_file(), 'Full 256-image ModelOpt package required')
    inspection = read(package/'inspection.json')
    config = read(package/'configuration.json')
    require(inspection['status'] == 'host_modelopt_qdq_prepared_board_validation_pending'
            and inspection['calibration_count'] == config['count'] == 256,
            'Incorrect quantization scope')
    require(inspection['unique_calibration_indices'] == list(range(256)), 'Incomplete calibration coverage')
    require(inspection['identity']['onnx_sha256'] == sha(package/'model.onnx'), 'Q/DQ ONNX changed')
    require(inspection['configuration_sha256'] == sha(package/'configuration.json'), 'Config changed')
    require(inspection['calibration_session_audit_sha256'] == sha(package/'session_audit.json'),
            'Calibration GPU execution evidence changed')
    sessions = read(package/'session_audit.json')
    require(any(s.get('output_count', 0) > 1 and any(op['provider'] == 'CUDAExecutionProvider'
                and op['op'] == 'Conv' for op in s.get('profiled_ops', [])) for s in sessions),
            'No actual CUDA calibration execution evidence')
    require(config['versions']['nvidia-modelopt'] == '0.47.0'
            and config['parameters']['quantize_mode'] == 'int8'
            and config['parameters']['calibration_eps'] == ['cuda:0']
            and config['parameters']['autotune'] is False, 'Unexpected ModelOpt configuration')
    require(inspection['identity']['input'] == [1, 3, 640, 640]
            and inspection['identity']['output'] == [1, 15, 8400], 'Model interface differs')
    return inspection, config


def verify_sources(project, manifest):
    for name, digest in read(manifest).items():
        relative = Path(name)
        require(not relative.is_absolute() and '..' not in relative.parts, 'Unsafe source path')
        require(sha(project/relative) == digest, 'Accepted source differs: '+name)


def build(args):
    inspection, config = verify_package(args.package)
    verify_sources(args.project, args.sources)
    reference = args.project/'outputs/trt_fp16_20261019/engine/model.engine'
    accepted_sha = '561dc85a3f279875dcf8751236ed4c09bebba2f6b5d860daa54961e7fc07870b'
    require(sha(reference) == accepted_sha, 'FP16 reference identity differs')
    device = json.loads(subprocess.check_output([str(args.project/'build-jetson/cuda_device_info')], text=True))
    require(str(device['cuda_architecture']) == '87' and device['name'] == 'Orin', 'Not target Orin')
    args.output.mkdir(parents=True, exist_ok=False)
    capture(['/usr/bin/trtexec', '--help'], args.output/'trtexec_help.log')
    require('--stronglyTyped' in (args.output/'trtexec_help.log').read_text(), 'Strong typing unsupported')
    command = ['/usr/bin/trtexec', '--onnx='+str((args.package/'model.onnx').resolve()),
               '--saveEngine='+str((args.output/'model.engine').resolve()),
               '--stronglyTyped', '--noTF32', '--skipInference', '--profilingVerbosity=detailed',
               '--exportLayerInfo='+str((args.output/'layers.json').resolve()),
               '--memPoolSize=workspace:2048M']
    write(args.output/'command.json', command)
    capture(command, args.output/'build.log')
    layers = read(args.output/'layers.json')
    layers = layers['Layers'] if isinstance(layers, dict) else layers
    require(isinstance(layers, list) and layers, 'No Engine Inspector layers')
    int8_layers = []
    for layer in layers:
        formats = [t.get('Format/Datatype', '') for t in layer.get('Inputs', [])+layer.get('Outputs', [])]
        if any(re.search(r'\bint8\b', fmt, re.I) for fmt in formats):
            int8_layers.append(dict(name=layer.get('Name'), type=layer.get('LayerType'), formats=formats))
    require(int8_layers, 'No INT8 tensor-format evidence; refuse INT8 success label')
    int8_compute = [layer for layer in int8_layers if re.search(r'conv|gemm|matmul', str(layer['type']), re.I)]
    require(int8_compute, 'No INT8 Conv/GEMM tensor-format evidence; inspect before proceeding')
    require(sha(args.package/'model.onnx') == inspection['identity']['onnx_sha256'], 'ONNX changed during build')
    verify_sources(args.project, args.sources)
    require(sha(reference) == accepted_sha, 'Accepted FP16 Engine changed')
    record = dict(status='jetson_native_qdq_engine_built_quality_performance_pending',
                  version=1, engine_file='model.engine',
                  build_profile='explicit_int8_qdq_modelopt_fp16_fp32_io_no_tf32', tf32_enabled=False,
                  created_utc=datetime.now(timezone.utc).isoformat(), device=device,
                  engine_sha256=sha(args.output/'model.engine'),
                  qdq_onnx_sha256=sha(args.package/'model.onnx'),
                  onnx_sha256=sha(args.package/'model.onnx'), source_sha256=read(args.sources),
                  host_configuration_sha256=sha(args.package/'configuration.json'),
                  builder_caller_sha256=sha(Path(__file__)),
                  accepted_sources_sha256=sha(args.sources), reference_fp16_sha256=accepted_sha,
                  trtexec_sha256=sha(Path('/usr/bin/trtexec').resolve()), command=command,
                  inspector_int8_tensor_layers=int8_layers,
                  inspector_int8_compute_layers=int8_compute,
                  interpretation='INT8 tensor-format evidence; not every fused instruction or accumulator precision',
                  quality_accepted=False, performance_measured=False,
                  evidence_sha256={n: sha(args.output/n) for n in ['command.json', 'build.log', 'layers.json']})
    write(args.output/'engine.json', record)
    (args.output/'ENGINE_BUILT.txt').write_text('PASS: native Orin Engine built; smoke, full quality and speed pending.\n')
    (args.output/'ENGINE_COMPLETE.txt').write_text('PASS: native ModelOpt Q/DQ build only; full quality and speed pending.\n')


def smoke(args):
    record = read(args.engine/'engine.json')
    require((args.engine/'ENGINE_BUILT.txt').is_file(), 'Native build incomplete')
    require(record['engine_sha256'] == sha(args.engine/'model.engine'), 'Engine changed')
    verify_sources(args.project, args.sources)
    manifest = read(args.bundle/'manifest.json')
    cases = manifest['cases']
    require({c['name'] for c in cases} == {'scene', 'wide_odd', 'tall_odd', 'blank'}, 'Wrong fixture set')
    for item in cases:
        for extension, key in [('png', 'image_sha256'), ('input.bin', 'input_sha256')]:
            require(sha(args.bundle/(item['name']+'.'+extension)) == item[key], 'Fixture changed')
    args.output.mkdir(parents=True, exist_ok=False)
    runner = args.project/'build-jetson/detect_images'
    runner_sha = sha(runner)
    command = [runner, args.engine/'model.engine', args.output/'session',
               *[args.bundle/(c['name']+'.png') for c in cases], '--export-raw', '--preprocess', 'cuda',
               '--dump-input', '--warmup', '8', '--repeat', '1']
    write(args.output/'command.json', list(map(str, command)))
    capture(command, args.output/'runner.log')
    results = []
    for index, item in enumerate(cases):
        directory = args.output/'session'/f'{index:04d}'
        raw = array('f'); raw.frombytes((directory/'raw.bin').read_bytes())
        require(raw.itemsize == 4 and len(raw) == 15*8400 and all(map(math.isfinite, raw)), 'Invalid raw output')
        require(all(0 <= x <= 1 for x in raw[4*8400:]), 'Invalid class scores')
        actual = array('f'); actual.frombytes((directory/'input.bin').read_bytes())
        expected = array('f'); expected.frombytes((args.bundle/(item['name']+'.input.bin')).read_bytes())
        require(len(actual) == len(expected) == 3*640*640, 'Wrong input length')
        maximum = max(abs(a-b) for a, b in zip(actual, expected))
        require(maximum <= 1/255+1e-7, 'Preprocessing differs from accepted tolerance')
        metadata = read(directory/'raw.json')
        require(metadata['shape'] == [1, 15, 8400] and metadata['nms_applied'] is False, 'Wrong output contract')
        results.append(dict(name=item['name'], input_max_abs=maximum,
                            raw_sha256=sha(directory/'raw.bin'), input_sha256=sha(directory/'input.bin')))
    require(sha(runner) == runner_sha and sha(args.engine/'model.engine') == record['engine_sha256'],
            'Runner or Engine changed during smoke')
    verify_sources(args.project, args.sources)
    write(args.output/'smoke.json', dict(status='jetson_native_load_and_four_fixed_inputs_passed',
          engine_sha256=record['engine_sha256'], runner_sha256=runner_sha, cases=results,
          quality_accepted=False, performance_measured=False))
    (args.output/'SMOKE_INFERENCE_COMPLETE.txt').write_text('PASS: Orin Engine load/inference and raw/input contracts; full quality and performance pending.\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['build', 'smoke']:
        command = sub.add_parser(name)
        command.add_argument('--project', type=Path, required=True)
        command.add_argument('--sources', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        if name == 'build':
            command.add_argument('--package', type=Path, required=True)
        else:
            command.add_argument('--engine', type=Path, required=True)
            command.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    (build if args.command == 'build' else smoke)(args)


if __name__ == '__main__':
    main()
