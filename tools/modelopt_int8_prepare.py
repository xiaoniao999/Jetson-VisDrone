#!/usr/bin/env python3
"""Prepare fixed train calibration data and run pinned ModelOpt ONNX PTQ.

Host preparation only. No TensorRT Engine, quality or speed acceptance is implied.
All outputs use new directories; accepted models and historical evidence are read-only.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata as metadata
import json
from pathlib import Path
import shutil
import sys

from visdrone_contract import check_onnx, sha256, write_json

BASE_SHA = '0fa60b36521d04ca65b6647dcb12c760f0eb0656dd8f891f41ef9cc458122847'
SELECTION_SHA = '01d82211ad791bbf7615250d32f68258eacc9f81cf78bca287a831c1695fc0e4'


def require(value, message):
    if not value:
        raise ValueError(message)


def new_directory(path):
    path.mkdir(parents=True, exist_ok=False)
    return path


def versions():
    result = {}
    for name in ['nvidia-modelopt', 'onnx', 'onnxruntime-gpu', 'numpy',
                 'opencv-python', 'ultralytics', 'torch']:
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def tensor_from_image(image):
    import numpy as np
    from ultralytics.data.augment import LetterBox
    padded = LetterBox(new_shape=(640, 640), auto=False, center=True)(image=image)
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor / np.float32(255)


def prepare(args):
    import cv2
    import numpy as np
    require(sha256(args.selection) == SELECTION_SHA, 'Frozen train selection differs')
    require(sha256(args.model) == BASE_SHA, 'Accepted FP32 ONNX differs')
    check_onnx(args.model)
    require(versions()['opencv-python'] == '4.11.0.86', 'Use the accepted OpenCV version')
    require(versions()['ultralytics'] == '8.4.163', 'Use pinned LetterBox implementation')
    selected = json.loads(args.selection.read_text())
    records = selected['records']
    require(len(records) == 256 and selected['seed'] == 20261022, 'Expected fixed 256 train selection')
    require(len({r['image'] for r in records}) == 256, 'Repeated calibration image')
    output = new_directory(args.output)
    manifest = json.loads((args.bundle/'manifest.json').read_text())
    fixture_results = []
    for item in manifest['cases']:
        name = item['name']
        image_path = args.bundle/(name+'.png')
        input_path = args.bundle/(name+'.input.bin')
        require(sha256(image_path) == item['image_sha256'], 'Fixture image changed')
        require(sha256(input_path) == item['input_sha256'], 'Fixture input changed')
        image = cv2.imread(str(image_path))
        require(image is not None, 'Cannot decode fixture')
        tensor = tensor_from_image(image)
        frozen = np.fromfile(input_path, dtype='<f4').reshape(1, 3, 640, 640)
        error = float(np.max(np.abs(tensor-frozen)))
        different = int(np.count_nonzero(np.rint(tensor*255) != np.rint(frozen*255)))
        fixture_results.append(dict(name=name, max_abs_error=error, different_uint8_values=different))
        require(error <= 1e-7 and different == 0, 'Preprocessing does not reproduce frozen fixture: '+name)
    evaluation_hashes = set()
    evaluation_images = 0
    for split in ['val', 'test-dev']:
        images = sorted((args.assets/f'data/DET/VisDrone2019-DET-{split}/images').glob('*.jpg'))
        require(len(images) == {'val': 548, 'test-dev': 1610}[split], 'Evaluation image set is incomplete')
        evaluation_images += len(images)
        evaluation_hashes.update(sha256(p) for p in images)
    tensors = np.lib.format.open_memmap(output/'calibration.npy', mode='w+', dtype='<f4',
                                       shape=(256, 3, 640, 640))
    train = args.assets/'data/DET/VisDrone2019-DET-train'
    tensor_records = []
    for index, record in enumerate(records):
        image_path = train/'images'/record['image']
        annotation_path = train/'annotations'/record['annotation']
        require(sha256(image_path) == record['image_sha256'], 'Train image changed')
        require(sha256(annotation_path) == record['annotation_sha256'], 'Train annotation changed')
        require(record['image_sha256'] not in evaluation_hashes, 'Calibration/evaluation overlap')
        image = cv2.imread(str(image_path))
        require(image is not None and image.shape[:2] == (record['height'], record['width']),
                'Cannot decode train image or dimensions differ')
        tensors[index:index+1] = tensor_from_image(image)
        import hashlib
        digest = hashlib.sha256(tensors[index:index+1].tobytes()).hexdigest()
        tensor_records.append(dict(record, tensor_sha256=digest))
        if (index+1) % 32 == 0:
            print(f'Calibration tensors: {index+1}/256', flush=True)
    tensors.flush()
    del tensors
    report = dict(status='calibration_inputs_prepared_not_model_quantized',
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  split='train', count=256, seed=20261022,
                  selection_sha256=sha256(args.selection), base_onnx_sha256=sha256(args.model),
                  tensor_sha256=sha256(output/'calibration.npy'), shape=[256, 3, 640, 640],
                  records=tensor_records, class_object_counts=selected['class_object_counts'],
                  fixture_comparison=fixture_results, versions=versions(),
                  evaluation_disjoint_images_checked=evaluation_images,
                  evaluation_distinct_hashes=len(evaluation_hashes))
    write_json(output/'calibration.json', report)
    (output/'CALIBRATION_INPUTS_COMPLETE.txt').write_text('PASS: fixed train inputs and four frozen fixtures checked; no quantization yet.\n')
    print('CALIBRATION_INPUTS_COMPLETE: '+str(output), flush=True)


def inspect_graph(path):
    import numpy as np
    import onnx
    from onnx import numpy_helper
    identity = check_onnx(path)
    model = onnx.load(str(path))
    counts = Counter(node.op_type for node in model.graph.node)
    require(counts['QuantizeLinear'] > 0 and counts['DequantizeLinear'] > 0, 'No Q/DQ coverage')
    initializers = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    producers = {name: node for node in model.graph.node for name in node.output}
    entries = []
    for node in model.graph.node:
        if node.op_type not in ['QuantizeLinear', 'DequantizeLinear']:
            continue
        require(len(node.input) >= 3, 'Explicit zero-point missing')
        scale, zero = (initializers.get(name) for name in node.input[1:3])
        require(scale is not None and zero is not None, 'Nonconstant Q/DQ parameters')
        require(np.isfinite(scale).all() and np.all(scale > 0), 'Invalid quantization scale')
        require(zero.dtype == np.int8 and np.all(zero == 0), 'Expected symmetric signed INT8')
        axis = next((a.i for a in node.attribute if a.name == 'axis'), None)
        entries.append(dict(name=node.name, op=node.op_type, source=node.input[0],
                            scale_shape=list(scale.shape), scale_dtype=str(scale.dtype), axis=axis,
                            scale_min=float(np.min(scale)), scale_max=float(np.max(scale))))
    quantized_conv_weights = []
    for node in model.graph.node:
        if node.op_type != 'Conv':
            continue
        dq = producers.get(node.input[1])
        if dq is None or dq.op_type != 'DequantizeLinear':
            continue
        weight = initializers.get(dq.input[0])
        q = producers.get(dq.input[0])
        if weight is None and q is not None and q.op_type == 'QuantizeLinear':
            weight = initializers.get(q.input[0])
        require(weight is not None and weight.ndim == 4, 'Cannot audit quantized Conv weight')
        scale = initializers[dq.input[1]]
        axis = next((a.i for a in dq.attribute if a.name == 'axis'), 1)
        require(axis == 0 and scale.shape == (weight.shape[0],),
                'Expected per-output-channel Conv weight quantization')
        quantized_conv_weights.append(node.name)
    require(quantized_conv_weights, 'No quantized Conv weights found')
    return dict(identity=identity, opset={o.domain: o.version for o in model.opset_import},
                node_types=dict(counts), qdq=entries, engine_built=False,
                quantized_conv_weights=quantized_conv_weights,
                quality_accepted=False, performance_measured=False)


def restore_class_metadata(raw, base, output):
    """Restore descriptive class names only, preserving every graph byte."""
    import hashlib
    import onnx
    model = onnx.load(str(raw))
    source = onnx.load(str(base))
    names = {p.key: p.value for p in source.metadata_props}['names']
    current = {p.key: p.value for p in model.metadata_props}
    require('names' not in current or current['names'] == names, 'Quantizer changed class order')
    before = hashlib.sha256(model.graph.SerializeToString()).hexdigest()
    current['names'] = names
    onnx.helper.set_model_props(model, current)
    after = hashlib.sha256(model.graph.SerializeToString()).hexdigest()
    require(before == after, 'Metadata restoration changed the computation graph')
    onnx.checker.check_model(model)
    require(not output.exists(), 'Final artifact already exists')
    onnx.save(model, str(output))
    return dict(raw_modelopt_sha256=sha256(raw), final_sha256=sha256(output),
                graph_sha256_before=before, graph_sha256_after=after,
                restored_metadata_keys=['names'], computation_and_scales_changed=False)


def gpu_check(args):
    import numpy as np
    import onnxruntime as ort
    require(sha256(args.model) == BASE_SHA, 'Accepted FP32 ONNX differs')
    require(ort.__version__ == '1.24.4', 'ORT version differs')
    output = new_directory(args.output)
    ort.preload_dlls(directory='')
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.enable_profiling = True
    options.profile_file_prefix = str(output/'ort_gpu_profile')
    session = ort.InferenceSession(str(args.model), sess_options=options,
                                   providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    require('CUDAExecutionProvider' in session.get_providers(), 'CUDA session unavailable; refuse CPU fallback')
    manifest = json.loads((args.bundle/'manifest.json').read_text())
    case = next(c for c in manifest['cases'] if c['name'] == 'scene')
    path = args.bundle/'scene.input.bin'
    require(sha256(path) == case['input_sha256'], 'Frozen real input changed')
    tensor = np.fromfile(path, dtype='<f4').reshape(1, 3, 640, 640)
    raw = session.run(['output0'], {'images': tensor})[0]
    profile = Path(session.end_profiling())
    require(raw.shape == (1, 15, 8400) and raw.dtype == np.float32 and np.isfinite(raw).all(),
            'Invalid GPU model result')
    events = json.loads(profile.read_text())
    providers = Counter()
    operations = Counter()
    for event in events:
        details = event.get('args', {})
        provider = details.get('provider')
        if provider:
            providers[provider] += 1
            operations[(provider, details.get('op_name', 'unknown'))] += 1
    require(operations[('CUDAExecutionProvider', 'Conv')] > 0,
            'No actual CUDA Conv execution in ORT profile')
    np.save(output/'raw.npy', raw, allow_pickle=False)
    write_json(output/'gpu_check.json', dict(status='real_fp32_model_cuda_execution_verified',
               model_sha256=BASE_SHA, input_sha256=sha256(path), versions=versions(),
               providers=session.get_providers(), profiled_node_events_by_provider=dict(providers),
               profiled_ops=[dict(provider=p, op=op, events=n) for (p, op), n in sorted(operations.items())],
               profile_sha256=sha256(profile), raw_sha256=sha256(output/'raw.npy'),
               scope='Single actual host GPU correctness/capability run, not speed or Jetson acceptance'))
    print('HOST_GPU_MODEL_EXECUTION_VERIFIED: '+str(output), flush=True)


def quantize(args):
    import numpy as np
    import onnxruntime as ort
    require(versions()['nvidia-modelopt'] == '0.47.0', 'ModelOpt version differs')
    require(ort.__version__ == '1.24.4', 'ORT version differs')
    ort.preload_dlls(directory='')
    proof = json.loads(args.gpu_proof.read_text())
    require(proof.get('status') == 'real_fp32_model_cuda_execution_verified'
            and proof.get('model_sha256') == BASE_SHA
            and proof.get('versions', {}).get('onnxruntime-gpu') == '1.24.4',
            'A real host CUDA model execution proof is required')
    require(sha256(args.model) == BASE_SHA, 'Accepted FP32 ONNX differs')
    prepared = json.loads((args.prepared/'calibration.json').read_text())
    require((args.prepared/'CALIBRATION_INPUTS_COMPLETE.txt').is_file(), 'Input checks incomplete')
    require(prepared['tensor_sha256'] == sha256(args.prepared/'calibration.npy'), 'Calibration tensor changed')
    require(prepared['base_onnx_sha256'] == BASE_SHA and prepared['count'] == 256, 'Input identity differs')
    data = np.load(args.prepared/'calibration.npy', mmap_mode='r', allow_pickle=False)
    require(data.shape == (256, 3, 640, 640) and data.dtype == np.float32, 'Calibration shape/dtype differs')
    output = new_directory(args.output)
    # ModelOpt load/preprocessing can rewrite its input even when simplify=False.
    # Never expose the accepted artifact to the quantizer's write path.
    private_input = output/'input.fp32.onnx'
    shutil.copyfile(args.model, private_input)
    require(sha256(private_input) == BASE_SHA, 'Private input copy differs')
    from modelopt.onnx.quantization import quantize as modelopt_quantize
    from modelopt.onnx.quantization.calib_utils import CalibrationDataProvider
    reader = CalibrationDataProvider(str(private_input), data[:args.limit])
    # Track actual data passes without altering ModelOpt quantization or ORT sessions.
    original_next = reader.get_next
    consumed = []
    requested_indices = set()
    start_address = data.__array_interface__['data'][0]
    sample_bytes = 3*640*640*4
    def next_input():
        value = original_next()
        if value is not None:
            consumed.append(1)
            address = value['images'].__array_interface__['data'][0]
            index = (address-start_address)//sample_bytes
            require(0 <= index < args.limit and address == start_address+index*sample_bytes,
                    'Calibration reader no longer references the frozen input views')
            requested_indices.add(index)
            if len(consumed) % 16 == 0:
                print(f'ModelOpt calibration reader consumed {len(consumed)} batches (includes any setup pass)', flush=True)
        return value
    reader.get_next = next_input
    config = dict(quantize_mode='int8', calibration_method='entropy', calibration_eps=['cuda:0'],
                  high_precision_dtype='fp16', direct_io_types=False, opset=19,
                  autotune=False, calibrate_per_node=False, simplify=False,
                  passes=['concat_elimination'], keep_intermediate_files=True,
                  use_external_data_format=False, use_zero_point=False, dq_only=False,
                  target_dla=False, disable_mha_qdq=False, mha_accumulation_dtype='fp16')
    write_json(output/'configuration.json', dict(parameters=config, versions=versions(),
               count=args.limit, prepared_manifest_sha256=sha256(args.prepared/'calibration.json'),
               gpu_proof_sha256=sha256(args.gpu_proof),
               calibration_tensor_sha256=prepared['tensor_sha256'], base_onnx_sha256=BASE_SHA,
               scope='Host ModelOpt Q/DQ preparation; no Jetson acceptance'))
    sessions = []
    original_session = ort.InferenceSession
    class AuditedSession(original_session):
        """Profile only the first run of each session; do not change numerical options."""
        def __init__(self, path, sess_options=None, **kwargs):
            options = sess_options if sess_options is not None else ort.SessionOptions()
            options.enable_profiling = True
            options.profile_file_prefix = str(output/f'calibration_session_{len(sessions)}')
            super().__init__(path, sess_options=options, **kwargs)
            require('CUDAExecutionProvider' in self.get_providers(), 'ModelOpt session fell back to CPU')
            self.audit = dict(session=len(sessions), model=str(path) if isinstance(path, str) else 'bytes',
                              output_count=len(self.get_outputs()), providers=self.get_providers(),
                              first_execution_profile=None)
            sessions.append(self.audit)

        def run(self, *run_args, **run_kwargs):
            values = super().run(*run_args, **run_kwargs)
            if self.audit['first_execution_profile'] is None:
                profile = Path(self.end_profiling())
                operations = Counter()
                for event in json.loads(profile.read_text()):
                    details = event.get('args', {})
                    if details.get('provider'):
                        operations[(details['provider'], details.get('op_name', 'unknown'))] += 1
                self.audit.update(first_execution_profile=str(profile), profile_sha256=sha256(profile),
                    profiled_ops=[dict(provider=p, op=op, events=n) for (p, op), n in sorted(operations.items())])
                write_json(output/'session_audit.json', sessions)
            return values
    ort.InferenceSession = AuditedSession
    try:
        modelopt_quantize(onnx_path=str(private_input), calibration_data_reader=reader,
                          output_path=str(output/'model.raw_modelopt.onnx'), log_file=str(output/'modelopt.log'), **config)
    finally:
        ort.InferenceSession = original_session
        write_json(output/'session_audit.json', sessions)
        require(sha256(args.model) == BASE_SHA, 'Accepted source ONNX changed during quantization')
    require(any(s['output_count'] > 1 and any(op['provider'] == 'CUDAExecutionProvider'
                and op['op'] == 'Conv' for op in s.get('profiled_ops', [])) for s in sessions),
            'No CUDA Conv execution proof for a multi-output calibration session')
    restoration = restore_class_metadata(output/'model.raw_modelopt.onnx', args.model, output/'model.onnx')
    write_json(output/'metadata_restoration.json', restoration)
    inspection = inspect_graph(output/'model.onnx')
    require(requested_indices == set(range(args.limit)), 'Calibration did not consume all requested images')
    inspection.update(status='host_modelopt_qdq_prepared_board_validation_pending',
                      calibration_count=args.limit, reader_batches_consumed=len(consumed),
                      unique_calibration_indices=sorted(requested_indices),
                      calibration_session_audit_sha256=sha256(output/'session_audit.json'),
                      configuration_sha256=sha256(output/'configuration.json'))
    write_json(output/'inspection.json', inspection)
    marker = 'QDQ_COMPLETE.txt' if args.limit == 256 else 'SMALL_QDQ_CHECK_COMPLETE.txt'
    (output/marker).write_text('PASS: ModelOpt Q/DQ static checks; Jetson Engine/quality/performance pending.\n')
    print(marker+': '+str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--selection', type=Path, required=True)
    prep.add_argument('--assets', type=Path, required=True)
    prep.add_argument('--bundle', type=Path, required=True)
    prep.add_argument('--model', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    quant = sub.add_parser('quantize')
    quant.add_argument('--model', type=Path, required=True)
    quant.add_argument('--prepared', type=Path, required=True)
    quant.add_argument('--output', type=Path, required=True)
    quant.add_argument('--gpu-proof', type=Path, required=True)
    quant.add_argument('--limit', type=int, choices=[1, 256], default=256)
    gpu = sub.add_parser('gpu-check')
    gpu.add_argument('--model', type=Path, required=True)
    gpu.add_argument('--bundle', type=Path, required=True)
    gpu.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output_existed = args.output.exists()
    try:
        {'prepare': prepare, 'quantize': quantize, 'gpu-check': gpu_check}[args.command](args)
    except Exception as exc:
        if not output_existed and args.output.exists():
            write_json(args.output/'failure.json', dict(type=type(exc).__name__, message=str(exc)))
        raise


if __name__ == '__main__':
    main()
