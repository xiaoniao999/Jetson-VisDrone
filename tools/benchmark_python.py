#!/usr/bin/env python3
"""Timing adapter for the existing Ultralytics YOLO.predict Python workflow.

No new detector, preprocessing or NMS implementation. Production CLI requires
CUDA; CPU use is limited to an explicit internal numerical regression test.
"""
import argparse
import ast
import csv
from datetime import datetime, timezone
import importlib.metadata
from pathlib import Path
import platform
import sys
import time

from analyze_cuda_benchmark import stats
from compare_image_detection import compare_detections, read_floats, INPUT_ATOL
from trt_quality import geometry, new_output, read_json, require
from visdrone_contract import WEIGHTS_SHA256, check_names, sha256, write_json

COLUMNS = ('request_index', 'repeat_index', 'image_index', 'image_path',
           'decode_ms', 'predict_and_cpu_results_ms', 'request_ms')
OPTIONS = dict(imgsz=640, rect=False, batch=1, conf=.25, iou=.7, max_det=300,
               quantize=32, nms=None, agnostic_nms=False, augment=False,
               save=False, save_txt=False, save_crop=False, show=False, verbose=False,
               stream=False, compile=False, embed=None, classes=None, visualize=False)


def dependencies(require_cuda=True):
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != 'torch':
            raise
        raise RuntimeError(f'{sys.executable} (Python {platform.python_version()}) has no PyTorch. '
            'Inspect existing environments with tools/inspect_jetson_python.py; '
            'set JETSON_PYTHON to an existing GPU environment or select a JetPack-compatible installation.') from error
    import cv2
    import ultralytics
    require(ultralytics.__version__ == '8.4.163', 'Use ultralytics==8.4.163 to match the frozen model contract')
    available = torch.cuda.is_available()
    require(available or not require_cuda, 'PyTorch cannot use CUDA; use a JetPack-compatible GPU PyTorch build')
    return dict(python=platform.python_version(), torch=torch.__version__,
        torchvision=importlib.metadata.version('torchvision'), ultralytics=ultralytics.__version__,
        opencv=cv2.__version__, torch_cuda=torch.version.cuda, cuda_available=available,
        device_name=torch.cuda.get_device_name(0) if available else 'CPU regression only',
        cuda_architecture=''.join(map(str, torch.cuda.get_device_capability(0))) if available else None)


def source_record(path):
    tree = ast.parse(path.read_text())
    function = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_yolo'), None)
    require(function is not None and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr == 'predict' for n in ast.walk(function)), 'Expected the existing run_yolo / model.predict source')
    return dict(path=str(path.resolve()), sha256=sha256(path),
        reused_core='ultralytics.YOLO.predict, as called by upstream run_yolo',
        adaptation='benchmark caller replaces saving/drawing wrapper; original asset source is unchanged')


class Pipeline:
    def __init__(self, weights, upstream, device='cuda:0', require_cuda=True):
        self.versions = dependencies(require_cuda)
        require(sha256(weights) == WEIGHTS_SHA256, 'Checkpoint differs from the trusted exported model')
        self.upstream = source_record(upstream)
        import cv2
        import numpy as np
        import torch
        from ultralytics import YOLO
        self.cv2, self.np, self.torch, self.device = cv2, np, torch, device
        cv2.setNumThreads(4)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        started = time.perf_counter_ns()
        self.model = YOLO(str(weights), task='detect')
        check_names(self.model.names)
        require(getattr(self.model.model, 'end2end', False) is False, 'Expected the pinned raw one-to-many head')
        self.model.predict(np.full((640, 640, 3), 114, np.uint8), device=device, **OPTIONS)
        self.sync()
        backend = self.model.predictor.model
        require(type(backend.backend).__name__ == 'PyTorchBackend' and not backend.fp16 and not backend.end2end,
                'Python backend must be FP32 PyTorch with external NMS')
        require(not device.startswith('cuda') or backend.device.type == 'cuda', 'Python model fell back to CPU')
        self.setup_ms = (time.perf_counter_ns() - started) / 1e6
        self.settings = dict(implementation='python_pytorch', prediction_options=OPTIONS,
            versions=self.versions, upstream_source=self.upstream, weights_sha256=sha256(weights),
            cpu_threads=4, opencv_threads=cv2.getNumThreads(), tf32_enabled=False,
            cudnn_benchmark=False, setup_ms=self.setup_ms,
            host_memory='library_managed', output_location='CPU xyxy, score and class arrays',
            stage_scope='OpenCV decode; YOLO.predict includes library GPU preprocessing, inference, GPU NMS and CPU result copy')

    def sync(self):
        if self.device.startswith('cuda'):
            self.torch.cuda.synchronize(0)

    def process(self, path, capture=False):
        self.sync()
        started = time.perf_counter_ns()
        image = self.cv2.imread(str(path), self.cv2.IMREAD_COLOR)
        require(image is not None, f'Cannot decode {path}')
        decoded = time.perf_counter_ns()
        original = self.model.predictor.preprocess
        original_postprocess = self.model.predictor.postprocess
        captured = []
        if capture:
            self.last_raw_prediction = None
            def preprocess(images):
                tensor = original(images)
                require(list(tensor.shape) == [1, 3, 640, 640] and tensor.dtype == self.torch.float32,
                        'Actual Python input shape/dtype differs')
                captured.append(tensor.detach().cpu().numpy().copy())
                return tensor
            def postprocess(predictions, *args, **kwargs):
                raw = predictions[0] if isinstance(predictions, (tuple, list)) else predictions
                require(list(raw.shape) == [1, 15, 8400], 'Expected the frozen raw one-to-many head')
                # Capture before library NMS mutates its prediction view. This
                # path is only used for correctness evidence, never measurement.
                self.last_raw_prediction = raw.detach().cpu().numpy().copy()
                return original_postprocess(predictions, *args, **kwargs)
            self.model.predictor.preprocess = preprocess
            self.model.predictor.postprocess = postprocess
        try:
            result = self.model.predict(image, device=self.device, **OPTIONS)[0]
            require(not self.device.startswith('cuda') or result.boxes.data.device.type == 'cuda',
                    'Python results unexpectedly fell back to CPU before the explicit CPU copy')
            boxes = result.boxes.data.detach().cpu().numpy().copy()
            self.sync()
        finally:
            if capture:
                self.model.predictor.preprocess = original
                self.model.predictor.postprocess = original_postprocess
        ended = time.perf_counter_ns()
        require(boxes.ndim == 2 and boxes.shape[1] == 6 and self.np.isfinite(boxes).all(), 'Invalid Python CPU results')
        # Only the smoke path serializes detections; normal timing includes the
        # CPU array above, matching the C++ CPU-resident output boundary.
        detection = None
        if capture:
            h, w = image.shape[:2]
            detection = dict(geometry(w, h), detections=[dict(class_id=int(b[5]),
                confidence=float(b[4]), box=[float(x) for x in b[:4]]) for b in boxes])
        return dict(decode_ms=(decoded-started)/1e6, predict_and_cpu_results_ms=(ended-decoded)/1e6,
                    request_ms=(ended-started)/1e6), detection, captured[0] if capture else None


def smoke(pipeline, bundle, output):
    manifest = read_json(bundle / 'manifest.json')
    checks = []
    for item in manifest['cases']:
        name = item['name']
        _, detection, tensor = pipeline.process(bundle / f'{name}.png', capture=True)
        directory = output / name
        directory.mkdir()
        # Preserve the failed case too; previously an exception discarded the
        # very detections needed to diagnose a count or matching difference.
        tensor.astype('<f4').tofile(directory / 'input.bin')
        write_json(directory / 'detections.json', detection)
        raw = getattr(pipeline, 'last_raw_prediction', None)
        if raw is not None:
            pipeline.np.save(directory / 'raw.npy', raw)
        require(pipeline.np.isfinite(tensor).all(), 'Nonfinite actual Python input')
        expected = pipeline.np.asarray(read_floats(bundle / f'{name}.input.bin')).reshape(1, 3, 640, 640)
        maximum = float(pipeline.np.max(pipeline.np.abs(tensor - expected)))
        require(maximum <= INPUT_ATOL, f'{name}: actual Python input differs, max_abs_error={maximum}')
        try:
            compare_detections(item['reference'], detection)  # Existing, unchanged tolerance and matching.
        except ValueError as error:
            write_json(output / 'correctness.json', dict(passed=False, failed_case=name,
                error=str(error), checks=checks, settings=pipeline.settings))
            raise ValueError(f'{name}: {error}; actual input/detections preserved in {directory}') from error
        checks.append(dict(name=name, max_abs_error=maximum, detection_count=len(detection['detections'])))
    write_json(output / 'correctness.json', dict(passed=True, checks=checks, settings=pipeline.settings))
    (output / 'SMOKE_COMPLETE.txt').write_text('PASS: actual Python inputs and detections match the fixed four-image reference.\n')


def measure(pipeline, images, warmup, repeat, output):
    for i in range(warmup):
        pipeline.process(images[i % len(images)])
    pipeline.sync()
    rows = []
    epoch_start = time.time_ns()
    started = time.perf_counter_ns()
    for repetition in range(repeat):
        for index, image in enumerate(images):
            metrics, _, _ = pipeline.process(image)
            rows.append(dict(request_index=len(rows), repeat_index=repetition, image_index=index,
                             image_path=str(image), **metrics))
    elapsed = (time.perf_counter_ns() - started) / 1e6
    epoch_end = time.time_ns()
    with (output / 'timings.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(pipeline.settings, version=1, executor_load_count=1, benchmark_mode=True,
        output_policy='timing_only', warmup_iterations=warmup, repeat=repeat, image_count=len(images),
        measured_requests=len(rows), measured_loop_ms=elapsed, measured_loop_start_unix_ns=epoch_start,
        measured_loop_end_unix_ns=epoch_end, throughput_requests_per_second=len(rows)*1000/elapsed,
        percentile_method='nearest-rank', timing_scope='decode through CPU detection array; excludes model setup, warmup, saving and logging',
        metrics={k: {s:v for s,v in stats([r[k] for r in rows]).items() if s != 'count'} for k in COLUMNS[4:]})
    write_json(output / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'smoke', 'run'))
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--upstream-source', type=Path)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--repeat', type=int, default=100)
    args = parser.parse_args()
    try:
        if args.action == 'check':
            from contextlib import redirect_stdout
            with redirect_stdout(sys.stderr):
                versions = dependencies()
            print(__import__('json').dumps(versions, indent=2))
            return 0
        require(all((args.weights, args.upstream_source, args.bundle, args.output))
                and args.warmup >= 1 and args.repeat >= 1, 'Weights/source/bundle/output and positive counts are required')
        output = new_output(args.output)
        pipeline = Pipeline(args.weights.resolve(), args.upstream_source.resolve())
        manifest = read_json(args.bundle / 'manifest.json')
        images = [args.bundle / i.get('image', i['name']+'.png') for i in manifest['cases']]
        for item in manifest['cases']:
            require(sha256(args.bundle / item.get('image', item['name']+'.png')) == item['image_sha256'], 'Fixed image changed')
        if args.action == 'smoke':
            smoke(pipeline, args.bundle, output)
        else:
            measure(pipeline, images, args.warmup, args.repeat, output)
        print(f'PASS: Python {args.action}: {output}')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
