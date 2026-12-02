#!/usr/bin/env bash
# CPU compilation of the kernel's pure pixel math versus independently executed
# cv2/Ultralytics. This does not compile CUDA or execute a GPU kernel.
set -euo pipefail
if [[ $# -gt 1 ]]; then
    echo 'Usage: bash tools/test_cuda_preprocess_host.sh [outputs/image_inputs]' >&2
    exit 1
fi
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project_dir"
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/jetson_visdrone-cuda-preprocess-math.XXXXXX")
trap 'rm -rf -- "$test_dir"' EXIT
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -I src \
    tests/cuda_preprocess_math_test.cpp -o "$test_dir/pixel_math"
"$test_dir/pixel_math"
"${PYTHON:-$project_dir/.venv/bin/python}" - "$test_dir" "$@" <<'PYTHON'
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from ultralytics.data.augment import LetterBox

temporary = Path(sys.argv[1])
letterbox = LetterBox(new_shape=(640, 640), auto=False, stride=32)
generator = np.random.default_rng(152640)
dimensions = [
    (1, 1), (1, 7), (7, 1), (2, 3), (3, 2),
    (3, 5), (5, 3), (639, 639), (640, 640), (641, 641),
    (1280, 720), (720, 1280), (1280, 1280),
    (1280, 721), (721, 1280), (1000, 501), (501, 1000),
    (810, 1080), (1920, 1080), (17, 643), (643, 17),
]
source_path, output_path = temporary / 'source.bgr', temporary / 'simulated.bin'
maximum_error = 0.0
changed_values = 0
total_values = 0
case_count = 0
for width, height in dimensions:
    yy, xx = np.indices((height, width), dtype=np.int64)
    gradient = np.stack(((xx * 17 + yy * 3) % 256,
                         (xx * 5 + yy * 13 + 43) % 256,
                         (xx * 11 + yy * 7 + 193) % 256), axis=-1).astype(np.uint8)
    noise = generator.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    constant = np.full((height, width, 3), (12, 83, 245), dtype=np.uint8)
    for name, image in [('gradient', gradient), ('noise', noise), ('constant', constant)]:
        source_path.write_bytes(image.tobytes())
        subprocess.run([str(temporary / 'pixel_math'), str(source_path), str(width), str(height),
                        str(output_path)], check=True)
        actual = np.fromfile(output_path, dtype='<f4').reshape(3, 640, 640)
        padded = letterbox(image=image)
        expected = padded[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / np.float32(255.0)
        errors = np.abs(actual - expected)
        maximum = float(errors.max())
        if not np.isfinite(actual).all() or np.any(errors > 1.0 / 255.0 + 1e-7):
            raise AssertionError(f'{name} {width}x{height}: max error {maximum}; exceeds one level')
        # Quantized interpolation, exact RGB layout and exact padding must all
        # hold; a continuous-float sampler must not silently pass the tolerance.
        if not np.allclose(actual * np.float32(255), np.rint(actual * np.float32(255)),
                           rtol=0, atol=2e-5):
            raise AssertionError('Sampler did not quantize to uint8 before normalization')
        if name == 'constant' and not np.array_equal(actual, expected):
            raise AssertionError(f'Constant/padding/channel mismatch: {width}x{height}')
        maximum_error = max(maximum_error, maximum)
        changed_values += int(np.count_nonzero(errors))
        total_values += errors.size
        case_count += 1
print(f'PASS: {case_count} CPU-simulated cases versus cv2 {cv2.__version__} / Ultralytics LetterBox')
print(f'Max FP32 difference: {maximum_error:.9f}; gray levels: {maximum_error * 255:.6f}')
print(f'Changed values: {changed_values}/{total_values}; tolerance: 1/255 + 1e-7')
print('NOTE: CPU math comparison only; CUDA compilation, async lifetime and GPU execution require Jetson.')

if len(sys.argv) == 2:
    print('Optional model check: prepare the four-image bundle in docs/development.md, then pass its directory to tools/test_cuda_preprocess_host.sh')
    sys.exit(0)

import hashlib
import json
import onnxruntime as ort
import torch
from ultralytics.utils.nms import non_max_suppression

sys.path.insert(0, 'tests')
from image_detection_reference import compare_case

bundle = Path(sys.argv[2])
manifest = json.loads((bundle / 'manifest.json').read_text())
model = Path('models/visdrone-yolo26x.onnx')
if hashlib.sha256(model.read_bytes()).hexdigest() != manifest['onnx_sha256']:
    raise AssertionError('ONNX model hash differs from the bundle reference')
if [case['name'] for case in manifest['cases']] != ['scene', 'wide_odd', 'tall_odd', 'blank']:
    raise AssertionError('Expected the complete four-image validation bundle')
session = ort.InferenceSession(str(model), providers=['CPUExecutionProvider'])
inputs, outputs = session.get_inputs(), session.get_outputs()
if (len(inputs) != 1 or inputs[0].name != 'images' or inputs[0].shape != [1, 3, 640, 640]
        or inputs[0].type != 'tensor(float)' or len(outputs) != 1
        or outputs[0].name != 'output0' or outputs[0].shape != [1, 15, 8400]
        or outputs[0].type != 'tensor(float)'):
    raise AssertionError('Expected FP32 images [1,3,640,640] and output0 [1,15,8400]')
for case in manifest['cases']:
    name, reference = case['name'], case['reference']
    image = cv2.imread(str(bundle / f'{name}.png'), cv2.IMREAD_COLOR)
    if image is None:
        raise AssertionError(f'Cannot read bundle image: {name}')
    source_path.write_bytes(image.tobytes())
    subprocess.run([str(temporary / 'pixel_math'), str(source_path), str(image.shape[1]),
                    str(image.shape[0]), str(output_path)], check=True)
    # The actual prediction uses the simulated GPU tensor, not the saved CPU
    # reference tensor. One session serves all four independently decoded PNGs.
    tensor = np.fromfile(output_path, dtype='<f4').reshape(1, 3, 640, 640)
    prediction = session.run(['output0'], {'images': tensor})[0]
    boxes = non_max_suppression(torch.from_numpy(prediction.copy()), conf_thres=0.25,
                                iou_thres=0.7, nc=11, max_det=300, end2end=False)[0].numpy()
    scale = np.float32(reference['scale'])
    left, top = reference['padding'][:2]
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / scale, 0, image.shape[1])
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / scale, 0, image.shape[0])
    actual = {key: reference[key] for key in ['width', 'height', 'scale', 'resized', 'padding']}
    actual.update({
        'confidence_threshold': 0.25, 'iou_threshold': 0.7, 'max_detections': 300,
        'detections': [{'class_id': int(row[5]), 'confidence': float(row[4]),
                        'box': row[:4].tolist()} for row in boxes],
    })
    result_path = temporary / f'{name}.actual.json'
    result_path.write_text(json.dumps(actual, allow_nan=False))
    # Keeps the existing input, class/count, box, score and IoU tolerances.
    compare_case(bundle, name, result_path, output_path)
print('PASS: CPU-simulated kernel + ONNX CPU predictions match the four-image references')
print('NOTE: This does not compile CUDA or execute TensorRT/GPU; Jetson remains the acceptance gate.')
PYTHON
