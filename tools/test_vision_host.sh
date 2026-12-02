#!/usr/bin/env bash
# Host geometry/postprocess tests. Real OpenCV C++ / TensorRT execution is a Jetson gate.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project_dir"
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/jetson_visdrone-vision-test.XXXXXX")
trap 'rm -rf -- "$test_dir"' EXIT
"${CXX:-g++}" -std=c++17 -Wall -Wextra -Werror -I src \
    tests/vision_contract_test.cpp -o "$test_dir/contracts"
"$test_dir/contracts"
if [[ $# == 0 ]]; then
    echo 'Optional real-model check: prepare the four-image bundle in docs/development.md, then pass its directory to tools/test_vision_host.sh'
    exit 0
fi
"${PYTHON:-$project_dir/.venv/bin/python}" - "$1" "$test_dir" <<'PYTHON'
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import onnxruntime as ort
sys.path.insert(0, 'tests')
from image_detection_reference import compare_case, compare_detections

bundle, temporary = map(Path, sys.argv[1:])
manifest = json.loads((bundle / 'manifest.json').read_text())
session = ort.InferenceSession('models/visdrone-yolo26x.onnx', providers=['CPUExecutionProvider'])
for case in manifest['cases']:
    name, reference = case['name'], case['reference']
    tensor = np.fromfile(bundle / f'{name}.input.bin', dtype='<f4').reshape(1, 3, 640, 640)
    output = session.run(['output0'], {'images': tensor})[0]
    raw = temporary / 'onnx-output.bin'
    output.astype('<f4').tofile(raw)
    lines = subprocess.check_output([str(temporary / 'contracts'), str(raw), str(reference['width']),
                                     str(reference['height'])], text=True).splitlines()
    geometry = lines[0].split()
    actual = dict(reference, scale=float(geometry[0]), resized=list(map(int, geometry[1:3])),
                  padding=list(map(int, geometry[3:])), detections=[])
    for line in lines[1:]:
        row = line.split()
        actual['detections'].append({'class_id': int(row[0]), 'confidence': float(row[1]),
                                      'box': list(map(float, row[2:]))})
    actual.update({k: manifest[k] for k in ['confidence_threshold', 'iou_threshold', 'max_detections']})
    result = temporary / 'actual.json'
    result.write_text(json.dumps(actual))
    compare_case(bundle, name, result, bundle / f'{name}.input.bin')
    # Verify the comparator rejects a real regression, rather than merely loading files.
    bad = dict(actual, padding=[-1, -1, -1, -1])
    try:
        compare_detections(reference, bad)
    except ValueError:
        pass
    else:
        raise AssertionError('Comparator accepted wrong letterbox geometry')
    if actual['detections']:
        bad = dict(actual, detections=actual['detections'][1:])
        try:
            compare_detections(reference, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Comparator accepted a missing detection')
print('PASS: C++ geometry/postprocess vs real ONNX + Ultralytics reference; comparator failure cases')
print('NOTE: this does not execute OpenCV C++ preprocessing or TensorRT; validate those on Jetson.')
PYTHON
