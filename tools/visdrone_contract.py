"""Pinned VisDrone deployment contract. No checkpoint loading or network access."""
import ast
import hashlib
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CLASSES = ('pedestrian', 'people', 'bicycle', 'car', 'van', 'truck', 'tricycle',
           'awning-tricycle', 'bus', 'motor', 'others')
MODEL_REVISION = '2daccb9375d2fce7d176f2555b7bef18ad93eac3'
WEIGHTS_SHA256 = '0292dfafe94d08ba9db9cecbef482f1c0dc156e1575284cd2ba6f28547723936'
INPUT_SHAPE = (1, 3, 640, 640)
OUTPUT_SHAPE = (1, 15, 8400)


def default_assets():
    return Path(os.environ.get('VISDRONE_ASSETS', str(PROJECT.parent / 'visdrone-assets')))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check_names(names):
    if isinstance(names, dict):
        if len(names) != len(CLASSES):
            raise ValueError('Expected eleven classes in the pinned VisDrone checkpoint')
        names = [names[i] if i in names else names[str(i)] for i in range(len(CLASSES))]
    if tuple(names) != CLASSES:
        raise ValueError(f'Wrong class order: {names!r}; expected {CLASSES!r}')


def check_onnx(path):
    import onnx
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError('Expected exactly one input and output')
    for node, name, shape in [(graph.input[0], 'images', INPUT_SHAPE),
                              (graph.output[0], 'output0', OUTPUT_SHAPE)]:
        tensor = node.type.tensor_type
        actual = tuple(d.dim_value for d in tensor.shape.dim)
        if node.name != name or tensor.elem_type != onnx.TensorProto.FLOAT or actual != shape:
            raise ValueError(f'Expected FP32 {name} {shape}, got {node.name} {actual}; '
                             'end-to-end / embedded-NMS exports are not supported')
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    if 'names' not in metadata:
        raise ValueError('ONNX must include class names metadata')
    check_names(ast.literal_eval(metadata['names']))
    return {'input': list(INPUT_SHAPE), 'output': list(OUTPUT_SHAPE),
            'class_names': list(CLASSES), 'onnx_sha256': sha256(path)}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
