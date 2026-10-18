#!/usr/bin/env python3
"""Host only: prepare PNG fixtures and an independent ONNX/Ultralytics reference."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import ultralytics
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from visdrone_contract import CLASSES, check_onnx, default_assets


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(model, source, destination):
    if destination.exists():
        raise ValueError(f'Refusing to overwrite an existing bundle: {destination}')
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read image: {source}')
    session = ort.InferenceSession(str(model), providers=['CPUExecutionProvider'])
    check_onnx(model)
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (len(inputs) != 1 or inputs[0].name != 'images' or inputs[0].shape != [1, 3, 640, 640]
            or inputs[0].type != 'tensor(float)' or len(outputs) != 1
            or outputs[0].name != 'output0' or outputs[0].shape != [1, 15, 8400]
            or outputs[0].type != 'tensor(float)'):
        raise ValueError('Expected FP32 images [1,3,640,640] and output0 [1,15,8400]')
    destination.mkdir(parents=True, exist_ok=True)
    # PNG keeps source pixels lossless across host and board JPEG decoders.
    # Wide/tall derived scenes exercise .5 rounding and odd dimensions.
    fixtures = {
        'scene': image,
        'wide_odd': cv2.resize(image, (1280, 721), interpolation=cv2.INTER_LINEAR),
        'tall_odd': cv2.resize(image, (721, 1280), interpolation=cv2.INTER_LINEAR),
        'blank': np.full((517, 333, 3), 114, dtype=np.uint8),
    }
    letterbox = LetterBox(new_shape=(640, 640), auto=False, center=True)
    manifest = {
        'version': 1, 'onnx_sha256': sha256(model), 'source_image_sha256': sha256(source),
        'dataset': 'VisDrone2019-DET', 'class_names': list(CLASSES),
        'onnx_path': str(model.resolve()), 'source_image': str(source.resolve()),
        'versions': {'opencv': cv2.__version__, 'onnxruntime': ort.__version__,
                     'ultralytics': ultralytics.__version__, 'torch': str(torch.__version__)},
        'confidence_threshold': 0.25, 'iou_threshold': 0.7, 'max_detections': 300,
        'cases': [],
    }
    for name, pixels in fixtures.items():
        image_path = destination / f'{name}.png'
        if not cv2.imwrite(str(image_path), pixels):
            raise RuntimeError(f'Cannot save {image_path}')
        params = letterbox.get_params({'img': pixels})
        padded = letterbox(image=pixels)
        tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        tensor /= np.float32(255)
        input_path = destination / f'{name}.input.bin'
        tensor.astype('<f4').tofile(input_path)
        prediction = session.run(['output0'], {'images': tensor})[0]
        # Use the library's NMS rather than the C++ implementation under test.
        boxes = non_max_suppression(torch.from_numpy(prediction.copy()), conf_thres=0.25,
                                    iou_thres=0.7, nc=11, max_det=300, end2end=False)[0].numpy()
        scale = np.float32(params['ratio'][0])
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - params['left']) / scale, 0, pixels.shape[1])
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - params['top']) / scale, 0, pixels.shape[0])
        reference = {
            'width': pixels.shape[1], 'height': pixels.shape[0], 'scale': params['ratio'][0],
            'resized': list(params['new_unpad']),
            'padding': [params['left'], params['top'], params['right'], params['bottom']],
            'detections': [{'class_id': int(row[5]), 'confidence': float(row[4]),
                            'box': row[:4].tolist()} for row in boxes],
        }
        manifest['cases'].append({'name': name, 'image_sha256': sha256(image_path),
                                  'input_sha256': sha256(input_path), 'reference': reference})
        print(f'{name}: {pixels.shape[1]}x{pixels.shape[0]}, resized {params["new_unpad"]}, '
              f'padding {reference["padding"]}, detections {len(boxes)}')
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(f'Saved validation inputs: {destination.resolve()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('models/visdrone-yolo26x.onnx'))
    parser.add_argument('--assets', type=Path, default=default_assets())
    parser.add_argument('--image', type=Path, help='Defaults to first DET-val image, sorted by name')
    parser.add_argument('--output', type=Path, default=Path('outputs/image_inputs'))
    args = parser.parse_args()
    source = args.image
    if source is None:
        images = sorted((args.assets / 'data/DET/VisDrone2019-DET-val/images').glob('*.jpg'))
        if not images:
            parser.error('No DET-val images found; supply --assets or --image')
        source = images[0]
    prepare(args.model, source, args.output)
