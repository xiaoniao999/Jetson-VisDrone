#!/usr/bin/env python3
"""Optional real-model host regression. This never executes TensorRT or CUDA."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from evaluate_visdrone import decode_prediction, preprocess
from score_visdrone_official import load_source_run, parse_predictions
from trt_quality import geometry, new_output, require, select_records
from visdrone_contract import PROJECT, check_onnx, sha256, write_json
from visdrone_official_metrics import evaluate, filter_ignored_regions, parse_annotations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-export', action='append', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=PROJECT / 'models/visdrone-yolo26x.onnx')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error('--limit must be positive')
    contract = check_onnx(args.model)
    output = new_output(args.output)
    (output / 'HOST_ONLY_NOT_TENSORRT.txt').write_text('ONNX CPU raw/NMS/scoring regression only. No GPU execution.\n')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    torch.set_num_threads(4)
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=['CPUExecutionProvider'])
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), execution='ONNX Runtime CPU only; NOT TensorRT',
                  board_quality_verified=False, contract=contract, test_source_sha256=sha256(__file__),
                  versions=dict(opencv=cv2.__version__, onnxruntime=ort.__version__, numpy=np.__version__), cases=[])
    for reference in args.reference_export:
        source = load_source_run(reference)
        require(contract == source['settings']['contract'], 'Model differs from the saved CPU export')
        split = source['settings']['split']
        actual, expected = [], []
        for record in select_records(source['records'], min(args.limit, len(source['records']))):
            image = source['dataset'] / 'images' / record['image']
            annotation = source['dataset'] / 'annotations' / record['annotation']
            require(sha256(image) == record['image_sha256'] and sha256(annotation) == record['annotation_sha256'],
                    'Image/GT changed since CPU export')
            pixels = cv2.imdecode(np.frombuffer(image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            tensor, params = preprocess(pixels)
            g = geometry(record['width'], record['height'])
            require(g['scale'] == params['ratio'][0] and g['padding'][:2] == [params['left'], params['top']],
                    'Portable geometry differs from actual LetterBox parameters')
            raw = session.run(['output0'], {'images': tensor})[0]
            path = output / f'{split}_{image.stem}.raw.bin'
            raw.astype('<f4').tofile(path)
            restored = np.fromfile(path, dtype='<f4').reshape(1, 15, 8400)
            np.testing.assert_array_equal(raw, restored)
            boxes, cap = decode_prediction(restored, record['width'], record['height'],
                dict(ratio=(g['scale'], g['scale']), left=g['padding'][0], top=g['padding'][1]), .001, .7, 8400)
            require(not cap, 'Candidate cap reached')
            prediction = output / f'{split}_{image.stem}.txt'
            np.savetxt(prediction, np.column_stack((boxes, np.full((len(boxes), 2), -1))), delimiter=',', fmt='%.9g')
            previous = source['source_run'] / 'predictions' / record['annotation']
            require(prediction.read_bytes() == previous.read_bytes(), f'Serialized prediction differs: {image.name}')
            gt = parse_annotations(annotation)
            for destination, file in ((actual, prediction), (expected, previous)):
                filtered_gt, filtered_det, _ = filter_ignored_regions(gt, parse_predictions(file), record['height'], record['width'])
                destination.append((filtered_gt, filtered_det))
            report['cases'].append(dict(split=split, image=record['image'], prediction_count=len(boxes),
                raw_sha256=sha256(path), prediction_sha256=sha256(prediction),
                saved_reference_prediction_sha256=sha256(previous), raw_roundtrip_exact=True,
                prediction_bytes_match_original_export=True))
            print(f'PASS: {split} {image.name}; {len(boxes)} predictions identical', flush=True)
        require(evaluate(actual) == evaluate(expected), 'Full subset AP/AR result differs')
    require(sha256(args.model) == contract['onnx_sha256'], 'Model changed during regression')
    report['full_ap_ar_matrices_equal_on_each_subset'] = True
    write_json(output / 'host_roundtrip.json', report)
    (output / 'HOST_VERIFICATION_COMPLETE.txt').write_text('PASS: host raw/geometry/NMS/prediction/subset-matrix regression; NOT TensorRT evidence.\n')
    print(output / 'host_roundtrip.json')


if __name__ == '__main__':
    main()
