#!/usr/bin/env python3
"""Evaluate the fixed raw ONNX head on an annotated DET split, on the host CPU."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch
import ultralytics
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression

from visdrone_contract import (CLASSES, INPUT_SHAPE, OUTPUT_SHAPE, PROJECT,
                               check_onnx, default_assets, sha256, write_json)
from visdrone_official_metrics import (PROTOCOL, SOURCE_COMMIT, evaluate,
                                       filter_ignored_regions, parse_annotations)


SPLIT_COUNTS = {'val': 548, 'test-dev': 1610}


def discover_dataset(assets, split, limit=None):
    root = Path(assets) / f'data/DET/VisDrone2019-DET-{split}'
    images = sorted((root / 'images').glob('*.jpg'))
    if not images:
        raise ValueError(f'No DET images found: {root / "images"}')
    annotations = {p.stem: p for p in (root / 'annotations').glob('*.txt')}
    if {p.stem for p in images} != set(annotations):
        raise ValueError('Image/annotation names must match exactly; missing GT is not an empty image')
    if limit is None and len(images) != SPLIT_COUNTS[split]:
        raise ValueError(f'Expected {SPLIT_COUNTS[split]} {split} images, found {len(images)}; '
                         'use --limit only for explicitly labelled smoke checks')
    selected = images if limit is None else images[:limit]
    return root, [(p, annotations[p.stem]) for p in selected], len(images)


def preprocess(image):
    letterbox = LetterBox(new_shape=(640, 640), auto=False, center=True)
    params = letterbox.get_params({'img': image})
    padded = letterbox(image=image)
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= np.float32(255)
    return tensor, params


def decode_prediction(raw, width, height, params, confidence, nms_iou, max_detections):
    if raw.shape != OUTPUT_SHAPE or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError('Expected finite FP32 raw output [1,15,8400]')
    if np.any((raw[:, 4:] < 0) | (raw[:, 4:] > 1)):
        raise ValueError('Invalid class scores in model output')
    # The detection head can emit nonpositive dimensions for individual
    # background candidates. Match the C++ decoder: reject those candidates,
    # rather than rejecting an otherwise valid image or letting them enter NMS.
    prediction = raw.copy()
    valid_dimensions = np.all(prediction[:, 2:4] > 0, axis=1)
    prediction[:, 4:] *= valid_dimensions[:, None, :]
    # Request one extra row to detect truncation; no time-based NMS cutoff for evaluation.
    boxes = non_max_suppression(
        torch.from_numpy(prediction), conf_thres=confidence, iou_thres=nms_iou,
        nc=len(CLASSES), max_det=max_detections + 1, max_nms=OUTPUT_SHAPE[-1],
        max_time_img=3600, multi_label=False, agnostic=False, end2end=False,
    )[0].numpy()
    truncated = len(boxes) > max_detections
    boxes = boxes[:max_detections].copy()
    scale = np.float32(params['ratio'][0])
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - params['left']) / scale, 0, width)
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - params['top']) / scale, 0, height)
    boxes[:, 2:4] -= boxes[:, :2]
    boxes[:, 5] += 1  # Model indices 0..10 -> raw annotation categories 1..11.
    boxes = boxes[(boxes[:, 2] > 0) & (boxes[:, 3] > 0)]
    boxes = boxes[np.argsort(-boxes[:, 4], kind='stable')]
    return boxes.astype(np.float64), truncated


def percentage(value):
    return 'N/A' if value is None else f'{value * 100:.3f}'


def make_report(metrics, run):
    lines = [
        '# DET ONNX CPU quality baseline — official-source Python port', '',
        f"Scope: **{run['scope']}**; split: **{run['split']}**; images: **{run['image_count']}**.",
        f"Protocol: `{metrics['protocol']}`. Head: raw one-to-many + class-aware NMS.", '',
        'Python port of the fixed official VisDrone DET toolkit source (commit 0054457).',
        'Preserves repeated evalClass weighting, all-GT recall denominators and original file-row budgets.',
        'MATLAB runtime parity has not been verified; this is not a leaderboard-certified score or a reproduction of the model card.', '',
        '| Metric | Percent |', '|---|---:|',
    ]
    for key in ('AP', 'AP50', 'AP75', 'AR1', 'AR10', 'AR100', 'AR500'):
        lines.append(f'| {key} | {percentage(metrics[key])} |')
    lines += ['', '| Category | AP (%) | AP50 (%) | AP75 (%) | AR500 (%) |', '|---|---:|---:|---:|---:|']
    for category, name in enumerate(CLASSES[:10], 1):
        row = metrics['per_class'][str(category)]
        values = ' | '.join(percentage(row[key]) for key in ('AP', 'AP50', 'AP75', 'AR500'))
        lines.append(f'| {name} | {values} |')
    lines += [
        '', f"Confidence: {run['confidence']}; NMS IoU: {run['nms_iou']}; "
            f"saved candidate cap: {run['max_detections']}; metric budgets: 1/10/100/500 per image across all 11 classes.",
        f"Candidate cap hit images: {run['candidate_cap_hit_images']}. "
            f"Metric budget-500 saturated images after region filtering: {run['metric_budget_500_saturated_images']}.",
        f"Nonpositive-dimension candidates rejected: {run['nonpositive_dimension_candidates']}; "
            f"above the confidence threshold: {run['nonpositive_dimension_candidates_above_confidence']}.",
        '', 'Raw 11-class predictions use VisDrone TXT layout in predictions/. Original GT is not modified.',
        'images.jsonl records the exact image/annotation hashes and per-image counts.',
        'Inference here uses ONNX Runtime CPU; these results do not measure TensorRT/FP16/INT8 quality or Jetson throughput.',
        'The community checkpoint training/tuning data usage is not fully disclosed; test-dev is a fixed comparison split, '
            'not a guarantee of an unseen test set.', '',
    ]
    return '\n'.join(lines)


def run(args):
    dataset, items, available = discover_dataset(args.assets, args.split, args.limit)
    contract = check_onnx(args.model)
    # Parse all selected annotations before inference so malformed/missing GT fails early.
    ground_truth = [(parse_annotations(annotation), sha256(annotation)) for _, annotation in items]
    if args.output is None:
        parent = PROJECT / 'outputs'
        parent.mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f'quality_{args.split}_', dir=parent))
    else:
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
    (output / 'predictions').mkdir()
    source_paths = [Path(__file__), PROJECT / 'tools/visdrone_official_metrics.py',
                    PROJECT / 'tools/visdrone_metrics.py', PROJECT / 'tools/visdrone_contract.py']
    source_hashes = {str(p.relative_to(PROJECT)): sha256(p) for p in source_paths}
    settings = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'full_split' if args.limit is None else 'smoke_subset',
        'split': args.split, 'image_count': len(items), 'available_images': available,
        'dataset': str(dataset.resolve()), 'model': str(args.model.resolve()),
        'contract': contract, 'head': 'raw_one_to_many_external_class_aware_nms',
        'evaluation_protocol': PROTOCOL, 'official_source_commit': SOURCE_COMMIT,
        'matlab_parity_verified': False,
        'confidence': args.confidence, 'nms_iou': args.nms_iou,
        'max_detections': args.max_detections, 'threads': args.threads,
        'source_sha256': source_hashes,
        'versions': {'python': platform.python_version(), 'opencv': cv2.__version__,
                     'numpy': np.__version__, 'onnxruntime': ort.__version__,
                     'torch': str(torch.__version__), 'ultralytics': ultralytics.__version__},
        'candidate_cap_hit_images': 0, 'metric_budget_500_saturated_images': 0,
        'nonpositive_dimension_candidates': 0, 'nonpositive_dimension_candidates_above_confidence': 0,
    }
    write_json(output / 'run.json', settings)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    torch.set_num_threads(args.threads)
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=['CPUExecutionProvider'])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (len(inputs) != 1 or inputs[0].name != 'images' or tuple(inputs[0].shape) != INPUT_SHAPE
            or inputs[0].type != 'tensor(float)' or len(outputs) != 1
            or outputs[0].name != 'output0' or tuple(outputs[0].shape) != OUTPUT_SHAPE
            or outputs[0].type != 'tensor(float)'):
        raise ValueError('ONNX Runtime input/output contract mismatch')
    print(f'Output: {output}', flush=True)
    evaluated = []
    started = time.monotonic()
    with (output / 'images.jsonl').open('w') as records:
        for index, ((image_path, annotation_path), (gt, annotation_hash)) in enumerate(zip(items, ground_truth), 1):
            image_bytes = image_path.read_bytes()
            image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Cannot decode image: {image_path}')
            height, width = image.shape[:2]
            tensor, params = preprocess(image)
            raw = session.run(['output0'], {'images': tensor})[0]
            detections, truncated = decode_prediction(raw, width, height, params, args.confidence,
                                                      args.nms_iou, args.max_detections)
            invalid_dimensions = np.any(raw[:, 2:4] <= 0, axis=1)
            invalid_count = int(np.count_nonzero(invalid_dimensions))
            invalid_confident_count = int(np.count_nonzero(
                invalid_dimensions & (np.max(raw[:, 4:], axis=1) > args.confidence)))
            # Keep unfiltered predictions for later official-toolkit checks.
            submission = np.column_stack((detections, np.full((len(detections), 2), -1)))
            np.savetxt(output / 'predictions' / f'{image_path.stem}.txt', submission, delimiter=',', fmt='%.9g')
            filtered_gt, filtered_det, stats = filter_ignored_regions(gt, detections, height, width)
            evaluated.append((filtered_gt, filtered_det))
            settings['candidate_cap_hit_images'] += int(truncated)
            settings['metric_budget_500_saturated_images'] += int(len(filtered_det) >= 500)
            settings['nonpositive_dimension_candidates'] += invalid_count
            settings['nonpositive_dimension_candidates_above_confidence'] += invalid_confident_count
            record = dict(image=image_path.name, annotation=annotation_path.name, width=width, height=height,
                          image_sha256=hashlib.sha256(image_bytes).hexdigest(), annotation_sha256=annotation_hash,
                          prediction_count=len(detections), candidate_cap_hit=truncated,
                          nonpositive_dimension_candidates=invalid_count,
                          nonpositive_dimension_candidates_above_confidence=invalid_confident_count,
                          filtered_prediction_count=len(filtered_det), ignore_filter=stats)
            records.write(json.dumps(record, allow_nan=False) + '\n')
            records.flush()
            if index == 1 or index % 25 == 0 or index == len(items):
                print(f'{index}/{len(items)} images; elapsed {time.monotonic() - started:.1f}s', flush=True)
    metrics = evaluate(evaluated)
    settings['elapsed_seconds'] = time.monotonic() - started
    if sha256(args.model) != contract['onnx_sha256'] or any(sha256(p) != source_hashes[str(p.relative_to(PROJECT))]
                                                         for p in source_paths):
        raise ValueError('Model or evaluator source changed during evaluation')
    write_json(output / 'run.json', settings)
    write_json(output / 'metrics.json', metrics)
    (output / 'report.md').write_text(make_report(metrics, settings))
    if settings['candidate_cap_hit_images']:
        raise ValueError('Candidate cap was reached; report is partial. Increase --max-detections and rerun in a new directory')
    marker = 'COMPLETE.txt' if args.limit is None else 'SMOKE_COMPLETE.txt'
    (output / marker).write_text(f'PASS: {settings["scope"]} ONNX CPU quality evaluation; {len(items)} images.\n')
    print(f'PASS: {settings["scope"]}; AP={percentage(metrics["AP"])}%; AP50={percentage(metrics["AP50"])}%')
    print(f'Report: {output / "report.md"}')
    return output


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--assets', type=Path, default=default_assets())
    result.add_argument('--model', type=Path, default=PROJECT / 'models/visdrone-yolo26x.onnx')
    result.add_argument('--split', choices=tuple(SPLIT_COUNTS), default='val')
    result.add_argument('--output', type=Path, help='New directory; existing outputs are never overwritten')
    result.add_argument('--limit', type=int, help='Explicit smoke subset; does not produce a full-split COMPLETE marker')
    result.add_argument('--confidence', type=float, default=0.001)
    result.add_argument('--nms-iou', type=float, default=0.7)
    result.add_argument('--max-detections', type=int, default=OUTPUT_SHAPE[-1])
    result.add_argument('--threads', type=int, default=4)
    return result


def main():
    argument_parser = parser()
    args = argument_parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        argument_parser.error('--limit must be positive')
    if (not 0 <= args.confidence < 1 or not 0 < args.nms_iou <= 1
            or not 500 <= args.max_detections <= OUTPUT_SHAPE[-1] or args.threads <= 0):
        argument_parser.error('Require confidence in [0,1), NMS IoU in (0,1], candidate cap in [500,8400], positive threads')
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
