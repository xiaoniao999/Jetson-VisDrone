#!/usr/bin/env python3
"""Host: apply the ONNX baseline's exact NMS and official-source scoring to TRT exports."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from evaluate_visdrone import decode_prediction, preprocess
from score_visdrone_official import parse_predictions, verify_toolkit
from trt_quality import (COUNTS, geometry, load_engine_record, new_output, read_json,
                         require, validate_job, validate_session, verify_sources)
from trt_quality import select_records
from visdrone_contract import PROJECT, OUTPUT_SHAPE, default_assets, sha256, write_json
from visdrone_official_metrics import (PROTOCOL, SOURCE_COMMIT, evaluate,
                                       filter_ignored_regions, parse_annotations)

KEYS = ('AP', 'AP50', 'AP75', 'AR1', 'AR10', 'AR100', 'AR500')
INPUT_TOLERANCE = 1 / 255 + 1e-7  # Unchanged deployment input tolerance: one uint8 level.


def load_export(path):
    root = Path(path).resolve()
    run = read_json(root / 'run.json')
    full = run['scope'] == 'full_split'
    require(full or run['scope'] == 'smoke_subset', 'Unknown export scope')
    marker = 'EXPORT_COMPLETE.txt' if full else 'SMOKE_EXPORT_COMPLETE.txt'
    require((root / marker).is_file(), 'Incomplete TensorRT export')
    job = validate_job(root / 'job.json')
    verify_sources(job['source_sha256'])
    identity = run['identity']
    require(identity['job_sha256'] == sha256(root / 'job.json')
            and identity['source_sha256'] == job['source_sha256'], 'Export job/source identity differs')
    _, engine = load_engine_record(root / 'engine_evidence/engine.json')
    require(engine == run['engine'] and engine['engine_sha256'] == identity['engine_sha256']
            and engine['onnx_sha256'] == job['model_contract']['onnx_sha256']
            and engine['source_sha256'] == job['source_sha256'] and engine['device'] == run['device'],
            'Export engine provenance differs')
    require(sha256(root / 'CMakeCache.txt') == run['cmake_cache_sha256'], 'Copied CMake configuration differs')
    expected_names = {'runner.log', 'job.json', 'CMakeCache.txt', 'session/summary.json',
                      'session/timings.csv', 'images.jsonl'}
    require(set(run['evidence_sha256']) == expected_names, 'Missing export evidence hashes')
    for name, digest in run['evidence_sha256'].items():
        require(sha256(root / name) == digest, f'Export evidence changed: {name}')
    count = run['image_count']
    require(type(count) is int and ((full and count == COUNTS[job['split']])
            or (not full and 4 <= count <= 16)), 'Export image count/scope differs')
    require(run['split'] == job['split'] and run['input_dumped'] is (not full), 'Export split or input policy differs')
    require(run['subset_selection'] == 'all_geometries_then_spread_in_original_order_v1',
            'Unknown smoke selection rule')
    selected = select_records(job['records'], None if full else count)
    records = validate_session(root / 'session', selected,
                               identity['preprocess_backend'], not full)
    saved = [json.loads(line) for line in (root / 'images.jsonl').read_text().splitlines()]
    require(records == saved, 'Raw outputs/input tensors differ from export hashes')
    if full:
        from trt_quality import validate_smoke_gate
        validate_smoke_gate(read_json(root / 'smoke_gate.json'), identity)
    return root, run, job, records


def score(args):
    root, export, job, records = load_export(args.export)
    toolkit = verify_toolkit(args.toolkit or default_assets() / 'code/VisDrone2018-DET-toolkit')
    dataset = args.assets / f'data/DET/VisDrone2019-DET-{job["split"]}'
    output = new_output(args.output)
    (output / 'predictions').mkdir()
    torch.set_num_threads(args.threads)
    run = dict(created_utc=datetime.now(timezone.utc).isoformat(), scope=export['scope'],
               split=job['split'], image_count=len(records), available_images=job['image_count'],
               runtime='TensorRT raw export; host shared ONNX decoder/NMS',
               dataset=str(dataset.resolve()), contract=job['model_contract'], head=job['head'],
               confidence=job['confidence'], nms_iou=job['nms_iou'], max_detections=job['max_detections'],
               evaluation_protocol=PROTOCOL, official_source_commit=SOURCE_COMMIT,
               matlab_parity_verified=False, identity=export['identity'], engine=export['engine'],
               toolkit=toolkit, source_sha256=job['source_sha256'],
               candidate_cap_hit_images=0, metric_budget_500_saturated_images=0,
               nonpositive_dimension_candidates=0, nonpositive_dimension_candidates_above_confidence=0,
               input_comparison=[], export_run_sha256=sha256(root / 'run.json'),
               export_manifest_sha256=sha256(root / 'images.jsonl'),
               versions=dict(opencv=cv2.__version__, numpy=np.__version__, torch=str(torch.__version__)))
    write_json(output / 'run.json', run)
    evaluated, recheck = [], []
    with (output / 'images.jsonl').open('w') as stream:
        for record in records:
            image = dataset / 'images' / record['image']
            annotation = dataset / 'annotations' / record['annotation']
            for path, digest in ((image, record['image_sha256']), (annotation, record['annotation_sha256'])):
                require(sha256(path) == digest, f'Host input differs from job: {path.name}')
                recheck.append((path, digest))
            pixels = cv2.imdecode(np.frombuffer(image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            require(pixels is not None and pixels.shape[:2] == (record['height'], record['width']),
                    'Host decoded image dimensions differ')
            directory = root / 'session' / f'{record["request_index"]:04d}'
            raw = np.fromfile(directory / 'raw.bin', dtype='<f4').reshape(OUTPUT_SHAPE)
            if export['input_dumped']:
                tensor = np.fromfile(directory / 'input.bin', dtype='<f4').reshape(1, 3, 640, 640)
                expected, _ = preprocess(pixels)
                require(np.isfinite(tensor).all() and np.all((tensor >= 0) & (tensor <= 1)),
                        'Diagnostic input must be finite and normalized to [0,1]')
                difference = np.abs(tensor - expected)
                maximum = float(difference.max())
                require(maximum <= INPUT_TOLERANCE, f'Preprocessing input differs: {record["image"]}; max_abs={maximum}')
                run['input_comparison'].append(dict(image=record['image'], max_abs_error=maximum,
                    mean_abs_error=float(difference.mean()), differing_values=int(np.count_nonzero(difference)),
                    tolerance=INPUT_TOLERANCE))
            g = geometry(record['width'], record['height'])
            params = dict(ratio=(g['scale'], g['scale']), left=g['padding'][0], top=g['padding'][1])
            boxes, truncated = decode_prediction(raw, record['width'], record['height'], params,
                                                  job['confidence'], job['nms_iou'], job['max_detections'])
            require(not truncated, 'Saved detection candidate cap was reached')
            invalid = np.any(raw[:, 2:4] <= 0, axis=1)
            invalid_count = int(np.count_nonzero(invalid))
            invalid_confident = int(np.count_nonzero(invalid & (np.max(raw[:, 4:], axis=1) > job['confidence'])))
            path = output / 'predictions' / record['annotation']
            np.savetxt(path, np.column_stack((boxes, np.full((len(boxes), 2), -1))), delimiter=',', fmt='%.9g')
            # Score the serialized rows, exactly as the official rescorer does.
            gt, dt, stats = filter_ignored_regions(parse_annotations(annotation), parse_predictions(path),
                                                   record['height'], record['width'])
            evaluated.append((gt, dt))
            run['metric_budget_500_saturated_images'] += int(len(dt) >= 500)
            run['nonpositive_dimension_candidates'] += invalid_count
            run['nonpositive_dimension_candidates_above_confidence'] += invalid_confident
            saved = dict(record, prediction_count=len(boxes), prediction_sha256=sha256(path),
                         candidate_cap_hit=False, filtered_prediction_count=len(dt), ignore_filter=stats,
                         nonpositive_dimension_candidates=invalid_count,
                         nonpositive_dimension_candidates_above_confidence=invalid_confident)
            recheck.append((path, saved['prediction_sha256']))
            stream.write(json.dumps(saved, allow_nan=False) + '\n')
            if len(evaluated) == 1 or len(evaluated) % 100 == 0 or len(evaluated) == len(records):
                print(f'{len(evaluated)}/{len(records)} scored', flush=True)
    metrics = evaluate(evaluated)
    for path, digest in recheck:
        require(sha256(path) == digest, f'Input/prediction changed during scoring: {path}')
    require(sha256(root / 'run.json') == run['export_run_sha256']
            and sha256(root / 'images.jsonl') == run['export_manifest_sha256'], 'Export manifests changed during scoring')
    load_export(root)  # Recheck every raw/input/metadata/evidence hash after scoring.
    require(verify_toolkit(Path(toolkit['path'])) == toolkit, 'Official toolkit changed during scoring')
    write_json(output / 'run.json', run)
    write_json(output / 'metrics.json', metrics)
    lines = ['# TensorRT DET quality — official-source Python port', '',
             f'Scope: **{run["scope"]}**; split: {job["split"]}; images: {len(records)}.',
             f'Engine: `{export["identity"]["engine_sha256"]}`; preprocess: `{export["identity"]["preprocess_backend"]}`.',
             'Same host NMS implementation and parameters as the ONNX baseline; predictions retain all eleven categories.',
             'Controlled FP32 I/O / noTF32 build; full tensor-format/layer inspection is retained in the export evidence.',
             'Inspector tensor formats do not establish the precision of every fused instruction or accumulator.',
             'This export/scoring run includes file I/O and is not a throughput benchmark.',
             '**MATLAB runtime parity has not been verified.**', '', '| Metric | Percent |', '|---|---:|']
    for key in KEYS:
        value = metrics[key]
        lines.append(f'| {key} | {value*100:.6f} |' if value is not None else f'| {key} | N/A |')
    if export['scope'] == 'smoke_subset':
        require(len(run['input_comparison']) == len(records), 'Missing smoke input checks')
        gate = dict(export['identity'], version=1, scope='smoke_subset', image_count=len(records),
                    input_comparison_passed=True, input_tolerance=INPUT_TOLERANCE,
                    protocol=PROTOCOL, matlab_parity_verified=False)
        write_json(output / 'smoke_gate.json', gate)
        lines += ['', 'Smoke subset only: do not report these metrics as full-split quality.']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
    marker = 'COMPLETE.txt' if export['scope'] == 'full_split' else 'SMOKE_COMPLETE.txt'
    (output / marker).write_text(f'PASS: {export["scope"]} TensorRT quality scored; MATLAB runtime parity not verified.\n')
    print(f'PASS: {output / "report.md"}')
    return output


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--export', type=Path, required=True)
    result.add_argument('--assets', type=Path, default=default_assets())
    result.add_argument('--toolkit', type=Path)
    result.add_argument('--output', type=Path, required=True)
    result.add_argument('--threads', type=int, default=4)
    return result


def main():
    argument_parser = parser()
    args = argument_parser.parse_args()
    if args.threads <= 0:
        argument_parser.error('--threads must be positive')
    try:
        score(args)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
