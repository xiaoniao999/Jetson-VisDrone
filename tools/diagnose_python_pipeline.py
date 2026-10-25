#!/usr/bin/env python3
"""Diagnose the Python four-image regression; never produces benchmark evidence.

Reuse YOLO.predict and library NMS: two GPU passes, one CPU control, and CPU
NMS on the saved GPU raw outputs. Frozen thresholds and reference stay intact.
"""
import argparse
import gc
import json
from pathlib import Path
import shutil
import sys

from benchmark_python import Pipeline, OPTIONS
from compare_image_detection import (BOX_ATOL, CONFIDENCE_ATOL, INPUT_ATOL,
                                     MIN_IOU, compare_detections, iou, read_floats)
from trt_quality import geometry, new_output, read_json, require
from visdrone_contract import sha256, write_json


def difference(reference, actual):
    expected, found = reference['detections'], actual['detections']
    candidates = [[j for j, detection in enumerate(found)
        if wanted['class_id'] == detection['class_id']
        and iou(wanted['box'], detection['box']) >= MIN_IOU
        and abs(wanted['confidence']-detection['confidence']) <= CONFIDENCE_ATOL
        and max(abs(a-b) for a,b in zip(wanted['box'], detection['box'])) <= BOX_ATOL]
        for wanted in expected]
    matches = {}

    def assign(index, visited):
        for choice in candidates[index]:
            if choice in visited:
                continue
            visited.add(choice)
            if choice not in matches or assign(matches[choice], visited):
                matches[choice] = index
                return True
        return False

    for index in range(len(expected)):
        assign(index, set())
    matched_reference = set(matches.values())
    extra = [dict(index=j, **d, distance_above_conf_threshold=d['confidence']-OPTIONS['conf'])
             for j,d in enumerate(found) if j not in matches]
    try:
        compare_detections(reference, actual)
        passed, error = True, None
    except ValueError as error_value:
        passed, error = False, str(error_value)
    return dict(passed=passed, error=error, expected_count=len(expected), actual_count=len(found),
                matched_count=len(matches), unmatched_actual=extra,
                unmatched_reference=[dict(index=j, **d) for j,d in enumerate(expected) if j not in matched_reference])


def capture(pipeline, bundle, manifest, output):
    import numpy as np
    output.mkdir()
    records = {}
    for item in manifest['cases']:
        name = item['name']
        _, detection, tensor = pipeline.process(bundle/f'{name}.png', capture=True)
        raw = pipeline.last_raw_prediction
        require(raw is not None and np.isfinite(raw).all(), 'Missing/nonfinite captured raw model output')
        expected = np.asarray(read_floats(bundle/f'{name}.input.bin')).reshape(1,3,640,640)
        error = float(np.max(np.abs(tensor-expected)))
        directory = output/name
        directory.mkdir()
        tensor.astype('<f4').tofile(directory/'input.bin')
        np.save(directory/'raw.npy', raw)
        write_json(directory/'detections.json', detection)
        result = difference(item['reference'], detection)
        result.update(input_max_abs_error=error, input_passed=bool(np.isfinite(tensor).all() and error <= INPUT_ATOL))
        write_json(directory/'comparison.json', result)
        records[name] = dict(detection=detection, raw=raw, comparison=result)
        print(f'{output.name} {name}: reference={result["expected_count"]}, actual={result["actual_count"]}, '
              f'matched={result["matched_count"]}, input_max_abs_error={error:.9g}', flush=True)
    write_json(output/'settings.json', dict(pipeline.settings, diagnostic_only=True,
               torchvision_imported='torchvision' in sys.modules))
    return records


def cpu_nms(raw, detection):
    import torch
    from ultralytics.utils import nms, ops
    with torch.inference_mode():
        rows = nms.non_max_suppression(torch.from_numpy(raw.copy()),
            conf_thres=OPTIONS['conf'], iou_thres=OPTIONS['iou'], max_det=OPTIONS['max_det'],
            nc=11, agnostic=OPTIONS['agnostic_nms'], end2end=False)[0]
        rows[:, :4] = ops.scale_boxes((640,640), rows[:, :4], (detection['height'], detection['width']))
    return dict(geometry(detection['width'], detection['height']), detections=[dict(class_id=int(b[5]),
        confidence=float(b[4]), box=[float(x) for x in b[:4]]) for b in rows.tolist()])


def compare_raw(cpu, gpu):
    import numpy as np
    scores_cpu, scores_gpu = cpu[0,4:].max(axis=0), gpu[0,4:].max(axis=0)
    above_cpu, above_gpu = scores_cpu > OPTIONS['conf'], scores_gpu > OPTIONS['conf']
    crossed = np.flatnonzero(above_cpu != above_gpu)
    return dict(box_max_abs_error=float(np.max(np.abs(cpu[:,:4]-gpu[:,:4]))),
        class_score_max_abs_error=float(np.max(np.abs(cpu[:,4:]-gpu[:,4:]))),
        cpu_candidates_above_threshold=int(above_cpu.sum()), gpu_candidates_above_threshold=int(above_gpu.sum()),
        confidence_threshold_crossings=[dict(candidate_index=int(j), cpu_score=float(scores_cpu[j]),
            gpu_score=float(scores_gpu[j]), cpu_class=int(cpu[0,4:,j].argmax()),
            gpu_class=int(gpu[0,4:,j].argmax())) for j in crossed])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--upstream-source', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = None
    report = dict(diagnostic_complete=False, python_four_image_comparison_passed=False,
                  scope='Correctness diagnosis only; no speed evidence, no changed thresholds', cases={})
    try:
        output = new_output(args.output)
        snapshot = output/'source_snapshot'
        snapshot.mkdir()
        sources = [Path(__file__), Path(__file__).with_name('benchmark_python.py'),
                   Path(__file__).with_name('compare_image_detection.py')]
        report['source_sha256'] = {path.name:sha256(path) for path in sources}
        for path in sources:
            shutil.copy2(path, snapshot/path.name)
        manifest = read_json(args.bundle/'manifest.json')
        report['reference_manifest_sha256'] = sha256(args.bundle/'manifest.json')
        for item in manifest['cases']:
            for extension,key in [('png','image_sha256'),('input.bin','input_sha256')]:
                require(sha256(args.bundle/f'{item["name"]}.{extension}') == item[key], 'Frozen input changed')
        pipeline = Pipeline(args.weights.resolve(), args.upstream_source.resolve())
        import numpy as np
        import torch
        report['gpu'] = dict(pipeline.versions, compiled_architectures=torch.cuda.get_arch_list())
        gpu = capture(pipeline, args.bundle, manifest, output/'gpu_first')
        repeat = capture(pipeline, args.bundle, manifest, output/'gpu_repeat')
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
        pipeline = Pipeline(args.weights.resolve(), args.upstream_source.resolve(), device='cpu', require_cuda=False)
        cpu = capture(pipeline, args.bundle, manifest, output/'cpu_control')
        report['cpu_replay_nms_implementation'] = ('torchvision.ops.nms' if 'torchvision' in sys.modules
                                                  else 'ultralytics.utils.nms.TorchNMS.nms')
        for item in manifest['cases']:
            name = item['name']
            replay = cpu_nms(gpu[name]['raw'], gpu[name]['detection'])
            write_json(output/'gpu_first'/name/'cpu_nms_on_gpu_raw.json', replay)
            case = dict(gpu_vs_reference=gpu[name]['comparison'], cpu_vs_reference=cpu[name]['comparison'],
                repeat_vs_reference=repeat[name]['comparison'],
                gpu_repeat_vs_first=difference(gpu[name]['detection'], repeat[name]['detection']),
                gpu_repeat_raw_max_abs_error=float(np.max(np.abs(gpu[name]['raw']-repeat[name]['raw']))),
                cpu_nms_on_gpu_raw_vs_gpu=difference(gpu[name]['detection'], replay),
                cpu_nms_on_gpu_raw_vs_reference=difference(item['reference'], replay),
                raw_cpu_vs_gpu=compare_raw(cpu[name]['raw'], gpu[name]['raw']))
            report['cases'][name] = case
        report['diagnostic_complete'] = True
        # This flag describes strict four-image comparisons only; even success
        # here never creates the benchmark's correctness or performance marker.
        report['python_four_image_comparison_passed'] = all(r['comparison']['passed'] and r['comparison']['input_passed']
            for run in (gpu,repeat,cpu) for r in run.values())
        lines = ['# Python pipeline diagnosis', '', 'Diagnostic only; no benchmark was run.', '',
            '| Case | Reference | GPU first | GPU repeat | CPU control | CPU NMS on GPU raw |',
            '|---|---:|---:|---:|---:|---:|']
        for name,case in report['cases'].items():
            first=case['gpu_vs_reference']
            lines.append(f'| {name} | {first["expected_count"]} | {first["actual_count"]} | '
                f'{case["repeat_vs_reference"]["actual_count"]} | {case["cpu_vs_reference"]["actual_count"]} | '
                f'{case["cpu_nms_on_gpu_raw_vs_reference"]["actual_count"]} |')
            print(f'{name}: unmatched GPU detections = {json.dumps(first["unmatched_actual"])}', flush=True)
        lines += ['', f'Strict Python four-image comparisons passed: {report["python_four_image_comparison_passed"]}',
                  '', 'See diagnosis.json for matching, raw-output differences and confidence-threshold crossings.']
        (output/'diagnosis_summary.md').write_text('\n'.join(lines)+'\n')
        (output/'DIAGNOSTIC_COMPLETE.txt').write_text('Evidence collection completed; inspect python_four_image_comparison_passed. No benchmark or regression acceptance is implied.\n')
        print('\n'.join(lines), flush=True)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as error:
        report['error'] = f'{type(error).__name__}: {error}'
        print(f'FAIL: {report["error"]}', file=sys.stderr)
    finally:
        if output is not None:
            write_json(output/'diagnosis.json', report)
    return 0 if report['diagnostic_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
