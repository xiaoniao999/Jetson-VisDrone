#!/usr/bin/env python3
"""Review recorded single-stream scheduling/delivery, optionally one diagnostic frame.

No model execution or AP scoring. Diagnostic parity reuses the existing CPU
pre/postprocessing reference on a previously saved decoded frame and raw output.
"""
import argparse
from bisect import bisect_right
import csv
import json
import math
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def stats(values):
    values = sorted(values)
    return {'mean': sum(values) / len(values),
            'p95': values[math.ceil(len(values) * .95) - 1],
            'p99': values[math.ceil(len(values) * .99) - 1],
            'max': values[-1]}


def diagnostic_parity(run, detections):
    import cv2
    import numpy as np
    from evaluate_visdrone import preprocess, decode_prediction
    image = cv2.imread(str(run / 'first_decoded.png'))
    require(image is not None, 'Missing diagnostic decoded frame')
    expected, params = preprocess(image)
    actual = np.fromfile(run / 'first_input_b4.f32', dtype=np.float32).reshape(4, 3, 640, 640)
    raw = np.fromfile(run / 'first_output_b4.f32', dtype=np.float32).reshape(4, 15, 8400)
    require(np.array_equal(actual[:1], expected), 'Video preprocessing differs from existing reference')
    require(np.all(actual[1:] == np.float32(114) / np.float32(255)), 'Invalid filler slots')
    require(np.isfinite(raw).all(), 'Non-finite raw head')
    reference, truncated = decode_prediction(raw[:1], 1280, 720, params, .25, .7, 300)
    observed = detections[0]['detections']
    require(len(reference) == len(observed), 'Slot-0 detection count differs from existing reference')
    # Equal confidence ties may have different sort order. Match one-to-one.
    remaining = list(observed)
    max_box_delta = 0.0
    for x, y, w, h, confidence, category in reference:
        match = None
        for i, item in enumerate(remaining):
            delta = max(abs(a - b) for a, b in zip(item['box'], [x, y, x + w, y + h]))
            if (item['class_id'] == int(category) - 1 and
                    abs(item['confidence'] - confidence) <= 1e-6 and delta <= 1e-3):
                match = i
                max_box_delta = max(max_box_delta, delta)
                break
        require(match is not None, 'Slot-0 NMS/class/coordinate result differs from reference')
        remaining.pop(match)
    return {'scope': 'one_saved_frame_only_no_AP_no_model_rerun',
            'valid_slot_input_bitexact_to_existing_preprocess': True,
            'three_filler_slots_constant_114_over_255': True,
            'raw_head_finite': True, 'reference_detection_count': len(reference),
            'detected_classes': sorted({item['class_id'] for item in observed}),
            'slot0_nms_and_coordinates_match': True,
            'max_box_abs_delta_pixels': max_box_delta, 'reference_truncated': bool(truncated)}


def review(directory, diagnostic=False):
    launch = json.loads((directory / 'launch.json').read_text())
    run = directory / 'result'
    summary = json.loads((run / 'summary.json').read_text())
    require(launch['exit_code'] == 0 and summary['completed'] and not summary['error'], 'Run did not complete')
    n = launch['planned_frames']
    require(n > 0 and summary['planned_frames'] == n and summary['fps_offered'] == 15, 'Wrong input plan')
    require(summary['batch'] == 4 and summary['valid_mask'] == [True, False, False, False], 'Invalid B4 mask')
    with (run / 'frames.csv').open() as f:
        rows = list(csv.DictReader(f))
    detections = [json.loads(line) for line in (run / 'detections.jsonl').read_text().splitlines()]
    require(len(rows) == len(detections) == n, 'Missing/extra ledger or delivery records')
    for field in ['decoded_frames', 'submitted_batches', 'delivered_real_frames']:
        require(summary[field] == n, f'Bad {field}')
    t0 = summary['schedule_start_raw_ns']
    releases = [t0 + i * 1_000_000_000 // 15 for i in range(n)]
    time_order = ['scheduled_release_ns', 'decoder_submit_ns', 'decoder_output_ns',
                  'sample_available_ns', 'read_end_ns', 'preprocess_begin_ns', 'preprocess_end_ns',
                  'batch_ready_ns', 'inference_submit_ns', 'inference_complete_ns',
                  'postprocess_end_ns', 'result_available_ns']
    spans = {name: [] for name in ['e2e', 'gate_lateness', 'decoder_submit_to_output',
                                    'decoded_output_to_owned_frame', 'preprocess', 'batch_prepare',
                                    'inference_host_with_transfers', 'postprocess', 'delivery']}
    deliveries, backlogs = [], []
    for i, (row, detection) in enumerate(zip(rows, detections)):
        values = {k: int(row[k]) for k in time_order}
        require(int(row['stream_id']) == launch['stream_id'] == detection['stream_id'], 'Stream mismatch')
        require(int(row['frame_id']) == int(row['batch_id']) == detection['frame_id'] == detection['batch_id'] == i,
                'Frame/batch identity mismatch')
        require(int(row['valid_mask']) == 1 and detection['valid_mask'] == [True, False, False, False], 'Filler counted')
        require(values['scheduled_release_ns'] == releases[i] == detection['scheduled_release_ns'], 'Release schedule shifted')
        require(abs(int(row['pts_ns']) - i * 1_000_000_000 // 15) <= 1 and int(row['pts_ns']) == detection['pts_ns'], 'PTS mismatch')
        require(all(values[a] <= values[b] for a, b in zip(time_order, time_order[1:])), 'Clock order or early decode')
        require(int(row['read_begin_ns']) <= values['sample_available_ns'], 'Read clock order')
        require(int(row['detections']) == len(detection['detections']) <= 300, 'Detection count mismatch')
        for item in detection['detections']:
            x1, y1, x2, y2 = item['box']
            require(all(math.isfinite(v) for v in [x1, y1, x2, y2, item['confidence']]) and
                    0 <= x1 <= x2 <= 1280 and 0 <= y1 <= y2 <= 720 and
                    .25 < item['confidence'] <= 1 and 0 <= item['class_id'] <= 10,
                    'Invalid delivered box, class or score')
        pairs = {'e2e': ('scheduled_release_ns', 'result_available_ns'),
                 'gate_lateness': ('scheduled_release_ns', 'decoder_submit_ns'),
                 'decoder_submit_to_output': ('decoder_submit_ns', 'decoder_output_ns'),
                 'decoded_output_to_owned_frame': ('decoder_output_ns', 'read_end_ns'),
                 'preprocess': ('preprocess_begin_ns', 'preprocess_end_ns'),
                 'batch_prepare': ('preprocess_end_ns', 'batch_ready_ns'),
                 'inference_host_with_transfers': ('inference_submit_ns', 'inference_complete_ns'),
                 'postprocess': ('inference_complete_ns', 'postprocess_end_ns'),
                 'delivery': ('postprocess_end_ns', 'result_available_ns')}
        for name, (a, b) in pairs.items():
            spans[name].append((values[b] - values[a]) / 1e6)
        delivered = values['result_available_ns']
        require(not deliveries or deliveries[-1] <= delivered, 'Delivery reordered')
        deliveries.append(delivered)
        due = bisect_right(releases, delivered)
        require(due == int(row['due_frames_at_delivery']), 'Due count mismatch')
        require(due - i - 1 == int(row['undelivered_due_after_delivery']), 'Backlog count mismatch')
        backlogs.append(due - i)
    window_end = t0 + n * 1_000_000_000 // 15
    require(summary['input_window_end_raw_ns'] == window_end, 'Input window changed')
    require(summary['last_delivery_raw_ns'] == deliveries[-1] and
            summary['peak_due_minus_delivered_including_inflight'] == max(backlogs), 'Summary delivery/backlog mismatch')
    delivered_in_window = bisect_right(deliveries, window_end)
    result = {'status': 'single_stream_fixed_release_and_delivery_verified',
              'scope': summary['scope'], 'model_changed': False, 'model_accuracy_retested': False,
              'stream_id': launch['stream_id'], 'input_scope': launch['input_scope'],
              'planned_frames': n, 'delivered_real_frames': n, 'filler_slots_counted': 0,
              'missing_frames': 0, 'duplicates': 0, 'early_decode_frames': 0, 'shifted_release_frames': 0,
              'fps_offered': 15, 'batch': 4, 'contexts': 1, 'launch': summary['launch'],
              'input_window_seconds': (window_end - t0) / 1e9,
              'delivered_by_input_window_end': delivered_in_window,
              'backlog_at_input_window_end': n - delivered_in_window,
              'completed_fps_within_input_window': delivered_in_window / ((window_end - t0) / 1e9),
              'completion_fps_including_drain': n / ((max(window_end, deliveries[-1]) - t0) / 1e9),
              'drain_after_input_window_ms': max(0, deliveries[-1] - window_end) / 1e6,
              'peak_due_minus_delivered_including_inflight': max(backlogs),
              'stage_ms': {key: stats(value) for key, value in spans.items()},
              'cuda_event_ms': {key: stats([float(row[key]) for row in rows]) for key in ['h2d_ms', 'gpu_inference_ms', 'd2h_ms']},
              'e2e_over_300ms_frames': sum(v > 300 for v in spans['e2e']),
              'diagnostic_first': summary['diagnostic_first'],
              'latency_first_last_ms': [spans['e2e'][0], spans['e2e'][-1]],
              'delivery_boundary': summary['delivery_boundary'],
              'limitations': ['integration observation, not controlled formal performance',
                             'one real sample per static B4; padded slots excluded',
                             'CPU preprocessing, ordinary enqueue, no Graph',
                             'compressed input may prefetch; no decoded frame before planned release',
                             'decode interval includes codec buffering, not exclusive hardware service']}
    if diagnostic:
        result['diagnostic_parity'] = diagnostic_parity(run, detections)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--diagnostic', action='store_true')
    args = parser.parse_args()
    result = review(args.run, args.diagnostic)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ['status', 'planned_frames', 'backlog_at_input_window_end',
                                                  'completion_fps_including_drain']}))


if __name__ == '__main__':
    main()
