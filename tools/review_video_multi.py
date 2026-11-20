#!/usr/bin/env python3
"""Audit multi-stream batching and measure existing ledgers; no model/AP execution."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from review_video_single import require, stats


def diagnostic_parity(run, detections, batch_id=0):
    import cv2
    import numpy as np
    from evaluate_visdrone import preprocess, decode_prediction
    actual = np.fromfile(run / 'first_input_b4.f32', dtype=np.float32).reshape(4, 3, 640, 640)
    raw = np.fromfile(run / 'first_output_b4.f32', dtype=np.float32).reshape(4, 15, 8400)
    require(np.isfinite(raw).all(), 'Nonfinite output')
    device_path = run / 'first_device_input_b4.f32'
    if device_path.exists():
        device_input = np.fromfile(device_path, dtype=np.float32).reshape(actual.shape)
        require(np.array_equal(device_input, actual), 'Actual device input differs from leased CPU batch')
    first = {d['slot']: d for d in detections if d['batch_id'] == batch_id}
    results = []
    for slot in range(4):
        if slot not in first:
            require(np.all(actual[slot] == np.float32(114) / np.float32(255)), 'Invalid filler')
            continue
        image = cv2.imread(str(run / f'first_slot{slot}.png'))
        require(image is not None, 'Missing diagnostic image')
        expected, params = preprocess(image)
        require(np.array_equal(actual[slot:slot+1], expected), f'Slot {slot} preprocess mismatch')
        reference, truncated = decode_prediction(raw[slot:slot+1], 1280, 720, params, .25, .7, 300)
        remaining = list(first[slot]['detections'])
        require(len(reference) == len(remaining), 'Detection count mismatch')
        max_delta = 0.0
        for x, y, w, h, conf, category in reference:
            match = None
            for i, d in enumerate(remaining):
                delta = max(abs(a-b) for a, b in zip(d['box'], [x, y, x+w, y+h]))
                if d['class_id'] == int(category)-1 and abs(conf-d['confidence']) <= 1e-6 and delta <= 1e-3:
                    match = i
                    max_delta = max(max_delta, delta)
                    break
            require(match is not None, f'Slot {slot} output mapping/NMS mismatch')
            remaining.pop(match)
        results.append(dict(slot=slot, stream_id=first[slot]['stream_id'], frame_id=first[slot]['frame_id'],
                            preprocess_bitexact=True, output_matches_reference=True,
                            detections=len(reference), max_box_abs_delta_pixels=max_delta,
                            reference_truncated=bool(truncated)))
    return dict(scope='saved_batch_only_no_AP_no_model_rerun', batch_id=batch_id, slots=results,
                device_input_bitexact_to_cpu_batch=True if device_path.exists() else None,
                invalid_slots_checked=4-len(first), invalid_slots_gray=True if len(first) < 4 else None,
                raw_head_finite=True)


def review(directory, diagnostic=False):
    launch = json.loads((directory / 'launch.json').read_text())
    run = directory / 'result'
    summary = json.loads((run / 'summary.json').read_text())
    require(launch['exit_code'] == 0 and summary['completed'], 'Run failed')
    require(summary['batch'] == 4 and summary['contexts'] == 1, 'Unexpected runtime')
    streams = launch['streams']
    n, count = launch['planned_frames'], len(streams)
    require(summary['frames_per_stream'] == n and summary['fps_offered_per_stream'] == 15, 'Wrong plan')
    def csv_rows(name):
        with (run / name).open() as f:
            return list(csv.DictReader(f))
    rows, batches = csv_rows('frames.csv'), csv_rows('batches.csv')
    detections = [json.loads(line) for line in (run / 'detections.jsonl').read_text().splitlines()]
    require(len(rows) == len(detections) == n*count == summary['delivered_real_frames'], 'Missing records')
    require(len(batches) == summary['submitted_batches'], 'Batch count mismatch')
    t0, end = summary['schedule_start_raw_ns'], summary['input_window_end_raw_ns']
    require(end == t0 + n*10**9//15, 'Window shifted')
    releases = [t0 + i*10**9//15 for i in range(n)]
    clocks = ['scheduled_release_ns', 'decoder_submit_ns', 'decoder_output_ns', 'sample_available_ns',
              'read_end_ns', 'queue_enqueue_ns', 'batch_selected_ns', 'preprocess_begin_ns',
              'preprocess_end_ns', 'batch_ready_ns', 'inference_submit_ns', 'inference_complete_ns',
              'postprocess_end_ns', 'result_available_ns']
    pairs = {'e2e': ('scheduled_release_ns', 'result_available_ns'),
             'gate_lateness': ('scheduled_release_ns', 'decoder_submit_ns'),
             'decoder_submit_to_output': ('decoder_submit_ns', 'decoder_output_ns'),
             'decoded_output_to_owned_frame': ('decoder_output_ns', 'read_end_ns'),
             'producer_queue_backpressure': ('read_end_ns', 'queue_enqueue_ns'),
             'queue_residence': ('queue_enqueue_ns', 'batch_selected_ns'),
             'preprocess': ('preprocess_begin_ns', 'preprocess_end_ns'),
             'result_write': ('postprocess_end_ns', 'result_available_ns')}
    spans = defaultdict(list)
    per = {s['stream_id']: [] for s in streams}
    members = defaultdict(list)
    peak = 0
    for i, (r, d) in enumerate(zip(rows, detections)):
        v = {k: int(value) for k, value in r.items()}
        slot, sid, fid, bid = v['slot'], v['stream_id'], v['frame_id'], v['batch_id']
        require(0 <= slot < count and streams[slot]['stream_id'] == sid, 'Slot/stream mismatch')
        require(fid == len(per[sid]), 'Non-FIFO, duplicate or missing frame')
        for key in ['slot', 'stream_id', 'frame_id', 'batch_id', 'valid_mask', 'pts_ns', 'scheduled_release_ns']:
            require(d[key] == v[key], f'Delivery/ledger mismatch: {key}')
        require(v['scheduled_release_ns'] == releases[fid], 'Release shifted')
        require(abs(v['pts_ns']-fid*10**9//15) <= 1, 'PTS mismatch')
        require(all(v[a] <= v[b] for a, b in zip(clocks, clocks[1:])), 'Clock ordering or early decode')
        require(1 <= v['queue_depth_at_selection'] <= 2, 'Unbounded queue')
        require(v['detections'] == len(d['detections']) <= 300, 'Wrong detection count')
        for obj in d['detections']:
            x1, y1, x2, y2 = obj['box']
            require(all(math.isfinite(x) for x in [x1,y1,x2,y2,obj['confidence']]) and
                    0 <= x1 <= x2 <= 1280 and 0 <= y1 <= y2 <= 720 and
                    0 <= obj['class_id'] <= 10 and .25 < obj['confidence'] <= 1, 'Invalid detection')
        due = bisect_right(releases, v['result_available_ns'])
        require(v['due_frames_at_delivery'] == due and v['undelivered_due_after_delivery'] == due-fid-1,
                'Per-stream backlog mismatch')
        peak = max(peak, due*count-i)
        if i:
            require(int(rows[i-1]['result_available_ns']) <= v['result_available_ns'], 'Delivery reordered')
        per[sid].append(v)
        members[bid].append(v)
        for key, (a,b) in pairs.items():
            spans[key].append((v[b]-v[a])/1e6)
    for bid, b in enumerate(batches):
        require(int(b['batch_id']) == bid and members[bid], 'Empty or missing batch')
        slots = [m['slot'] for m in members[bid]]
        mask = sum(1 << s for s in slots)
        require(len(set(slots)) == len(slots) and mask == int(b['valid_mask']), 'Invalid batch members')
        require(int(b['real_frames']) == len(slots), 'Filler counted')
        for m in members[bid]:
            for key in ['valid_mask','batch_selected_ns','batch_ready_ns','inference_submit_ns','inference_complete_ns']:
                require(m[key] == int(b[key]), f'Batch/frame mismatch: {key}')
        if bid:
            require(int(b['inference_submit_ns']) >= int(batches[bid-1]['inference_complete_ns']), 'C1 overlap')
    require(peak == summary['peak_due_minus_delivered_including_inflight'], 'Aggregate pending mismatch')
    last = int(rows[-1]['result_available_ns'])
    require(last == summary['last_delivery_raw_ns'], 'Final clock mismatch')
    window = (end-t0)/1e9
    elapsed = (max(end,last)-t0)/1e9
    per_metrics = []
    for s, raw_summary in zip(streams, summary['streams']):
        rs = per[s['stream_id']]
        require(len(rs) == raw_summary['decoded_frames'] == raw_summary['delivered_frames'] == n and
                raw_summary['stream_id'] == s['stream_id'] and raw_summary['slot'] == s['slot'], 'Stream totals mismatch')
        require(raw_summary['fifo_highwater'] <= 2, 'FIFO capacity exceeded')
        window_count = sum(r['result_available_ns'] <= end for r in rs)
        latency = [(r['result_available_ns']-r['scheduled_release_ns'])/1e6 for r in rs]
        per_metrics.append(dict(stream_id=s['stream_id'], slot=s['slot'], delivered=n,
                                delivered_by_input_window_end=window_count, backlog_at_input_window_end=n-window_count,
                                completion_fps_common_window_including_drain=n/elapsed,
                                e2e_ms=stats(latency), first_last_e2e_ms=[latency[0],latency[-1]],
                                fifo_highwater=raw_summary['fifo_highwater']))
    within = sum(s['delivered_by_input_window_end'] for s in per_metrics)
    result = dict(status='multi_stream_fixed_release_batch_mapping_and_delivery_verified', scope=summary['scope'],
                  model_changed=False, model_accuracy_retested=False, streams=count, frames_per_stream=n,
                  planned_real_frames=n*count, delivered_real_frames=len(rows), missing_frames=0, duplicates=0,
                  filler_slots_counted=0, early_decode_frames=0, shifted_release_frames=0,
                  batch=4, contexts=1, launch=summary['launch'], batch_wait_ms=summary['batch_wait_ms'],
                  submitted_batches=len(batches), valid_frames_per_batch=stats([int(b['real_frames']) for b in batches]),
                  batch_mask_counts=dict(Counter(b['valid_mask'] for b in batches)),
                  batch_reason_counts=dict(Counter(b['reason'] for b in batches)),
                  fps_offered=count*15, input_window_seconds=window, delivered_by_input_window_end=within,
                  backlog_at_input_window_end=len(rows)-within, completed_fps_within_input_window=within/window,
                  completion_fps_including_drain=len(rows)/elapsed, drain_after_input_window_ms=max(0,last-end)/1e6,
                  peak_due_minus_delivered_including_inflight=peak, per_stream=per_metrics,
                  stage_ms={k:stats(v) for k,v in spans.items()},
                  batch_stage_ms={k:stats([(int(b[z])-int(b[a]))/1e6 for b in batches]) for k,a,z in [
                      ('prepare_all_valid_slots_and_pinned_copy','batch_selected_ns','batch_ready_ns'),
                      ('inference_host_with_transfers','inference_submit_ns','inference_complete_ns')]},
                  cuda_event_ms={k:stats([float(b[k]) for b in batches]) for k in ['h2d_ms','gpu_inference_ms','d2h_ms']},
                  diagnostic_first=summary['diagnostic_first'], delivery_boundary=summary['delivery_boundary'],
                  limitations=['short integration observation; no controlled clock/power or long stability claim',
                               'CPU preprocessing, ordinary enqueue; no Graph',
                               'decode interval includes codec buffering and downstream backpressure',
                               'FIFO 2 plus producer-owned frame and decoder internal buffers; pending is not queue size'])
    if 'preparation_mode' in summary:
        mode = summary['preparation_mode']
        previous_use = {}
        overlap = []
        for bid, b in enumerate(batches):
            selected, cpu_end, copy_begin, ready = [int(b[k]) for k in
                ['batch_selected_ns','cpu_prepare_end_ns','pinned_copy_begin_ns','batch_ready_ns']]
            require(selected <= cpu_end <= copy_begin <= ready, 'Preparation ownership clock order')
            buffer_id = int(b['preparation_buffer_id'])
            require(buffer_id in (range(2) if mode == 'overlap' else range(1)), 'Unexpected preparation buffer')
            if buffer_id in previous_use:
                require(selected >= previous_use[buffer_id], 'Reused batch buffer before previous delivery')
            previous_use[buffer_id] = max(m['result_available_ns'] for m in members[bid])
            for m in members[bid]:
                require(m['preprocess_end_ns'] <= cpu_end and all(m[k] == int(b[k]) for k in
                    ['cpu_prepare_end_ns','pinned_copy_begin_ns','preparation_buffer_id']), 'Preparation frame mapping mismatch')
            if bid:
                previous = batches[bid-1]
                overlap.append(max(0, min(cpu_end,int(previous['inference_complete_ns'])) -
                                      max(selected,int(previous['inference_submit_ns']))) / 1e6)
        result['preparation_mode'] = mode
        result['cpu_batch_buffers'] = summary['cpu_batch_buffers']
        for name, a, z in [('cpu_prepare','batch_selected_ns','cpu_prepare_end_ns'),
                           ('prepared_wait_for_consumer','cpu_prepare_end_ns','pinned_copy_begin_ns'),
                           ('pinned_copy','pinned_copy_begin_ns','batch_ready_ns')]:
            result['batch_stage_ms'][name] = stats([(int(b[z])-int(b[a]))/1e6 for b in batches])
        # Selected -> batch-ready includes waiting for the consumer in overlap
        # mode; the old aggregate is retained for compatibility, not CPU cost.
        result['preparation_timing_note'] = 'Use cpu_prepare for work; selected-to-ready also includes waiting for consumer in overlap mode'
        result['overlap_with_previous_inference_ms'] = stats(overlap) if overlap else None
        result['batches_overlapping_previous_inference'] = sum(v > 0 for v in overlap)
        result['buffer_reused_before_previous_delivery'] = 0
    if 'input_mode' in summary:
        result['input_mode'] = summary['input_mode']
        result['result_mode'] = summary['result_mode']
        result['result_snapshot_buffers'] = summary['result_snapshot_buffers']
        result_reuse = {}
        post_overlap, gaps, snapshots, handoff_waits = [], [], [], []
        for bid,b in enumerate(batches):
            complete, snap, begin = [int(b[k]) for k in
                ['inference_complete_ns','output_snapshot_end_ns','result_begin_ns']]
            require(complete <= snap <= begin, 'Output snapshot/consumer clock order')
            rb = int(b['result_buffer_id'])
            require(rb in (range(2) if summary['result_mode'] == 'overlap' else range(1)), 'Invalid result buffer')
            if rb in result_reuse:
                require(int(b['inference_submit_ns']) >= result_reuse[rb], 'Result slot reused before delivery')
            last_delivery = max(m['result_available_ns'] for m in members[bid])
            result_reuse[rb] = last_delivery
            for m in members[bid]:
                require(begin <= m['postprocess_end_ns'] and all(m[k] == int(b[k]) for k in
                    ['output_snapshot_end_ns','result_begin_ns','result_buffer_id']), 'Result handoff frame mismatch')
            snapshots.append((snap-complete)/1e6)
            handoff_waits.append((begin-snap)/1e6)
            if bid:
                prev=batches[bid-1]
                prev_delivery=max(m['result_available_ns'] for m in members[bid-1])
                post_overlap.append(max(0,min(complete,prev_delivery)-
                    max(int(b['inference_submit_ns']),int(prev['result_begin_ns'])))/1e6)
                gaps.append((int(b['inference_submit_ns'])-int(prev['inference_complete_ns']))/1e6)
        result['batch_stage_ms']['output_snapshot'] = stats(snapshots)
        result['batch_stage_ms']['result_handoff_wait'] = stats(handoff_waits)
        result['batch_stage_ms']['inference_interbatch_gap'] = stats(gaps) if gaps else None
        result['previous_result_processing_overlapped_ms'] = stats(post_overlap) if post_overlap else None
        result['batches_overlapping_previous_result_processing'] = sum(x>0 for x in post_overlap)
        result['result_buffer_reused_before_delivery'] = 0
        result['input_cpu_copy_bytes_per_batch'] = 0 if summary['input_mode']=='direct' else 4*3*640*640*4
        result['input_timing_note'] = 'Direct mode pinned_copy field measures selection overhead only; H2D still occurs'
    if diagnostic:
        result['diagnostic_parity'] = diagnostic_parity(run, detections)
        if summary.get('diagnostic_batches', 0) > 1:
            result['diagnostic_batches'] = [result['diagnostic_parity']] + [
                diagnostic_parity(run / f'diagnostic_batch{bid}', detections, bid)
                for bid in range(1, min(summary['diagnostic_batches'],len(batches)))]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--diagnostic', action='store_true')
    args = p.parse_args()
    result = review(args.run, args.diagnostic)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','streams','completion_fps_including_drain',
                                          'backlog_at_input_window_end','batch_mask_counts']}))

if __name__ == '__main__':
    main()
