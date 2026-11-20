#!/usr/bin/env python3
"""Match one completed decode run to its frozen inputs; no GPU work."""
import argparse
import csv
import json
from pathlib import Path


def review(manifest_path, run):
    manifest = json.loads(manifest_path.read_text())
    summary = json.loads((run / 'summary.json').read_text())
    if not summary['decode_success'] or summary['max_frames_per_stream'] != 0:
        raise ValueError('Expected a successful full-file decode run')
    if len(summary['streams']) != len(manifest['streams']):
        raise ValueError('Stream count mismatch')
    results = []
    for expected, observed in zip(manifest['streams'], summary['streams']):
        stream_id = expected['stream_id']
        if observed['stream_id'] != stream_id or observed['error'] or not observed['eos']:
            raise ValueError(f'Stream {stream_id}: error, missing EOS or wrong stream ID')
        if Path(observed['file']).name != expected['video']:
            raise ValueError(f'Stream {stream_id}: wrong video')
        if summary['backend'] == 'jetson' and not all(
                word in observed['decoder_src_caps'] for word in ('memory:NVMM', 'NV12')):
            raise ValueError(f'Stream {stream_id}: expected actual NVMM/NV12 decoder output')
        with (run / f'stream{stream_id}.csv').open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != expected['frames'] or observed['frames'] != len(rows):
            raise ValueError(f'Stream {stream_id}: missing or extra frames')
        previous_end = observed['pipeline_start_raw_ns']
        for i, row in enumerate(rows):
            values = {key: int(value) for key, value in row.items()}
            if values['stream_id'] != stream_id or values['frame_id'] != i:
                raise ValueError(f'Stream {stream_id}: duplicate, missing or reordered frame ID')
            if abs(values['pts_ns'] - i * 1_000_000_000 // 15) > 1:
                raise ValueError(f'Stream {stream_id}: PTS mismatch at {i}')
            if not previous_end <= values['read_begin_raw_ns'] <= values['read_end_raw_ns']:
                raise ValueError(f'Stream {stream_id}: inconsistent RAW read interval')
            previous_end = values['read_end_raw_ns']
            if (values['width'], values['height'], values['owned_stride'], values['owned_bytes']) != (
                    1280, 720, 3840, 1280 * 720 * 3) or values['mapped_stride'] < 3840:
                raise ValueError(f'Stream {stream_id}: image layout mismatch')
        if observed['first_pts_ns'] != int(rows[0]['pts_ns']) or observed['last_pts_ns'] != int(rows[-1]['pts_ns']):
            raise ValueError(f'Stream {stream_id}: summary PTS mismatch')
        if observed['application_copy_bytes'] != len(rows) * 1280 * 720 * 3:
            raise ValueError(f'Stream {stream_id}: copy accounting mismatch')
        results.append({'stream_id': stream_id, 'video': expected['video'],
                        'video_sha256_from_manifest': expected['sha256'],
                        'frames': len(rows), 'missing': 0, 'duplicates': 0,
                        'pts_errors': 0, 'dimensions_and_stride_pass': True,
                        'eos': True, 'decoder_src_caps': observed['decoder_src_caps'],
                        'application_copy_bytes': observed['application_copy_bytes']})
    return {'status': 'full_decode_matches_frozen_inputs', 'backend': summary['backend'],
            'input_manifest': str(manifest_path.resolve()), 'run': str(run.resolve()),
            'streams': results, 'total_frames': sum(r['frames'] for r in results),
            'scope': 'Decode/copy correctness only. Includes read-ahead and preview/CSV work; '
                     'not inference, model accuracy, realtime FPS, E2E latency or stability acceptance.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.manifest, args.run)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f"PASS: {result['total_frames']} frames across {len(result['streams'])} streams")


if __name__ == '__main__':
    main()
