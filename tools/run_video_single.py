#!/usr/bin/env python3
"""Run the single- or multi-stream C++ pipeline on Jetson using the frozen delivery.

Loads the existing Engine and original verified board libraries in manifest
order. No Engine building, model evaluation, power policy changes or sudo.
"""
import argparse
import hashlib
import json
import os
import resource
import time
from pathlib import Path
import subprocess


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--executable', type=Path, required=True)
    p.add_argument('--delivery', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument('--stream-id', type=int)
    selection.add_argument('--streams', type=int, nargs='+', help='Stable slot order for multi-stream executable')
    p.add_argument('--frames', type=int, default=0, help='0: whole frozen file, otherwise declared prefix')
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--diagnostic-first', action='store_true')
    p.add_argument('--preparation-mode', choices=['baseline','reuse','overlap'])
    p.add_argument('--input-mode', choices=['copy','direct'])
    p.add_argument('--result-mode', choices=['inline','overlap'])
    p.add_argument('--diagnostic-batches', type=int, default=0)
    p.add_argument('--tegrastats', action='store_true', help='Sample board state every second during the whole child lifetime')
    identity = p.add_mutually_exclusive_group(required=True)
    identity.add_argument('--verify-artifacts', action='store_true', help='First integration: hash only Engine + used libraries')
    identity.add_argument('--identity-reference', type=Path, help='Reuse prior launch.json identity; no repeat hashing')
    args = p.parse_args()
    delivery = json.loads(args.delivery.read_text())
    manifest = json.loads((args.inputs / 'video_manifest.json').read_text())
    ids = args.streams if args.streams is not None else [args.stream_id]
    if len(set(ids)) != len(ids) or (args.streams is not None and not 2 <= len(ids) <= 4):
        p.error('Use 2..4 unique stream IDs for multi-stream')
    streams = [next(s for s in manifest['streams'] if s['stream_id'] == i) for i in ids]
    stream = streams[0]
    frames = args.frames or min(s['frames'] for s in streams)
    if frames < 1 or any(frames > s['frames'] for s in streams):
        p.error('Frame extent must be within the frozen input')
    engine = delivery['board_engine_already_present']
    libraries = delivery['original_verified_board_LD_PRELOAD'].split(':')
    relative = delivery['library_preload_order_relative_to_bundle']
    if len(libraries) != len(relative) or any(Path(a).name != Path(b).name for a, b in zip(libraries, relative)):
        raise ValueError('Delivery library order/path mismatch')
    record = {'engine': engine, 'engine_sha256_expected': delivery['files_sha256'][delivery['engine']],
              'libraries': libraries, 'delivery': str(args.delivery.resolve()),
              'video': str((args.inputs / stream['video']).resolve()),
              'video_sha256_from_manifest': stream['sha256'],
              'video_manifest_sha256': digest(args.inputs / 'video_manifest.json'),
              'stream_id': args.stream_id, 'frozen_file_frames': stream['frames'], 'planned_frames': frames,
              'input_scope': 'whole_file' if frames == stream['frames'] else 'declared_prefix',
              'fps_offered': 15, 'source_timebase_status': manifest['source_timebase_status'],
              'model_modified': False, 'accuracy_evaluation': False,
              'artifact_identity_rehashed': args.verify_artifacts,
              'artifact_identity_reference': str(args.identity_reference.resolve()) if args.identity_reference else None}
    if args.streams is not None:
        for key in ('video', 'video_sha256_from_manifest', 'stream_id', 'frozen_file_frames', 'input_scope'):
            record.pop(key)
        record['streams'] = [dict(stream_id=s['stream_id'], slot=slot, video=str((args.inputs / s['video']).resolve()),
                                  video_sha256_from_manifest=s['sha256'], frozen_file_frames=s['frames'],
                                  planned_frames=frames, input_scope='whole_file' if frames == s['frames'] else 'declared_prefix')
                             for slot, s in enumerate(streams)]
        record['planned_real_frames'] = frames * len(streams)
        record['fps_offered'] = 15 * len(streams)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    exit_code = 1
    try:
        if args.verify_artifacts:
            checks = [(engine, record['engine_sha256_expected'])] + [
                (path, delivery['files_sha256'][key]) for path, key in zip(libraries, relative)]
            record['artifact_checks'] = []
            for path, expected in checks:
                actual = digest(path)
                record['artifact_checks'].append({'path': path, 'sha256': actual, 'matches': actual == expected})
                if actual != expected:
                    raise ValueError(f'Frozen model/library mismatch: {path}')
        else:
            previous = json.loads(args.identity_reference.read_text())
            if (not previous.get('artifact_identity_verified') or previous['engine'] != engine or
                    previous['libraries'] != libraries or
                    previous['engine_sha256_expected'] != record['engine_sha256_expected']):
                raise ValueError('Identity reference does not describe this frozen model')
        record['artifact_identity_verified'] = True
        command = [str(args.executable.resolve()), '--engine', engine,
                   '--output', str((args.run_dir / 'result').resolve()), '--frames', str(frames), '--warmup', '5']
        if args.streams is None:
            command.extend(['--video', record['video'], '--stream-id', str(args.stream_id)])
        else:
            for selected in record['streams']:
                command.extend(['--stream', str(selected['stream_id']), selected['video']])
        if args.preparation_mode:
            if args.streams is None:
                raise ValueError('Preparation mode requires --streams')
            command.extend(['--preparation-mode', args.preparation_mode])
            record['preparation_mode'] = args.preparation_mode
        for option in ['input_mode','result_mode']:
            value = getattr(args, option)
            if value:
                command.extend(['--'+option.replace('_','-'), value])
                record[option] = value
        if args.diagnostic_batches:
            command.extend(['--diagnostic-batches', str(args.diagnostic_batches)])
        if args.diagnostic_first:
            command.append('--diagnostic-first')
        record['command'] = command
        record['executable_sha256'] = digest(args.executable)
        env = os.environ.copy()
        env['LD_PRELOAD'] = ':'.join(libraries)
        with (args.run_dir / 'process.log').open('w') as log, (args.run_dir / 'tegrastats.log').open('w') as telemetry:
            sampler = None
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            started = time.monotonic()
            try:
                if args.tegrastats:
                    sampler = subprocess.Popen(['/usr/bin/tegrastats', '--interval', '1000'],
                                               stdout=telemetry, stderr=subprocess.STDOUT)
                result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=max(60, frames * len(streams) * 2))
            finally:
                usage = resource.getrusage(resource.RUSAGE_CHILDREN)
                record['child_resource_observation'] = dict(
                    scope='whole_process_including_model_load_warmup_and_drain',
                    elapsed_seconds=time.monotonic()-started,
                    user_cpu_seconds=usage.ru_utime-before.ru_utime,
                    system_cpu_seconds=usage.ru_stime-before.ru_stime,
                    max_rss_kib=usage.ru_maxrss)
                if sampler is not None:
                    sampler.terminate()
                    try:
                        sampler.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        sampler.kill()
                        sampler.wait()
                    record['tegrastats'] = '1 second samples during whole child lifetime; no power/clock changes'
        exit_code = result.returncode
    except Exception as error:
        record['launcher_error'] = str(error)
    record['exit_code'] = exit_code
    (args.run_dir / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'run_dir': str(args.run_dir), 'exit_code': exit_code,
                      'identity_rehashed': args.verify_artifacts}))
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
