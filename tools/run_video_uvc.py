#!/usr/bin/env python3
"""Run four same-host MJPEG loopback sources and the frozen realtime detector."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from run_video_single import digest


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'delivery', 'inputs', 'identity-reference', 'run-dir'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=6)
    parser.add_argument('--stall-ms', type=int, default=0)
    parser.add_argument('--pause-start-frame', type=int, default=0)
    parser.add_argument('--pause-frames', type=int, default=0)
    parser.add_argument('--pause-stagger-frames', type=int, default=0)
    args = parser.parse_args()
    pauses = []
    if min(args.pause_start_frame, args.pause_frames, args.pause_stagger_frames) < 0:
        parser.error('Pause positions must be nonnegative')
    if args.pause_frames:
        for stream in range(4):
            begin = args.pause_start_frame + stream * args.pause_stagger_frames
            end = begin + args.pause_frames
            if end >= args.seconds * 24:
                parser.error('Every pause needs a recovery inside the test window')
            pauses.append(dict(stream_id=stream, start_frame=begin, end_frame=end))
    manifest = json.loads((args.inputs / 'manifest.json').read_text())
    if args.seconds < 1 or args.seconds > 60 or manifest['source_fps'] != 24:
        parser.error('Use a 1..60 second declared 24 Hz simulation')
    if len(manifest['streams']) != 4 or any(len(s['frames']) < args.seconds * 24 for s in manifest['streams']):
        parser.error('Prepared four-stream prefix is too short')

    delivery = json.loads(args.delivery.read_text())
    previous = json.loads(args.identity_reference.read_text())
    engine = delivery['board_engine_already_present']
    libraries = delivery['original_verified_board_LD_PRELOAD'].split(':')
    if (not previous['artifact_identity_verified'] or previous['engine'] != engine or
            previous['libraries'] != libraries or
            previous['engine_sha256_expected'] != delivery['files_sha256'][delivery['engine']]):
        raise ValueError('Frozen delivery identity reference mismatch')

    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    detector = args.build.resolve() / 'detect_video_realtime'
    sender = args.build.resolve() / 'mjpeg_v4l2_sender'
    source_command = [str(sender), str(args.inputs.resolve()), str(run / 'sender'),
                      str(run / 'result/start_raw_ns.txt'), str(args.seconds * 24),
                      str(args.pause_start_frame), str(args.pause_frames), str(args.pause_stagger_frames)]
    command = [str(detector), '--engine', engine, '--output', str(run / 'result'),
               '--duration-seconds', str(args.seconds), '--capture-fps', '24',
               '--simulation-tags', '1', '--stall-ms', str(args.stall_ms)]
    for stream in range(4):
        command += ['--uvc-stream', str(stream), f'/dev/video{stream + 10}']
    record = dict(command=command, source_command=source_command, model_changed=False,
                  model_accuracy_retested=False, engine=engine, libraries=libraries,
                  engine_sha256_expected=previous['engine_sha256_expected'],
                  artifact_identity_reference=str(args.identity_reference), artifact_identity_rehashed=False,
                  input_manifest_sha256=digest(args.inputs / 'manifest.json'),
                  detector_sha256=digest(detector), sender_sha256=digest(sender),
                  scope='four virtual V4L2 MJPG devices; not physical USB/UVC performance',
                  age_origin='same-host tagged source schedule CLOCK_MONOTONIC_RAW',
                  frames_per_stream=args.seconds * 24, seconds=args.seconds, stall_ms=args.stall_ms,
                  supply_pauses=pauses, capture_starved_timeout_ms=250)
    env = os.environ.copy()
    env['LD_PRELOAD'] = ':'.join(libraries)
    source = capture = telemetry = None
    code = 1
    started = time.monotonic()
    with (run / 'sender.log').open('w') as source_log, (run / 'detector.log').open('w') as log, \
            (run / 'tegrastats.log').open('w') as stats:
        try:
            source = subprocess.Popen(source_command, stdout=source_log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 20
            while not (run / 'sender/ready').exists():
                if source.poll() is not None:
                    raise RuntimeError('Sender failed before opening all four devices; see sender.log')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Sender readiness timed out')
                time.sleep(.05)
            telemetry = subprocess.Popen(['/usr/bin/tegrastats', '--interval', '1000'], stdout=stats,
                                         stderr=subprocess.STDOUT)
            capture = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            code = capture.wait(timeout=args.seconds + 40)
            record['detector_exit_code'] = code
            # On failure the sender may still await t0; stop it without waiting a minute.
            if code:
                stop(source)
            else:
                source.wait(timeout=5)
            record['sender_exit_code'] = source.returncode
            if source.returncode:
                code = 1
        except Exception as error:
            code = 1
            record['error'] = str(error)
        finally:
            stop(capture)
            stop(source)
            stop(telemetry)
    record['wall_seconds_including_setup'] = time.monotonic() - started
    record['exit_code'] = code
    (run / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(run_dir=str(run), exit_code=code)))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
