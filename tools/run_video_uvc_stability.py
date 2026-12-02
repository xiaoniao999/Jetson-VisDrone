#!/usr/bin/env python3
"""Bounded four-camera replay with one-second memory samples and rotating process logs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from visdrone_contract import sha256

LIMIT = 2 * 1024 * 1024
CPU_CLOCK_TICKS_PER_SECOND = os.sysconf('SC_CLK_TCK')


def delivery_identity(delivery, reference=None):
    engine = delivery['board_engine_already_present']
    preload = delivery['original_verified_board_LD_PRELOAD']
    libraries = preload.split(':') if preload else []
    relative = delivery['library_preload_order_relative_to_bundle']
    if [Path(path).name for path in libraries] != [Path(path).name for path in relative]:
        raise ValueError('Delivery library order/path mismatch')
    hashes = delivery['files_sha256']
    engine_sha256 = hashes[delivery['engine']]
    expected = [dict(path=path, sha256=hashes[key], matches=True)
                for path, key in zip([engine, *libraries], [delivery['engine'], *relative])]
    previous_checks = None
    if reference is not None:
        previous = json.loads(reference.read_text())
        if (previous.get('artifact_identity_verified') is not True or
                previous.get('engine') != engine or previous.get('libraries') != libraries or
                previous.get('engine_sha256_expected') != engine_sha256):
            raise ValueError('Frozen delivery identity reference mismatch')
        previous_checks = previous.get('artifact_checks')
        if previous_checks is not None and previous_checks != expected:
            raise ValueError('Frozen delivery artifact hashes differ from the reference')
    # Older indirect references recorded the paths but omitted the library hashes.
    if previous_checks is None:
        for check in expected:
            if sha256(check['path']) != check['sha256']:
                raise ValueError(f"Frozen delivery SHA-256 mismatch: {check['path']}")
    return dict(engine=engine, libraries=libraries, engine_sha256_expected=engine_sha256,
                engine_sha256_reference=engine_sha256, artifact_checks=expected,
                artifact_identity_verified=True, artifact_identity_rehashed=previous_checks is None,
                artifact_identity_reference=str(reference.resolve()) if reference is not None else None)


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class RingLog:
    """One writer per file, three complete-line segments; no growing record list."""
    def __init__(self, path, header=''):
        self.path = path
        self.header = header
        self.file = path.open('w')
        self.file.write(header)
        self.size = len(header.encode())
        self.rotations = 0

    def write(self, line):
        length = len(line.encode())
        if length + len(self.header.encode()) > LIMIT:
            raise ValueError('Oversized log record')
        if self.size + length > LIMIT:
            self.file.close()
            older, recent = Path(str(self.path) + '.2'), Path(str(self.path) + '.1')
            older.unlink(missing_ok=True)
            if recent.exists():
                recent.rename(older)
            self.path.rename(recent)
            self.file = self.path.open('w')
            self.file.write(self.header)
            self.size = len(self.header.encode())
            self.rotations += 1
        self.file.write(line)
        self.file.flush()
        self.size += length

    def close(self):
        self.file.close()
        Path(str(self.path) + '.rotation.json').write_text(json.dumps(
            dict(segment_limit_bytes=LIMIT, retained_segments=3, rotations=self.rotations)) + '\n')


def process_memory(pid, unavailable=None):
    values = {}
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            key, _, value = line.partition(':')
            if key in {'VmRSS', 'VmHWM', 'RssAnon', 'RssFile', 'Threads'}:
                values[key] = int(value.split()[0])
        values['fds'] = len(list(Path(f'/proc/{pid}/fd').iterdir()))

        # comm (field 2) may contain spaces or parentheses. Parse after its final
        # ')' so fields 14/15 remain utime/stime, rather than indexing split(comm).
        # These are cumulative process/thread-group times; child processes and
        # the independently sampled sender are not included in detector CPU.
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        values['cpu_user_seconds'] = int(stat[11]) / CPU_CLOCK_TICKS_PER_SECOND
        values['cpu_system_seconds'] = int(stat[12]) / CPU_CLOCK_TICKS_PER_SECOND
        values['cpu_total_seconds'] = values['cpu_user_seconds'] + values['cpu_system_seconds']
    except (FileNotFoundError, ProcessLookupError, PermissionError) as error:
        # /proc may disappear or deny fd inspection while a process exits.
        # Telemetry is best-effort; keep the child exit code authoritative and
        # record missing samples instead of aborting a completed benchmark.
        if unavailable is not None:
            reason = type(error).__name__
            unavailable[reason] = unavailable.get(reason, 0) + 1
        return None
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'delivery', 'inputs', 'run-dir'):
        parser.add_argument('--' + key, type=Path, required=True)
    identity_args = parser.add_mutually_exclusive_group(required=True)
    identity_args.add_argument('--verify-artifacts', action='store_true',
                               help='Hash the board engine and preload libraries against the delivery manifest')
    identity_args.add_argument('--identity-reference', type=Path, help='Reuse a verified launch.json for this delivery')
    parser.add_argument('--seconds', type=int, default=1800)
    parser.add_argument('--detection-hz', type=int, default=12, choices=range(1, 25))
    parser.add_argument('--stage-timing', action='store_true')
    parser.add_argument('--execution', choices=['enqueue', 'graph'], default='enqueue')
    parser.add_argument('--video-path', choices=['cpu', 'nvmm'], default='cpu')
    parser.add_argument('--h2d-mode', choices=['serial', 'slots-serial', 'overlap', 'zero-copy'], default='serial')
    parser.add_argument('--prepare-policy', choices=['eager', 'paced', 'sample-aware', 'sample-ready'], default='eager')
    parser.add_argument('--memory-policy', choices=['legacy', 'compact'], default='legacy')
    parser.add_argument('--memory-rollup', action='store_true')
    parser.add_argument('--prepare-margin-ms', type=int, default=6)
    parser.add_argument('--normalize-mode', choices=['divide', 'lookup'], default='divide')
    parser.add_argument('--prepare-workers', type=int, choices=[1, 2, 4], default=1)
    parser.add_argument('--trace-seconds', type=int, default=0)
    parser.add_argument('--trace-delay-seconds', type=int, default=10)
    parser.add_argument('--nsys', default='/usr/local/bin/nsys')
    args = parser.parse_args()
    if not (20 if args.trace_seconds else 60) <= args.seconds <= 86400:
        parser.error('Duration must be 60..86400 seconds, or at least 20 seconds for tracing')
    if args.trace_seconds and not (1 <= args.trace_seconds <= 30 and args.trace_delay_seconds >= 0
                                  and args.trace_delay_seconds + args.trace_seconds < args.seconds):
        parser.error('Trace window must fit inside the run and last at most 30 seconds')
    manifest = json.loads((args.inputs / 'manifest.json').read_text())
    lengths = {len(stream['frames']) for stream in manifest['streams']}
    if len(manifest['streams']) != 4 or len(lengths) != 1 or manifest['source_fps'] != 24:
        parser.error('Requires four equal-length prepared 24 Hz clips')
    clip_frames = lengths.pop()
    delivery = json.loads(args.delivery.read_text())
    identity = delivery_identity(delivery, args.identity_reference)

    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    build = args.build.resolve()
    source_command = [str(build / 'mjpeg_v4l2_sender'), str(args.inputs.resolve()),
                      str(run / 'sender'), str(run / 'result/start_raw_ns.txt'),
                      str(args.seconds * 24), '0', '0', '0', str(clip_frames), '2',
                      'exact' if args.memory_policy == 'compact' else 'legacy']
    command = [str(build / 'detect_video_realtime'), '--engine', identity['engine'], '--output',
               str(run / 'result'), '--duration-seconds', str(args.seconds),
               '--capture-fps', '24', '--simulation-tags', '1', '--bounded-logs', '1',
               '--detection-hz', str(args.detection_hz),
               '--stage-timing', str(int(args.stage_timing)), '--execution', args.execution,
               '--h2d-mode', args.h2d_mode, '--prepare-policy', args.prepare_policy,
               '--prepare-margin-ms', str(args.prepare_margin_ms), '--normalize-mode', args.normalize_mode,
               '--prepare-workers', str(args.prepare_workers), '--memory-policy', args.memory_policy]
    # CPU remains the detector's existing default. Omitting its new option keeps
    # this runner usable with frozen V017 binaries as a measured baseline.
    if args.video_path != 'cpu':
        command += ['--video-path', args.video_path]
    if args.trace_seconds:
        command += ['--trace-seconds', str(args.trace_seconds),
                    '--trace-delay-seconds', str(args.trace_delay_seconds)]
    for stream in range(4):
        command += ['--uvc-stream', str(stream), f'/dev/video{stream + 10}']
    record = dict(command=command, source_command=source_command, seconds=args.seconds,
                  clip_frames=clip_frames, source_fps=24, detection_fps=args.detection_hz, stage_timing=args.stage_timing,
                  execution=args.execution, h2d_mode=args.h2d_mode, trace_seconds=args.trace_seconds,
                  video_path=args.video_path,
                  prepare_policy=args.prepare_policy, prepare_margin_ms=args.prepare_margin_ms,
                  normalize_mode=args.normalize_mode,
                  prepare_workers=args.prepare_workers,
                  memory_policy=args.memory_policy, memory_rollup=args.memory_rollup,
                  trace_delay_seconds=args.trace_delay_seconds, diagnostic=bool(args.trace_seconds),
                  model_changed=False, model_accuracy_retested=False, **identity,
                  detector_sha256=sha256(build / 'detect_video_realtime'),
                  sender_sha256=sha256(build / 'mjpeg_v4l2_sender'),
                  inputs_sha256=sha256(args.inputs / 'manifest.json'),
                  log_segment_limit_bytes=LIMIT, retained_segments=3, memory_sample_seconds=1,
                  cpu_clock_ticks_per_second=CPU_CLOCK_TICKS_PER_SECOND,
                  cpu_accounting='process utime+stime including threads, excluding child processes; delta cpu_total_seconds / (delta raw_ns / 1e9) gives equivalent CPU cores',
                  scope='same-host four virtual V4L2 devices, looping content, monotonically increasing source identities')
    (run / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
    env = os.environ.copy()
    env['LD_PRELOAD'] = ':'.join(identity['libraries'])
    if args.trace_seconds:
        # Preload model libraries in the detector only, not in the profiling tool.
        command = [args.nsys, 'profile', '--trace=cuda,nvtx,osrt', '--sample=none',
                   '--cpuctxsw=none', '--cuda-graph-trace=node',
                   '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
                   '--export=sqlite', '--output=' + str(run / 'execution'),
                   'env', 'LD_PRELOAD=' + env['LD_PRELOAD'], *command]
        env = None
        record['profile_command'] = command
        record['profile_scope'] = 'one inference-worker gated window; node trace is diagnostic, not capacity'
        (run / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
    processes, threads, thread_errors = [], [], []
    # Keep the old column order and append CPU counters for existing CSV readers.
    resources = RingLog(run / 'resources.csv',
        'raw_ns,process,pid,rss_kib,hwm_kib,anon_kib,file_kib,threads,fds,mem_available_kib,'
        'retained_log_bytes,retained_log_files,cpu_user_seconds,cpu_system_seconds,cpu_total_seconds\n')
    source = capture = telemetry = None
    code = 1
    detector_pid = None
    memory_unavailable = {}
    hardware = RingLog(run / 'trace_hardware.jsonl') if args.trace_seconds else None
    rollup = RingLog(run / 'memory_maps.csv', 'raw_ns,process,rss_kib,pss_kib,private_kib,shared_kib,read_ms\n') if args.memory_rollup else None
    last_rollup = 0

    def launch(cmd, name, environment=None):
        process = subprocess.Popen(cmd, env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        processes.append(process)

        def pump():
            log = RingLog(run / name)
            try:
                while True:
                    # Bound the read even if an external diagnostic omits '\n'.
                    line = process.stdout.readline(256 * 1024)
                    if not line:
                        break
                    log.write(line)
            except Exception as error:
                thread_errors.append(str(error))
            finally:
                process.stdout.close()
                log.close()
        thread = threading.Thread(target=pump)
        thread.start()
        threads.append(thread)
        return process

    try:
        source = launch(source_command, 'sender.log')
        deadline = time.monotonic() + 30
        while not (run / 'sender/ready').exists():
            if source.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError('Sender readiness failed; see sender.log')
            time.sleep(.05)
        telemetry = launch(['/usr/bin/tegrastats', '--interval', '1000'], 'tegrastats.log')
        capture = launch(command, 'detector.log', env)
        deadline = time.monotonic() + args.seconds + 45
        while capture.poll() is None:
            if thread_errors:
                raise RuntimeError('; '.join(thread_errors))
            if time.monotonic() > deadline:
                raise TimeoutError('Configured run duration exceeded')
            # /proc data is read-only. Both replay and detector processes are
            # sampled so moving allocations into the sender cannot hide growth.
            mem_available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                                 if line.startswith('MemAvailable:'))
            log_files = [path for path in run.rglob('*') if path.is_file()]
            disk_bytes = 0
            for path in log_files:
                try:
                    disk_bytes += path.stat().st_size
                except FileNotFoundError:
                    # A segment can be renamed/deleted between enumeration and
                    # stat. Skip that racing sample; do not abort the GPU run.
                    pass
            now = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
            sample_rollup = rollup is not None and now - last_rollup >= 5_000_000_000
            if sample_rollup:
                last_rollup = now
            if hardware:
                clocks = {}
                for key in ('cur_freq', 'min_freq', 'max_freq'):
                    path = Path('/sys/class/devfreq/17000000.gpu') / key
                    try:
                        clocks[key + '_hz'] = int(path.read_text())
                    except (OSError, ValueError):
                        clocks[key + '_hz'] = None
                hardware.write(json.dumps(dict(raw_ns=now, **clocks)) + '\n')
            if args.trace_seconds and detector_pid is None:
                pid_file = run / 'result/detector_pid.txt'
                if pid_file.exists():
                    value = pid_file.read_text().strip()
                    if value:
                        detector_pid = int(value)
            for name, process in [('detector', capture), ('sender', source)]:
                # nsys is a wrapper process. Sample the actual detector PID once
                # it publishes its identity, rather than reporting profiler RSS.
                pid = detector_pid if name == 'detector' and args.trace_seconds else process.pid
                memory = process_memory(pid, memory_unavailable) if pid is not None else None
                if memory is not None:
                    resources.write(','.join(map(str, [now, name, pid, memory.get('VmRSS', 0),
                        memory.get('VmHWM', 0), memory.get('RssAnon', 0), memory.get('RssFile', 0),
                        memory.get('Threads', 0), memory['fds'], mem_available, disk_bytes, len(log_files),
                        memory['cpu_user_seconds'], memory['cpu_system_seconds'],
                        memory['cpu_total_seconds']])) + '\n')
                if sample_rollup and pid is not None:
                    # Page-table RSS/PSS distinguish real residency from VmRSS
                    # fast counters. Five-second sampling bounds observer cost.
                    try:
                        rollup_begin = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                        fields = {}
                        for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines():
                            key, _, value = line.partition(':')
                            if key in {'Rss', 'Pss', 'Private_Clean', 'Private_Dirty', 'Shared_Clean', 'Shared_Dirty'}:
                                fields[key] = int(value.split()[0])
                        read_ms = (time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) - rollup_begin) / 1e6
                        rollup.write(','.join(map(str, [rollup_begin, name, fields['Rss'], fields['Pss'],
                            fields['Private_Clean'] + fields['Private_Dirty'],
                            fields['Shared_Clean'] + fields['Shared_Dirty'], read_ms])) + '\n')
                    except (OSError, KeyError, ValueError) as error:
                        reason = 'smaps_' + type(error).__name__
                        memory_unavailable[reason] = memory_unavailable.get(reason, 0) + 1
            time.sleep(1)
        record['detector_exit_code'] = capture.returncode
        if capture.returncode:
            stop(source)
        else:
            source.wait(timeout=5)
        record['sender_exit_code'] = source.returncode
        code = 0 if capture.returncode == source.returncode == 0 else 1
    except Exception as error:
        record['error'] = str(error)
    finally:
        for process in processes:
            stop(process)
        for thread in threads:
            thread.join(timeout=5)
        resources.close()
        if rollup:
            rollup.close()
        if hardware:
            hardware.close()
        if thread_errors:
            record['log_errors'] = thread_errors
            code = 1
        record['memory_sample_unavailable'] = memory_unavailable
        record['exit_code'] = code
        (run / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(run_dir=str(run), exit_code=code)))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
