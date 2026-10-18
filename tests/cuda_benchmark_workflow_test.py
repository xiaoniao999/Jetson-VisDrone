#!/usr/bin/env python3
"""Exercise wrapper orchestration with fake tools; no CUDA/performance evidence."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap


PROJECT = Path(__file__).resolve().parents[1]
TOOLS = ['cuda_benchmark_common.sh', 'run_cuda_benchmark.sh',
         'profile_cuda_preprocess.sh', 'export_cuda_preprocess_profile.sh']

FAKE_RUNNER = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys
if sys.argv[1:] == ['--capabilities']:
    print('preprocess=cpu,cuda')
    raise SystemExit(0)
output = Path(sys.argv[2]); output.mkdir()
backend = sys.argv[sys.argv.index('--preprocess') + 1]
warmup = int(sys.argv[sys.argv.index('--warmup') + 1])
repeat = int(sys.argv[sys.argv.index('--repeat') + 1])
assert '--benchmark' in sys.argv and '--dump-input' not in sys.argv
if os.environ.get('FAKE_RUN_FAILURE') == '1':
    raise SystemExit(11)
(output / 'summary.json').write_text(json.dumps(dict(benchmark_mode=True,
    preprocess_backend=backend, warmup_iterations=warmup, measured_requests=4*repeat)))
(output / 'timings.csv').write_text('request_index,request_ms\n0,1\n')
'''

# This runner exercises the real analyzer's schema, statistics and telemetry
# window interfaces. Every value is synthetic; no image or GPU is processed.
SCHEMA_RUNNER = r'''#!/usr/bin/env python3
import csv
import json
from pathlib import Path
import sys
import time
if sys.argv[1:] == ['--capabilities']:
    print('preprocess=cpu,cuda'); raise SystemExit(0)
output = Path(sys.argv[2]); output.mkdir()
backend = sys.argv[sys.argv.index('--preprocess') + 1]
warmup = int(sys.argv[sys.argv.index('--warmup') + 1])
repeat = int(sys.argv[sys.argv.index('--repeat') + 1])
assert '--benchmark' in sys.argv and '--dump-input' not in sys.argv
cases = ('scene', 'wide_odd', 'tall_odd', 'blank')
base = dict(decode_ms=.01, preprocess_ms=.01, prepare_ms=.01, h2d_ms=.01,
            inference_ms=.01, d2h_ms=.01, transfer_inference_ms=.04,
            postprocess_ms=.01, request_ms=.08)
rows = [dict(request_index=index, repeat_index=index//4, image_index=index%4,
             image_path='/synthetic/path/' + cases[index%4] + '.png', **base)
        for index in range(4*repeat)]
start_epoch = time.time_ns()
start_steady = time.perf_counter_ns()
time.sleep(.3)  # Real-duration envelope for fake 100 ms monitoring timestamps.
loop_ms = (time.perf_counter_ns() - start_steady) / 1e6
end_epoch = time.time_ns()
with (output/'timings.csv').open('w', newline='') as stream:
    writer=csv.DictWriter(stream, tuple(rows[0])); writer.writeheader(); writer.writerows(rows)
def constant_stats(value):
    return dict(mean_ms=value, p50_ms=value, p95_ms=value)
summary = dict(version=1, executor_load_count=1, warmup_iterations=warmup,
    repeat=repeat, image_count=4, measured_requests=4*repeat, preprocess_backend=backend,
    host_memory='pinned', benchmark_mode=True, output_policy='timing_only',
    percentile_method='nearest-rank', engine_load_ms=1.,
    preprocess_setup_ms=0. if backend=='cpu' else 1., measured_loop_ms=loop_ms,
    measured_loop_start_unix_ns=start_epoch, measured_loop_end_unix_ns=end_epoch,
    throughput_requests_per_second=4*repeat*1000/loop_ms,
    metrics={key:constant_stats(value) for key,value in base.items()})
if backend=='cuda':
    values=dict(upload_ms=.01, kernel_ms=.01, input_stage_ms=.02)
    cuda_rows=[dict(request_index=index, **values) for index in range(4*repeat)]
    with (output/'cuda_timings.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream, tuple(cuda_rows[0])); writer.writeheader(); writer.writerows(cuda_rows)
    summary['cuda_metrics']={key:constant_stats(value) for key,value in values.items()}
(output/'summary.json').write_text(json.dumps(summary))
'''

FAKE_CMAKE = r'''#!/usr/bin/env python3
import os
from pathlib import Path
import sys
project = Path(os.environ['FAKE_PROJECT'])
if '--version' in sys.argv:
    print('Mock CMake'); raise SystemExit(0)
if '--build' not in sys.argv:
    directory = Path(sys.argv[sys.argv.index('-B') + 1]); directory.mkdir(exist_ok=True)
    (directory / 'CMakeCache.txt').write_text('CMAKE_BUILD_TYPE:STRING=Release\n'
        'CMAKE_CUDA_ARCHITECTURES:STRING=87\nJETSON_VISDRONE_CUDA_PREPROCESS:BOOL=ON\n'
        'CMAKE_CUDA_COMPILER:FILEPATH=' + str(project / 'fake-bin/nvcc') + '\n')
else:
    directory = Path(sys.argv[sys.argv.index('--build') + 1])
    target = directory / 'cuda_device_info'
    target.write_text('#!/usr/bin/env python3\nimport json\nprint(json.dumps(' + repr(dict(
        device_index=0, name='Mock GPU', compute_major=8, compute_minor=7,
        cuda_architecture='87', runtime_version=13020, driver_version=13020)) + '))\n')
    target.chmod(0o755)
    target = directory / 'detect_images'
    target.write_text((project / 'fake_runner.py').read_text()); target.chmod(0o755)
'''

FAKE_NSYS = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys
arguments = sys.argv[1:]
with open(os.environ['FAKE_NSYS_LOG'], 'a') as stream:
    stream.write(json.dumps(arguments) + '\n')
if arguments == ['--version']:
    print('Mock Nsight; no GPU activity'); raise SystemExit(0)
if arguments == ['stats', '--help-reports']:
    print('cuda_api_sum cuda_gpu_kern_sum cuda_gpu_mem_time_sum cuda_gpu_trace')
    raise SystemExit(1)  # Real version may return nonzero for valid help.
if arguments[0] == 'profile':
    prefix = next(value.split('=',1)[1] for value in arguments if value.startswith('--output='))
    Path(prefix + '.nsys-rep').write_text('Mock report; not CUDA evidence')
    executable = next(index for index,value in enumerate(arguments) if value.endswith('/detect_images'))
    raise SystemExit(subprocess.run(arguments[executable:]).returncode)
if os.environ.get('FAKE_EXPORT_FAILURE') == '1':
    raise SystemExit(19)
if '--sqlite' in arguments:
    Path(arguments[arguments.index('--sqlite') + 1]).write_text('Mock SQLite')
report = arguments[arguments.index('--report') + 1]
name = 'preprocessKernel' if report == 'cuda_gpu_kern_sum' else 'cudaMemcpyAsync'
if os.environ.get('FAKE_EMPTY_KERNEL') == '1' and report == 'cuda_gpu_kern_sum':
    print('Time (%),Total Time (ns),Name'); raise SystemExit(0)
print('Time (%),Total Time (ns),Name\n100,100,' + name)
'''

FAKE_TEGRastats = r'''#!/usr/bin/env python3
from datetime import datetime
import os
from pathlib import Path
import sys
import time
path = Path(sys.argv[sys.argv.index('--logfile') + 1])
with open(os.environ['FAKE_MONITOR_PIDS'], 'a') as stream:
    stream.write(str(os.getpid()) + '\n')
while True:
    with path.open('a') as stream:
        stream.write(datetime.now().strftime('%m-%d-%Y %H:%M:%S') +
            ' RAM 1/2MB CPU [0%@729] EMC_FREQ 0%@2133 GR3D_FREQ 0%@[1013] cpu@54C gpu@55C VDD_IN 5500mW/5500mW\n')
    time.sleep(.1)
'''


def executable(path, content):
    path.write_text(content)
    path.chmod(0o755)


def fixture(base):
    project = base / 'project with spaces'
    (project / 'tools').mkdir(parents=True)
    (project / 'fake-bin').mkdir()
    for filename in TOOLS:
        shutil.copy2(PROJECT / 'tools' / filename, project / 'tools' / filename)
    (project / 'CMakeLists.txt').write_text('# Fake CMake project for orchestration only.\n')
    (project / 'fake_runner.py').write_text(FAKE_RUNNER)
    executable(project / 'fake-bin/cmake', FAKE_CMAKE)
    executable(project / 'fake-bin/nvcc', '#!/bin/sh\nprintf "Mock nvcc; no GPU compilation\\n"\n')
    executable(project / 'fake-bin/nsys', FAKE_NSYS)
    executable(project / 'fake-bin/nvpmodel', '#!/bin/sh\nprintf "NV Power Mode: 25W\\n1\\n"\n')
    executable(project / 'fake-bin/tegrastats', FAKE_TEGRastats)
    executable(project / 'fake-bin/sudo', '#!/bin/sh\nif [ "$1" = "-v" ]; then exit 0; fi\n'
               'if [ "$1" = "-n" ]; then shift; fi\nexec "$@"\n')
    (project / 'tools/validate_cuda_preprocess.sh').write_text(textwrap.dedent('''\
        #!/usr/bin/env bash
        set -eu
        if [[ "${FAKE_GATE_FAILURE:-0}" == 1 ]]; then exit 17; fi
        directory=$(mktemp -d "$PWD/outputs/cuda_preprocess_mock.XXXXXX")
        mkdir -p "$directory/cpu/session" "$directory/cuda/session"
        printf 'Saving CUDA preprocessing validation to: %s\\n' "$directory"
        printf 'PASS: numerical gate fixture\\n' > "$directory/COMPLETE.txt"
        printf 'PASS: CPU and CUDA preprocessing sessions each match the unchanged reference\\n' > "$directory/compare.txt"
        cp outputs/image_inputs/manifest.json "$directory/reference.json"
        '''))
    (project / 'tools/analyze_cuda_benchmark.py').write_text(textwrap.dedent('''\
        import json,os
        from pathlib import Path
        import sys
        root=Path(sys.argv[1])
        if os.environ.get('FAKE_ANALYSIS_FAILURE')=='1': raise SystemExit(23)
        plan=json.loads((root/'plan.json').read_text())
        assert plan['order']==['cpu','cuda','cuda','cpu']
        assert plan['requests_per_round']==400 and plan['warmup']==50
        assert (root/'correctness/COMPLETE.txt').is_file()
        assert (root/'assets.sha256').read_bytes()==(root/'assets_after.sha256').read_bytes()
        for descriptor in plan['rounds']:
            directory=root/descriptor['path']
            assert (directory/'tegrastats.txt').stat().st_size>0
            summary=json.loads((directory/'session/summary.json').read_text())
            assert summary['measured_requests']==400
            assert summary['preprocess_backend']==descriptor['backend']
        (root/'analysis').mkdir()
        (root/'analysis/summary.json').write_text('"mock orchestration only"')
        '''))
    bundle = project / 'outputs/image_inputs'
    bundle.mkdir(parents=True)
    (bundle / 'manifest.json').write_text('{}')
    for name in ('scene', 'wide_odd', 'tall_odd', 'blank'):
        (bundle / (name + '.png')).write_bytes(b'fake PNG')
        (bundle / (name + '.input.bin')).write_bytes(b'fake tensor')
    engine = project / 'model.engine'; engine.write_bytes(b'fake engine')
    env = dict(os.environ, PATH=str(project / 'fake-bin') + os.pathsep + os.environ['PATH'],
               FAKE_PROJECT=str(project), FAKE_NSYS_LOG=str(project / 'nsys_calls.jsonl'),
               FAKE_MONITOR_PIDS=str(project / 'monitor_pids.txt'))
    return project, engine, env


def run(project, arguments, env):
    result = subprocess.run(['bash', str(project / 'tools' / arguments[0]), *map(str, arguments[1:])],
                            cwd=project, env=env, text=True, capture_output=True, timeout=30)
    if result.returncode not in (0, 11, 17, 19, 23, 1):
        raise AssertionError(result.stdout + result.stderr)
    return result


def assert_monitors_stopped(project):
    path = project / 'monitor_pids.txt'
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                os.kill(int(line), 0)
            except ProcessLookupError:
                continue
            raise AssertionError('Monitor process survived wrapper exit: ' + line)


def main():
    with tempfile.TemporaryDirectory(prefix='jetson_visdrone wrapper tests ') as directory:
        base = Path(directory)
        project, engine, env = fixture(base / 'success')
        result = run(project, ['run_cuda_benchmark.sh', engine], env)
        assert result.returncode == 0, result.stdout + result.stderr
        root, = (project / 'outputs').glob('cuda_benchmark_*')
        assert (root / 'COMPLETE.txt').is_file()
        assert (root / 'PERFORMANCE_COMPLETE.txt').is_file()
        assert (root / 'profiles/COMPLETE.txt').is_file()
        assert not list((project / 'outputs').glob('cuda_preprocess_*')), 'Correctness was duplicated instead of moved'
        assert_monitors_stopped(project)
        commands = [json.loads(line) for line in (project / 'nsys_calls.jsonl').read_text().splitlines()]
        exports = [command for command in commands if '--report' in command]
        assert len(exports) == 8
        for offset in (0, 4):
            assert '--force-export=true' in exports[offset]
            assert exports[offset][-1].endswith('.nsys-rep')
            assert all('--force-export=true' not in command and command[-1].endswith('.sqlite')
                       for command in exports[offset+1:offset+4])
        # Rerunning export overwrites stale SQLite once and never invokes inference.
        before_profiles = sum(command[:1] == ['profile'] for command in commands)
        result = run(project, ['export_cuda_preprocess_profile.sh', root / 'profiles'], env)
        assert result.returncode == 0, result.stdout + result.stderr
        commands = [json.loads(line) for line in (project / 'nsys_calls.jsonl').read_text().splitlines()]
        assert sum(command[:1] == ['profile'] for command in commands) == before_profiles
        # Even an early missing-report retry invalidates previous success before
        # prerequisite checks; formal performance evidence remains available.
        report = root / 'profiles/cuda/timeline.nsys-rep'
        saved_report = report.read_bytes()
        report.unlink()
        for marker in (root / 'COMPLETE.txt', root / 'profiles/COMPLETE.txt'):
            marker.write_text('PASS: seeded stale marker\n')
        result = run(project, ['export_cuda_preprocess_profile.sh', root / 'profiles'], env)
        assert result.returncode != 0 and 'Missing profile:' in result.stderr
        assert not (root / 'profiles/COMPLETE.txt').exists()
        assert not (root / 'COMPLETE.txt').exists()
        assert (root / 'PERFORMANCE_COMPLETE.txt').is_file()
        report.write_bytes(saved_report)
        result = run(project, ['export_cuda_preprocess_profile.sh', root / 'profiles'],
                     dict(env, FAKE_EMPTY_KERNEL='1'))
        assert result.returncode != 0 and not (root / 'profiles/COMPLETE.txt').exists()
        assert not (root / 'COMPLETE.txt').exists(), 'Failed export retry left stale full-batch marker'
        for failure, expected_performance in [('FAKE_GATE_FAILURE', False),
                                              ('FAKE_RUN_FAILURE', False),
                                              ('FAKE_ANALYSIS_FAILURE', False),
                                              ('FAKE_EXPORT_FAILURE', True)]:
            project, engine, env = fixture(base / failure)
            result = run(project, ['run_cuda_benchmark.sh', engine], dict(env, **{failure: '1'}))
            assert result.returncode != 0, failure
            root, = (project / 'outputs').glob('cuda_benchmark_*')
            assert not (root / 'COMPLETE.txt').exists(), failure
            assert (root / 'PERFORMANCE_COMPLETE.txt').exists() == expected_performance, failure
            assert_monitors_stopped(project)
        project, engine, env = fixture(base / 'skip-profile')
        result = run(project, ['run_cuda_benchmark.sh', engine, '--skip-profile'], env)
        assert result.returncode == 0, result.stdout + result.stderr
        root, = (project / 'outputs').glob('cuda_benchmark_*')
        assert (root / 'PERFORMANCE_COMPLETE.txt').is_file() and not (root / 'COMPLETE.txt').exists()
        assert not (project / 'nsys_calls.jsonl').exists()
        assert_monitors_stopped(project)
        # Integrate actual analysis/imports with the shell-generated plan, moved
        # correctness gate, runtime/build records, hash checks and live fake
        # telemetry. The other cases intentionally isolate wrapper failures.
        project, engine, env = fixture(base / 'real-analyzer-synthetic-inputs')
        (project / 'fake_runner.py').write_text(SCHEMA_RUNNER)
        for filename in ('analyze_cuda_benchmark.py', 'compare_cuda_preprocess.py',
                         'compare_multi_image.py', 'compare_image_detection.py'):
            shutil.copy2(PROJECT / 'tools' / filename, project / 'tools' / filename)
        result = run(project, ['run_cuda_benchmark.sh', engine], env)
        assert result.returncode == 0, result.stdout + result.stderr
        root, = (project / 'outputs').glob('cuda_benchmark_*')
        analysis = json.loads((root / 'analysis/summary.json').read_text())
        assert analysis['status'] == 'complete'
        assert analysis['formal_measurement_checks_passed'] is True
        assert (root / 'COMPLETE.txt').is_file()
        assert analysis['backends']['cpu']['requests'] == 800
        assert analysis['backends']['cuda']['requests'] == 800
        assert all(item['telemetry']['selected_samples'] >= 2 for item in analysis['rounds'])
        assert analysis['correctness_record']['directory'] == 'correctness'
        assert (root / 'analysis/report.md').is_file()
        assert_monitors_stopped(project)
    print('PASS: mocked build/device gate, ABBA batch, monitor cleanup, export refresh/recovery and failure markers; no GPU execution.')
    print('PASS: real analyzer accepts shell-generated metadata and synthetic timing/telemetry schemas; no performance claim.')


if __name__ == '__main__':
    main()
