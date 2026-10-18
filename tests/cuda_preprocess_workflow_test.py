#!/usr/bin/env python3
"""Test CPU/CUDA validation orchestration with a fake runner; no CUDA execution."""
from array import array
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

from multi_image_workflow_test import FAKE_RUNNER, expect_rejection, png


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'tools'))
from compare_cuda_preprocess import (CUDA_COLUMNS, check_cuda_timings,  # noqa: E402
                                     compare_preprocess_sessions)


# Reuse the established fake image workflow, adding only the new backend metadata
# and CUDA timing outputs. The compiled program/kernel are deliberately not simulated.
FAKE_CUDA_RUNNER = '''#!/usr/bin/env python3
import sys
if sys.argv[1:] == ['--capabilities']:
    print('preprocess=cpu,cuda')
    sys.exit(0)
backend = 'cpu'
if '--preprocess' in sys.argv:
    option = sys.argv.index('--preprocess')
    backend = sys.argv[option + 1]
    del sys.argv[option:option + 2]
''' + '\nexec(' + repr(FAKE_RUNNER) + ')\n' + r'''
def statistics(values):
    values = sorted(values)
    return dict(mean_ms=sum(values) / len(values),
                p50_ms=values[math.ceil(len(values) * .50) - 1],
                p95_ms=values[math.ceil(len(values) * .95) - 1])

summary['preprocess_backend'] = backend
summary['preprocess_setup_ms'] = 0 if backend == 'cpu' else 1
if backend == 'cuda':
    cuda_rows = [dict(request_index=row['request_index'], upload_ms=row['h2d_ms'],
                      kernel_ms=.08, input_stage_ms=.30) for row in rows]
    with (output / 'cuda_timings.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ['request_index', 'upload_ms', 'kernel_ms', 'input_stage_ms'])
        writer.writeheader()
        writer.writerows(cuda_rows)
    summary['cuda_metrics'] = {key: statistics([row[key] for row in cuda_rows])
                               for key in ['upload_ms', 'kernel_ms', 'input_stage_ms']}
    if os.environ.get('JETSON_VISDRONE_FAKE_BAD_CUDA') == '1':
        summary['cuda_metrics']['kernel_ms']['p95_ms'] += 1
(output / 'summary.json').write_text(json.dumps(summary))
'''


def write_csv(path, columns, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    with tempfile.TemporaryDirectory(prefix='jetson_visdrone cuda workflow ') as directory:
        fixture = Path(directory) / 'Jetson fixture'
        for pattern in ['CMakeLists.txt', 'src/*.cpp', 'src/*.hpp', 'src/*.cu',
                        'include/jetson_visdrone/*.hpp', 'runtime/*.cpp', 'runtime/*.hpp', 'runtime/*.cu',
                        'tools/prepare_image_validation.py', 'tools/compare_image_detection.py',
                        'tools/compare_multi_image.py', 'tools/compare_cuda_preprocess.py',
                        'tools/validate_cuda_preprocess.sh']:
            for source in PROJECT.glob(pattern):
                target = fixture / source.relative_to(PROJECT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        # Ensure the hash wrapper records CUDA files even before kernel work lands.
        (fixture / 'src/workflow_fixture.cu').write_text('// Workflow hash fixture, not a CUDA kernel.\n')
        (fixture / 'build-jetson').mkdir()
        runner = fixture / 'build-jetson/detect_images'
        runner.write_text(FAKE_CUDA_RUNNER)
        runner.chmod(0o755)
        (fixture / 'build-jetson/CMakeCache.txt').write_text(
            'CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_CXX_FLAGS_RELEASE:STRING=-O3 -DNDEBUG\n'
            'CMAKE_CUDA_FLAGS_RELEASE:STRING=-O3 -DNDEBUG\nCMAKE_CUDA_ARCHITECTURES:STRING=87\n'
            'CMAKE_CUDA_COMPILER:FILEPATH=/fixture/nvcc\n')
        engine = fixture / 'fixture.engine'
        engine.write_bytes(b'fake engine for validation workflow only')
        bundle = fixture / 'outputs/image_inputs'
        bundle.mkdir(parents=True)
        image = png(2, 2)
        raw = array('f', [0]) * (3 * 640 * 640)
        if sys.byteorder != 'little':
            raw.byteswap()
        raw = raw.tobytes()
        names = ('scene', 'wide_odd', 'tall_odd', 'blank')
        manifest = dict(version=1, confidence_threshold=.25, iou_threshold=.7,
                        max_detections=300, cases=[])
        for name in names:
            (bundle / f'{name}.png').write_bytes(image)
            (bundle / f'{name}.input.bin').write_bytes(raw)
            manifest['cases'].append(dict(name=name, image_sha256=hashlib.sha256(image).hexdigest(),
                                         input_sha256=hashlib.sha256(raw).hexdigest(),
                                         reference=dict(width=2, height=2, scale=320,
                                                        resized=[640, 640], padding=[0, 0, 0, 0],
                                                        detections=[])))
        (bundle / 'manifest.json').write_text(json.dumps(manifest))
        command = ['bash', str(fixture / 'tools/validate_cuda_preprocess.sh'), str(engine)]
        run = subprocess.run(command, capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        results = list((fixture / 'outputs').glob('cuda_preprocess_*'))
        assert len(results) == 1
        result, = results
        assert (result / 'COMPLETE.txt').is_file()
        assert 'workflow_fixture.cu' in (result / 'source.sha256').read_text()
        assert 'CMAKE_CUDA_ARCHITECTURES:STRING=87' in (result / 'build_configuration.txt').read_text()
        assert 'CMAKE_CUDA_FLAGS_RELEASE:STRING=-O3' in (result / 'build_configuration.txt').read_text()
        cpu, cuda = result / 'cpu/session', result / 'cuda/session'
        summary_path, csv_path = cuda / 'summary.json', cuda / 'cuda_timings.csv'
        original_summary, original_csv = summary_path.read_text(), csv_path.read_text()
        summary = json.loads(original_summary)
        rows = list(csv.DictReader(io.StringIO(original_csv)))
        base_path = cuda / 'timings.csv'
        original_base = base_path.read_text()
        base_rows = list(csv.DictReader(io.StringIO(original_base)))

        for key, bad in [('request_index', '1'), ('upload_ms', 'nan'), ('kernel_ms', '-1'),
                         ('input_stage_ms', '0'), ('upload_ms', '.21')]:
            changed = [dict(row) for row in rows]
            changed[0][key] = bad
            write_csv(csv_path, CUDA_COLUMNS, changed)
            expect_rejection(lambda: check_cuda_timings(cuda, summary), f'wrong CUDA CSV {key}')
        write_csv(csv_path, CUDA_COLUMNS, rows[:-1])
        expect_rejection(lambda: check_cuda_timings(cuda, summary), 'missing CUDA request')
        csv_path.write_text(original_csv)
        summary['cuda_metrics']['kernel_ms']['p95_ms'] += 1
        expect_rejection(lambda: check_cuda_timings(cuda, summary), 'wrong CUDA P95 summary')
        summary = json.loads(original_summary)
        changed = [dict(row) for row in base_rows]
        changed[0]['transfer_inference_ms'] = '3.1'
        write_csv(base_path, tuple(base_rows[0]), changed)
        expect_rejection(lambda: check_cuda_timings(cuda, summary), 'inference wall time omitting CUDA processing')
        base_path.write_text(original_base)
        summary_path.write_text(json.dumps(dict(summary, preprocess_backend='cpu')))
        expect_rejection(lambda: compare_preprocess_sessions(bundle, cpu, cuda), 'wrong CUDA backend')
        summary_path.write_text(json.dumps(dict(summary, preprocess_setup_ms=-1)))
        expect_rejection(lambda: compare_preprocess_sessions(bundle, cpu, cuda), 'negative setup timing')
        summary_path.write_text(original_summary)
        cpu_summary_path = cpu / 'summary.json'
        original_cpu_summary = cpu_summary_path.read_text()
        cpu_summary = json.loads(original_cpu_summary)
        cpu_summary_path.write_text(json.dumps(dict(cpu_summary, preprocess_setup_ms=.1)))
        expect_rejection(lambda: compare_preprocess_sessions(bundle, cpu, cuda), 'nonzero CPU preprocessing setup')
        cpu_summary_path.write_text(json.dumps(dict(cpu_summary, preprocess_backend='cuda')))
        expect_rejection(lambda: compare_preprocess_sessions(bundle, cpu, cuda), 'wrong CPU backend')
        cpu_summary_path.write_text(original_cpu_summary)

        # Input numerical tolerance must stay unchanged; one clearly wrong value fails.
        diagnostic = cuda / '0000/input.bin'
        diagnostic.unlink()  # Fake runner uses a hard link; leave the reference unmodified.
        diagnostic.write_bytes(struct.pack('<f', 1.0) + raw[4:])
        bad_input = subprocess.run(
            [sys.executable, str(fixture / 'tools/compare_cuda_preprocess.py'), str(bundle), str(cpu), str(cuda)],
            capture_output=True, text=True)
        assert bad_input.returncode != 0 and 'Preprocessing mismatch at 0' in bad_input.stdout + bad_input.stderr
        diagnostic.write_bytes(raw)

        # A failed later session leaves the earlier successful run and its COMPLETE intact.
        failed = subprocess.run(command, capture_output=True, text=True,
                                env=dict(os.environ, JETSON_VISDRONE_FAKE_BAD_CUDA='1'))
        assert failed.returncode != 0 and 'cuda_metrics.kernel_ms.p95_ms' in failed.stdout + failed.stderr
        results = list((fixture / 'outputs').glob('cuda_preprocess_*'))
        assert len(results) == 2 and sum((path / 'COMPLETE.txt').exists() for path in results) == 1
        assert summary_path.read_text() == original_summary and csv_path.read_text() == original_csv
        # Failed compilation may leave an old executable. Reject it before
        # creating a new result directory or starting the CPU half of the gate.
        for program, expected in [
            ("#!/usr/bin/env python3\nimport sys\nprint('Usage: old detect_images')\nsys.exit(1)\n", 'outdated'),
            ("#!/usr/bin/env python3\nprint('preprocess=cpu')\n", 'no CUDA preprocessing support'),
        ]:
            runner.write_text(program)
            rejected = subprocess.run(command, capture_output=True, text=True)
            assert rejected.returncode == 2 and expected in rejected.stderr
            assert len(list((fixture / 'outputs').glob('cuda_preprocess_*'))) == 2
        print('PASS: fake CPU/CUDA validation workflow, CUDA source/flags records, backend/row/timing '
              'boundaries/summary rejection, unchanged input tolerance, earlier-run preservation and stale-binary rejection')
        print('NOTE: no CUDA kernel or TensorRT engine was executed by this test.')


if __name__ == '__main__':
    main()
