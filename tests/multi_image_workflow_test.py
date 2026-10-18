#!/usr/bin/env python3
"""Exercise the real multi-image wrapper/comparator with a fake runner, not TensorRT."""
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
import zlib


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'tools'))
from compare_multi_image import CASES, COLUMNS, METRICS, compare_session  # noqa: E402


def png(width, height):
    def chunk(kind, data):
        return (struct.pack('>I', len(data)) + kind + data
                + struct.pack('>I', zlib.crc32(kind + data)))
    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress((b'\x00' * (1 + width * 3)) * height))
            + chunk(b'IEND', b''))


FAKE_RUNNER = r'''#!/usr/bin/env python3
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from compare_multi_image import METRICS, COLUMNS

engine, output = Path(sys.argv[1]), Path(sys.argv[2])
args = sys.argv[3:]
warmup, repeat, images = 8, 1, []
i = 0
while i < len(args):
    if args[i] in ['--warmup', '--repeat']:
        if args[i] == '--warmup':
            warmup = int(args[i + 1])
        else:
            repeat = int(args[i + 1])
        i += 2
    elif args[i] == '--dump-input':
        i += 1
    else:
        images.append(Path(args[i]))
        i += 1
for image in images:
    if not image.is_file():
        print('Cannot read image: ' + str(image), file=sys.stderr)
        sys.exit(2)
output.mkdir()  # Match the production requirement: do not overwrite an earlier session.
manifest = json.loads((images[0].parent / 'manifest.json').read_text())
rows = []
for cycle in range(repeat):
    for image_index, image in enumerate(images):
        index = len(rows)
        request = output / f'{index:04d}'
        request.mkdir()
        case = next(c for c in manifest['cases'] if c['name'] == image.stem)
        detection = dict(case['reference'])
        detection.update({key: manifest[key] for key in
                          ['confidence_threshold', 'iou_threshold', 'max_detections']})
        (request / 'detections.json').write_text(json.dumps(detection))
        shutil.copy2(image, request / 'annotated.png')
        os.link(image.with_suffix('.input.bin'), request / 'input.bin')
        timings = dict(decode_ms=1 + index / 100, preprocess_ms=2, prepare_ms=0.1,
                       h2d_ms=0.2, inference_ms=3, d2h_ms=0.1,
                       transfer_inference_ms=3.5, postprocess_ms=0.5)
        timings['request_ms'] = sum(timings[key] for key in
                                   ['decode_ms', 'preprocess_ms', 'prepare_ms',
                                    'transfer_inference_ms', 'postprocess_ms']) + 0.001
        rows.append(dict(request_index=index, repeat_index=cycle, image_index=image_index,
                         image_path=str(image), **timings))
with (output / 'timings.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
summary = dict(version=1, executor_load_count=1, warmup_iterations=warmup, repeat=repeat,
               image_count=len(images), measured_requests=len(rows), engine_load_ms=5,
               host_memory='pinned', percentile_method='nearest-rank', metrics={})
for key in METRICS:
    values = sorted(row[key] for row in rows)
    summary['metrics'][key] = dict(mean_ms=sum(values) / len(values),
                                 p50_ms=values[math.ceil(len(values) * .50) - 1],
                                 p95_ms=values[math.ceil(len(values) * .95) - 1])
if os.environ.get('JETSON_VISDRONE_FAKE_BAD_SUMMARY') == '1':
    summary['executor_load_count'] = len(rows)
(output / 'summary.json').write_text(json.dumps(summary))
print('Fake runner completed: workflow testing only, not GPU execution')
'''


def expect_rejection(callback, description):
    try:
        callback()
    except (ValueError, KeyError, OSError, TypeError):
        return
    raise AssertionError('Comparator accepted ' + description)


def main():
    with tempfile.TemporaryDirectory(prefix='jetson_visdrone multi image ') as directory:
        fixture = Path(directory) / 'Jetson fixture'
        for pattern in ['CMakeLists.txt', 'src/*.cpp', 'src/*.hpp', 'include/jetson_visdrone/*.hpp',
                        'runtime/*.cpp', 'runtime/cuda_check.hpp', 'tools/prepare_image_validation.py',
                        'tools/compare_image_detection.py', 'tools/compare_multi_image.py',
                        'tools/validate_multi_image.sh']:
            for source in PROJECT.glob(pattern):
                target = fixture / source.relative_to(PROJECT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        (fixture / 'build-jetson').mkdir()
        runner = fixture / 'build-jetson/detect_images'
        runner.write_text(FAKE_RUNNER)
        runner.chmod(0o755)
        (fixture / 'build-jetson/CMakeCache.txt').write_text(
            'CMAKE_BUILD_TYPE:STRING=Release\nCMAKE_CXX_FLAGS_RELEASE:STRING=-O3 -DNDEBUG\n')
        engine = fixture / 'fixture.engine'
        engine.write_bytes(b'fake engine for workflow only')
        bundle = fixture / 'outputs/image_inputs'
        bundle.mkdir(parents=True)
        image = png(2, 2)
        raw = array('f', [0]) * (3 * 640 * 640)
        if sys.byteorder != 'little':
            raw.byteswap()
        raw = raw.tobytes()
        manifest = dict(version=1, confidence_threshold=.25, iou_threshold=.7,
                        max_detections=300, cases=[])
        for name in CASES:
            (bundle / f'{name}.png').write_bytes(image)
            (bundle / f'{name}.input.bin').write_bytes(raw)
            manifest['cases'].append(dict(name=name, image_sha256=hashlib.sha256(image).hexdigest(),
                                         input_sha256=hashlib.sha256(raw).hexdigest(),
                                         reference=dict(width=2, height=2, scale=320,
                                                        resized=[640, 640], padding=[0, 0, 0, 0],
                                                        detections=[])))
        (bundle / 'manifest.json').write_text(json.dumps(manifest))
        command = ['bash', str(fixture / 'tools/validate_multi_image.sh'), str(engine)]
        run = subprocess.run(command, capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        results = list((fixture / 'outputs').glob('multi_image_*'))
        assert len(results) == 1
        result, = results
        assert (result / 'COMPLETE.txt').is_file()
        assert (result / 'source.sha256').is_file() and (result / 'assets.sha256').is_file()
        assert 'CMAKE_BUILD_TYPE:STRING=Release' in (result / 'build_configuration.txt').read_text()
        assert 'Cannot read image:' in (result / 'missing-image.txt').read_text()
        session = result / 'session'
        summary_path, csv_path = session / 'summary.json', session / 'timings.csv'
        original_summary, original_csv = summary_path.read_text(), csv_path.read_text()
        summary = json.loads(original_summary)

        # These failures must be caught before reviewing the corresponding performance claim.
        for key, bad in [('executor_load_count', 8), ('warmup_iterations', 0),
                         ('measured_requests', 9), ('host_memory', 'pageable'),
                         ('percentile_method', 'linear')]:
            summary_path.write_text(json.dumps(dict(summary, **{key: bad})))
            expect_rejection(lambda: compare_session(bundle, session), f'wrong {key}')
        summary_path.write_text(original_summary)
        summary['metrics']['request_ms']['p95_ms'] += 1
        summary_path.write_text(json.dumps(summary))
        expect_rejection(lambda: compare_session(bundle, session), 'incorrect percentile summary')
        summary_path.write_text(original_summary)

        rows = list(csv.DictReader(io.StringIO(original_csv)))
        for key, bad in [('request_index', '1'), ('image_index', '3'), ('repeat_index', '1'),
                         ('image_path', str(bundle / 'blank.png')), ('inference_ms', 'nan'),
                         ('decode_ms', '-1'), ('request_ms', '0')]:
            changed = [dict(row) for row in rows]
            changed[0][key] = bad
            with csv_path.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, COLUMNS)
                writer.writeheader()
                writer.writerows(changed)
            expect_rejection(lambda: compare_session(bundle, session), f'wrong CSV {key}')
        csv_path.write_text(original_csv)

        # A pulled session retains the Jetson paths. Require an explicit, exact
        # original directory instead of accepting arbitrary matching filenames.
        recorded_directory = Path('/recorded-jetson/Jetson-VisDrone/outputs/image_inputs')
        remapped = [dict(row, image_path=str(recorded_directory / Path(row['image_path']).name))
                    for row in rows]
        with csv_path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, COLUMNS)
            writer.writeheader()
            writer.writerows(remapped)
        expect_rejection(lambda: compare_session(bundle, session),
                         'foreign input paths without explicit directory mapping')
        mapped_run = subprocess.run(
            [sys.executable, str(fixture / 'tools/compare_multi_image.py'), str(bundle), str(session),
             '--recorded-input-dir', str(recorded_directory)], capture_output=True, text=True)
        assert mapped_run.returncode == 0, mapped_run.stdout + mapped_run.stderr
        assert '8 measured requests' in mapped_run.stdout
        expect_rejection(lambda: compare_session(bundle, session,
                                                 recorded_input_dir=Path('/wrong-jetson/image_inputs')),
                         'foreign input paths with incorrect directory mapping')
        expect_rejection(lambda: compare_session(bundle, session,
                                                 recorded_input_dir=Path('relative/image_inputs')),
                         'a relative recorded input directory')
        csv_path.write_text(original_csv)

        # Check that a failed subsequent run cannot receive COMPLETE or remove earlier evidence.
        bad_env = dict(os.environ, JETSON_VISDRONE_FAKE_BAD_SUMMARY='1')
        failed = subprocess.run(command, capture_output=True, text=True, env=bad_env)
        assert failed.returncode != 0 and 'executor_load_count' in failed.stdout + failed.stderr
        results = list((fixture / 'outputs').glob('multi_image_*'))
        assert len(results) == 2 and sum((path / 'COMPLETE.txt').exists() for path in results) == 1
        assert summary_path.read_text() == original_summary and csv_path.read_text() == original_csv
        print('PASS: simulated multi-image workflow, references, reused-session metadata, CSV order, '
              'invalid timing/percentile rejection, explicit cross-machine input paths, '
              'missing image and preservation of earlier runs')
        print('NOTE: a fake runner exercises the validation workflow; this is not Jetson/CUDA evidence.')


if __name__ == '__main__':
    main()
