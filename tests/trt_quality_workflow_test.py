"""Real file/CLI workflow with explicitly simulated TensorRT executables; no GPU evidence."""
import argparse
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import compare_visdrone_quality as comparison
import score_trt_quality as scoring
import score_visdrone_official as official
import precision_benchmark as benchmark
import trt_quality as workflow
from visdrone_contract import CLASSES, PROJECT, sha256, write_json


def executable(path, source):
    path.write_text('#!/usr/bin/env python3\n' + source)
    path.chmod(0o755)
    return path


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        # Four synthetic images replace the real 548-image requirement ONLY in
        # this disposable unit-test process. Production constants remain fixed.
        self.stack.enter_context(patch.dict(workflow.COUNTS, {'val': 4}))
        self.stack.enter_context(patch.dict(official.SPLIT_COUNTS, {'val': 4}))
        self.toolkit = self.root / 'toolkit'
        self.toolkit.mkdir()
        self.stack.enter_context(patch.object(scoring, 'verify_toolkit', return_value={
            'path': str(self.toolkit), 'commit': 'unit-test fixture'}))
        self.assets = self.root / 'assets'
        self.dataset = self.assets / 'data/DET/VisDrone2019-DET-val'
        self.images = self.dataset / 'images'
        self.annotations = self.dataset / 'annotations'
        self.images.mkdir(parents=True)
        self.annotations.mkdir()
        self.reference = self.root / 'reference'
        (self.reference / 'predictions').mkdir(parents=True)
        self.onnx = self.root / 'fixture.onnx'
        self.onnx.write_bytes(b'fake model used only by simulated build')
        records = []
        for index in range(4):
            name = f'{index:04d}'
            cv2.imwrite(str(self.images / f'{name}.jpg'), np.zeros((32, 32, 3), np.uint8))
            (self.annotations / f'{name}.txt').write_text('8,8,16,16,1,1,0,0\n')
            (self.reference / 'predictions' / f'{name}.txt').write_text('')
            records.append(dict(image=f'{name}.jpg', annotation=f'{name}.txt', width=32, height=32,
                image_sha256=sha256(self.images / f'{name}.jpg'),
                annotation_sha256=sha256(self.annotations / f'{name}.txt'), prediction_count=0))
        settings = dict(scope='full_split', split='val', image_count=4, available_images=4,
            dataset=str(self.dataset), candidate_cap_hit_images=0,
            head='raw_one_to_many_external_class_aware_nms', confidence=0.001, nms_iou=0.7,
            max_detections=8400, contract=dict(input=[1,3,640,640], output=[1,15,8400],
                class_names=list(CLASSES), onnx_sha256=sha256(self.onnx)))
        write_json(self.reference / 'run.json', settings)
        (self.reference / 'images.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        (self.reference / 'COMPLETE.txt').write_text('PASS: full_split fixture\n')
        self.job_dir = workflow.prepare(argparse.Namespace(reference_export=self.reference,
            assets=None, output=self.root/'job'))
        self.job = self.job_dir / 'job.json'
        self.build_dir = self.root / 'build'
        self.build_dir.mkdir()
        (self.build_dir / 'CMakeCache.txt').write_text('CMAKE_BUILD_TYPE:STRING=Release\n'
            'JETSON_VISDRONE_CUDA_PREPROCESS:BOOL=ON\nCMAKE_CUDA_ARCHITECTURES:STRING=87\n')
        self.probe = executable(self.build_dir/'cuda_device_info',
            'import json\nprint(json.dumps({"name":"fixture GPU","cuda_architecture":"87"}))\n')
        self.builder = executable(self.root/'trtexec', '''import json, sys
from pathlib import Path
options = dict(arg.split('=', 1) for arg in sys.argv[1:] if '=' in arg)
assert '--noTF32' in sys.argv and '--skipInference' in sys.argv
half = '--fp16' in sys.argv
Path(options['--saveEngine']).write_bytes(b'explicitly fake TensorRT engine' + bytes([half]))
Path(options['--exportLayerInfo']).write_text(json.dumps({'Layers': [
    {'Name':'fixture', 'Inputs':[{'Format/Datatype':'Row major linear FP32'}],
     'Outputs':[{'Format/Datatype':'Row major linear Half' if half else 'Row major linear FP32'}]}]}))
print('SIMULATED ENGINE BUILD: not TensorRT')
''')
        self.engine = workflow.build(argparse.Namespace(job=self.job, onnx=self.onnx,
            trtexec=self.builder, device_probe=self.probe, output=self.root/'engine'))
        self.runner = executable(self.build_dir/'detect_images', '''import csv, json, struct, sys
from pathlib import Path
engine, output = sys.argv[1:3]
args = sys.argv[3:]
images = args[:args.index('--export-raw')]
assert '--export-raw' in args and '--repeat' in args and args[args.index('--repeat')+1]=='1'
backend=args[args.index('--preprocess')+1]
output=Path(output)
output.mkdir()
raw=[0.0]*(15*8400)
raw[0]=320.0; raw[8400]=320.0; raw[2*8400]=320.0; raw[3*8400]=320.0; raw[4*8400]=0.9
raw_bytes=struct.pack('<'+str(len(raw))+'f',*raw)
for i,image in enumerate(images):
    directory=output/f'{i:04d}'; directory.mkdir()
    (directory/'raw.bin').write_bytes(raw_bytes)
    (directory/'raw.json').write_text(json.dumps(dict(dtype='float32_le',shape=[1,15,8400],
        nms_applied=False,width=32,height=32,scale=20.0,resized=[640,640],padding=[0,0,0,0])))
    if '--dump-input' in args:(directory/'input.bin').write_bytes(bytes(3*640*640*4))
with (output/'timings.csv').open('w',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['request_index','repeat_index','image_index','image_path','request_ms'])
    for i,image in enumerate(images):writer.writerow([i,0,i,image,1.0])
(output/'summary.json').write_text(json.dumps(dict(output_policy='raw_outputs_for_quality',
    benchmark_mode=False,executor_load_count=1,host_memory='pinned',repeat=1,
    preprocess_backend=backend,image_count=len(images),measured_requests=len(images))))
print('SIMULATED RAW EXPORT: not TensorRT')
''')

    def export(self, name='smoke', full=False, gate=None):
        return workflow.export(argparse.Namespace(job=self.job, images=self.images,
            engine_record=self.engine/'engine.json', runner=self.runner, device_probe=self.probe,
            preprocess='cuda', limit=None if full else 4, smoke_gate=gate, output=self.root/name))

    def score(self, export, name='scored'):
        return scoring.score(argparse.Namespace(export=export, assets=self.assets, toolkit=None,
            output=self.root/name, threads=1))

    def build_fp16(self):
        return workflow.build(argparse.Namespace(job=self.job, onnx=self.onnx,
            trtexec=self.builder, device_probe=self.probe, precision='fp16', output=self.root/'fp16'))

    def test_fp16_build_smoke_full_and_comparison_to_archived_fp32(self):
        smoke32 = self.score(self.export())
        full32 = self.score(self.export('full32', True, smoke32/'smoke_gate.json'), 'score32')
        self.engine = self.build_fp16()
        _, record = workflow.load_engine_record(self.engine/'engine.json')
        self.assertEqual(record['build_profile'], 'fp16_mixed_fp32_io_no_tf32')
        self.assertIn('--fp16', record['command'])
        self.assertIn('--inputIOFormats=fp32:chw', record['command'])
        self.assertIn('--outputIOFormats=fp32:chw', record['command'])
        with self.assertRaisesRegex(ValueError, 'engine_sha256'):
            self.export('wrong_gate', True, smoke32/'smoke_gate.json')
        smoke16 = self.score(self.export('smoke16'), 'score_smoke16')
        full16 = self.score(self.export('full16', True, smoke16/'smoke_gate.json'), 'score16')
        result = comparison.compare(argparse.Namespace(reference=full32, candidate=full16,
            output=self.root/'compare16', max_ap_delta_pp=0.1))
        summary = workflow.read_json(result/'summary.json')
        self.assertEqual(summary['reference_label'], 'TensorRT FP32')
        self.assertEqual(summary['candidate_label'], 'TensorRT mixed FP16')
        self.assertIn('fp16_mixed_fp32_io_no_tf32', (full16/'report.md').read_text())
        self.assertEqual(summary['acceptance'], 'pass')
        # Exercise the host gate using two full-score-shaped split fixtures.
        self.stack.enter_context(patch.dict(workflow.COUNTS, {'test-dev': 4}))
        roots = {}
        for label, source in (('fp32', full32), ('fp16', full16)):
            roots[label] = self.root / label / 'scores'
            for split in ('val', 'test-dev'):
                target = roots[label] / f'{split}_full'
                shutil.copytree(source, target)
                run = workflow.read_json(target/'run.json')
                run['split'] = split
                write_json(target/'run.json', run)
        args = argparse.Namespace(fp32_scores=roots['fp32'], fp16_scores=roots['fp16'],
            max_ap_delta_pp=0.1, output=self.root/'performance_gate')
        benchmark.prepare(args)
        gate = workflow.read_json(args.output/'quality_gate.json')
        self.assertEqual(gate['engine_sha256']['fp16'], record['engine_sha256'])
        self.assertEqual(gate['splits'], ['val', 'test-dev'])
        bad = roots['fp16']/'test-dev_full/metrics.json'
        metrics = workflow.read_json(bad)
        metrics['AP'] -= 0.01
        write_json(bad, metrics)
        args.output = self.root/'rejected_performance_gate'
        with self.assertRaisesRegex(ValueError, 'accuracy needs review'):
            benchmark.prepare(args)
        self.assertFalse((args.output/'quality_gate.json').exists())

    def test_fp16_without_observed_half_formats_cannot_complete(self):
        self.builder.write_text(self.builder.read_text().replace("half = '--fp16' in sys.argv", 'half = False'))
        with self.assertRaisesRegex(ValueError, 'tensor formats'):
            self.build_fp16()
        self.assertFalse((self.root/'fp16/ENGINE_COMPLETE.txt').exists())

    def test_precision_profile_flags_and_io_must_agree(self):
        _, record = workflow.load_engine_record(self.build_fp16()/'engine.json')
        for flag in ('--fp16', '--noTF32', '--inputIOFormats=fp32:chw', '--outputIOFormats=fp32:chw'):
            bad = copy.deepcopy(record)
            bad['command'].remove(flag)
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                workflow.validate_build_profile(bad)
        for flag in ('--stronglyTyped', '--int8', '--best', '--inputIOFormats=fp16:chw'):
            bad = copy.deepcopy(record)
            bad['command'].append(flag)
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                workflow.validate_build_profile(bad)
        bad = copy.deepcopy(record)
        bad['build_profile'] = 'fp32_io_no_tf32'
        with self.assertRaisesRegex(ValueError, 'FP16 flag'):
            workflow.validate_build_profile(bad)

    def test_smoke_then_full_export_score_and_comparison(self):
        smoke = self.score(self.export())
        gate = workflow.read_json(smoke/'smoke_gate.json')
        self.assertTrue(gate['input_comparison_passed'])
        self.assertFalse((smoke/'COMPLETE.txt').exists())
        full = self.score(self.export('full', True, smoke/'smoke_gate.json'), 'full_score')
        metrics = workflow.read_json(full/'metrics.json')
        self.assertAlmostEqual(metrics['AP'], 1)
        self.assertTrue((full/'COMPLETE.txt').exists())
        # Build a score-shaped CPU fixture with the same image/model/GT contract.
        write_json(self.reference/'metrics.json', metrics)
        result = comparison.compare(argparse.Namespace(reference=self.reference, candidate=full,
            output=self.root/'compare', max_ap_delta_pp=0))
        self.assertEqual(workflow.read_json(result/'summary.json')['acceptance'], 'pass')
        self.assertEqual(workflow.read_json(result/'summary.json')['candidate_minus_reference_pp']['AP'], 0)

    def test_full_export_without_host_smoke_gate_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'smoke-gate'):
            self.export(full=True)
        self.assertFalse((self.root/'smoke').exists())

    def test_smoke_gate_must_match_engine_binary_backend_job_and_source(self):
        run = self.export()
        identity = workflow.read_json(run/'run.json')['identity']
        gate = dict(identity, version=1, scope='smoke_subset', input_comparison_passed=True, image_count=4)
        for key in identity:
            bad = copy.deepcopy(gate)
            bad[key] = 'changed'
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'differs'):
                workflow.validate_smoke_gate(bad, identity)

    def test_changed_raw_bytes_are_rejected(self):
        export = self.export()
        path = export/'session/0000/raw.bin'
        with path.open('r+b') as stream:
            stream.write(b'xxxx')
        with self.assertRaisesRegex(ValueError, 'hashes'):
            self.score(export)

    def test_input_discrepancy_cannot_produce_smoke_gate(self):
        export = self.export()
        path = export/'session/0000/input.bin'
        with path.open('r+b') as stream:
            stream.write(np.array([1], dtype='<f4').tobytes())
        # Update the simulated export's integrity records so this tests the
        # numerical input gate, not the earlier corruption gate.
        records = workflow.validate_session(export/'session', workflow.validate_job(self.job)['records'], 'cuda', True)
        (export/'images.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        run=workflow.read_json(export/'run.json')
        run['evidence_sha256']['images.jsonl']=sha256(export/'images.jsonl')
        write_json(export/'run.json',run)
        with self.assertRaisesRegex(ValueError, 'Preprocessing input differs'):
            self.score(export)
        self.assertFalse((self.root/'scored/smoke_gate.json').exists())

    def test_wrong_image_hash_fails_before_runner(self):
        (self.images/'0000.jpg').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Image differs'):
            self.export()
        self.assertFalse((self.root/'smoke').exists())

    def test_engine_log_tampering_is_rejected(self):
        (self.engine/'build.log').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'evidence changed'):
            self.export()

    def test_source_mismatch_is_rejected(self):
        with patch.object(workflow,'source_hashes',return_value={'changed':'changed'}):
            with self.assertRaisesRegex(ValueError, 'Source differs'):
                self.export()

    def test_existing_result_is_not_overwritten(self):
        export=self.export()
        before=sha256(export/'run.json')
        with self.assertRaises(FileExistsError):self.export()
        self.assertEqual(before,sha256(export/'run.json'))
        self.assertFalse((export/'FAILED.txt').exists())

    def test_geometry_and_request_order_are_validated(self):
        export=self.export()
        metadata=export/'session/0000/raw.json'
        data=workflow.read_json(metadata);data['padding']=[1,0,0,0];write_json(metadata,data)
        with self.assertRaisesRegex(ValueError,'letterbox metadata'):
            workflow.validate_session(export/'session',workflow.validate_job(self.job)['records'],'cuda',True)

    def test_smoke_scores_cannot_be_used_as_full_quality(self):
        smoke=self.score(self.export())
        with self.assertRaisesRegex(ValueError,'completed full-split'):
            comparison.load_quality(smoke)

    def test_device_and_compile_architecture_must_match(self):
        (self.build_dir/'CMakeCache.txt').write_text('CMAKE_BUILD_TYPE:STRING=Release\n'
            'JETSON_VISDRONE_CUDA_PREPROCESS:BOOL=ON\nCMAKE_CUDA_ARCHITECTURES:STRING=80\n')
        with self.assertRaisesRegex(ValueError,'compile architecture'):
            self.export()

    def test_extra_request_directory_is_rejected(self):
        export=self.export()
        (export/'session/9999').mkdir()
        with self.assertRaisesRegex(ValueError,'request directories'):
            scoring.load_export(export)

    def test_raw_shape_is_validated(self):
        export=self.export()
        (export/'session/0000/raw.bin').write_bytes(b'wrong size')
        with self.assertRaisesRegex(ValueError,'byte count'):
            scoring.load_export(export)

    def test_board_cli_does_not_import_external_python_packages(self):
        process=subprocess.run([sys.executable,'-S',str(PROJECT/'tools/trt_quality.py'),'run','--help'],
            capture_output=True,text=True)
        self.assertEqual(process.returncode,0,process.stderr)

    def test_smoke_selection_covers_geometries_and_keeps_file_order(self):
        records=[dict(image=f'{index:04d}.jpg',width=32 if index<16 else 80,
            height=32 if index<16 else 40) for index in range(20)]
        records[19]['width']=100
        selected=workflow.select_records(records,8)
        self.assertEqual(len(selected),8)
        self.assertEqual({(r['width'],r['height']) for r in selected},{(32,32),(80,40),(100,40)})
        self.assertEqual([r['image'] for r in selected],sorted(r['image'] for r in selected))
        self.assertEqual(workflow.select_records(records),records)

    def full_scores(self):
        smoke=self.score(self.export())
        candidate=self.score(self.export('full',True,smoke/'smoke_gate.json'),'full_score')
        write_json(self.reference/'metrics.json',workflow.read_json(candidate/'metrics.json'))
        return candidate

    def test_comparison_rejects_different_input_hash_or_nms(self):
        candidate=self.full_scores()
        args=argparse.Namespace(reference=self.reference,candidate=candidate,
            output=self.root/'comparison',max_ap_delta_pp=None)
        original=workflow.read_json(candidate/'run.json')
        changed=copy.deepcopy(original);changed['nms_iou']=0.5
        write_json(candidate/'run.json',changed)
        with self.assertRaisesRegex(ValueError,'nms_iou'):comparison.compare(args)
        write_json(candidate/'run.json',original)
        path=candidate/'images.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['image_sha256']='a'*64
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        with self.assertRaisesRegex(ValueError,'hashes differ'):comparison.compare(args)
        self.assertFalse(args.output.exists())

    def test_comparison_reports_pp_and_preserves_failed_tolerance(self):
        candidate=self.full_scores()
        path=candidate/'metrics.json';metrics=workflow.read_json(path)
        metrics['AP']-=0.01;write_json(path,metrics)
        output=comparison.compare(argparse.Namespace(reference=self.reference,candidate=candidate,
            output=self.root/'comparison',max_ap_delta_pp=0.1))
        result=workflow.read_json(output/'summary.json')
        self.assertAlmostEqual(result['candidate_minus_reference_pp']['AP'],-1)
        self.assertFalse(result['within_requested_ap_tolerance'])
        self.assertTrue((output/'REVIEW_REQUIRED.txt').is_file())
        self.assertFalse((output/'COMPARISON_COMPLETE.txt').exists())

    def test_invalid_raw_scores_do_not_get_a_quality_complete_marker(self):
        export=self.export()
        path=export/'session/0000/raw.bin'
        raw=np.fromfile(path,dtype='<f4');raw[4*8400]=1.1;raw.tofile(path)
        records=workflow.validate_session(export/'session',workflow.validate_job(self.job)['records'],'cuda',True)
        (export/'images.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        run=workflow.read_json(export/'run.json')
        run['evidence_sha256']['images.jsonl']=sha256(export/'images.jsonl')
        write_json(export/'run.json',run)
        with self.assertRaisesRegex(ValueError,'Invalid class scores'):self.score(export)
        self.assertFalse((self.root/'scored/SMOKE_COMPLETE.txt').exists())


if __name__=='__main__':
    unittest.main()
