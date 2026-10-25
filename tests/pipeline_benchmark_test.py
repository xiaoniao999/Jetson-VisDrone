"""Synthetic pipeline timing/telemetry and host-adapter tests; no GPU evidence."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import cuda_benchmark_analysis_test as seed
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import benchmark_python as python
import pipeline_benchmark as pipeline
from trt_quality import layer_summary, read_json
from visdrone_contract import WEIGHTS_SHA256, sha256, write_json


def fixture(root,half=True):
    original=seed.fixture(root/'seed')
    plan=pipeline.plan_for(half)
    names=[f'image{i:02}.jpg' for i in range(16)]
    plan['image_filenames']=names
    cases=[dict(image=n,image_sha256='e'*64) for n in names]
    device=read_json(original/'device.json')
    check=dict(fp16_enabled=half,workload=dict(cases=cases),device=device,
        python=dict(cuda_available=True,cuda_architecture='87'),runner_sha256='c'*64,
        fp32_engine_sha256='a'*64,python_executable_sha256='d'*64,python_adapter_sha256='f'*64)
    write_json(root/'preflight.json',check)
    write_json(root/'workload.json',check['workload'])
    write_json(root/'plan.json',plan)
    write_json(root/'correctness.json',dict(passed=True,stages=plan['stages']))
    write_json(root/'fp32_quality.json',dict(engine=dict(engine_sha256='a'*64)))
    (root/'CMakeCache.txt').write_text((original/'build_configuration.txt').read_text())
    assets={'/board/runner':'c'*64,'/board/fp32.engine':'a'*64,'/board/fp16.engine':'b'*64,
        '/board/python':'d'*64,'/board/benchmark_python.py':'f'*64,
        '/board/best.pt':WEIGHTS_SHA256,'/board/inference.py':'1'*64,
        '/board/workload/manifest.json':sha256(root/'workload.json'),
        **{f'/board/workload/{n}':'e'*64 for n in names}}
    for name in ('assets_before.json','assets_after.json'):write_json(root/name,assets)
    for label in ('fp32','fp16'):
        target=root/'engines'/label
        target.mkdir(parents=True)
        command=['trtexec','--noTF32','--profilingVerbosity=detailed']
        if label=='fp16':command+=['--fp16','--inputIOFormats=fp32:chw','--outputIOFormats=fp32:chw']
        write_json(target/'command.json',command)
        write_json(target/'layers.json',{'Layers':[{'Inputs':[{'Format/Datatype':'Half' if label=='fp16' else 'Float'}]}]})
        (target/'build.log').write_text('SIMULATED, not TensorRT')
        (target/'ENGINE_COMPLETE.txt').write_text('PASS: simulated fixture')
        write_json(target/'engine.json',dict(engine_file='model.engine',engine_sha256=('a' if label=='fp32' else 'b')*64,
            command=command,onnx_sha256='0'*64,device=device,build_profile='fp32_io_no_tf32' if label=='fp32' else 'fp16_mixed_fp32_io_no_tf32',
            tf32_enabled=False,inspection=layer_summary(target/'layers.json'),evidence_sha256={
                n:sha256(target/n) for n in ('command.json','layers.json','build.log')}))
    write_json(root/'fp16_quality_gate.json',dict(full_quality_passed=True,splits=['val','test-dev'],
        engine_sha256=dict(fp32='a'*64,fp16='b'*64),runner_sha256='c'*64,device=device))
    for i,entry in enumerate(plan['rounds'],1):
        directory=root/entry['path']
        source=original/('01_cpu' if entry['stage']=='cpp' else '02_cuda')
        shutil.copytree(source,directory)
        session=directory/'session'
        start=(1792238400+i*20)*10**9
        if entry['stage']=='python':
            rows=[dict(request_index=j,repeat_index=j//16,image_index=j%16,image_path='/board/workload/'+names[j%16],
                decode_ms=2.,predict_and_cpu_results_ms=10.,request_ms=12.) for j in range(400)]
            seed.write_rows(session/'timings.csv',python.COLUMNS,rows)
            summary=dict(implementation='python_pytorch',prediction_options=python.OPTIONS,
                versions=check['python'],upstream_source=dict(sha256='1'*64),executor_load_count=1,
                benchmark_mode=True,output_policy='timing_only',warmup_iterations=50,repeat=25,image_count=16,
                measured_requests=400,tf32_enabled=False,weights_sha256=WEIGHTS_SHA256,
                metrics={k:{s:v for s,v in seed.stats([r[k] for r in rows]).items() if s!='count'} for k in python.COLUMNS[4:]})
            loop=4840.
            command=['/board/python','/board/benchmark_python.py','run','--weights','/board/best.pt',
                '--upstream-source','/board/inference.py','--bundle','/board/workload','--warmup','50','--repeat','25','--output','/board/output/session']
        else:
            with (session/'timings.csv').open() as f:rows=list(csv.DictReader(f))
            for j,row in enumerate(rows):
                row.update(repeat_index=j//16,image_index=j%16,image_path='/board/workload/'+names[j%16])
            seed.write_rows(session/'timings.csv',tuple(rows[0]),rows)
            summary=read_json(session/'summary.json')
            summary.update(repeat=25,image_count=16)
            loop=summary['measured_loop_ms']
            command=['/board/runner','/board/'+('fp16' if entry['stage']=='fp16' else 'fp32')+'.engine','/board/output/session',
                *['/board/workload/'+n for n in names],'--preprocess',entry['backend'],'--warmup','50','--repeat','25','--benchmark']
        end=start+round(loop*1e6)
        summary.update(measured_loop_ms=loop,measured_loop_start_unix_ns=start,measured_loop_end_unix_ns=end,
            throughput_requests_per_second=400000/loop)
        write_json(session/'summary.json',summary)
        write_json(directory/'command.json',command)
        lines=[]
        for second in range(start//10**9-1,end//10**9+2):
            instant=datetime.fromtimestamp(second,timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
            lines += [instant+' RAM 100/7485MB CPU [2%@729] EMC_FREQ 4%@2133 GR3D_FREQ 3%@[1013,1014] cpu@54C gpu@55C VDD_IN 5537mW']*10
        (directory/'tegrastats.txt').write_text('\n'.join(lines))
    shutil.rmtree(original)
    seal(root)


def seal(root):
    write_json(root/'artifact_sha256.json',{str(p.relative_to(root)):sha256(p) for p in root.rglob('*')
        if p.is_file() and p.name!='artifact_sha256.json'})


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        fixture(self.root)

    def audit(self):pipeline.audit(argparse.Namespace(result=self.root))

    def test_four_stages_3200_requests_and_honest_attribution(self):
        self.audit()
        summary=read_json(self.root/'optimization_summary.json')
        self.assertEqual(list(summary['stages']),['python','cpp','cuda','fp16'])
        self.assertEqual(sum(s['requests'] for s in summary['stages'].values()),3200)
        self.assertLess(summary['stages']['cpp']['speedup_vs_previous'],1)  # A slower stage stays slower.
        self.assertFalse(summary['python_full_dataset_quality_verified'])
        self.assertIn('backend',summary['attribution'])
        self.assertEqual(list(summary['measured_environment']['groups']),['python','cpp','cuda','fp16'])
        report=(self.root/'optimization_report.md').read_text()
        for field in ('CPU °C min/mean/max','GPU °C min/mean/max','Board W min/mean/max','EMC MHz','01_python','08_python'):
            self.assertIn(field,report)
        self.audit()

    def test_abc_never_invents_fp16_results(self):
        other=self.root/'abc'
        other.mkdir()
        fixture(other,False)
        pipeline.audit(argparse.Namespace(result=other))
        summary=read_json(other/'optimization_summary.json')
        self.assertNotIn('fp16',summary['stages'])
        self.assertEqual(len(summary['rounds']),6)

    def test_changed_csv_refused(self):
        path=self.root/'01_python/session/timings.csv'
        path.write_text(path.read_text().replace('12.0','1.0'))
        with self.assertRaisesRegex(ValueError,'Artifact changed'):self.audit()

    def test_order_refused_even_after_resealing(self):
        path=self.root/'plan.json'
        plan=read_json(path)
        plan['order'].reverse()
        plan['order'][0]='cpp'
        write_json(path,plan)
        seal(self.root)
        with self.assertRaisesRegex(ValueError,'stage plan'):self.audit()

    def test_wrong_cpp_engine_refused(self):
        path=self.root/'02_cpp/command.json'
        command=read_json(path)
        command[1]='/board/fp16.engine'
        write_json(path,command)
        seal(self.root)
        with self.assertRaisesRegex(ValueError,r'C\+\+ command'):self.audit()

    def test_python_gpu_fallback_refused(self):
        path=self.root/'01_python/session/summary.json'
        value=read_json(path)
        value['versions']['cuda_available']=False
        write_json(path,value)
        seal(self.root)
        with self.assertRaisesRegex(ValueError,'device differ'):self.audit()

    def test_missing_full_fp16_quality_refused(self):
        path=self.root/'fp16_quality_gate.json'
        value=read_json(path)
        value['full_quality_passed']=False
        write_json(path,value)
        seal(self.root)
        with self.assertRaisesRegex(ValueError,'FP16 quality gate'):self.audit()

    def test_python_prediction_parameters_are_fixed(self):
        self.assertFalse(python.OPTIONS['rect'])
        self.assertFalse(python.OPTIONS['save'])
        self.assertFalse(python.OPTIONS['verbose'])
        self.assertEqual(python.OPTIONS['quantize'],32)
        self.assertIsNone(python.OPTIONS['nms'])

    def test_unsynchronized_clock_stops_before_model_or_gpu_access(self):
        environment={k:'4' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM')}
        with patch.dict(os.environ,environment), patch.object(pipeline.time,'time',return_value=1792238400), \
             self.assertRaisesRegex(ValueError,'Jetson clock'):
            pipeline.preflight(argparse.Namespace(host_unix_time=1))

    def test_changed_cpp_implementation_cannot_reuse_old_quality(self):
        baseline=dict(status='full_fp32_quality_passed',engine=dict(engine_sha256='a'*64),
            splits={s:dict(image_count=n) for s,n in [('val',548),('test-dev',1610)]},
            implementation_sha256={'src/detect_images.cpp':'b'*64})
        record=dict(engine_sha256='a'*64,build_profile='fp32_io_no_tf32')
        with patch.object(pipeline,'source_hashes',return_value={'src/detect_images.cpp':'c'*64}), \
             self.assertRaisesRegex(ValueError,'implementation changed'):
            pipeline.baseline_check(baseline,record)

    def test_python_warmup_and_request_order_without_per_request_artifacts(self):
        clock={'ns':0}
        class Fake:
            settings={'implementation':'unit-test fixture, not PyTorch'}
            def __init__(self):self.calls=[]
            def sync(self):pass
            def process(self,path):
                self.calls.append(path)
                clock['ns']+=3_000_000
                return dict(decode_ms=1.,predict_and_cpu_results_ms=2.,request_ms=3.),None,None
        fake=Fake()
        images=[Path(f'{i}.jpg') for i in range(16)]
        output=self.root/'python_adapter'
        output.mkdir()
        with patch.object(python.time,'perf_counter_ns',side_effect=lambda:clock['ns']), \
             patch.object(python.time,'time_ns',side_effect=lambda:1792238400*10**9+clock['ns']):
            python.measure(fake,images,50,25,output)
        self.assertEqual(len(fake.calls),450)
        self.assertEqual(fake.calls[50:66],images)
        summary=read_json(output/'summary.json')
        self.assertEqual(summary['measured_requests'],400)
        self.assertEqual(summary['measured_loop_ms'],1200)
        self.assertEqual({p.name for p in output.iterdir()},{'summary.json','timings.csv'})


if __name__=='__main__':unittest.main()
