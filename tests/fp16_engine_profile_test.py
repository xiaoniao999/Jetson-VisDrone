"""Synthetic parser/workflow checks, never evidence of real TensorRT/GPU performance."""
import copy
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import fp16_engine_profile as profile
from trt_quality import layer_summary
from visdrone_contract import sha256, write_json


def trace():
    return [dict(startEnqMs=2000+i*35-1,endEnqMs=2000+i*35-.5,
                 startComputeMs=2000+i*35,endComputeMs=2000+(i+1)*35,
                 computeMs=35.,latencyMs=35.,h2dMs=0.,d2hMs=0.) for i in range(400)]


def execution(launch):
    return dict(launch_unix_ns=launch,exit_unix_ns=launch+17_200_000_000,
        launch_monotonic_ns=100_000_000_000,exit_monotonic_ns=117_200_000_000,
        returncode=0,clock_ticks_per_second=100)


def layer_fixture():
    inspection=dict(Bindings=['images','output0'],Layers=[
        dict(Name='/model.2/conv/Conv',LayerType='CaskConvolution',
             Inputs=[{'Name':'images','Dimensions':[1,3,640,640],'Format/Datatype':'Float'}],Outputs=[{'Format/Datatype':'Half'}]),
        dict(Name='Reformat for /model.10/attn',LayerType='Reformat',
             Inputs=[{'Format/Datatype':'Half'}],Outputs=[{'Format/Datatype':'Float'}]),
        dict(Name='/model.10/MatMul + /model.22/Mul',LayerType='gemm',
             Inputs=[{'Format/Datatype':'Half'}],Outputs=[{'Name':'output0','Dimensions':[1,15,8400],'Format/Datatype':'Float'}])])
    data=[dict(count=400)]
    for info,average in zip(inspection['Layers'],[20.,5.,10.]):
        data.append(dict(name=info['Name'],timeMs=average*400,averageMs=average,medianMs=average,percentage=average/35*100))
    return data,inspection


def fixture(root):
    root.mkdir()
    engine=root/'engine_evidence';engine.mkdir()
    data,layers=layer_fixture()
    write_json(engine/'layers.json',layers)
    command=['trtexec','--onnx=source.onnx','--noTF32','--profilingVerbosity=detailed','--fp16',
             '--inputIOFormats=fp32:chw','--outputIOFormats=fp32:chw']
    write_json(engine/'command.json',command)
    (engine/'build.log').write_text('Synthetic build metadata only; no engine built\n')
    (engine/'ENGINE_COMPLETE.txt').write_text('Synthetic fixture\n')
    device=dict(name='Orin',device_index=0,compute_major=8,compute_minor=7,cuda_architecture='87',runtime_version=13020,driver_version=13020)
    record=dict(engine_file='model.engine',engine_sha256='a'*64,onnx_sha256='b'*64,
        device=device,trtexec_sha256='c'*64,command=command,tf32_enabled=False,
        build_profile='fp16_mixed_fp32_io_no_tf32',inspection=layer_summary(engine/'layers.json'),
        evidence_sha256={name:sha256(engine/name) for name in ['command.json','build.log','layers.json']})
    write_json(engine/'engine.json',record)
    gate=dict(full_quality_passed=True,splits=['val','test-dev'],device=device,
              engine_sha256={'fp16':'a'*64},onnx_sha256='b'*64)
    write_json(root/'quality_gate.json',gate)
    (root/'input').mkdir();(root/'input/scene.input.bin').write_bytes(bytes(3*640*640*4))
    digest=sha256(root/'input/scene.input.bin')
    source=root/'source_snapshot';source.mkdir()
    for name in profile.SOURCE_FILES:shutil.copyfile(Path(profile.__file__).parent/name,source/name)
    source_hashes={name:sha256(source/name) for name in profile.SOURCE_FILES}
    write_json(root/'preflight.json',dict(device=device,engine_sha256='a'*64,onnx_sha256='b'*64,
        trtexec_sha256='c'*64,input_sha256=digest,input_bytes=3*640*640*4,caller_source_sha256=source_hashes))
    write_json(root/'plan.json',profile.SETTINGS);write_json(root/'reference.json',{})
    before={'/board/trtexec':'c'*64,'/board/model.engine':'a'*64,'/board/input/scene.input.bin':digest}
    before.update({'/board/callers/'+name:digest for name,digest in source_hashes.items()})
    for name in ('assets_before.json','assets_after.json'):write_json(root/name,before)
    epoch=int(datetime(2026,10,21,12,tzinfo=timezone.utc).timestamp())*1_000_000_000
    for i in range(1,5):
        name=f'{i:02}_'+('baseline' if i<4 else 'profile');directory=root/name;directory.mkdir()
        write_json(directory/'command.json',profile.command_for('/board/trtexec','/board/model.engine',
            Path('/board/input/scene.input.bin'),Path('/board/output')/name,i==4))
        write_json(directory/'times.json',trace())
        launch=epoch+i*30_000_000_000
        write_json(directory/'execution.json',execution(launch))
        (directory/'timezone.txt').write_text('+0800')
        for marker in ('power_before.txt','power_after.txt'):(directory/marker).write_text('NV Power Mode: 25W\n1\n')
        (directory/'run.log').write_text('Synthetic parser fixture; no GPU work\n'
            'Using values loaded from /board/input/scene.input.bin for input images\n'
            'Input binding for images with dimensions 1x3x640x640 and type Float is created.\n'
            'Output binding for output0 with dimensions 1x15x8400 and type Float is created.\n'
            '&&&& PASSED TensorRT.trtexec [synthetic]\n')
        (directory/'tegrastats.txt').write_text(''.join(
            datetime.fromtimestamp((launch+j*100_000_000)/1e9,tz=timezone(timedelta(hours=8))).strftime('%m-%d-%Y %H:%M:%S')+
            ' RAM 2000/7485MB CPU [50%@729,0%@729,0%@729,0%@729,0%@729,0%@729] '
            'EMC_FREQ 25%@3199 GR3D_FREQ 90%@[917] cpu@56C gpu@59C VDD_IN 15000mW/10000mW/20000mW\n'
            for j in range(173)))
        write_json(directory/'process_samples.json',[
            dict(unix_ns=launch+j*100_000_000,monotonic_ns=100_000_000_000+j*100_000_000,
                 cpu_ticks=j*5,rss_mib=64.,observed_lifetime_hwm_mib=96.) for j in range(173)])
        if i==4:write_json(directory/'profile.json',data);write_json(directory/'layers.json',layers)
    profile.freeze_artifacts(root)


class ProfileTests(unittest.TestCase):
    def test_static_fp32_bindings_are_checked_against_engine_inspector(self):
        _,layers=layer_fixture();profile.validate_bindings(layers)
        for field,value in [('Dimensions',[1,3,1280,1280]),('Format/Datatype','Half')]:
            bad=copy.deepcopy(layers);bad['Layers'][0]['Inputs'][0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):profile.validate_bindings(bad)

    def test_inspector_concat_alias_slices_are_not_runtime_binding_shapes(self):
        _,layers=layer_fixture()
        layers['Layers'][-1]['Outputs']=[{'Name':'output0','Dimensions':[1,11,8400],'Format/Datatype':'Float'},
                                       {'Name':'output0','Dimensions':[1,4,8400],'Format/Datatype':'Float'}]
        profile.validate_bindings(layers)
        log=('Input binding for images with dimensions 1x3x640x640 is created.\n'
             'Output binding for output0 with dimensions 1x15x8400 is created.\n'
             'Using values loaded from /real/input.bin for input images\n')
        profile.validate_runtime_bindings(log,'/real/input.bin')
        with self.assertRaisesRegex(ValueError,'dimensions differ'):
            profile.validate_runtime_bindings(log.replace('1x15x8400','1x4x8400'),'/real/input.bin')
        with self.assertRaisesRegex(ValueError,'fixed real input'):
            profile.validate_runtime_bindings(log,'/other/input.bin')
    def test_engine_load_only_and_profile_is_separate(self):
        plain=profile.command_for('trtexec','existing.engine','real.bin',Path('/result'))
        detailed=profile.command_for('trtexec','existing.engine','real.bin',Path('/result'),True)
        profile.validate_command(plain,False);profile.validate_command(detailed,True)
        self.assertIn('--loadEngine=existing.engine',plain)
        self.assertIn('--loadInputs=images:real.bin',plain)
        self.assertNotIn('--dumpProfile',plain)
        for flag in ('--onnx=new.onnx','--saveEngine=overwrite.engine','--fp16','--useCudaGraph','--dumpProfile'):
            with self.subTest(flag=flag),self.assertRaises(ValueError):profile.validate_command(plain+[flag],False)

    def test_actual_counts_percentiles_and_gpu_throughput(self):
        result=profile.trace_metrics(trace())
        self.assertEqual(result['iterations'],400)
        self.assertEqual(result['compute']['mean_ms'],35.)
        self.assertAlmostEqual(result['throughput_requests_per_second'],1000/35)
        self.assertEqual(result['enqueue']['mean_ms'],.5)
        rows=trace();rows.append(dict(rows[-1],startEnqMs=15999.,endEnqMs=15999.5,
                                       startComputeMs=16000.,endComputeMs=16035.))
        self.assertEqual(profile.trace_metrics(rows)['iterations'],401)

    def test_bad_or_warmup_timing_is_rejected(self):
        variants=[]
        for key,value in [('startComputeMs',1999.),('computeMs',float('nan')),('h2dMs',.1),('d2hMs',.1),('endComputeMs',100.)]:
            rows=trace();rows[0][key]=value;variants.append(rows)
        variants.append(trace()[:-1])
        for rows in variants:
            with self.subTest(first=rows[0]),self.assertRaises(ValueError):profile.trace_metrics(rows)

    def test_formal_core_is_inside_true_gpu_interval_and_excludes_warmup(self):
        launch=1_700_000_000_000_000_000
        core=profile.formal_core(execution(launch),profile.trace_metrics(trace()))
        # Simulated GPU epoch=launch+1s, formal starts2s later and ends at17s.
        self.assertGreaterEqual(core['start_unix_ns'],launch+3_000_000_000)
        self.assertLessEqual(core['end_unix_ns'],launch+17_000_000_000)
        self.assertEqual(core['start_unix_ns']%1_000_000_000,0)
        changed=execution(launch);changed['exit_unix_ns']+=1_000_000_000
        with self.assertRaisesRegex(ValueError,'clock stepped'):profile.formal_core(changed,profile.trace_metrics(trace()))
        slow=execution(launch);slow['exit_unix_ns']+=30_000_000_000;slow['exit_monotonic_ns']+=30_000_000_000
        with self.assertRaisesRegex(ValueError,'monitoring window'):profile.formal_core(slow,profile.trace_metrics(trace()))

    def test_layer_join_measures_reformat_and_keeps_fused_module_groups(self):
        data,layers=layer_fixture();result=profile.profile_layers(data,layers)
        self.assertEqual(result['invocations'],400)
        self.assertEqual(result['unmapped_layers'],0)
        reformat=next(v for v in result['by_type'] if v['group']=='Reformat')
        self.assertEqual(reformat['average_ms'],5.)
        self.assertTrue(any(v['group']=='model.10+model.22' for v in result['by_module']))
        self.assertEqual(result['sum_layer_average_ms'],35.)

    def test_corrupt_or_duplicate_profile_cannot_rank_layers(self):
        data,layers=layer_fixture()
        for key,value in [('count',0),('averageMs',float('nan')),('averageMs',999999.)]:
            bad=copy.deepcopy(data);bad[0 if key=='count' else 1][key]=value
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):profile.profile_layers(bad,layers)
        with self.assertRaisesRegex(ValueError,'Duplicate'):profile.profile_layers(data+[data[1]],layers)

    def test_layer_callback_counts_may_differ_from_global_invocations(self):
        data,layers=layer_fixture()
        data[1]['averageMs']=40.  # 200 callbacks, while the global header records400.
        result=profile.profile_layers(data,layers)
        layer=next(v for v in result['layers'] if v['name']==data[1]['name'])
        self.assertEqual(layer['reported_average_ms'],40.)
        self.assertEqual(layer['average_ms'],20.)

    def test_full_synthetic_audit_and_portable_reaudit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'result';fixture(root)
            profile.audit(root)
            result=json.loads((root/'summary.json').read_text())
            self.assertEqual(result['formal']['compute']['count'],1200)
            self.assertEqual(result['resource_metrics']['board_power_w']['mean'],15.)
            self.assertEqual(result['resource_metrics']['ram_used_mb']['mean'],2000.)
            self.assertEqual(result['formal']['rounds'][0]['process']['rss_mib']['mean'],64.)
            self.assertEqual(result['formal']['rounds'][0]['process']['cpu_percent_one_core']['mean'],50.)
            self.assertEqual(result['profile_process_resources']['telemetry']['metrics']['board_power_w']['mean'],15.)
            self.assertIn('Entire separate profile process',result['profile_process_resources']['scope'])
            for text in ('CPU °C','GPU °C','板级 W','活跃 CPU MHz','EMC MHz','VmHWM','Reformat'):
                self.assertIn(text,(root/'report.md').read_text())
            moved=Path(temporary)/'moved';root.rename(moved);profile.audit(moved)
            self.assertTrue((moved/profile.COMPLETE).is_file())
            (moved/'01_baseline/times.json').write_text('[]')
            with self.assertRaisesRegex(ValueError,'artifact changed'):profile.audit(moved)
            self.assertFalse((moved/profile.COMPLETE).exists())

    def test_semantic_gate_rejects_profile_in_formal_run_after_rehash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'result';fixture(root)
            command=json.loads((root/'01_baseline/command.json').read_text());command.append('--dumpProfile')
            write_json(root/'01_baseline/command.json',command);profile.freeze_artifacts(root)
            with self.assertRaisesRegex(ValueError,'profiling in formal'):profile.audit(root)

    def test_zero_rss_at_process_start_is_not_treated_as_formal_memory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'result';fixture(root)
            path=root/'01_baseline/process_samples.json';rows=json.loads(path.read_text())
            rows[0].update(rss_mib=0.,observed_lifetime_hwm_mib=0.)
            write_json(path,rows);profile.freeze_artifacts(root);profile.audit(root)
            result=json.loads((root/'summary.json').read_text())
            self.assertEqual(result['formal']['rounds'][0]['process']['rss_mib']['minimum'],64.)

    def test_missing_monitoring_or_nonfinite_process_memory_is_not_accepted(self):
        for broken in ('telemetry','rss','input'):
            with self.subTest(broken=broken),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)/'result';fixture(root)
                if broken=='telemetry':(root/'01_baseline/tegrastats.txt').write_text('')
                elif broken=='rss':
                    rows=json.loads((root/'01_baseline/process_samples.json').read_text());rows[50]['rss_mib']=-1
                    write_json(root/'01_baseline/process_samples.json',rows)
                else:
                    command=json.loads((root/'01_baseline/command.json').read_text())
                    command[2]='--loadInputs=images:/wrong/scene.input.bin';write_json(root/'01_baseline/command.json',command)
                profile.freeze_artifacts(root)
                with self.assertRaises(ValueError):profile.audit(root)

    def test_launcher_private_snapshot_imports_without_the_project_tools_directory(self):
        tools=Path(profile.__file__).parent
        launcher=(tools/'run_fp16_engine_profile.sh').read_text()
        match=re.search(r'^files=\(([^)]*)\)',launcher,re.M)
        self.assertIsNotNone(match,'Launcher must declare its actual staged files')
        files=shlex.split(match[1])
        self.assertEqual(files,list(profile.SOURCE_FILES),'Staged and audited caller sources must match')
        with tempfile.TemporaryDirectory() as temporary:
            isolated=Path(temporary)/'callers';isolated.mkdir()
            for name in files:shutil.copyfile(tools/name,isolated/name)
            # -E ignores PYTHONPATH; -S excludes site-packages. Only staged files and stdlib exist.
            result=subprocess.run([sys.executable,'-E','-S',str(isolated/'fp16_engine_profile.py'),'plan'],
                                  cwd=temporary,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('PLAN ONLY: no SSH, GPU or experiment started.',result.stdout)
            result_dir=Path(temporary)/'synthetic_evidence';fixture(result_dir)
            audited=subprocess.run([sys.executable,'-E','-S',str(isolated/'fp16_engine_profile.py'),
                                    'audit',str(result_dir)],cwd=temporary,capture_output=True,text=True)
            self.assertEqual(audited.returncode,0,audited.stderr)
            self.assertTrue((result_dir/profile.COMPLETE).is_file())

    def test_launcher_plan_has_no_ssh_or_gpu_actions(self):
        result=subprocess.run(['bash',str(Path(profile.__file__).parent/'run_fp16_engine_profile.sh'),'--plan'],
                              capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('PLAN ONLY: no SSH, GPU or experiment started.',result.stdout)


if __name__=='__main__':unittest.main()
