#!/usr/bin/env python3
"""Board-only, quality-labelled native capacity collection and separate profiles."""
import argparse,json,os,shutil,subprocess,threading,time
from pathlib import Path
import fp16_engine_profile as fp
from modelopt_capacity import audit,require,quality_eligible,validate_plan
from modelopt_capacity_trace import collect_traces

def policy():
    paths=[Path('/sys/devices/system/cpu/online')]
    for root,patterns in [('/sys/class/devfreq',['*/governor','*/min_freq','*/max_freq']),
            ('/sys/devices/system/cpu/cpufreq',['policy*/scaling_governor','policy*/scaling_min_freq','policy*/scaling_max_freq'])]:
        for pattern in patterns:paths.extend(Path(root).glob(pattern))
    return {str(p):p.read_text().strip() for p in paths}

def monitored(command,directory):
    original=fp.validate_command
    fp.validate_command=lambda actual,profile:require(actual==command,'Command changed')
    try:fp.monitored(command,directory)
    finally:fp.validate_command=original

def collect(a):
    project=a.project.resolve();study=a.study.resolve();root=study/'measurement'
    gate=fp.read(study/'quality_gate.json');require(gate['scope']=='native_fixed_batch_full_val_and_context_smoke','Wrong quality gate')
    engines=fp.read(study/'engine_manifest.json');identity=fp.read(study/'runner_identity.json')
    runner=Path(identity['path']);require(fp.sha256(runner)==identity['sha256'],'Runner changed')
    require(gate['runner_sha256']==identity['sha256'] and gate['source_sha256']==identity['source_sha256'],
            'Quality gate does not qualify this runner/source')
    require(all(os.environ.get(k)=='4' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']),'Four thread environment required')
    assets=[runner,study/'quality_gate.json',study/'engine_manifest.json',study/'runner_identity.json']
    for name,h in identity['source_sha256'].items():
        require(fp.sha256(project/name)==h,'Original source changed');assets.append(project/name)
    for name,h in identity['new_source_sha256'].items():
        require(fp.sha256(study/name)==h,'Runner source changed');assets.append(study/name)
    bundle=fp.read(study/'input_bundle/manifest.json')
    for batch in [1,2,4]:
        item=bundle['tensors'][str(batch)];f=study/'input_bundle'/item['file']
        require(fp.sha256(f)==item['sha256'] and f.stat().st_size==batch*3*640*640*4,'Fixed real input differs');assets.append(f)
    configs=[]
    for batch in [1,2,4]:
        for contexts in [1,2]:
            for label in ['fresh_fp16','A','B']:
                engine=engines[label][str(batch)];q=gate['models'][label][str(batch)]
                require(fp.sha256(Path(engine['path']))==engine['sha256']==q['engine_sha256'],'Engine/gate differs')
                for c in [1,2]:
                    manifest=study/'quality'/label/f'batch{batch}'/f'smoke_context{c}'/'artifact_sha256.json'
                    require(fp.sha256(manifest)==q['native_context_manifest_sha256'][str(c)],'Native context evidence differs')
                    assets.append(manifest)
                eligible=quality_eligible(gate,label,batch,contexts)
                require(eligible or a.diagnostic_quality_failed,'Failed quality; explicit diagnostic flag required')
                configs.append(dict(label=label,batch=batch,contexts=contexts,engine=engine['path'],quality_pass=eligible))
    require(len(configs)==18,'Wrong matrix')
    for label in engines:
        for item in engines[label].values():assets.append(Path(item['path']))
    baseline=fp.read(study/'native_baselines.json');probe=Path(baseline['full_device_property_probe'])
    require(fp.sha256(probe)==baseline['full_device_probe_sha256'],'Device probe differs')
    properties=json.loads(subprocess.check_output([str(probe)],text=True))
    require(properties==baseline['accepted_full_device_properties'],'Current device/runtime changed')
    assets.append(probe);root.mkdir(exist_ok=False);(root/'source_snapshot').mkdir()
    for name in ['quality_gate.json','runner_identity.json']:
        shutil.copyfile(study/name,root/name)
    callers=[f for f in Path(__file__).parent.iterdir() if f.is_file()]
    for f in callers:shutil.copyfile(f,root/'source_snapshot'/f.name);assets.append(f)
    specs=[]
    order=[*configs,*reversed(configs)]
    for i,item in enumerate(order,1):
        name=f"{i:02d}_{item['label']}_b{item['batch']}_c{item['contexts']}"
        command=[str(runner),item['engine'],str(root/name/'session'),'--batch',str(item['batch']),
            '--contexts',str(item['contexts']),'--input',str(study/'input_bundle'/f"input{item['batch']}.bin"),
            '--duration-ms','10000','--min-jobs','400','--warmup-ms','2000','--nvtx','none']
        specs.append(dict(item,id=name,command=command))
    profile_specs=[]
    for label in ['fresh_fp16','A','B']:
        for batch in [1,2,4]:
            d=root/f'profile_{label}_b{batch}'
            command=['/usr/bin/trtexec','--loadEngine='+engines[label][str(batch)]['path'],
                '--loadInputs=images:'+str(study/'input_bundle'/f'input{batch}.bin'),'--noDataTransfers',
                '--infStreams=1','--warmUp=2000','--duration=0','--iterations=100','--avgRuns=100','--percentile=50,95,99',
                '--dumpProfile','--separateProfileRun','--exportProfile='+str(d/'profile.json'),
                '--dumpLayerInfo','--exportLayerInfo='+str(d/'layers.json'),'--exportTimes='+str(d/'times.json')]
            profile_specs.append(dict(label=label,batch=batch,id=d.name,command=command))
    plan=dict(scope='native_fixed_batch_context_capacity_not_video',rounds=specs,profiles=profile_specs,
        quality_gate_sha256=fp.sha256(study/'quality_gate.json'),quality_gate=gate,
        runner_sha256=identity['sha256'],engines=engines,minimum_batches=400,minimum_duration_ms=10000,
        warmup_ms=2000,minimum_warmup_batches=50,poll_sleep_us=50,telemetry_interval_ms=100,nvtx_verbosity='none',profiler_enabled=False,cuda_graph=False,
        source_sha256={f.name:fp.sha256(f) for f in callers},diagnostic_quality_failed_allowed=a.diagnostic_quality_failed,
        environment={k:os.environ[k] for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']},
        video_accepted=False,historical_85_cause_resolved=False,
        parameter_reason='Static batches isolate batch changes without profile-switch overhead. Two contexts test overlap under 8GB memory. Reverse second pass balances order; short samples are exploratory.')
    validate_plan(plan)
    fp.write_json(root/'plan.json',plan);fp.write_json(root/'policy_before.json',policy())
    fp.write_json(root/'full_device_properties_before.json',properties)
    before={str(f):fp.sha256(f) for f in assets};fp.write_json(root/'assets_before.json',before)
    subprocess.run(['sudo','-n','true'],check=True);stop=threading.Event();auth_errors=[]
    def keep_auth():
        while not stop.wait(60):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth_errors.append(q.stderr)
    keeper=threading.Thread(target=keep_auth,daemon=True);keeper.start()
    try:
        for spec in specs:
            require(not auth_errors,'Monitoring authentication expired')
            print('Capacity round:',spec['id'],'quality eligible:',spec['quality_pass'],flush=True)
            monitored(spec['command'],root/spec['id'])
        for spec in profile_specs:
            require(not auth_errors,'Monitoring authentication expired')
            print('Separate Profile:',spec['id'],flush=True);monitored(spec['command'],root/spec['id'])
        require(not auth_errors,'Monitoring authentication expired')
        collect_traces(plan,root,monitored)
    finally:
        stop.set();keeper.join(timeout=5);fp.write_json(root/'monitor_auth_errors.json',auth_errors)
        fp.write_json(root/'assets_after.json',{str(f):fp.sha256(f) for f in assets})
        fp.write_json(root/'policy_after.json',policy())
        fp.write_json(root/'full_device_properties_after.json',json.loads(subprocess.check_output([str(probe)],text=True)))
        fp.write_json(root/'artifact_sha256.json',{str(f.relative_to(root)):fp.sha256(f) for f in sorted(root.rglob('*')) if f.is_file() and f.name!='artifact_sha256.json'})
    require(before==fp.read(root/'assets_after.json'),'Measurement assets changed')
    audit(root,root/'review')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--study',type=Path,required=True)
    p.add_argument('--diagnostic-quality-failed',action='store_true');collect(p.parse_args())
