#!/usr/bin/env python3
"""Board collection of qualified one-factor Runtime/tiling controls; logs retained."""
from pathlib import Path
import argparse,os,sys,subprocess,json,threading,time,shutil,signal
import fp16_engine_profile as fp
from modelopt_capacity_collect import policy,monitored
from modelopt_optimization import audit,require,eligible,validate_plan

def trace(root,study,runner,engine,launch):
    d=root/f'trace_old_B_{launch}_c2'
    c=['/usr/bin/timeout','--signal=TERM','--kill-after=10s','120s','/usr/local/bin/nsys','profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none','--capture-range=cudaProfilerApi','--capture-range-end=stop','--flush-on-cudaprofilerstop=false','--wait=primary','--cuda-graph-trace=node','--force-overwrite=false','--output='+str(d/'timeline'),str(runner),engine,str(d/'session'),'--batch','4','--contexts','2','--input',str(study/'input4.bin'),'--duration-ms','1000','--min-jobs','100','--warmup-ms','2000','--nvtx','none','--launch',launch,'--trace-range','on']
    record=dict(launch=launch,command=c,scope='Separate instrumented measured-loop capture only; excludes warmup/startup by cudaProfilerStart/Stop, not formal capacity. RSS sampling is the nsys wrapper, not the target runner.')
    try:
        monitored(c,d);record['reports']={}
        for report in ['cuda_api_sum','cuda_gpu_kern_sum','cuda_gpu_trace','cuda_kern_exec_trace']:
            with (d/(report+'.csv')).open('w') as out, (d/(report+'.stderr')).open('w') as err:
                q=subprocess.run(['/usr/local/bin/nsys','stats','--report',report,'--format','csv','--force-export=false',str(d/'timeline.nsys-rep')],stdout=out,stderr=err,timeout=90)
            lines=[v for v in (d/(report+'.csv')).read_text().splitlines() if v and not v.startswith(('Generating','Processing','NOTICE:','SKIPPED:'))]
            record['reports'][report]=dict(returncode=q.returncode,csv_lines=len(lines))
        record['status']='cuda_records_exported' if all(x['returncode']==0 and x['csv_lines']>1 for x in record['reports'].values()) else 'missing_cuda_records'
    except Exception as e:record.update(status='trace_failed',error=str(e))
    finally:
        # Nsight can put the application in a separate process group. The CLI
        # timeout alone may leave it behind; never signal unrelated GPU users.
        cleanup=[]
        for proc in Path('/proc').glob('[0-9]*'):
            try:args=(proc/'cmdline').read_bytes().split(b'\0')
            except (FileNotFoundError,PermissionError,ProcessLookupError):continue
            if args and args[0]==str(runner).encode() and str(d/'session').encode() in args:
                try:os.kill(int(proc.name),signal.SIGTERM);cleanup.append(int(proc.name))
                except ProcessLookupError:pass
        record['bounded_shutdown']=dict(timeout_seconds=120,kill_after_seconds=10,export_timeout_seconds=90,own_leftover_target_pids_terminated=cleanup)
    if d.exists():fp.write_json(d/'trace_review.json',record)
    return record

def collect(a):
    p=a.project.resolve();study=a.study.resolve();root=study/'measurement';gate=fp.read(study/'quality_gate.json');identity=fp.read(study/'runner_identity.json');engines=fp.read(study/'runtime_engine_manifest.json')
    runner=Path(identity['path']);require(fp.sha256(runner)==identity['sha256']==gate['runner_sha256'],'Runner/gate differs')
    require(gate['scope']=='native_graph_tiling_full_val_and_context_smoke','Wrong quality gate')
    assets=[runner,study/'quality_gate.json',study/'runner_identity.json',study/'runtime_engine_manifest.json',study/'input4.bin']
    for n,h in identity['source_sha256'].items():require(fp.sha256(p/n)==h,'Original core source changed');assets.append(p/n)
    for n,h in identity['new_source_sha256'].items():require(fp.sha256(study/n)==h,'Runtime source changed');assets.append(study/n)
    require(fp.sha256(study/'input4.bin')==gate['input4_sha256'],'Input bundle changed')
    for label,x in engines.items():require(fp.sha256(Path(x['path']))==x['sha256'],'Engine changed: '+label);assets.append(Path(x['path']))
    for qset in gate['models'].values():
        for q in qset.values():
            for n,h in q['evidence_files'].items():require(fp.sha256(study/n)==h,'Quality evidence changed: '+n);assets.append(study/n)
    require(all(os.environ.get(k)=='4' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']),'Four-thread environment required')
    configs=[]
    for contexts in [1,2]:
        for label,launch in [('old_B','enqueue'),('old_B','graph'),('control_t0','enqueue'),('tiling_t1','enqueue')]:
            if eligible(gate,label,launch,contexts):configs.append(dict(label=label,launch=launch,contexts=contexts,batch=4))
    require(all(eligible(gate,'old_B','enqueue',c) for c in [1,2]),'Old B baseline is not qualified')
    root.mkdir(exist_ok=False);(root/'source_snapshot').mkdir()
    for n in ['quality_gate.json','runner_identity.json']:shutil.copyfile(study/n,root/n)
    callers=[f for f in Path(__file__).parent.iterdir() if f.is_file()]
    for f in callers:shutil.copyfile(f,root/'source_snapshot'/f.name);assets.append(f)
    rounds=[]
    for i,v in enumerate([*configs,*reversed(configs)],1):
        name=f"{i:02d}_{v['label']}_{v['launch']}_c{v['contexts']}";c=[str(runner),engines[v['label']]['path'],str(root/name/'session'),'--batch','4','--contexts',str(v['contexts']),'--launch',v['launch'],'--input',str(study/'input4.bin'),'--duration-ms','10000','--min-jobs','400','--warmup-ms','2000','--nvtx','none','--trace-range','off']
        rounds.append(dict(v,id=name,command=c))
    profiles=[]
    for label in ['old_B','control_t0','tiling_t1']:
        if not eligible(gate,label,'enqueue',1):continue
        name='profile_'+label;d=root/name;c=['/usr/bin/trtexec','--loadEngine='+engines[label]['path'],'--loadInputs=images:'+str(study/'input4.bin'),'--noDataTransfers','--infStreams=1','--warmUp=2000','--duration=0','--iterations=100','--avgRuns=100','--percentile=50,95,99','--dumpProfile','--separateProfileRun','--exportProfile='+str(d/'profile.json'),'--dumpLayerInfo','--exportLayerInfo='+str(d/'layers.json'),'--exportTimes='+str(d/'times.json')]
        profiles.append(dict(label=label,id=name,command=c))
    plan=dict(scope='native_one_factor_graph_tiling_not_video',configurations=configs,rounds=rounds,profiles=profiles,quality_gate=gate,quality_gate_sha256=fp.sha256(study/'quality_gate.json'),runner_sha256=identity['sha256'],minimum_batches=400,minimum_duration_ms=10000,warmup_ms=2000,
        source_sha256={f.name:fp.sha256(f) for f in callers},telemetry_interval_ms=100,video_accepted=False,timing_policy=dict(version=2,primary='CLOCK_MONOTONIC_RAW',physical_interval_tolerance_ms=.01,MONOTONIC='retained_secondary_observations'),parameter_reason='Existing Engine enqueue/graph isolate launch mode; fresh tiling0/tiling1 compare one build flag. Same paired-clock/API instrumentation, real fixed inputs, aux0, context1/2, reverse order. No context4 or new calibration.')
    validate_plan(plan);fp.write_json(root/'plan.json',plan)
    probe=Path(fp.read(study/'board_property_probe.json')['path']);require(fp.sha256(probe)==fp.read(study/'board_property_probe.json')['sha256'],'Property probe changed');assets.append(probe)
    properties=json.loads(subprocess.check_output([str(probe)],text=True));require(properties==fp.read(study/'board_property_probe.json')['accepted_properties'],'Device/runtime changed')
    fp.write_json(root/'properties_before.json',properties);fp.write_json(root/'policy_before.json',policy());fp.write_json(root/'assets_before.json',{str(f):fp.sha256(f) for f in assets})
    subprocess.run(['sudo','-n','true'],check=True);stop=threading.Event();auth=[]
    def keep():
        while not stop.wait(60):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    keeper=threading.Thread(target=keep,daemon=True);keeper.start()
    (study/'STOP_CLOCK_OBSERVER').touch()
    # The preparation observer terminates on this flag; collect a fresh scoped observer.
    deadline=time.monotonic()+10
    while (study/'clock_observation').exists() and not (study/'clock_observation/FINISHED.txt').exists() and time.monotonic()<deadline:time.sleep(.2)
    log=(root/'clock_observer.log').open('w');observer=subprocess.Popen([sys.executable,str(Path(__file__).with_name('modelopt_clock_observer.py')),'--output',str(root/'clock_observation'),'--stop-file',str(root/'STOP_CLOCK_OBSERVER'),'--maximum-seconds','3600'],stdout=log,stderr=subprocess.STDOUT)
    traces=[]
    try:
        for v in rounds:
            require(not auth,'Telemetry authentication expired');print('Optimization round:',v['id'],flush=True);monitored(v['command'],root/v['id'])
        for v in profiles:print('Separate Profile:',v['id'],flush=True);monitored(v['command'],root/v['id'])
        if eligible(gate,'old_B','graph',2):
            for launch in ['enqueue','graph']:print('Separate Nsight:',launch,flush=True);traces.append(trace(root,study,runner,engines['old_B']['path'],launch))
    finally:
        stop.set();keeper.join(timeout=5);(root/'STOP_CLOCK_OBSERVER').touch()
        try:observer.wait(timeout=10)
        except subprocess.TimeoutExpired:observer.terminate();observer.wait(timeout=5)
        log.close();fp.write_json(root/'clock_observer_exit.json',dict(returncode=observer.returncode));fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'nsight_review.json',traces)
        fp.write_json(root/'assets_after.json',{str(f):fp.sha256(f) for f in assets});fp.write_json(root/'policy_after.json',policy());fp.write_json(root/'properties_after.json',json.loads(subprocess.check_output([str(probe)],text=True)))
        fp.write_json(root/'artifact_sha256.json',{str(f.relative_to(root)):fp.sha256(f) for f in sorted(root.rglob('*')) if f.is_file() and f.name!='artifact_sha256.json'})
    require(observer.returncode==0,'Clock observer failed');audit(root,root/'review')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--study',type=Path,required=True);collect(p.parse_args())
