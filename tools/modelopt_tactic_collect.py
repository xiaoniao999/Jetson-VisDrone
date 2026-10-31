#!/usr/bin/env python3
"""Native level3/5 paired capacity, independent Profiles and bounded NCU cases."""
from pathlib import Path
import argparse,os,sys,subprocess,json,threading,time,shutil,csv,io,re
import fp16_engine_profile as fp
from modelopt_capacity_collect import policy,monitored
from modelopt_tactic_study import audit,require,validate_plan,TIMING

def own_case_runner(args,runner,case):
    if len(args)<3 or args[0]!=str(runner):return False
    return Path(args[2]).resolve().is_relative_to((case/'passes').resolve())

def cleanup_case(runner,case):
    killed=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:args=[x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if own_case_runner(args,runner,case):
            q=subprocess.run(['sudo','-n','/bin/kill','-TERM',proc.name],capture_output=True,text=True)
            record=dict(pid=int(proc.name),returncode=q.returncode,command=args);killed.append(record)
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                try:current=[x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
                except (FileNotFoundError,PermissionError,ProcessLookupError):break
                if not own_case_runner(current,runner,case):break
                time.sleep(.1)
            else:
                # Revalidate immediately before escalation; never signal a reused
                # PID or a different application/session.
                try:current=[x.decode() for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
                except (FileNotFoundError,PermissionError,ProcessLookupError):current=[]
                if own_case_runner(current,runner,case):
                    k=subprocess.run(['sudo','-n','/bin/kill','-KILL',proc.name],capture_output=True,text=True);record['kill_returncode']=k.returncode
    return killed

def capture_ncu(root,study,spec,runner,ncu,metrics):
    d=root/'ncu'/spec['id'];uid,gid=os.getuid(),os.getgid()
    exporter=Path(__file__).with_name('export_ncu_report.py')
    require(exporter.is_file(),'Missing offline NVIDIA report API extractor')
    cmd=['sudo','-n','/usr/bin/env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','MKL_NUM_THREADS=4','OPENCV_FOR_THREADS_NUM=4','LC_ALL=C','/usr/bin/timeout','--signal=TERM','--kill-after=10s','240s',str(ncu),
        '--target-processes','all','--target-processes-filter',runner.name,'--devices','0','--replay-mode','application','--app-replay-mode','strict','--app-replay-match','grid','--clock-control','none','--cache-control','none','--profile-from-start','off','--launch-count','512' if spec.get('mapping_only') else '1',
        '--section','LaunchStats','--nvtx','--kernel-name-base','demangled','--rename-kernels','off','--import-sass','off','--export',str(d/'report')]
    if not spec.get('mapping_only'):cmd+=['--metrics',','.join(metrics),'--nvtx-include',spec['nvtx_include']]
    if spec.get('kernel_filter'):cmd+=['--kernel-name',spec['kernel_filter']]
    cmd+=['/bin/bash',str(study/spec['launcher'])]
    result=dict(label=spec['label'],target=spec['target'],expected_nvtx_substring=spec.get('expected_nvtx_substring'),required_kernel_substring=spec.get('required_kernel_substring'),expected_kernel_from_mapping=spec.get('expected_kernel_from_mapping'),command=cmd,
        status='not_completed',scope='Separate C1/application-replay kernel diagnostic. No direct DRAM counter; no formal capacity from this process. Process RSS belongs to sudo/timeout/profiler wrapper.')
    try:
        monitored(cmd,d)
    except Exception as error:result.update(status='capture_failed',error=str(error))
    finally:
        result['leftover_cleanup']=cleanup_case(runner,d)
        if d.exists():
            q=subprocess.run(['sudo','-n','chown','-R',f'{uid}:{gid}',str(d)],capture_output=True,text=True)
            result['artifact_owner_normalization_returncode']=q.returncode
    if result['status']!='capture_failed':
        try:
            require((d/'report.ncu-rep').is_file(),'Missing actual NCU report')
            for name,extra in [('metrics_cli',[]),('nvtx_names_cli',['--print-nvtx-rename','kernel']),('session',[])]:
                c=[str(ncu),'--import',str(d/'report.ncu-rep'),'--page','session' if name=='session' else 'raw','--csv','--print-units','base',*extra]
                fp.write_json(d/(name+'_command.json'),c)
                with (d/(name+'.csv')).open('w') as out,(d/(name+'.stderr')).open('w') as err:
                    q=subprocess.run(c,stdout=out,stderr=err,timeout=90)
                require(q.returncode==0,'NCU export failed: '+name)
            # CLI CSV can contain unescaped rich NVTX JSON. Preserve it above,
            # then extract canonical CSV through NVIDIA's binary report API.
            c=[sys.executable,str(exporter),'--report',str(d/'report.ncu-rep'),'--output',str(d/'canonical'),
               '--module-dir',str(ncu.parent/'extras/python'),'--metrics',','.join(metrics or ['gpu__time_duration.sum'])]
            fp.write_json(d/'canonical_command.json',c)
            with (d/'canonical_export.log').open('w') as log:
                q=subprocess.run(c,stdout=log,stderr=subprocess.STDOUT,timeout=90)
            require(q.returncode==0,'NVIDIA report API extraction failed')
            for name in ['metrics.csv','nvtx_names.csv','report_api.json']:shutil.copyfile(d/'canonical'/name,d/name)
            result['status']='exported'
        except Exception as error:result.update(status='export_failed',error=str(error))
    if d.exists():fp.write_json(d/'counter_record.json',result)
    return result

def mapping_rows(path):
    lines=path.read_text().splitlines();start=next((i for i,x in enumerate(lines) if '"Metric Name"' in x and '"Kernel Name"' in x),None)
    require(start is not None,'No actual mapping kernel rows')
    result={}
    for row in csv.DictReader(io.StringIO('\n'.join(lines[start:]))):
        require(None not in row,'Malformed NCU CSV; use binary report API extraction')
        if row.get('ID') is not None:result.setdefault(row['ID'],row)
    require(result,'Empty kernel mapping');return result

def verified_target(spec,raw,nvtx):
    require(set(raw)==set(nvtx),'Raw/NVTX mapping IDs differ')
    for identity in sorted(raw,key=int):
        name=raw[identity]['Kernel Name'];range_name=nvtx[identity]['Kernel Name']
        if spec.get('required_kernel_substring'):
            if spec['required_kernel_substring'] not in name:continue
            prefixes=['images_cast_to_fp16','images_QuantizeLinear','Reformatting CopyNode for Input Tensor 0 to model.0.conv.weight','ExecutionContext::enqueueV3']
            prefix=next((v for v in prefixes if range_name.startswith(v)),None)
        else:prefix=spec['expected_nvtx_substring'] if range_name.startswith(spec['expected_nvtx_substring']) else None
        if prefix is None:continue
        # Prefixes have no NVTX delimiter or comma. Any actual domain is allowed;
        # raw and renamed report IDs independently bind the selected layer.
        require(not any(x in prefix for x in ['/',',','@']),'Unsafe NVTX prefix')
        selected=dict(spec,expected_nvtx_substring=prefix,nvtx_include='regex:.*@'+re.escape(prefix)+'.*/',expected_kernel_from_mapping=name,mapping_result_id=identity)
        if spec.get('required_kernel_substring'):selected['kernel_filter']='regex:.*'+re.escape(spec['required_kernel_substring'])+'.*'
        return selected
    raise ValueError('Requested target not verified by actual kernel/NVTX mapping')

def collect(args,*,study_spec=None):
    labels=study_spec.LABELS if study_spec else ['control_l3','builder_l5']
    quality_scope=study_spec.QUALITY_SCOPE if study_spec else 'native_builder_tactic_full_val_and_context_smoke'
    plan_scope=study_spec.SCOPE if study_spec else 'native_builder_level3_level5_not_video'
    validator=study_spec.validate_plan if study_spec else validate_plan
    auditor=study_spec.audit if study_spec else audit
    p=args.project.resolve();study=args.study.resolve();root=study/'measurement';gate=fp.read(study/'quality_gate.json');identity=fp.read(study/'runner_identity.json');engines=fp.read(study/'engine_manifest.json');prep=fp.read(study/'ncu_plan.json')
    require(gate['scope']==quality_scope,'Wrong quality gate')
    runner=Path(identity['path']);require(fp.sha256(runner)==identity['sha256']==gate['runner_sha256'],'Runner identity differs')
    require(all(os.environ.get(k)=='4' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']),'Four-thread environment required')
    ncu=Path(prep['binary']);require(fp.sha256(ncu.resolve())==prep['binary_sha256'],'NCU tool changed')
    assets=[runner,ncu.resolve(),study/'input4.bin',study/'quality_gate.json',study/'runner_identity.json',study/'engine_manifest.json',study/'ncu_plan.json']
    runtime_assets=study_spec.runtime_assets(study) if study_spec and hasattr(study_spec,'runtime_assets') else {}
    runtime_environment=study_spec.runtime_environment(study) if runtime_assets else {}
    for name,digest in runtime_assets.items():
        path=Path(name);require(path.is_absolute() and fp.sha256(path)==digest,'Runtime extension changed');assets.append(path)
    for key,value in runtime_environment.items():require(os.environ.get(key)==value,'Runtime extension environment differs: '+key)
    require(fp.sha256(study/'input4.bin')==gate['input4_sha256'],'Input tensor differs')
    for n,h in identity['source_sha256'].items():require(fp.sha256(p/n)==h,'Original core changed');assets.append(p/n)
    for n,h in identity['new_source_sha256'].items():require(fp.sha256(study/n)==h,'Runner source copy changed');assets.append(study/n)
    for label,item in engines.items():require(fp.sha256(Path(item['path']))==item['sha256'],'Engine changed');assets.append(Path(item['path']))
    for qset in gate['models'].values():
        for q in qset.values():
            for n,h in q['evidence_files'].items():require(fp.sha256(study/n)==h,'Quality evidence changed');assets.append(study/n)
    for spec in prep['cases']+prep['mapping_cases']:assets.append(study/spec['launcher'])
    callers=[f for f in Path(__file__).parent.iterdir() if f.is_file()]
    assets.extend(callers)
    configurations=[dict(label=n,contexts=c,batch=4,launch='enqueue',quality_pass=gate['models'][n]['enqueue']['quality_pass']) for c in [1,2] for n in labels]
    rounds=[]
    paired_cycles=getattr(study_spec,'PAIRED_CYCLES',1) if study_spec else 1
    require(type(paired_cycles) is int and 1<=paired_cycles<=4,'Invalid bounded paired repeat count')
    for i,spec in enumerate([*configurations,*reversed(configurations)]*paired_cycles,1):
        name=f"{i:02d}_{spec['label']}_c{spec['contexts']}";cmd=[str(runner),engines[spec['label']]['path'],str(root/name/'session'),'--batch','4','--contexts',str(spec['contexts']),'--launch','enqueue','--input',str(study/'input4.bin'),'--duration-ms','10000','--min-jobs','400','--warmup-ms','2000','--nvtx','none','--trace-range','off']
        rounds.append(dict(spec,id=name,command=cmd))
    profiles=[]
    for label in labels:
        name='profile_'+label;d=root/name
        cmd=['/usr/bin/trtexec','--loadEngine='+engines[label]['path'],'--loadInputs=images:'+str(study/'input4.bin'),'--noDataTransfers','--infStreams=1','--warmUp=2000','--duration=0','--iterations=100','--avgRuns=100','--percentile=50,95,99','--dumpProfile','--separateProfileRun','--exportProfile='+str(d/'profile.json'),'--dumpLayerInfo','--exportLayerInfo='+str(d/'layers.json'),'--exportTimes='+str(d/'times.json')]
        profiles.append(dict(label=label,id=name,quality_pass=gate['models'][label]['enqueue']['quality_pass'],command=cmd))
    plan=dict(scope=plan_scope,configurations=configurations,rounds=rounds,profiles=profiles,quality_gate=gate,quality_gate_sha256=fp.sha256(study/'quality_gate.json'),runner_sha256=identity['sha256'],engines=engines,
        minimum_batches=400,minimum_duration_ms=10000,warmup_ms=2000,timing_policy=TIMING,source_sha256={f.name:fp.sha256(f) for f in callers},diagnostic_quality_failed_allowed=(bool(getattr(args,'diagnostic_quality_failed',False)) if getattr(study_spec,'REQUIRE_EXPLICIT_DIAGNOSTIC_QUALITY',False) else True),counter_metrics=prep['metrics'],counter_cases=prep['cases'],telemetry_interval_ms=100,video_accepted=False,paired_cycles=paired_cycles)
    if runtime_assets:plan.update(runtime_extension_assets=runtime_assets,runtime_environment=runtime_environment)
    validator(plan)
    probe=fp.read(study/'board_property_probe.json');require(fp.sha256(Path(probe['path']))==probe['sha256'],'Property probe changed');assets.append(Path(probe['path']))
    properties=json.loads(subprocess.check_output([probe['path']],text=True));require(properties==probe['accepted_properties'],'Device/runtime changed')
    require(not root.exists(),'Collection already started; inspect existing evidence')
    asset_hashes={str(f):fp.sha256(f) for f in assets};policy_before=policy()
    if getattr(args,'preflight_only',False):
        print(json.dumps(dict(status='actual_collection_preflight_pass',asset_files_verified=len(asset_hashes),formal_rounds=len(rounds),profiles=len(profiles),counter_cases=len(prep['cases']),measurement_created=False,inference_started=False,sudo_requested=False)))
        return
    root.mkdir(exist_ok=False);(root/'source_snapshot').mkdir();(root/'ncu').mkdir()
    for n in ['quality_gate.json','runner_identity.json','ncu_plan.json']:shutil.copyfile(study/n,root/n)
    for f in callers:shutil.copyfile(f,root/'source_snapshot'/f.name)
    fp.write_json(root/'plan.json',plan)
    fp.write_json(root/'properties_before.json',properties);fp.write_json(root/'policy_before.json',policy_before);fp.write_json(root/'assets_before.json',asset_hashes)
    subprocess.run(['sudo','-n','true'],check=True);stop=threading.Event();auth=[]
    root_properties=json.loads(subprocess.check_output(['sudo','-n',probe['path']],text=True));require(root_properties==properties,'Root device/runtime differs');fp.write_json(root/'root_properties_before.json',root_properties)
    def keep():
        while not stop.wait(60):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    keeper=threading.Thread(target=keep,daemon=True);keeper.start()
    log=(root/'clock_observer.log').open('w');observer=subprocess.Popen([sys.executable,str(Path(__file__).with_name('modelopt_clock_observer.py')),'--output',str(root/'clock_observation'),'--stop-file',str(root/'STOP_CLOCK_OBSERVER'),'--maximum-seconds','7200'],stdout=log,stderr=subprocess.STDOUT)
    counters={};mappings={}
    try:
        for spec in rounds:
            require(not auth,'Monitoring authentication expired');print('Tactic capacity:',spec['id'],flush=True);monitored(spec['command'],root/spec['id'])
        for spec in profiles:print('Separate Profile:',spec['id'],flush=True);monitored(spec['command'],root/spec['id'])
        for spec in prep['mapping_cases']:
            require(not auth,'Counter authentication expired');print('Bounded NCU mapping:',spec['id'],flush=True);mappings[spec['label']]=capture_ncu(root,study,spec,runner,ncu,[])
        for original in prep['cases']:
            require(not auth,'Counter authentication expired');print('Separate bounded NCU:',original['id'],flush=True)
            try:
                require(mappings[original['label']]['status']=='exported','No valid mapping capture for Engine')
                d=root/'ncu'/('map_'+original['label']);spec=verified_target(original,mapping_rows(d/'metrics.csv'),mapping_rows(d/'nvtx_names.csv'))
                counters[spec['id']]=capture_ncu(root,study,spec,runner,ncu,prep['metrics'])
            except Exception as error:counters[original['id']]=dict(status='target_mapping_or_capture_unavailable',error=str(error),label=original['label'],target=original['target'])
    finally:
        stop.set();keeper.join(timeout=5);(root/'STOP_CLOCK_OBSERVER').touch()
        try:observer.wait(timeout=10)
        except subprocess.TimeoutExpired:observer.terminate();observer.wait(timeout=5)
        log.close();fp.write_json(root/'clock_observer_exit.json',dict(returncode=observer.returncode));fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'ncu_review.json',counters);fp.write_json(root/'ncu_mapping_review.json',mappings)
        fp.write_json(root/'assets_after.json',{str(f):fp.sha256(f) for f in assets});fp.write_json(root/'policy_after.json',policy());fp.write_json(root/'properties_after.json',json.loads(subprocess.check_output([probe['path']],text=True)))
        fp.write_json(root/'root_properties_after.json',json.loads(subprocess.check_output(['sudo','-n',probe['path']],text=True)))
        fp.write_json(root/'artifact_sha256.json',{str(f.relative_to(root)):fp.sha256(f) for f in sorted(root.rglob('*')) if f.is_file() and f.name!='artifact_sha256.json'})
    require(observer.returncode==0,'Clock observer failed');auditor(root,root/'review')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project',type=Path,required=True);parser.add_argument('--study',type=Path,required=True);collect(parser.parse_args())
