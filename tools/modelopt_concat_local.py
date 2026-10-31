#!/usr/bin/env python3
"""Concat-specific qualification/plan, reusing existing trtexec monitor and audits."""
from pathlib import Path
import argparse,json,os,subprocess,threading
import fp16_engine_profile as fp
import modelopt_input_pack_local as sampling
from modelopt_capacity_collect import policy

SCOPE='native_complete_concat_two_branches_and_cv3_not_full_model_or_video'
LABELS=['reference','packed']
ORDER=(LABELS+list(reversed(LABELS)))*2
THREADS=['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']
MIN_REDUCTION_PERCENT=5.0


def command(study,identity,label,d,profile=False):
    c=['/usr/bin/timeout','--signal=TERM','--kill-after=10s','120s','/usr/bin/trtexec',
       '--loadEngine='+identity['engines'][label]['path'],
       '--loadInputs=images:'+str(study/'real_neighborhood/images.bin'),
       '--noDataTransfers','--infStreams=1','--warmUp=2000','--duration='+('0' if profile else '10'),
       '--iterations='+('100' if profile else '400'),'--avgRuns=100','--percentile=50,95,99',
       '--exportTimes='+str(d/'times.json')]
    if profile:c+=['--dumpProfile','--separateProfileRun','--exportProfile='+str(d/'profile.json'),
                   '--dumpLayerInfo','--exportLayerInfo='+str(d/'layers.json')]
    return c


def validate_plan(plan):
    fp.require(plan['scope']==SCOPE and plan['order']==ORDER and plan['minimum_local_reduction_percent']==5.0,'Changed local scope/order/gate')
    study=Path(plan['study_on_board']);identity=plan['identity'];fp.require(plan['environment']['LD_PRELOAD']==identity['LD_PRELOAD'],'Changed preload')
    fp.require(len(plan['rounds'])==8 and len(plan['profiles'])==2,'Expected eight rounds and two separate Profiles')
    for i,(label,row) in enumerate(zip(ORDER,plan['rounds']),1):
        fp.require(row==dict(id=f'{i:02d}_{label}',label=label,command=command(study,identity,label,study/'local_measurement'/f'{i:02d}_{label}')),'Changed formal command')
    for label,row in zip(LABELS,plan['profiles']):
        fp.require(row==dict(id='profile_'+label,label=label,command=command(study,identity,label,study/'local_measurement'/('profile_'+label),True)),'Changed Profile command')


def preflight(study):
    ready=fp.read(study/'LOCAL_READY.json');fp.require(ready['scope']==SCOPE,'Wrong local readiness')
    required={'local_identity.json','original_runner_identity.json','board_property_probe.json','sampler_probe.json',
       'NATIVE_LOCAL_CORRECTNESS_PASS.txt','candidate_comparison.json','native_analysis_review.json','ncu_plan.json',
       'plugin_src/concat_quantize_pack.cu','checker_src/check_concat.cpp',
       'graph/neighborhood_reference.onnx','graph/neighborhood_packed.onnx','real_neighborhood/images.bin',
       'build_probe/neighborhood_reference.engine','build_candidate/neighborhood_packed.engine',
       'build_candidate/libconcat_pack.so','build_probe/check_concat_attempt2',
       'correctness/oracle.bin','correctness/packed_oracle.bin','correctness/generated_reference.bin',
       'correctness/generated_packed.bin','correctness/real_reference.bin','correctness/real_packed.bin',
       'logs/packed_oracle_native.log','logs/generated_packed.log','logs/real_packed.log'}
    required|={'callers/'+name for name in ready['callers']}
    fp.require(required<=set(ready['board_files']),'Incomplete required input closure');assets={}
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(f.is_file() and fp.sha256(f)==h,'Local input changed:'+n);assets[str(f)]=h
    counter=fp.read(study/'ncu_plan.json');fp.require(counter['scope']=='single_batch_concat_input_pack_hardware_evidence_not_capacity','Wrong diagnostic scope')
    for name,digest in counter['assets_sha256'].items():
        f=Path(name);fp.require(f.is_absolute() and f.is_file() and fp.sha256(f)==digest,'Changed/missing diagnostic input:'+name);assets[name]=digest
    identity=fp.read(study/'local_identity.json')
    for x in [*identity['libraries'].values(),*identity['engines'].values()]:
        f=Path(x['path']);fp.require(fp.sha256(f)==x['sha256'],'Changed Engine/library');assets[str(f)]=x['sha256']
    checker=study/'build_probe/check_concat_attempt2';fp.require(fp.sha256(checker)==identity['checker_sha256'],'Changed checker')
    fp.require(fp.sha256(Path('/usr/bin/trtexec').resolve())==identity['trtexec_sha256'],'Changed trtexec');assets['/usr/bin/trtexec']=identity['trtexec_sha256'];assets['/usr/bin/timeout']=fp.sha256(Path('/usr/bin/timeout'))
    comparisons=fp.read(study/'candidate_comparison.json');fp.require(set(comparisons)=={'oracle','generated','real'},'Missing native input domain')
    for x in comparisons.values():fp.require(x['elements']==9830400 and x['mismatches']==0 and x['reference_sha256']==x['candidate_sha256'],'Native output differs')
    review=fp.read(study/'native_analysis_review.json');fp.require(review['local_correctness_pass'] and not review['full_model_quality_pass'] and review['conv_tactic_changes']==0 and review['conv_quantization_fusion_retained'],'Wrong neighborhood qualification')
    probe=fp.read(study/'board_property_probe.json');fp.require(fp.sha256(Path(probe['path']))==probe['sha256'],'Probe changed');fp.require(json.loads(subprocess.check_output([probe['path']],text=True))==probe['accepted_properties']==identity['properties'],'Device changed');assets[probe['path']]=probe['sha256']
    for n,h in fp.read(study/'original_runner_identity.json')['source_sha256'].items():
        f=study.parents[1]/n;fp.require(fp.sha256(f)==h,'Core changed:'+n);assets[str(f)]=h
    sampler=fp.read(study/'sampler_probe.json');fp.require(sampler['status']=='pass' and sampler['rss_positive'] and sampler['hwm_positive'] and sampler['module_sha256']==fp.sha256(Path(sampling.__file__)),'Sampler evidence differs')
    fp.require(all(os.environ.get(k)=='4' for k in THREADS) and os.environ.get('LD_PRELOAD')==identity['LD_PRELOAD'],'Wrong runtime environment')
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:name=Path(f.read_bytes().split(b'\0')[0].decode()).name
        except (OSError,UnicodeDecodeError):continue
        fp.require(name not in ['trtexec','optimization_runner','ncu','nsys','check_concat','check_concat_attempt2'],'Other GPU work active')
    return identity,assets


def collect(study):
    identity,assets=preflight(study);subprocess.run(['sudo','-n','true'],check=True)
    root=study/'local_measurement';root.mkdir(exist_ok=False)
    plan=dict(scope=SCOPE,study_on_board=str(study),identity=identity,order=ORDER,
       environment={k:os.environ[k] for k in ['LD_PRELOAD',*THREADS]},minimum_local_reduction_percent=5.0,
       rounds=[dict(id=f'{i:02d}_{n}',label=n,command=command(study,identity,n,root/f'{i:02d}_{n}')) for i,n in enumerate(ORDER,1)],
       profiles=[dict(id='profile_'+n,label=n,command=command(study,identity,n,root/('profile_'+n),True)) for n in LABELS])
    validate_plan(plan);fp.write_json(root/'plan.json',plan);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy());stop=threading.Event();auth=[]
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    keeper=threading.Thread(target=keep,daemon=True);keeper.start()
    try:
        for row in plan['rounds']+plan['profiles']:
            fp.require(not auth,'Sudo expired');print('Concat complete neighborhood '+row['id']+'; detailed logs retained.',flush=True)
            sampling.monitored_local(row['command'],root/row['id'])
    finally:
        stop.set();keeper.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());probe=fp.read(study/'board_property_probe.json');fp.write_json(root/'device_after.json',json.loads(subprocess.check_output([probe['path']],text=True)))
    fp.require(assets==fp.read(root/'assets_after.json'),'Assets changed');fp.freeze_artifacts(root);audit(root,root/'review')


def audit(root,out):
    out.mkdir(exist_ok=False);plan=fp.read(root/'plan.json');validate_plan(plan);manifest=fp.read(root/'artifact_sha256.json')
    required={'plan.json','assets_before.json','assets_after.json','policy_before.json','policy_after.json','device_after.json','monitor_auth_errors.json'}
    for row in plan['rounds']+plan['profiles']:
        required|={row['id']+'/'+x for x in ['command.json','execution.json','times.json','run.log','process_samples.json','tegrastats.txt','timezone.txt','power_before.txt','power_after.txt','monitor_errors.txt']}
    for row in plan['profiles']:required|={row['id']+'/'+x for x in ['profile.json','layers.json']}
    fp.require(required<=set(manifest),'Missing raw artifact')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(root,n))==h,'Raw changed:'+n)
    fp.require(fp.read(root/'assets_before.json')==fp.read(root/'assets_after.json'),'Assets changed');fp.require(fp.read(root/'policy_before.json')==fp.read(root/'policy_after.json'),'Policy changed');fp.require(fp.read(root/'device_after.json')==plan['identity']['properties'],'Device changed');fp.require(not fp.read(root/'monitor_auth_errors.json'),'Auth failed')
    groups={label:dict(values=[],samples=[],rss=[],hwm=[],rounds=[]) for label in LABELS};rounds=[];profiles={};last=0;power=None
    for row in plan['rounds']+plan['profiles']:
        d=root/row['id'];fp.require(fp.read(d/'command.json')==row['command'],'Command differs');e=fp.read(d/'execution.json');fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlapping execution');last=e['exit_unix_ns'];m=fp.read_power_mode(d/'power_before.txt');fp.require(m==fp.read_power_mode(d/'power_after.txt') and m['id']==1 and '25W' in m['name'],'Power changed')
        if power is None:power=m
        fp.require(m==power,'Power differs');log=(d/'run.log').read_text();fp.require('&&&& PASSED TensorRT.trtexec' in log and 'Using values loaded from '+str(Path(plan['study_on_board'])/'real_neighborhood/images.bin')+' for input images' in log and 'Using random values for input images' not in log,'Wrong execution/input');fp.require(not (d/'monitor_errors.txt').read_text().strip(),'Monitor error')
        ps=fp.read(d/'process_samples.json');fp.require(ps and all(x['sampled_executable']=='/usr/bin/trtexec' and x['sampled_pid']!=x['sampled_parent_pid'] and x['rss_mib']>0 for x in ps),'Missing/incorrect process RSS')
        if row['id'].startswith('profile_'):
            window={'start_unix_ns':e['launch_unix_ns'],'end_unix_ns':e['exit_unix_ns']};telemetry,proc,samples,_=fp.resource_stats(d,window);profile=fp.profile_layers(fp.read(d/'profile.json'),fp.read(d/'layers.json'));profiles[row['label']]=dict(profile=profile,telemetry=telemetry,process=proc,power_mode=m,resource_scope='Whole independent instrumented process, including startup/warmup; <=1s telemetry boundary uncertainty.')
        else:
            values=fp.read(d/'times.json');trace=fp.trace_metrics(values);window=fp.formal_core(e,trace);telemetry,proc,samples,_=fp.resource_stats(d,window);stats=sampling.ms([x['computeMs'] for x in values]);rounds.append(dict(id=row['id'],label=row['label'],compute=stats,trace=trace,window=window,telemetry=telemetry,process=proc,power_mode=m));g=groups[row['label']];g['values'] += [x['computeMs'] for x in values];g['samples']+=samples;g['rss'] += [x['rss_mib'] for x in ps if window['start_unix_ns']<=x['unix_ns']<window['end_unix_ns']];g['hwm'] += [x['observed_lifetime_hwm_mib'] for x in ps];g['rounds'].append(row['id'])
        for k in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(telemetry['metrics'][k]['count']>0,'Missing resource:'+k)
        for k,limit in [('cpu_temperature_c',150),('gpu_temperature_c',150),('board_power_w',100)]:fp.require(0<telemetry['metrics'][k]['minimum']<=telemetry['metrics'][k]['maximum']<limit,'Invalid resource')
    for g in groups.values():fp.require(g['rss'] and g['hwm'] and g['samples'],'Empty formal RSS/HWM/resources')
    result={label:dict(compute=sampling.ms(g['values']),round_ids=g['rounds'],resource_metrics={k:fp.numeric_stats([v[k] for v in g['samples']]) for k in g['samples'][0] if k!='epoch_second'},rss_mib=fp.numeric_stats(g['rss']),observed_lifetime_hwm_mib=fp.numeric_stats(g['hwm']),resource_samples=len(g['samples'])) for label,g in groups.items()}
    a=[v['compute']['mean_ms'] for v in rounds if v['label']=='reference'];b=[v['compute']['mean_ms'] for v in rounds if v['label']=='packed'];ratios=[y/x for x,y in zip(a,b)];reduction=(1-result['packed']['compute']['mean_ms']/result['reference']['compute']['mean_ms'])*100;passes=reduction>=5 and all(v<1 for v in ratios)
    summary=dict(status='native_concat_local_raw_audited',scope=SCOPE,plan=plan,raw_artifacts_verified=len(manifest),groups=result,rounds=rounds,profiles=profiles,power_mode=power,comparison=dict(packed_mean_reduction_percent=reduction,paired_packed_over_reference=ratios,passes_screen=passes),eligible_for_full_engine_build=passes,full_engine_built=False,full_model_quality_pass=False,limitations=['Complete original both-branch computation/preparation and consuming cv3 Conv included; source QINT8 is common to both paths.','trtexec managed I/O, noDataTransfers and enqueue-ahead; not application/video FPS.','Formal resources cover conservative interior subsets; independent Profile resources include whole instrumented process.','System power/RAM/load and actual process RSS separate; HWM includes startup/warmup. No isolated GPU allocation peak.','Four short pairs do not prove significance, long stability or no throttling. Hardware metrics do not substitute this local screen or fullval/whole Engine.'])
    fp.write_json(out/'summary.json',summary);(out/'LOCAL_RAW_AUDITED.txt').write_text('PASS: full local Concat neighborhood timing/resources audited. Adoption requires screen and subsequent full-model qualification.\n');print('Concat local data audited; screen='+str(passes),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--result',type=Path);a.add_argument('--output',type=Path);a=a.parse_args()
    if a.result:audit(a.result.resolve(),a.output.resolve())
    elif a.preflight_only:
        _,assets=preflight(a.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True)))
    else:collect(a.study.resolve())
