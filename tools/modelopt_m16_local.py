#!/usr/bin/env python3
"""Model16 adapter: reuses established C1 capture, RAW/resource and Profile audit.

command/collect/audit are taken from the prior qualified P3 adapter. The timing,
resource window, RSS, replay-count and paired-screen computations are unchanged;
only scope/readiness and descriptions are different.
"""
from pathlib import Path
import argparse,json,os,subprocess,threading
import fp16_engine_profile as fp
import modelopt_input_pack_local as sampling
from modelopt_capacity_collect import policy
SCOPE='native_m16_original25Conv_four_residual_C1_not_full_model_video'
LABELS=['reference','packed']
ORDER=(LABELS+list(reversed(LABELS)))*2
THREADS=['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']
MIN_REDUCTION_PERCENT=5.0
LIBRARY_COUNT=7

def command(study,identity,label,d,profile=False):
    c=['/usr/bin/timeout','--signal=TERM','--kill-after=10s','120s','/usr/bin/trtexec',
       '--loadEngine='+identity['engines'][label]['path'],
       '--loadInputs=a:'+str(study/'real_neighborhood/a.bin')+',b:'+str(study/'real_neighborhood/b.bin'),
       '--noDataTransfers','--infStreams=1','--warmUp=2000','--duration='+('0' if profile else '10'),
       '--iterations='+('100' if profile else '400'),'--avgRuns=100','--percentile=50,95,99',
       '--exportTimes='+str(d/'times.json')]
    if profile:c+=['--dumpProfile','--separateProfileRun','--exportProfile='+str(d/'profile.json'),
                   '--dumpLayerInfo','--exportLayerInfo='+str(d/'layers.json')]
    return c

def validate_plan(plan):
    fp.require(plan['scope']==SCOPE and plan['order']==ORDER and plan['minimum_local_reduction_percent']==5.0,'Changed original scope/order/gate')
    study=Path(plan['study_on_board']);identity=plan['identity']
    fp.require(identity['original_semantic_Conv_count']==25 and identity['candidate_native_Conv_count']==25 and identity['original_scope_not_shrunk'] and identity['supported_static_batch']==4,'Changed fixed original25Conv scope')
    fp.require(plan['environment']['LD_PRELOAD']==identity['LD_PRELOAD'] and len(identity['libraries'])==7 and identity['LD_PRELOAD']==':'.join(x['path'] for x in identity['libraries'].values()),'Changed seven-library environment')
    fp.require(len(plan['rounds'])==8 and len(plan['profiles'])==2,'Expected eight rounds and two separate Profiles')
    for i,(label,row) in enumerate(zip(ORDER,plan['rounds']),1):
        fp.require(row==dict(id=f'{i:02d}_{label}',label=label,command=command(study,identity,label,study/'local_measurement'/f'{i:02d}_{label}')),'Changed formal command')
    for label,row in zip(LABELS,plan['profiles']):
        fp.require(row==dict(id='profile_'+label,label=label,command=command(study,identity,label,study/'local_measurement'/('profile_'+label),True)),'Changed independent Profile command')


def preflight(study):
    ready=fp.read(study/'LOCAL_READY.json');fp.require(ready['scope']==SCOPE and ready['hardware_reports']==0,'Wrong study scope')
    required={'measurement_identity.json','native_review.json','original_runner_identity.json','board_property_probe.json','sampler_probe.json','TOOL_TESTS.json','real_neighborhood/a.bin','real_neighborhood/b.bin','graph_reference.onnx','graph_candidate.onnx','NUMERICAL_COMPLETE.json','DEVICE_CODE_IDENTITY.json','GRAPH_REWRITE.json','REFERENCE_PATCHES.json'}
    required|={'callers/'+n for n in ready['callers']}
    for kind in ['generated','real']:
        for label in LABELS:
            for port in ['cls','reg','neck']:required.add('qualified_outputs/'+kind+'_'+label+'.'+port+'.bin')
    fp.require(required<=set(ready['board_files']),'Missing required original25Conv input');assets={}
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(fp.sha256(f)==h,'Changed input:'+n);assets[str(f)]=h
    identity=fp.read(study/'measurement_identity.json');plan=fp.read(study/'local_plan.json');validate_plan(plan);fp.require(plan['identity']==identity,'Plan/identity differs')
    for v in [*identity['libraries'].values(),*identity['engines'].values()]:
        fp.require(fp.sha256(Path(v['path']))==v['sha256'],'Engine/library changed');assets[v['path']]=v['sha256']
    for n,h in ready['external_assets_sha256'].items():fp.require(fp.sha256(Path(n))==h,'External asset changed');assets[n]=h
    checker=Path(identity['checker_path']);fp.require(os.access(checker,os.X_OK) and fp.sha256(checker)==identity['checker_sha256'],'Checker changed/not executable')
    p=subprocess.run([str(checker)],capture_output=True,text=True,timeout=10);fp.require(p.returncode==1 and 'Usage: check_p3' in p.stderr,'Actual checker startup failed')
    review=fp.read(study/'native_review.json')
    fp.require(review['status']=='original_full25Conv_and_four_residual_bitwise_qualified' and review['all25_reference_tactics_match_current_full'] and review['all25_candidate_Conv_tactics_formats_preserved'] and review['other_fused_arithmetic_preserved'],'Native model16/reference qualification missing')
    fp.require(not review['candidate_adopted'] and not review['local_performance_measured'] and review['full_val_not_run'],'Changed phase')
    for kind in ['generated','real']:
        fp.require(review['results'][kind+'_reference']==review['results'][kind+'_candidate'],'Original25Conv outputs differ')
        for label,source in [('reference','reference'),('packed','candidate')]:
            for port,h in review['results'][kind+'_'+source].items():fp.require(fp.sha256(study/'qualified_outputs'/(kind+'_'+label+'.'+port+'.bin'))==h,'Qualified output changed')
    numeric=fp.read(study/'NUMERICAL_COMPLETE.json');fp.require(numeric['status']=='native_numeric_byteexact' and numeric['all_finite_Half_by_all_INT8_per_scale'] and len(numeric['cases'])==28,'Primitive native numerical qualification missing')
    code=fp.read(study/'DEVICE_CODE_IDENTITY.json');fp.require(code['status']=='production_and_numerical_probe_full128bit_SASS_equal' and code['spill_load_bytes']==code['spill_store_bytes']==0 and code['library_sha256']==identity['libraries']['m4_linear96']['sha256'],'Production code changed')
    for port in ['a','b']:fp.require(fp.sha256(study/'real_neighborhood'/(port+'.bin'))==identity['inputs_sha256'][port],'Input changed')
    probe=fp.read(study/'board_property_probe.json');fp.require(json.loads(subprocess.check_output([probe['path']],text=True))==probe['accepted_properties']==identity['properties'],'Device changed')
    project=study.parents[2]
    for n,h in fp.read(study/'original_runner_identity.json')['source_sha256'].items():
        f=project/n;fp.require(fp.sha256(f)==h,'Original27core changed:'+n);assets[str(f)]=h
    sampler=fp.read(study/'sampler_probe.json');fp.require(sampler['status']=='pass' and sampler['rss_positive'] and sampler['hwm_positive'] and sampler['module_sha256']==fp.sha256(Path(sampling.__file__)),'Sampler changed')
    fp.require(all(os.environ.get(k)=='4' for k in THREADS) and os.environ.get('LD_PRELOAD')==identity['LD_PRELOAD'],'Actual environment differs')
    fp.require(not (study/'local_measurement').exists(),'Already started; inspect instead of repeat')
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=[v.decode() for v in f.read_bytes().split(b'\0') if v]
        except (OSError,UnicodeDecodeError):continue
        fp.require(not args or Path(args[0]).name not in ['trtexec','optimization_runner','ncu','nsys','p3_cache_builder','check_p3','check_native','numeric_probe'],'Other GPU work active')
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
            fp.require(not auth,'Sudo expired');print('M16 original25Conv neighborhood '+row['id']+'; detailed logs retained.',flush=True)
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
        fp.require(m==power,'Power differs');log=(d/'run.log').read_text();fp.require('&&&& PASSED TensorRT.trtexec' in log and all('Using values loaded from '+str(Path(plan['study_on_board'])/'real_neighborhood'/(name+'.bin'))+' for input '+name in log and 'Using random values for input '+name not in log for name in ['a','b']),'Wrong m16 execution/input');fp.require(not (d/'monitor_errors.txt').read_text().strip(),'Monitor error')
        ps=fp.read(d/'process_samples.json');fp.require(ps and all(x['sampled_executable']=='/usr/bin/trtexec' and x['sampled_pid']!=x['sampled_parent_pid'] and x['rss_mib']>0 for x in ps),'Missing/incorrect process RSS')
        if row['id'].startswith('profile_'):
            resources=fp.diagnostic_resources(d,e);telemetry=resources['telemetry'];profile=fp.profile_layers(fp.read(d/'profile.json'),fp.read(d/'layers.json'));profiles[row['label']]=dict(profile=profile,resources=resources,power_mode=m,resource_scope=resources['scope'])
        else:
            values=fp.read(d/'times.json');trace=fp.trace_metrics(values);window=fp.formal_core(e,trace);telemetry,proc,samples,_=fp.resource_stats(d,window);stats=sampling.ms([x['computeMs'] for x in values]);rounds.append(dict(id=row['id'],label=row['label'],compute=stats,trace=trace,window=window,telemetry=telemetry,process=proc,power_mode=m));g=groups[row['label']];g['values'] += [x['computeMs'] for x in values];g['samples']+=samples;g['rss'] += [x['rss_mib'] for x in ps if window['start_unix_ns']<=x['unix_ns']<window['end_unix_ns']];g['hwm'] += [x['observed_lifetime_hwm_mib'] for x in ps];g['rounds'].append(row['id'])
        for k in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(telemetry['metrics'][k]['count']>0,'Missing resource:'+k)
        for k,limit in [('cpu_temperature_c',150),('gpu_temperature_c',150),('board_power_w',100)]:fp.require(0<telemetry['metrics'][k]['minimum']<=telemetry['metrics'][k]['maximum']<limit,'Invalid resource')
    for g in groups.values():fp.require(g['rss'] and g['hwm'] and g['samples'],'Empty formal RSS/HWM/resources')
    result={label:dict(compute=sampling.ms(g['values']),round_ids=g['rounds'],resource_metrics={k:fp.numeric_stats([v[k] for v in g['samples']]) for k in g['samples'][0] if k!='epoch_second'},rss_mib=fp.numeric_stats(g['rss']),observed_lifetime_hwm_mib=fp.numeric_stats(g['hwm']),resource_samples=len(g['samples'])) for label,g in groups.items()}
    a=[v['compute']['mean_ms'] for v in rounds if v['label']=='reference'];b=[v['compute']['mean_ms'] for v in rounds if v['label']=='packed'];ratios=[y/x for x,y in zip(a,b)];reduction=(1-result['packed']['compute']['mean_ms']/result['reference']['compute']['mean_ms'])*100;passes=reduction>=5 and all(v<1 for v in ratios)
    summary=dict(status='native_m16_four_residual_original25Conv_local_raw_audited',scope=SCOPE,plan=plan,raw_artifacts_verified=len(manifest),groups=result,rounds=rounds,profiles=profiles,power_mode=power,comparison=dict(packed_mean_reduction_percent=reduction,paired_packed_over_reference=ratios,passes_screen=passes),eligible_for_full_engine_build=passes,full_engine_built=False,full_model_quality_pass=False,limitations=['Complete fixed25Conv:model14Resize/model15ConcatQ producer,all16 model16Convs,full8 P3headConvs/inheritedP3layout,othermodel17 downsample consumer throughmodel18ConcatQ. Four model16 C96postops,original25Conv andother fused arithmetic preserved. Full scope and native bitwise gates qualified;no omitted preparation.','trtexec managed I/O, noDataTransfers and enqueue-ahead; not application/video FPS.','Formal resources cover conservative interior subsets; independent Profile resources include whole instrumented process.','System power/RAM/load and actual process RSS separate; HWM includes startup/warmup. No isolated GPU allocation peak.','Four short pairs do not prove significance, long stability or no throttling. Hardware metrics do not substitute this local screen or fullval/whole Engine.'])
    fp.write_json(out/'summary.json',summary);(out/'LOCAL_RAW_AUDITED.txt').write_text('PASS: full original25Conv neighborhood timing/resources audited. Adoption requires screen and subsequent full-model qualification.\n');print('M16 local data audited; screen='+str(passes),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--result',type=Path);a.add_argument('--output',type=Path);a=a.parse_args()
    if a.result:audit(a.result.resolve(),a.output.resolve())
    elif a.preflight_only:
        _,assets=preflight(a.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True)))
    else:collect(a.study.resolve())
