#!/usr/bin/env python3
"""Input-mapping-specific qualification/plan, reusing existing trtexec monitor and audits."""
from pathlib import Path
import argparse,json,os,subprocess,threading
import fp16_engine_profile as fp
import modelopt_input_pack_local as sampling
from modelopt_capacity_collect import policy

SCOPE='native_input_pack_piece_mapping_complete_stem_not_full_model_video'
LABELS=['reference','packed']
ORDER=(LABELS+list(reversed(LABELS)))*2
THREADS=['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']
MIN_REDUCTION_PERCENT=5.0
LIBRARY_COUNT=4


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
    fp.require(len(identity['libraries'])==LIBRARY_COUNT and identity['LD_PRELOAD']==':'.join(x['path'] for x in identity['libraries'].values()),'Wrong library identities/order')
    for i,(label,row) in enumerate(zip(ORDER,plan['rounds']),1):
        fp.require(row==dict(id=f'{i:02d}_{label}',label=label,command=command(study,identity,label,study/'local_measurement'/f'{i:02d}_{label}')),'Changed formal command')
    for label,row in zip(LABELS,plan['profiles']):
        fp.require(row==dict(id='profile_'+label,label=label,command=command(study,identity,label,study/'local_measurement'/('profile_'+label),True)),'Changed Profile command')


def preflight(study,*,after_local=False):
    ready=fp.read(study/'LOCAL_READY.json');fp.require(ready['scope']==SCOPE and ready['hardware_cases']==4,'Wrong mapping scope/hardware count')
    required={'measurement_identity.json','local_identity.json','original_runner_identity.json','board_property_probe.json','sampler_probe.json',
        'native_plan.json','native_review.json','native_engine_manifest.json','STATIC_REVIEWED.json','NATIVE_LOCAL_CORRECTNESS_PASS.txt',
        'plugin_src/input_quantize_pack_piece.cu','source_reference/input_quantize_pack.cu','graph/stem_reference.onnx','graph/stem_packed.onnx',
        'real_neighborhood/images.bin','build/stem_packed.engine','build/libinput_pack_piece.so','checker/check_quantize','ncu_plan.json'}
    required|={'callers/'+name for name in ready['callers']}
    for domain in ['quant','stem']:
        for label in LABELS:
            for source in ['generated','real']:required.add(f'correctness/{domain}_{label}_{source}.bin')
    for batch in [1,2,3]:
        for label in LABELS:required.add(f'correctness/quant_{label}_b{batch}_real.bin')
    fp.require(required<=set(ready['board_files']),'Missing mapping qualification inputs');assets={}
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(f.is_file() and fp.sha256(f)==h,'Staged input differs:'+n);assets[str(f)]=h
    identity=fp.read(study/'measurement_identity.json');native=fp.read(study/'local_identity.json')
    fp.require({k:v for k,v in identity.items() if k!='properties'}==native,'Native identity differs')
    fp.require(len(identity['libraries'])==4 and identity['LD_PRELOAD']==':'.join(x['path'] for x in identity['libraries'].values()),'Wrong four-library environment')
    piece=identity['libraries']['input_pack_piece'];fp.require(piece['version']=='2' and piece['scale']==.007843017578125,'Wrong input version/scale')
    for x in [*identity['libraries'].values(),*identity['engines'].values(),*identity['quant_engines'].values()]:
        f=Path(x['path']);fp.require(fp.sha256(f)==x['sha256'],'Engine/library differs');assets[str(f)]=x['sha256']
    checker=Path(identity['checker_path']);fp.require(fp.sha256(checker)==identity['checker_sha256'] and os.access(checker,os.X_OK),'Checker changed/not executable')
    for f in [checker,study/'checker/check_quantize']:
        fp.require(os.access(f,os.X_OK),'Missing executable bit');q=subprocess.run([str(f)],capture_output=True,text=True,timeout=10);fp.require(q.returncode==1 and 'Usage:' in q.stderr,'Real no-argument checker startup failed')
    assets[str(checker)]=identity['checker_sha256']
    fp.require(fp.sha256(Path('/usr/bin/trtexec').resolve())==identity['trtexec_sha256'],'trtexec changed');assets['/usr/bin/trtexec']=identity['trtexec_sha256'];assets['/usr/bin/timeout']=fp.sha256(Path('/usr/bin/timeout'))
    review=fp.read(study/'native_review.json');fp.require(review['local_correctness_pass'] and review['conv_count']==1 and review['conv_tactic_changes']==0 and review['selected_full_parent_Conv_tactic_preserved'] and review['supported_batch1_2_3_4_verified'] and not review['full_model_quality_pass'],'Wrong complete-stem qualification')
    fp.require(len(review['results'])==7 and all(x['mismatches']==0 and x['reference_sha256']==x['candidate_sha256'] for x in review['results'].values()),'Native mismatch/incomplete domains')
    for source in ['generated','real']:
        fp.require(review['results']['quant_'+source]['physical_elements']==52428800 and review['results']['stem_'+source]['elements']==39321600 and review['results']['quant_'+source]['frozen_v1_reproduced'] and review['results']['stem_'+source]['frozen_v1_reproduced'],'Frozen v1 output not reproduced')
    static=fp.read(study/'STATIC_REVIEWED.json');fp.require(static['common_full_warp_store_qualified'] and static['candidate_library_sha256']==piece['sha256'] and static['source_arithmetic_and_enqueue_geometry_byteexact'],'Static source/SASS unqualified')
    probe=fp.read(study/'board_property_probe.json');fp.require(fp.sha256(Path(probe['path']))==probe['sha256'],'Property probe changed');fp.require(json.loads(subprocess.check_output([probe['path']],text=True))==probe['accepted_properties']==identity['properties'],'Device/runtime changed');assets[probe['path']]=probe['sha256']
    for n,h in fp.read(study/'original_runner_identity.json')['source_sha256'].items():
        f=study.parents[1]/n;fp.require(fp.sha256(f)==h,'Original core changed:'+n);assets[str(f)]=h
    sampler=fp.read(study/'sampler_probe.json');fp.require(sampler['status']=='pass' and sampler['rss_positive'] and sampler['hwm_positive'] and sampler['module_sha256']==fp.sha256(Path(sampling.__file__)),'Sampler proof differs')
    fp.require(all(os.environ.get(k)=='4' for k in THREADS) and os.environ.get('LD_PRELOAD')==identity['LD_PRELOAD'],'Wrong four-thread/preload environment')
    if after_local:fp.require((study/'local_measurement/review/LOCAL_RAW_AUDITED.txt').is_file(),'Complete local audit required before counters')
    else:fp.require(not (study/'local_measurement').exists(),'Collection already started; never repeat')
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:name=Path(f.read_bytes().split(b'\0')[0].decode()).name
        except (OSError,UnicodeDecodeError):continue
        fp.require(name not in ['trtexec','optimization_runner','ncu','nsys','check_concat_attempt2','check_quantize'],'Other GPU work active')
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
            fp.require(not auth,'Sudo expired');print('Input mapping complete stem '+row['id']+'; detailed logs retained.',flush=True)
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
            resources=fp.diagnostic_resources(d,e);telemetry=resources['telemetry'];profile=fp.profile_layers(fp.read(d/'profile.json'),fp.read(d/'layers.json'));profiles[row['label']]=dict(profile=profile,resources=resources,power_mode=m,resource_scope=resources['scope'])
        else:
            values=fp.read(d/'times.json');trace=fp.trace_metrics(values);window=fp.formal_core(e,trace);telemetry,proc,samples,_=fp.resource_stats(d,window);stats=sampling.ms([x['computeMs'] for x in values]);rounds.append(dict(id=row['id'],label=row['label'],compute=stats,trace=trace,window=window,telemetry=telemetry,process=proc,power_mode=m));g=groups[row['label']];g['values'] += [x['computeMs'] for x in values];g['samples']+=samples;g['rss'] += [x['rss_mib'] for x in ps if window['start_unix_ns']<=x['unix_ns']<window['end_unix_ns']];g['hwm'] += [x['observed_lifetime_hwm_mib'] for x in ps];g['rounds'].append(row['id'])
        for k in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(telemetry['metrics'][k]['count']>0,'Missing resource:'+k)
        for k,limit in [('cpu_temperature_c',150),('gpu_temperature_c',150),('board_power_w',100)]:fp.require(0<telemetry['metrics'][k]['minimum']<=telemetry['metrics'][k]['maximum']<limit,'Invalid resource')
    for g in groups.values():fp.require(g['rss'] and g['hwm'] and g['samples'],'Empty formal RSS/HWM/resources')
    result={label:dict(compute=sampling.ms(g['values']),round_ids=g['rounds'],resource_metrics={k:fp.numeric_stats([v[k] for v in g['samples']]) for k in g['samples'][0] if k!='epoch_second'},rss_mib=fp.numeric_stats(g['rss']),observed_lifetime_hwm_mib=fp.numeric_stats(g['hwm']),resource_samples=len(g['samples'])) for label,g in groups.items()}
    a=[v['compute']['mean_ms'] for v in rounds if v['label']=='reference'];b=[v['compute']['mean_ms'] for v in rounds if v['label']=='packed'];ratios=[y/x for x,y in zip(a,b)];reduction=(1-result['packed']['compute']['mean_ms']/result['reference']['compute']['mean_ms'])*100;passes=reduction>=5 and all(v<1 for v in ratios)
    summary=dict(status='native_input_mapping_local_raw_audited',scope=SCOPE,plan=plan,raw_artifacts_verified=len(manifest),groups=result,rounds=rounds,profiles=profiles,power_mode=power,comparison=dict(packed_mean_reduction_percent=reduction,paired_packed_over_reference=ratios,passes_screen=passes),eligible_for_full_engine_build=passes,full_engine_built=False,full_model_quality_pass=False,limitations=['Complete original FP32 input quantization, all physicalC32 padding and consuming native Conv/SiLU/Q retained; one16B-piece mapping intervention. No free preparation.','trtexec managed I/O, noDataTransfers and enqueue-ahead; not application/video FPS.','Formal resources cover conservative interior subsets; independent Profile resources include whole instrumented process.','System power/RAM/load and actual process RSS separate; HWM includes startup/warmup. No isolated GPU allocation peak.','Four short pairs do not prove significance, long stability or no throttling. Hardware metrics do not substitute this local screen or fullval/whole Engine.'])
    fp.write_json(out/'summary.json',summary);(out/'LOCAL_RAW_AUDITED.txt').write_text('PASS: full local input-mapping neighborhood timing/resources audited. Adoption requires screen and subsequent full-model qualification.\n');print('Input mapping local data audited; screen='+str(passes),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--result',type=Path);a.add_argument('--output',type=Path);a=a.parse_args()
    if a.result:audit(a.result.resolve(),a.output.resolve())
    elif a.preflight_only:
        _,assets=preflight(a.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True)))
    else:collect(a.study.resolve())
