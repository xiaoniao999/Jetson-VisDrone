#!/usr/bin/env python3
"""Exact phase2 stem representation; unchanged full18Conv monitor, timing and resource protocol."""
from pathlib import Path
import argparse,json,os,subprocess,threading
import fp16_engine_profile as fp
import modelopt_input_pack_local as sampling
from modelopt_capacity_collect import policy

SCOPE='model0_phase2_FP32_prepare_complete18Conv_C1_not_full_model_video'
LABELS=['reference','packed']
ORDER=(LABELS+list(reversed(LABELS)))*2
THREADS=['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']
MIN_REDUCTION_PERCENT=5.0
LIBRARY_COUNT=6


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


def layers_identity(layers):
    import hashlib
    return hashlib.sha256(json.dumps(layers,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def preflight(study,*,after_local=False):
    ready=fp.read(study/'LOCAL_READY.json')
    fp.require(ready['scope']==SCOPE and ready['hardware_reports']==2,'Wrong phase2 scope')
    required={'measurement_identity.json','s2d_local_plan.json','s2d_ncu_plan.json','original_runner_identity.json','board_property_probe.json','sampler_probe.json','real_neighborhood/images.bin','s2d_diagnostic/summary.json','s2d_candidate_v1/native_review.json','s2d_candidate_v1/MATH_PROOF.json','s2d_candidate_v1/graph/derivation.json','s2d_candidate_v1/NATIVE_COMPLETE.json','s2d_candidate_v1/QUANT_NATIVE_COMPLETE.json','s2d_candidate_v1/STATIC_COMPLETE.json','s2d_candidate_v1/native_candidate.py','s2d_candidate_v1/plugin_src/stem_s2d.cu','s2d_candidate_v1/NATIVE_INPUTS.json','s2d_candidate_v1/native_plan.json','TOOL_TESTS_S2D.json','qualify_s2d_diagnostic.py'}
    required|={'callers/'+name for name in ready['callers']}
    required|={'qualify_s2d_diagnostic_resume.py','ncu_launchers/map_packed.sh','ncu_launchers/packed_first_conv.sh'}
    for kind in ['generated','real']:
        for suffix in ['stem_candidate','neighborhood_candidate']:
            required|={f's2d_candidate_v1/outputs/{kind}_{suffix}.bin',f's2d_candidate_v1/outputs/{kind}_{suffix}.bin.layers.json'}
    fp.require(required<=set(ready['board_files']),'Required phase2 qualification omitted')
    assets={}
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(f.is_file() and fp.sha256(f)==h,'Missing/changed local input:'+n);assets[str(f)]=h
    identity=fp.read(study/'measurement_identity.json')
    fp.require(len(identity['libraries'])==6 and identity['LD_PRELOAD']==':'.join(x['path'] for x in identity['libraries'].values()),'Wrong common six-library environment')
    for x in [*identity['libraries'].values(),*identity['engines'].values()]:
        f=Path(x['path']);fp.require(fp.sha256(f)==x['sha256'],'Engine/library changed');assets[str(f)]=x['sha256']
    for n,h in ready['external_assets_sha256'].items():
        fp.require(fp.sha256(Path(n))==h,'Changed external input:'+n);assets[n]=h
    checker=Path(identity['checker_path']);fp.require(fp.sha256(checker)==identity['checker_sha256'] and os.access(checker,os.X_OK),'Checker changed/not executable')
    q=subprocess.run([str(checker)],capture_output=True,text=True,timeout=10);fp.require(q.returncode==1 and 'Usage: check_concat' in q.stderr,'Real checker startup failed');assets[str(checker)]=identity['checker_sha256']
    fp.require(fp.sha256(Path('/usr/bin/trtexec').resolve())==identity['trtexec_sha256'],'trtexec changed');assets['/usr/bin/trtexec']=identity['trtexec_sha256']
    review=fp.read(study/'s2d_candidate_v1/native_review.json');native=fp.read(study/'s2d_candidate_v1/NATIVE_COMPLETE.json')
    fp.require(review['status']=='independent_native_s2d_candidate_qualification_pass' and review['local_correctness_pass'] and review['original_Conv_scope']==18 and review['remaining17Conv_Tactic_formats_verified'] and review['native_kgen_implementations_equal'] and review['quant_B1through4_complete'],'Original18Conv numerical/implementation qualification incomplete')
    fp.require(native['status']=='phase2_candidate_native_quant_stem_complete18Conv_exact' and native['library_sha256']==review['library_sha256']==identity['libraries']['stem_s2d']['sha256'] and review['LD_PRELOAD']==identity['LD_PRELOAD'],'Native identity differs')
    fp.require(review['results']==native['results'] and not review['new_full_AP'] and not review['new_performance'],'Changed native review')
    for suffix,result in review['results'].items():
        for kind,row in result['outputs'].items():
            f=study/'s2d_candidate_v1/outputs'/f'{kind}_{suffix}.bin'
            fp.require(row['byteexact'] and row['sha256']==row['reference_sha256']==fp.sha256(f) and f.stat().st_size==39321600,'Qualified native output changed')
    fp.require(fp.read(study/'s2d_candidate_v1/MATH_PROOF.json')['status']=='full_generated_real_integer_algebra_exact','Missing algebra proof')
    fp.require(fp.read(study/'s2d_candidate_v1/QUANT_NATIVE_COMPLETE.json')['status']=='B1through4_native_quantization_DCR_all_padding_exact','Missing quantization/padding proof')
    fp.require(identity['input_sha256']==fp.sha256(study/'real_neighborhood/images.bin'),'Real FP32 input changed')
    diag=fp.read(study/'s2d_diagnostic/summary.json');fp.require(diag['status']=='common_six_library_bounded_reference_and_s2d_pass' and diag['LD_PRELOAD']==identity['LD_PRELOAD'],'Bounded diagnostic environment unqualified')
    for label,case in diag['cases'].items():
        meta=case['meta'];fp.require(meta['diagnostic'] and meta['formal_batches']==1 and meta['warm_batches']>=50 and meta['warm_RAW_seconds']>=2 and meta['output_bytes']==39321600,'Unbounded diagnostic')
        fp.require(case['engine_sha256']==identity['engines'][label]['sha256'] and case['output_sha256']=={'out':identity['output_sha256']} and case['inputs_sha256']=={'images':identity['input_sha256']},'Diagnostic fixture changed')
    probe=fp.read(study/'board_property_probe.json');fp.require(fp.sha256(Path(probe['path']))==probe['sha256'] and json.loads(subprocess.check_output([probe['path']],text=True))==probe['accepted_properties']==identity['properties'],'Device changed');assets[probe['path']]=probe['sha256']
    for n,h in fp.read(study/'original_runner_identity.json')['source_sha256'].items():
        f=study.parents[1]/n;fp.require(fp.sha256(f)==h,'Original core changed:'+n);assets[str(f)]=h
    sampler=fp.read(study/'sampler_probe.json');fp.require(sampler['status']=='pass' and sampler['rss_positive'] and sampler['hwm_positive'] and sampler['module_sha256']==fp.sha256(Path(sampling.__file__)),'Sampler proof changed')
    fp.require(all(os.environ.get(k)=='4' for k in THREADS) and os.environ.get('LD_PRELOAD')==identity['LD_PRELOAD'],'Wrong thread/preload environment')
    validate_plan(fp.read(study/'s2d_local_plan.json'))
    if after_local:fp.require((study/'local_measurement/review/LOCAL_RAW_AUDITED.txt').is_file(),'Local raw audit required')
    else:fp.require(not (study/'local_measurement').exists(),'Already started; inspect, never repeat')
    fp.require(not (study/'s2d_counter_measurement').exists(),'Counter already started; inspect, never repeat')
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=[v.decode() for v in f.read_bytes().split(b'\0') if v]
        except (OSError,UnicodeDecodeError):continue
        fp.require(not args or Path(args[0]).name not in ['trtexec','ncu','nsys','p3_cache_builder','check_cv2','optimization_runner'],'Other GPU work active')
    return identity,assets

def collect(study):
    identity,assets=preflight(study);subprocess.run(['sudo','-n','true'],check=True)
    root=study/'local_measurement';root.mkdir(exist_ok=False)
    plan=dict(scope=SCOPE,study_on_board=str(study),identity=identity,order=ORDER,
       environment={k:os.environ[k] for k in ['LD_PRELOAD',*THREADS]},minimum_local_reduction_percent=5.0,
       rounds=[dict(id=f'{i:02d}_{n}',label=n,command=command(study,identity,n,root/f'{i:02d}_{n}')) for i,n in enumerate(ORDER,1)],
       profiles=[dict(id='profile_'+n,label=n,command=command(study,identity,n,root/('profile_'+n),True)) for n in LABELS])
    validate_plan(plan);fp.require(plan==fp.read(study/'s2d_local_plan.json'),'Collected plan differs from prebound plan');fp.write_json(root/'plan.json',plan);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy());stop=threading.Event();auth=[]
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    keeper=threading.Thread(target=keep,daemon=True);keeper.start()
    try:
        for row in plan['rounds']+plan['profiles']:
            fp.require(not auth,'Sudo expired');print('model0 phase2 complete neighborhood '+row['id']+'; detailed logs retained.',flush=True)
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
        fp.require(m==power,'Power differs');log=(d/'run.log').read_text();fp.require('&&&& PASSED TensorRT.trtexec' in log and all('Using values loaded from '+str(Path(plan['study_on_board'])/'real_neighborhood'/(name+'.bin'))+' for input '+name in log and 'Using random values for input '+name not in log for name in ['images']),'Wrong model0 phase2 execution/input');fp.require(not (d/'monitor_errors.txt').read_text().strip(),'Monitor error')
        ps=fp.read(d/'process_samples.json');fp.require(ps and all(x['sampled_executable']=='/usr/bin/trtexec' and x['sampled_pid']!=x['sampled_parent_pid'] and x['rss_mib']>0 for x in ps),'Missing/incorrect process RSS')
        if row['id'].startswith('profile_'):
            resources=fp.diagnostic_resources(d,e);telemetry=resources['telemetry'];fp.require(layers_identity(fp.read(d/'layers.json')['Layers'])==plan['identity']['layers_sha256'][row['label']],'Profile runtime layer identity changed');profile=fp.profile_layers(fp.read(d/'profile.json'),fp.read(d/'layers.json'));profiles[row['label']]=dict(profile=profile,resources=resources,power_mode=m,resource_scope=resources['scope'])
        else:
            values=fp.read(d/'times.json');trace=fp.trace_metrics(values);window=fp.formal_core(e,trace);telemetry,proc,samples,_=fp.resource_stats(d,window);stats=sampling.ms([x['computeMs'] for x in values]);rounds.append(dict(id=row['id'],label=row['label'],compute=stats,trace=trace,window=window,telemetry=telemetry,process=proc,power_mode=m));g=groups[row['label']];g['values'] += [x['computeMs'] for x in values];g['samples']+=samples;g['rss'] += [x['rss_mib'] for x in ps if window['start_unix_ns']<=x['unix_ns']<window['end_unix_ns']];g['hwm'] += [x['observed_lifetime_hwm_mib'] for x in ps];g['rounds'].append(row['id'])
        for k in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(telemetry['metrics'][k]['count']>0,'Missing resource:'+k)
        for k,limit in [('cpu_temperature_c',150),('gpu_temperature_c',150),('board_power_w',100)]:fp.require(0<telemetry['metrics'][k]['minimum']<=telemetry['metrics'][k]['maximum']<limit,'Invalid resource')
    for g in groups.values():fp.require(g['rss'] and g['hwm'] and g['samples'],'Empty formal RSS/HWM/resources')
    result={label:dict(compute=sampling.ms(g['values']),round_ids=g['rounds'],resource_metrics={k:fp.numeric_stats([v[k] for v in g['samples']]) for k in g['samples'][0] if k!='epoch_second'},rss_mib=fp.numeric_stats(g['rss']),observed_lifetime_hwm_mib=fp.numeric_stats(g['hwm']),resource_samples=len(g['samples'])) for label,g in groups.items()}
    a=[v['compute']['mean_ms'] for v in rounds if v['label']=='reference'];b=[v['compute']['mean_ms'] for v in rounds if v['label']=='packed'];ratios=[y/x for x,y in zip(a,b)];reduction=(1-result['packed']['compute']['mean_ms']/result['reference']['compute']['mean_ms'])*100;passes=reduction>=5 and all(v<1 for v in ratios)
    summary=dict(status='native_model0_phase2_local_raw_audited',scope=SCOPE,plan=plan,raw_artifacts_verified=len(manifest),groups=result,rounds=rounds,profiles=profiles,power_mode=power,comparison=dict(packed_mean_reduction_percent=reduction,paired_packed_over_reference=ratios,passes_screen=passes),eligible_for_full_engine_build=passes,full_engine_built=False,full_model_quality_pass=False,limitations=['Full original18Conv scope: real FP32 B4 input preparation, model0, model1 and complete model2. Candidate changes exact DCR phase2 packing and first Conv weight positions/2x2 geometry only; other17 Conv and native fusion implementations retained. Both preload identical six libraries; no omitted preparation. Sparse inserted zero MACs are not useful INT8 share or measured hardware work.','trtexec managed I/O, noDataTransfers and enqueue-ahead; not application/video FPS.','Formal resources cover conservative interior subsets; independent Profile resources include whole instrumented process.','System power/RAM/load and actual process RSS separate; HWM includes startup/warmup. No isolated GPU allocation peak.','Four short pairs do not prove significance, long stability or no throttling. Hardware metrics do not substitute this local screen or fullval/whole Engine.'])
    fp.write_json(out/'summary.json',summary);(out/'LOCAL_RAW_AUDITED.txt').write_text('PASS: full local model0 phase2 neighborhood timing/resources audited. Adoption requires screen and subsequent full-model qualification.\n');print('model0 phase2 local data audited; screen='+str(passes),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--result',type=Path);a.add_argument('--output',type=Path);a=a.parse_args()
    if a.result:audit(a.result.resolve(),a.output.resolve())
    elif a.preflight_only:
        _,assets=preflight(a.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True)))
    else:collect(a.study.resolve())
