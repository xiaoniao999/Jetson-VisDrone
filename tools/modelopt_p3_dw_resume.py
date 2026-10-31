#!/usr/bin/env python3
"""Resume only three native target reports; preserve/reuse the successful full map.

One DW layer launches a helper and a main kernel. Myelin has its own NVTX alias.
Bindings are exact (TensorRT layer, optional Myelin domain, actual CUDA function).
"""
from pathlib import Path
import argparse,json,math,os,subprocess,threading
import fp16_engine_profile as fp
import modelopt_p3_dw_evidence as original
from modelopt_capacity_collect import policy

SCOPE='current_P3_native_DW_helper_main_SiLU_resume_not_capacity'
NAMES=['native_depthwise_main','native_depthwise_helper','native_silu']

def audit_source(raw):
    manifest=fp.read(raw/'artifact_sha256.json')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'Source raw changed:'+n)
    p=fp.read(raw/'plan.json');original.validate_plan(p)
    fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json') and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json') and not fp.read(raw/'monitor_auth_errors.json'),'Source assets/policy/auth mismatch')
    d=raw/'map_reference';case=fp.read(d/'payload_review.json');e=fp.read(d/'execution.json');a=fp.read(d/'canonical/report_api.json')
    fp.require(e['returncode']==0 and not fp.read(d/'leftover_cleanup.json') and not (d/'monitor_errors.txt').read_text().strip(),'Source mapping failed')
    fp.require(fp.read(d/'command.json')==original.command(p,Path(p['study_on_board']),'map_reference',['gpu__time_duration.sum']),'Source mapping command changed')
    fp.require(case['action_count']==a['action_count']==425 and case['records']==a['records'] and not a['missing_requested_metrics'] and a['report_sha256']==case['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Source report mismatch')
    for row in a['records']:
        fp.require(not row['missing_requested_metrics'] and any('ConcatDiagnostic' in v['ranges'] for v in row['nvtx_domains']),'Wrong source range')
        value=row['metrics']['gpu__time_duration.sum']['value'];fp.require(isinstance(value,(int,float)) and math.isfinite(value) and value>=0 and row['metrics']['launch__sm_count']['value']==8,'Invalid source metric')
    fp.require(case['replays']==original.old.replay_audit(d,p['diagnostic_case']['output_sha256']),'Source replay mismatch')
    mode=fp.read_power_mode(d/'power_before.txt');fp.require(mode==fp.read_power_mode(d/'power_after.txt')==case['power_mode'] and mode==dict(id=1,name='25W'),'Source power mismatch')
    resources=fp.diagnostic_resources(d,e);fp.require(resources['telemetry']==case['telemetry'] and {k:resources[k] for k in ['rss_mib','observed_lifetime_hwm_mib']}==case['wrapper_process'],'Source resources differ')
    return dict(status='successful_full_mapping_independently_audited',raw_files=len(manifest),mapping_actions=425,report_sha256=a['report_sha256'],records=a['records'],resources=resources,power_mode=mode,source_summary_expected_absent_due_to_binding_guard=True)

def bindings(records,p):
    dw=p['original_targets'][0];silu=p['native_SiLU'];layer=dw['layer_name'];main=dw['expected_kernel'];helper=main.removesuffix('_execute_kernel_trt')+'_execute_helper_kernel_trt'
    dw_rows=[x for x in records if x['nvtx_layer']==layer]
    fp.require(len(dw_rows)==2 and {x['kernel_name'] for x in dw_rows}=={main,helper},'DW must retain both actual helper/main')
    selected={}
    for name,layer_name,kernel in [(NAMES[0],layer,main),(NAMES[1],layer,helper),(NAMES[2],silu['TensorRT_NVTX_name'],silu['TacticName'])]:
        matches=[x for x in records if x['nvtx_layer']==layer_name and x['kernel_name']==kernel]
        fp.require(len(matches)==1,'Exact actual target pair not unique');row=matches[0]
        fp.require(any('ConcatDiagnostic' in x['ranges'] for x in row['nvtx_domains']),'Outside single batch')
        if name==NAMES[2]:fp.require(any(x['name']=='myelin-exec' and silu['Inspector_name'] in x['ranges'] for x in row['nvtx_domains']),'Wrong Myelin domain/alias')
        selected[name]=row
    return selected

def validate(p):
    fp.require(p['scope']==SCOPE and p['C1_primary'] and not p['candidate_selected'] and not p['new_mapping'] and not p['new_Profile_or_build_or_val_or_capacity'],'Changed resume scope')
    fp.require(p['engine']['sha256']==original.ENGINE and p['metrics']==p['original_thirty_metrics']+original.old.EXTRA_METRICS and len(set(p['metrics']))==38,'Changed Engine/metrics')
    fp.require([x['id'] for x in p['targets']]==NAMES,'Wrong bounded targets')
    fp.require(p['original_full_scope_Conv_count']==10 and p['protocol']['first_payload_gate_before_second'],'Changed full scope/gate')
    selected=bindings(p['source_map_records'],p);fp.require(selected==p['actual_bindings'],'Changed source bindings')
    dw_filter=p['original_targets'][0]['nvtx_filter']
    fp.require(dw_filter==r'regex:.*@model\.23\.cv3\.0\.0\.0\.conv\.weight.*/','Wrong DW scope')
    silu_filter='myelin-exec@__myl_CastMulTanhMulAddMulCast_myl312_0/'
    for spec in p['targets']:
        name=spec['id'];row=selected[name]
        fp.require(spec['layer_name']==row['nvtx_layer'] and spec['expected_kernel']==row['kernel_name'] and spec['nvtx_filter']==(silu_filter if name==NAMES[2] else dw_filter),'Wrong exact selector')
    fp.require(p['LD_PRELOAD']==':'.join(v['path'] for v in p['libraries'].values()) and len(p['libraries'])==6,'Wrong libraries')
    q=p['diagnostic_case']['meta'];fp.require(q['diagnostic'] and q['formal_batches']==1 and q['warm_batches']>=50 and q['warm_RAW_seconds']>=2 and q['output_bytes']==2016000,'Wrong replay work/output')

def preflight(study):
    ready=fp.read(study/'RESUME_READY.json');p=fp.read(study/'ncu_plan.json');validate(p);assets={}
    required={'ncu_plan.json','SOURCE_MAP_AUDIT.json','FIX_TESTS.json'}|{'callers/'+v for v in ready['callers']}|{'ncu_launchers/'+n+'.sh' for n in NAMES}
    fp.require(required<=set(ready['board_files']),'Missing required input')
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(fp.sha256(f)==h,'Resume asset changed:'+n);assets[str(f)]=h
    source=Path(p['source_study_on_board']);source_ready=fp.read(source/'EVIDENCE_READY.json')
    for n,h in source_ready['board_files'].items():
        f=fp.local_path(source,n);fp.require(fp.sha256(f)==h,'Original qualification changed:'+n);assets[str(f)]=h
    for n,h in p['external_assets'].items():fp.require(fp.sha256(Path(n))==h,'Reused asset changed:'+n);assets[n]=h
    actual=audit_source(source/'evidence_measurement');fp.require(actual==fp.read(study/'SOURCE_MAP_AUDIT.json') and actual['records']==p['source_map_records'],'Source raw audit differs')
    native=fp.read(source/'NATIVE_CONTEXT_BINDING.json')['actual_chain'][2]
    fp.require(native['Name']==p['native_SiLU']['Inspector_name'] and native['TacticName']==p['native_SiLU']['TacticName'],'Current SiLU implementation differs')
    for name in NAMES:fp.require((study/'ncu_launchers'/(name+'.sh')).read_text()==original.launcher(p,name),'Changed launcher environment/argv')
    for name in [p['runner'],p['binary']]:fp.require(os.access(name,os.X_OK),'Missing executable mode')
    q=subprocess.run([p['runner']],capture_output=True,text=True,timeout=10);fp.require(q.returncode==1 and 'Usage: check_p3_dw' in q.stderr,'Actual caller startup failed')
    prop=fp.read(source/'board_property_probe.json');fp.require(json.loads(subprocess.check_output([prop['path']],text=True))==prop['accepted_properties'],'Board changed')
    fp.require(os.environ.get('LD_PRELOAD')==p['LD_PRELOAD'] and all(os.environ.get(k)=='4' for k in original.THREADS),'Wrong actual environment')
    banned={'ncu','check_p3_dw','trtexec','optimization_runner','nsys','p3_cache_builder'}
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:a=[v.decode() for v in f.read_bytes().split(b'\0') if v]
        except (OSError,UnicodeDecodeError):continue
        fp.require(not a or Path(a[0]).name not in banned,'Other GPU work active')
    fp.require(not (study/'evidence_measurement').exists(),'Already started;inspect instead of repeat')
    return p,assets

def collect(study):
    p,assets=preflight(study);subprocess.run(['sudo','-n','true'],check=True)
    root=study/'evidence_measurement';root.mkdir(exist_ok=False);fp.write_json(root/'plan.json',p);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy());stop=threading.Event();auth=[];done={}
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    keeper=threading.Thread(target=keep,daemon=True);keeper.start()
    try:
        for spec in p['targets']:
            fp.require(not auth,'Authentication expired');name=spec['id'];print('Only missing native target: '+name,flush=True)
            done[name]=original.capture(root,study,p,name,p['actual_bindings'][name],spec)
            if name==NAMES[2]:fp.require(any(v['name']=='myelin-exec' and p['native_SiLU']['Inspector_name'] in v['ranges'] for v in done[name]['records'][0]['nvtx_domains']),'Target Myelin alias changed')
            fp.write_json(root/'progress.json',done)
        fp.write_json(root/'summary.json',dict(status='three_missing_native_targets_collected',scope=SCOPE,cases=done,new_mapping=False,candidate_selected=False))
    finally:
        stop.set();keeper.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
    audit(root,root/'review')

def audit(raw,out):
    manifest=fp.read(raw/'artifact_sha256.json')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'New raw changed:'+n)
    p=fp.read(raw/'plan.json');validate(p);s=fp.read(raw/'summary.json');fp.require(s['status']=='three_missing_native_targets_collected' and list(s['cases'])==NAMES,'Missing reports')
    fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json') and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json') and not fp.read(raw/'monitor_auth_errors.json'),'Asset/policy/auth mismatch')
    totals=dict(reports=0,target_actions=0,target_metrics=0,replay_processes=0,reused_mapping_actions=425);last=0
    for spec in p['targets']:
        name=spec['id'];d=raw/name;case=s['cases'][name];mapped=p['actual_bindings'][name];e=fp.read(d/'execution.json')
        fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlapping process');last=e['exit_unix_ns']
        fp.require(fp.read(d/'command.json')==original.command(p,Path(p['study_on_board']),name,p['metrics'],mapped,spec),'Exact command changed')
        a=fp.read(d/'canonical/report_api.json');fp.require(a['records']==case['records'] and a['action_count']==case['action_count']==1 and not a['missing_requested_metrics'] and a['report_sha256']==case['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Report differs')
        row=a['records'][0];original.target_identity(row,mapped,spec)
        if name==NAMES[2]:fp.require(any(v['name']=='myelin-exec' and p['native_SiLU']['Inspector_name'] in v['ranges'] for v in row['nvtx_domains']),'Wrong Myelin execution domain')
        for k in p['metrics']:
            v=row['metrics'][k]['value'];fp.require(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0,'Invalid metric')
        fp.require(row['metrics']['launch__sm_count']['value']==8 and case['source_mapping_action_id']==mapped['id'] and case['sass']==original.review_sass(d,mapped['kernel_name']),'SASS/mapping differs')
        fp.require(case['replays']==original.old.replay_audit(d,p['diagnostic_case']['output_sha256']),'Replay output/work differs')
        resources=fp.diagnostic_resources(d,e);fp.require(resources['telemetry']==case['telemetry'] and {k:resources[k] for k in ['rss_mib','observed_lifetime_hwm_mib']}==case['wrapper_process'],'Resources differ')
        for k in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(resources['telemetry']['metrics'][k]['count']>0,'Missing resource')
        power=fp.read_power_mode(d/'power_before.txt');fp.require(power==fp.read_power_mode(d/'power_after.txt')==case['power_mode']==dict(id=1,name='25W'),'Power differs')
        fp.require(not fp.read(d/'leftover_cleanup.json') and not (d/'monitor_errors.txt').read_text().strip(),'Leftover/monitor failed')
        totals['reports']+=1;totals['target_actions']+=1;totals['target_metrics']+=len(p['metrics']);totals['replay_processes']+=len(case['replays'])
    fp.require(totals['reports']==3 and totals['target_metrics']==114,'Wrong counts')
    out.mkdir(exist_ok=False);fp.write_json(out/'summary.json',dict(status='three_native_targets_with_reused425map_audited',raw_files_verified=len(manifest),totals=totals,scope=SCOPE,source_summary_sha256=fp.sha256(raw/'summary.json'),candidate_selected=False,formal_capacity_claim_allowed=False,high_hardware_efficiency_proven=False));(out/'EVIDENCE_RAW_AUDITED.txt').write_text('Three missing native DW main/helper/SiLU targets independently audited; original425map reused.\n');print('Three missing targets audited.',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--result',type=Path);a.add_argument('--output',type=Path);x=a.parse_args()
    if x.result:audit(x.result.resolve(),x.output.resolve())
    elif x.preflight_only:
        _,assets=preflight(x.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True,reports=3,new_mapping=False)))
    else:collect(x.study.resolve())
