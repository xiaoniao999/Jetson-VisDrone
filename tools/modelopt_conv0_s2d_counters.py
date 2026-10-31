#!/usr/bin/env python3
"""Only the new phase2 candidate map and first-Conv payload; reuse old reference evidence."""
from pathlib import Path
import argparse,json,math,os,re,subprocess,threading
import fp16_engine_profile as fp
import modelopt_conv3_counters as counter
import modelopt_conv0_s2d_local as local
from modelopt_capacity_collect import policy

SCOPE='phase2_candidate_firstConv_single_batch38_sass_not_capacity'
PREFIX='model.0.conv.weight'
NODE='/model.0/conv/Conv'
NVTX=r'regex:.*@model\.0\.conv\.weight.*/'
NAMES=['map_packed','packed_first_conv']

def select(records,selector):
    rows=[x for x in records if x['nvtx_layer'].startswith(PREFIX)]
    fp.require(len(rows)==1,'First Conv must have one actual mapped action')
    row=rows[0]
    fp.require(NODE in row['nvtx_layer'] and row['kernel_name']==selector['expected_kernel'],'Wrong first Conv layer/function')
    fp.require(selector['nvtx_filter']==NVTX and any('ConcatDiagnostic' in x['ranges'] for x in row['nvtx_domains']),'Wrong diagnostic layer range')
    return row

def validate_plan(plan):
    fp.require(plan['scope']==SCOPE and plan['C1_primary'] and plan['reference_hardware_reused'],'Wrong candidate-only scope')
    fp.require(len(plan['metrics'])==len(set(plan['metrics']))==38 and plan['metrics'][:30]==plan['original_thirty_metrics'] and plan['metrics'][30:]==counter.EXTRA_METRICS,'Changed hardware evidence set')
    fp.require(list(plan['diagnostic_cases'])==['packed'] and len(plan['targets'])==1,'Only candidate missing map/target allowed')
    target=plan['targets'][0]
    fp.require(target['id']=='packed_first_conv' and target['label']=='packed' and target['selector']==dict(expected_kernel=plan['candidate_TacticName']+'_execute_kernel_trt',nvtx_filter=NVTX),'Wrong native candidate target')
    fp.require(len(plan['libraries'])==6 and plan['LD_PRELOAD']==':'.join(x['path'] for x in plan['libraries'].values()),'Changed common preload')
    meta=plan['diagnostic_cases']['packed']['meta']
    fp.require(meta['diagnostic'] and meta['formal_batches']==1 and meta['warm_batches']>=50 and meta['warm_RAW_seconds']>=2 and meta['output_bytes']==39321600,'Unbounded/incomplete candidate replay')
    fp.require(not plan['new_reference_report'] and not plan['new_metric_query'],'Completed reference evidence must be reused')

def preflight(study,*,after_local=False):
    identity,assets=local.preflight(study,after_local=after_local)
    plan=fp.read(study/'s2d_ncu_plan.json');validate_plan(plan)
    fp.require(plan['LD_PRELOAD']==identity['LD_PRELOAD'] and plan['runner']==identity['checker_path'],'Wrong replay environment')
    case=plan['diagnostic_cases']['packed'];engine=identity['engines']['packed']
    fp.require(case['engine']==engine['path'] and case['engine_sha256']==engine['sha256'] and case['input_directory']==str(study/'real_neighborhood') and case['output_sha256']=={'out':identity['output_sha256']} and case['inputs_sha256']=={'images':identity['input_sha256']},'Wrong candidate replay fixture')
    review=fp.read(study/'s2d_candidate_v1/native_review.json')
    fp.require(review['target_layer']['TacticName']==plan['candidate_TacticName'],'Target differs from actual Inspector')
    for n,h in plan['assets_sha256'].items():
        fp.require(fp.sha256(Path(n))==h,'Changed NCU asset:'+n);assets[n]=h
    for n in [plan['binary'],plan['runner']]:fp.require(os.access(n,os.X_OK),'Missing executable mode')
    inventory=fp.read(Path(plan['reused_inventory']))
    fp.require(inventory['requested']==plan['metrics'],'Wrong reused actual-device metric inventory')
    fp.require(all((study/'ncu_launchers'/(n+'.sh')).is_file() for n in NAMES),'Missing prebound launchers')
    return plan,assets

def collect(study):
    plan,assets=preflight(study,after_local=True);subprocess.run(['sudo','-n','true'],check=True)
    root=study/'s2d_counter_measurement';root.mkdir(exist_ok=False)
    fp.write_json(root/'plan.json',plan);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy())
    stop=threading.Event();auth=[];cases={}
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    thread=threading.Thread(target=keep,daemon=True);thread.start()
    try:
        print('phase2 candidate only: one bounded mapping; old reference/report/query reused.',flush=True)
        mapping=counter.capture(root,study,plan,'packed','map_packed',['gpu__time_duration.sum'],True)
        target=plan['targets'][0];mapped=select(mapping['records'],target['selector']);cases['map_packed']=mapping
        fp.require(not auth,'Authentication expired')
        print('phase2 candidate first Conv:38 metrics and complete SASS.',flush=True)
        result=counter.capture(root,study,plan,'packed',target['id'],plan['metrics'],kernel=mapped['kernel_name'],selector=target['selector'],mapped=mapped)
        result['source_mapping_action_id']=mapped['id'];cases[target['id']]=result
        fp.write_json(root/'summary.json',dict(status='phase2_candidate_map38_sass_collected',cases=cases,reference_hardware_reused=True))
    finally:
        stop.set();thread.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
    audit(root,root/'review')

def audit(raw,out):
    manifest=fp.read(raw/'artifact_sha256.json')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'Counter raw changed:'+n)
    plan=fp.read(raw/'plan.json');validate_plan(plan);summary=fp.read(raw/'summary.json')
    fp.require(summary['status']=='phase2_candidate_map38_sass_collected' and list(summary['cases'])==NAMES,'Wrong bounded reports')
    fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json') and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json') and not fp.read(raw/'monitor_auth_errors.json'),'Assets/policy/auth changed')
    totals=dict(reports=0,mapping_actions=0,target_actions=0,replay_processes=0,requested_target_metrics=0);last=0
    for name,case in summary['cases'].items():
        d=raw/name;e=fp.read(d/'execution.json');mapping=name=='map_packed';selector=plan['targets'][0]['selector']
        fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlapping diagnostic');last=e['exit_unix_ns']
        fp.require(not fp.read(d/'leftover_cleanup.json') and not (d/'monitor_errors.txt').read_text().strip(),'Leftover/monitor error')
        expected=counter.command(Path(plan['binary']),Path(plan['runner']),Path(plan['study_on_board'])/'ncu_launchers'/(name+'.sh'),Path(plan['study_on_board'])/'s2d_counter_measurement'/name,['gpu__time_duration.sum'] if mapping else plan['metrics'],mapping,None if mapping else selector['expected_kernel'],None if mapping else selector['nvtx_filter'])
        fp.require(fp.read(d/'command.json')==expected,'Changed exact diagnostic command')
        api=fp.read(d/'canonical/report_api.json')
        fp.require(api['records']==case['records'] and api['action_count']==case['action_count'] and not api['missing_requested_metrics'] and api['report_sha256']==case['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Actual report payload mismatch')
        fp.require(0<api['action_count']<=64 if mapping else api['action_count']==1,'Wrong capture count')
        needed=['gpu__time_duration.sum'] if mapping else plan['metrics']
        for row in api['records']:
            fp.require(not row['missing_requested_metrics'] and any('ConcatDiagnostic' in x['ranges'] for x in row['nvtx_domains']),'Wrong range/missing metrics')
            for key in needed:
                value=row['metrics'][key]['value'];fp.require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>=0,'Invalid metric:'+key)
            fp.require(row['metrics']['launch__sm_count']['value']==8,'Wrong device')
        fp.require(counter.replay_audit(d,plan['diagnostic_cases']['packed']['output_sha256'])==case['replays'],'Replay work/output changed')
        actual=fp.diagnostic_resources(d,e);fp.require(actual['telemetry']==case['telemetry'],'Diagnostic resource mismatch')
        for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(actual['telemetry']['metrics'][key]['count']>0,'Missing diagnostic resource:'+key)
        for key in ['rss_mib','observed_lifetime_hwm_mib']:fp.require(actual[key]==case['wrapper_process'][key],'Wrapper memory mismatch')
        mode=fp.read_power_mode(d/'power_before.txt');fp.require(mode==fp.read_power_mode(d/'power_after.txt')==case['power_mode'] and mode['id']==1 and mode['name']=='25W','Power mode changed')
        totals['reports']+=1;totals['replay_processes']+=len(case['replays']);totals['mapping_actions' if mapping else 'target_actions']+=case['action_count']
        if mapping:select(api['records'],selector)
        else:
            match=select(summary['cases']['map_packed']['records'],selector);counter.verify_target(case['records'][0],selector,match)
            fp.require(case['source_mapping_action_id']==match['id'] and case['sass']==counter.review_sass(d,match['kernel_name']),'SASS/action identity changed');totals['requested_target_metrics']+=len(needed)
    fp.require(totals['reports']==2 and totals['target_actions']==1 and totals['requested_target_metrics']==38,'Wrong report totals')
    out.mkdir(exist_ok=False)
    fp.write_json(out/'summary.json',dict(status='phase2_candidate_map38_sass_raw_audited',scope=SCOPE,raw_files_verified=len(manifest),totals=totals,source_summary_sha256=fp.sha256(raw/'summary.json'),reference_hardware_reused=True,formal_capacity_claim_allowed=False,hardware_efficiency_proven=False))
    (out/'COUNTER_RAW_AUDITED.txt').write_text('Candidate-only bounded map/firstConv38/SASS audited; historical reference not recaptured.\n');print('phase2 candidate hardware raw audited.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path);parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--result',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.result:audit(args.result.resolve(),args.output.resolve())
    elif args.preflight_only:
        _,assets=preflight(args.study.resolve());print(json.dumps(dict(status='counter_preflight_pass',assets_verified=len(assets),reports=2,no_inference=True,no_sudo=True)))
    else:collect(args.study.resolve())
