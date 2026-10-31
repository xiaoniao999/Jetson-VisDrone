#!/usr/bin/env python3
"""Only the missing first-Conv report; reuse the qualified current mapping/Profile."""
from pathlib import Path
import argparse,json,math,os,subprocess,threading
import fp16_engine_profile as fp
import modelopt_conv3_counters as counter
from modelopt_capacity_collect import policy

SCOPE='copy4_model0_original18Conv_C1_missing_target_only_not_capacity'
PREFIX='model.0.conv.weight'
NODE='/model.0/conv/Conv'
NVTX=r'regex:.*@model\.0\.conv\.weight.*/'
THREADS=['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']

def validate_plan(plan):
    fp.require(plan['scope']==SCOPE and plan['C1_primary'] and not plan['candidate_selected'],'Changed evidence scope')
    fp.require(len(plan['metrics'])==len(set(plan['metrics']))==38 and plan['metrics'][:30]==plan['original_thirty_metrics'] and plan['metrics'][30:]==counter.EXTRA_METRICS,'Changed hardware metrics')
    fp.require(list(plan['diagnostic_cases'])==['reference'] and len(plan['targets'])==1,'Only the missing reference target is allowed')
    target=plan['targets'][0]
    fp.require(target['id']=='reference_first_conv' and target['label']=='reference','Changed target')
    fp.require(target['selector']==dict(expected_kernel=plan['reference_TacticName']+'_execute_kernel_trt',nvtx_filter=NVTX),'Changed first Conv identity')
    fp.require(len(plan['libraries'])==5 and plan['LD_PRELOAD']==':'.join(x['path'] for x in plan['libraries'].values()),'Changed preload')
    fp.require(not plan['new_Profile'] and not plan['new_mapping'] and not plan['new_native_build'],'Previously completed work must be reused')
    case=plan['diagnostic_cases']['reference'];meta=case['meta']
    fp.require(meta['diagnostic'] and meta['formal_batches']==1 and meta['warm_batches']>=50 and meta['warm_RAW_seconds']>=2 and meta['output_bytes']==39321600,'Unbounded or incomplete reference')
    fp.require(set(case['inputs_sha256'])=={'images'} and set(case['output_sha256'])=={'out'},'Wrong fixture')

def reused_mapping(plan):
    reuse=plan['reused_reference'];row=reuse['map_record'];spec=plan['targets'][0]['selector']
    fp.require(row['nvtx_layer'].startswith(PREFIX) and NODE in row['nvtx_layer'] and row['kernel_name']==spec['expected_kernel'],'Wrong reused layer/function')
    fp.require(any('ConcatDiagnostic' in x['ranges'] for x in row['nvtx_domains']),'Old mapping is outside the qualified one-batch range')
    fp.require(reuse['map_actions']==37 and reuse['current_parent_all18Conv_match'] and reuse['original_native_numerical_pass'],'Missing current reference qualification')
    return row

def preflight(study):
    ready=fp.read(study/'EVIDENCE_READY.json');plan=fp.read(study/'ncu_plan.json');validate_plan(plan);mapped=reused_mapping(plan)
    required={'ncu_plan.json','REUSED_REFERENCE.json','expected_target.json','original_runner_identity.json','selected_parent.json','board_property_probe.json','WORK_LEDGER.json','TOOL_TESTS.json'}
    required|={'callers/'+n for n in ready['callers']};fp.require(required<=set(ready['board_files']),'Missing required input binding');assets={}
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(f.is_file() and fp.sha256(f)==h,'Changed study input:'+n);assets[str(f)]=h
    reuse=fp.read(study/'REUSED_REFERENCE.json');fp.require(reuse==plan['reused_reference'],'Reuse identity changed')
    for n,h in {**reuse['source_board_files'],**plan['assets_sha256']}.items():fp.require(fp.sha256(Path(n))==h,'Changed referenced asset:'+n);assets[n]=h
    source=Path(reuse['source_study_on_board'])
    api=fp.read(source/'evidence_measurement/map_reference/canonical/report_api.json')
    fp.require(api['action_count']==37 and api['report_sha256']==reuse['map_report_sha256'],'Wrong source mapping report')
    rows=[v for v in api['records'] if v['nvtx_layer'].startswith(PREFIX)];fp.require(rows==[mapped],'Reused mapping row changed')
    fp.require(fp.sha256(source/'evidence_measurement/map_reference/report.ncu-rep')==reuse['map_report_sha256'],'Source report changed')
    old=fp.read(source/'NATIVE_BASELINE_COMPLETE.json');case=plan['diagnostic_cases']['reference']
    fp.require(case==reuse['engine'] and case['engine_sha256']==old['results']['neighborhood']['engine']['sha256'] and fp.sha256(Path(case['engine']))==case['engine_sha256'],'Wrong qualified Engine')
    fp.require(case['inputs_sha256']=={'images':fp.sha256(Path(case['input_directory'])/'images.bin')} and case['output_sha256']=={'out':old['results']['neighborhood']['exports']['real']['output_sha256']},'Changed real input/output')
    inventory=fp.read(source/'evidence_measurement/metric_inventory.json');fp.require(inventory['requested']==plan['metrics'],'Requested metric inventory differs')
    expected=fp.read(study/'expected_target.json');fp.require(expected['TacticName']==plan['reference_TacticName'] and '[ONNX Layer: '+NODE+']' in expected['Metadata'],'Wrong original target')
    for n,h in fp.read(study/'original_runner_identity.json')['source_sha256'].items():
        f=study.parents[1]/n;fp.require(fp.sha256(f)==h,'Original core changed:'+n);assets[str(f)]=h
    parent=fp.read(study/'selected_parent.json');fp.require(fp.sha256(Path(parent['engine_path_on_board']))==parent['engine_sha256'],'Parent Engine changed');assets[parent['engine_path_on_board']]=parent['engine_sha256']
    runner=Path(plan['runner']);fp.require(os.access(runner,os.X_OK),'Checker is not executable');q=subprocess.run([str(runner)],capture_output=True,text=True,timeout=10);fp.require(q.returncode==1 and 'Usage: check_concat' in q.stderr,'Actual checker startup failed')
    prop=fp.read(study/'board_property_probe.json');fp.require(fp.sha256(Path(prop['path']))==prop['sha256'] and json.loads(subprocess.check_output([prop['path']],text=True))==prop['accepted_properties'],'Device changed');assets[prop['path']]=prop['sha256']
    fp.require(all(os.environ.get(k)=='4' for k in THREADS) and os.environ.get('LD_PRELOAD')==plan['LD_PRELOAD'],'Changed environment')
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=[v.decode() for v in f.read_bytes().split(b'\0') if v]
        except (OSError,UnicodeDecodeError):continue
        fp.require(not args or Path(args[0]).name not in ['ncu','trtexec','p3_cache_builder','check_cv2','optimization_runner','nsys'],'Other GPU work active')
    fp.require(not (study/'evidence_measurement').exists(),'Already started;inspect,do not repeat')
    return plan,assets

def collect(study):
    plan,assets=preflight(study);subprocess.run(['sudo','-n','true'],check=True)
    root=study/'evidence_measurement';root.mkdir(exist_ok=False);fp.write_json(root/'plan.json',plan);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy())
    stop=threading.Event();auth=[]
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    keeper=threading.Thread(target=keep,daemon=True);keeper.start()
    try:
        print('model0 only missing first-Conv38 metrics/SASS;qualified map/Profile reused.',flush=True)
        target=plan['targets'][0];mapped=reused_mapping(plan)
        result=counter.capture(root,study,plan,'reference',target['id'],plan['metrics'],kernel=mapped['kernel_name'],selector=target['selector'],mapped=mapped)
        result['source_mapping_action_id']=mapped['id'];fp.write_json(root/'summary.json',dict(status='missing_model0_target_evidence_collected',cases={target['id']:result},candidate_selected=False))
    finally:
        stop.set();keeper.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
    audit(root,root/'review')

def audit(raw,out):
    manifest=fp.read(raw/'artifact_sha256.json')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'Raw changed:'+n)
    plan=fp.read(raw/'plan.json');validate_plan(plan);mapped=reused_mapping(plan);summary=fp.read(raw/'summary.json')
    fp.require(summary['status']=='missing_model0_target_evidence_collected' and list(summary['cases'])==['reference_first_conv'],'Wrong missing-only capture')
    fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json') and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json') and not fp.read(raw/'monitor_auth_errors.json'),'Asset/policy/auth changed')
    name='reference_first_conv';case=summary['cases'][name];d=raw/name;execution=fp.read(d/'execution.json');fp.require(execution['returncode']==0,'Target failed')
    fp.require(not fp.read(d/'leftover_cleanup.json') and not (d/'monitor_errors.txt').read_text().strip(),'Leftover/monitor error')
    spec=plan['targets'][0]['selector'];expected=counter.command(Path(plan['binary']),Path(plan['runner']),Path(plan['study_on_board'])/'ncu_launchers'/(name+'.sh'),Path(plan['study_on_board'])/'evidence_measurement'/name,plan['metrics'],False,spec['expected_kernel'],spec['nvtx_filter'])
    fp.require(fp.read(d/'command.json')==expected,'Changed exact target command')
    api=fp.read(d/'canonical/report_api.json');fp.require(api['records']==case['records'] and api['action_count']==case['action_count']==1 and not api['missing_requested_metrics'] and api['report_sha256']==case['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Actual report payload mismatch')
    counter.verify_target(case['records'][0],spec,mapped)
    for row in api['records']:
        for key in plan['metrics']:
            value=row['metrics'][key]['value'];fp.require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>=0,'Invalid metric:'+key)
        fp.require(row['metrics']['launch__sm_count']['value']==8,'Wrong device')
    fp.require(counter.replay_audit(d,plan['diagnostic_cases']['reference']['output_sha256'])==case['replays'],'Replay work/output changed')
    fp.require(case['source_mapping_action_id']==mapped['id'] and case['sass']==counter.review_sass(d,mapped['kernel_name']),'SASS/source mapping identity differs')
    actual=fp.diagnostic_resources(d,execution);fp.require(actual['telemetry']==case['telemetry'],'Diagnostic resource mismatch')
    for key in ['rss_mib','observed_lifetime_hwm_mib']:fp.require(actual[key]==case['wrapper_process'][key],'Wrapper memory differs')
    for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(actual['telemetry']['metrics'][key]['count']>0,'Missing resource:'+key)
    mode=fp.read_power_mode(d/'power_before.txt');fp.require(mode==fp.read_power_mode(d/'power_after.txt')==case['power_mode'] and mode['id']==1 and mode['name']=='25W','Power mode changed')
    out.mkdir(exist_ok=False);fp.write_json(out/'summary.json',dict(status='model0_missing_target38_sass_raw_audited',scope=SCOPE,raw_files_verified=len(manifest),totals=dict(reports=1,target_actions=1,replay_processes=len(case['replays']),requested_metrics=38,new_Profile=0,new_mapping=0,new_native_build=0),source_summary_sha256=fp.sha256(raw/'summary.json'),candidate_selected=False,formal_capacity_claim_allowed=False,hardware_efficiency_proven=False))
    (out/'EVIDENCE_RAW_AUDITED.txt').write_text('Only missing first-Conv target evidence audited;qualified mapping/Profile reused;no candidate/capacity claim.\n');print('model0 missing target evidence audited.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path);parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--result',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.result:audit(args.result.resolve(),args.output.resolve())
    elif args.preflight_only:
        _,assets=preflight(args.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True)))
    else:collect(args.study.resolve())
