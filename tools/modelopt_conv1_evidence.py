#!/usr/bin/env python3
"""Missing model.1 reference evidence only; reuse qualified monitoring/NCU APIs."""
from pathlib import Path
import argparse,hashlib,json,math,os,re,subprocess,threading
import fp16_engine_profile as fp
import modelopt_input_pack_local as sampling
import modelopt_conv3_counters as counter
from modelopt_capacity_collect import policy

SCOPE='current_copy4_model1_original18Conv_C1_reference_evidence_not_capacity'
LAYER='model.1.conv.weight'
NODE='/model.1/conv/Conv'
NVTX=r'regex:.*@model\.1\.conv\.weight.*/'
THREADS=['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']

def layers_identity(layers):
    # trtexec and the native checker use different JSON whitespace/envelopes.
    return hashlib.sha256(json.dumps(layers,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def select(records,selector):
    rows=[x for x in records if x['nvtx_layer'].startswith(LAYER)]
    fp.require(len(rows)==1,'Current model1 mapping must be unique')
    row=rows[0]
    fp.require(NODE in row['nvtx_layer'] and row['kernel_name']==selector['expected_kernel'],'Wrong model1 layer/function')
    fp.require(selector['nvtx_filter']==NVTX and any('ConcatDiagnostic' in x['ranges'] for x in row['nvtx_domains']),'Wrong model1 diagnostic range')
    return row

def profile_command(study,plan):
    d=study/'evidence_measurement/profile_reference'
    return ['/usr/bin/timeout','--signal=TERM','--kill-after=10s','120s','/usr/bin/trtexec',
            '--loadEngine='+plan['diagnostic_cases']['reference']['engine'],
            '--loadInputs=images:'+str(study/'real_neighborhood/images.bin'),
            '--noDataTransfers','--infStreams=1','--warmUp=2000','--duration=0',
            '--iterations=100','--avgRuns=100','--percentile=50,95,99',
            '--exportTimes='+str(d/'times.json'),'--dumpProfile','--separateProfileRun',
            '--exportProfile='+str(d/'profile.json'),'--dumpLayerInfo','--exportLayerInfo='+str(d/'layers.json')]

def validate_plan(plan):
    fp.require(plan['scope']==SCOPE and plan['C1_primary'] and not plan['candidate_selected'],'Changed evidence-only scope')
    fp.require(len(plan['metrics'])==len(set(plan['metrics']))==38 and plan['metrics'][30:]==counter.EXTRA_METRICS,'Changed hardware evidence set')
    fp.require(list(plan['diagnostic_cases'])==['reference'] and len(plan['targets'])==1,'Reference only')
    target=plan['targets'][0]
    fp.require(target['id']=='reference_tensor_schedule' and target['label']=='reference' and target['selector']['nvtx_filter']==NVTX,'Changed bounded target')
    fp.require(target['selector']['expected_kernel']==plan['reference_TacticName']+'_execute_kernel_trt','Wrong current parent function')
    fp.require(len(plan['libraries'])==5 and plan['LD_PRELOAD']==':'.join(x['path'] for x in plan['libraries'].values()),'Changed libraries/order')
    case=plan['diagnostic_cases']['reference']
    fp.require(case['input_directory']==str(Path(plan['study_on_board'])/'real_neighborhood') and set(case['inputs_sha256'])=={'images'} and set(case['output_sha256'])=={'out'},'Wrong native fixture')
    fp.require(case['meta']['diagnostic'] and case['meta']['formal_batches']==1 and case['meta']['warm_batches']>=50 and case['meta']['warm_RAW_seconds']>=2,'Unbounded diagnostic entry')
    fp.require(case['meta']['output_bytes']==39321600,'Wrong full consumer output')

def preflight(study):
    ready=fp.read(study/'EVIDENCE_READY.json');plan=fp.read(study/'ncu_plan.json');validate_plan(plan)
    required={'ncu_plan.json','NATIVE_BASELINE_COMPLETE.json','native_review.json','original_runner_identity.json','selected_parent.json','board_property_probe.json','diagnostic/summary.json','expected_Conv.json','real_neighborhood/images.bin'}
    required|={'callers/'+n for n in ready['callers']}
    fp.require(required<=set(ready['board_files']),'Missing required input from binding');assets={}
    for name,h in ready['board_files'].items():
        path=fp.local_path(study,name);fp.require(path.is_file() and fp.sha256(path)==h,'Changed evidence input:'+name);assets[str(path)]=h
    review=fp.read(study/'native_review.json')
    fp.require(review['current_parent_all18Conv_match'] and review['generated_real_target_and_neighborhood_byteexact'] and not review['candidate_selected'],'Reference numerical/identity qualification missing')
    case=plan['diagnostic_cases']['reference'];native=fp.read(study/'NATIVE_BASELINE_COMPLETE.json')
    fp.require(case['engine']==str(study/'reference_locked/model.engine') and case['engine_sha256']==native['results']['neighborhood']['engine']['sha256'] and plan['assets_sha256'].get(case['engine'])==case['engine_sha256'],'Wrong qualified reference Engine')
    fp.require(case['inputs_sha256']=={'images':fp.sha256(study/'real_neighborhood/images.bin')} and case['output_sha256']=={'out':native['results']['neighborhood']['exports']['real']['output_sha256']},'Changed real input/output binding')
    for name,h in fp.read(study/'original_runner_identity.json')['source_sha256'].items():
        path=study.parents[1]/name;fp.require(fp.sha256(path)==h,'Original core changed:'+name);assets[str(path)]=h
    for name,h in plan['assets_sha256'].items():fp.require(fp.sha256(Path(name))==h,'Changed installed asset:'+name);assets[name]=h
    parent=fp.read(study/'selected_parent.json');fp.require(fp.sha256(Path(parent['engine_path_on_board']))==parent['engine_sha256'],'Parent changed');assets[parent['engine_path_on_board']]=parent['engine_sha256']
    runner=Path(plan['runner']);fp.require(os.access(runner,os.X_OK),'Checker not executable');usage=subprocess.run([str(runner)],capture_output=True,text=True,timeout=10);fp.require(usage.returncode==1 and 'Usage: check_concat' in usage.stderr,'Real checker startup failed')
    prop=fp.read(study/'board_property_probe.json');fp.require(fp.sha256(Path(prop['path']))==prop['sha256'] and json.loads(subprocess.check_output([prop['path']],text=True))==prop['accepted_properties'],'Device changed');assets[prop['path']]=prop['sha256']
    fp.require(all(os.environ.get(k)=='4' for k in THREADS) and os.environ.get('LD_PRELOAD')==plan['LD_PRELOAD'],'Changed environment')
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:a=[v.decode() for v in f.read_bytes().split(b'\0') if v]
        except (OSError,UnicodeDecodeError):continue
        fp.require(not a or Path(a[0]).name not in ['trtexec','p3_cache_builder','check_cv2','optimization_runner','ncu','nsys'],'Other GPU work active')
    fp.require(not (study/'evidence_measurement').exists(),'Already started; inspect, do not repeat')
    return plan,assets

def collect(study):
    plan,assets=preflight(study);subprocess.run(['sudo','-n','true'],check=True)
    root=study/'evidence_measurement';root.mkdir(exist_ok=False)
    fp.write_json(root/'plan.json',plan);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy())
    stop=threading.Event();auth=[];cases={}
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    thread=threading.Thread(target=keep,daemon=True);thread.start()
    try:
        print('model1 current-parent separate complete18Conv Profile; no capacity timing.',flush=True)
        sampling.monitored_local(profile_command(study,plan),root/'profile_reference')
        fp.require(not auth,'Authentication expired')
        cmd=['sudo','-n',plan['binary'],'--query-metrics','--devices','0','--query-metrics-mode','all'];fp.write_json(root/'query_command.json',cmd)
        with (root/'metric_query.log').open('x') as out,(root/'metric_query.stderr').open('x') as err:q=subprocess.run(cmd,stdout=out,stderr=err,timeout=60)
        text=(root/'metric_query.log').read_text()+(root/'metric_query.stderr').read_text();fp.require(q.returncode==0 and '==ERROR==' not in text,'Actual device query failed')
        available=set(re.findall(r'^([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+)\s',text,re.M));fp.require(set(plan['metrics'])<=available,'Missing requested metrics')
        fp.write_json(root/'metric_inventory.json',dict(available_count=len(available),requested=plan['metrics'],direct_DRAM_counters=False))
        print('model1 reference one-batch mapping.',flush=True)
        mapping=counter.capture(root,study,plan,'reference','map_reference',['gpu__time_duration.sum'],True)
        target=plan['targets'][0];mapped=select(mapping['records'],target['selector']);cases['map_reference']=mapping
        fp.require(not auth,'Authentication expired');print('model1 reference38 metrics and complete SASS.',flush=True)
        result=counter.capture(root,study,plan,'reference',target['id'],plan['metrics'],kernel=mapped['kernel_name'],selector=target['selector'],mapped=mapped)
        result['source_mapping_action_id']=mapped['id'];cases[target['id']]=result
        fp.write_json(root/'summary.json',dict(status='model1_reference_evidence_collected',cases=cases,candidate_selected=False))
    finally:
        stop.set();thread.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
    audit(root,root/'review')

def audit(raw,out):
    manifest=fp.read(raw/'artifact_sha256.json')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'Raw changed:'+n)
    plan=fp.read(raw/'plan.json');validate_plan(plan);summary=fp.read(raw/'summary.json')
    fp.require(summary['status']=='model1_reference_evidence_collected' and list(summary['cases'])==['map_reference','reference_tensor_schedule'],'Missing reference evidence')
    fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json') and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json') and not fp.read(raw/'monitor_auth_errors.json'),'Assets/policy/auth changed')
    d=raw/'profile_reference';e=fp.read(d/'execution.json');fp.require(e['returncode']==0 and fp.read(d/'command.json')==profile_command(Path(plan['study_on_board']),plan),'Wrong Profile execution')
    log=(d/'run.log').read_text();fp.require('&&&& PASSED TensorRT.trtexec' in log and 'Using values loaded from '+plan['diagnostic_cases']['reference']['input_directory']+'/images.bin for input images' in log and 'Using random values for input images' not in log,'Wrong Profile input')
    fp.require(not (d/'monitor_errors.txt').read_text().strip(),'Profile monitor error')
    resources=fp.diagnostic_resources(d,e);mode=fp.read_power_mode(d/'power_before.txt');fp.require(mode==fp.read_power_mode(d/'power_after.txt') and mode['id']==1 and mode['name']=='25W','Profile power changed')
    ps=fp.read(d/'process_samples.json');fp.require(ps and all(v['rss_mib']>0 and v['sampled_executable']=='/usr/bin/trtexec' for v in ps),'Wrong Profile RSS')
    fp.require(layers_identity(fp.read(d/'layers.json')['Layers'])==plan['qualified_profile_layers_sha256'],'Profile current-parent layer identity changed')
    for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:
        fp.require(resources['telemetry']['metrics'][key]['count']>0,'Missing Profile resource:'+key)
    profile=fp.profile_layers(fp.read(d/'profile.json'),fp.read(d/'layers.json'));last=e['exit_unix_ns'];totals=dict(reports=0,mapping_actions=0,target_actions=0,replay_processes=0,requested_target_metrics=0)
    for name,case in summary['cases'].items():
        d=raw/name;e=fp.read(d/'execution.json');fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlapping diagnostic');last=e['exit_unix_ns']
        fp.require(not fp.read(d/'leftover_cleanup.json') and not (d/'monitor_errors.txt').read_text().strip(),'Leftover/monitor error')
        command=fp.read(d/'command.json');mapping=name=='map_reference';spec=plan['targets'][0];selector=spec['selector']
        fp.require(command==counter.command(Path(plan['binary']),Path(plan['runner']),Path(plan['study_on_board'])/'ncu_launchers'/(name+'.sh'),Path(plan['study_on_board'])/'evidence_measurement'/name,['gpu__time_duration.sum'] if mapping else plan['metrics'],mapping,None if mapping else selector['expected_kernel'],None if mapping else selector['nvtx_filter']),'Changed exact diagnostic command')
        api=fp.read(d/'canonical/report_api.json');fp.require(api['records']==case['records'] and api['action_count']==case['action_count'] and not api['missing_requested_metrics'] and api['report_sha256']==case['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Actual payload mismatch')
        fp.require(0<api['action_count']<=64 if mapping else api['action_count']==1,'Wrong capture count')
        needed=['gpu__time_duration.sum'] if mapping else plan['metrics']
        for row in api['records']:
            fp.require(any('ConcatDiagnostic' in x['ranges'] for x in row['nvtx_domains']) and not row['missing_requested_metrics'],'Wrong range/missing payload')
            for key in needed:
                value=row['metrics'][key]['value'];fp.require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>=0,'Invalid metric')
            fp.require(row['metrics']['launch__sm_count']['value']==8,'Wrong GPU')
        fp.require(counter.replay_audit(d,plan['diagnostic_cases']['reference']['output_sha256'])==case['replays'],'Changed replay list/output')
        actual=fp.diagnostic_resources(d,e);fp.require(actual['telemetry']==case['telemetry'],'Diagnostic resources changed')
        for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:
            fp.require(actual['telemetry']['metrics'][key]['count']>0,'Missing diagnostic resource:'+key)
        for k in ['rss_mib','observed_lifetime_hwm_mib']:fp.require(actual[k]==case['wrapper_process'][k],'Wrapper RSS differs')
        power=fp.read_power_mode(d/'power_before.txt');fp.require(power==fp.read_power_mode(d/'power_after.txt')==case['power_mode']==mode,'Diagnostic power changed')
        totals['reports']+=1;totals['replay_processes']+=len(case['replays']);totals['mapping_actions' if mapping else 'target_actions']+=case['action_count']
        if not mapping:
            match=select(summary['cases']['map_reference']['records'],selector);counter.verify_target(case['records'][0],selector,match)
            fp.require(case['source_mapping_action_id']==match['id'] and case['sass']==counter.review_sass(d,match['kernel_name']),'SASS/action identity differs');totals['requested_target_metrics']+=len(needed)
    fp.require(totals['reports']==2 and totals['target_actions']==1 and totals['requested_target_metrics']==38,'Wrong totals')
    out.mkdir(exist_ok=False)
    fp.write_json(out/'summary.json',dict(status='reference_profile_map38_sass_raw_audited',scope=SCOPE,raw_files_verified=len(manifest),totals=totals,profile=profile,profile_resources=resources,power_mode=mode,source_summary_sha256=fp.sha256(raw/'summary.json'),candidate_selected=False,formal_capacity_claim_allowed=False,hardware_efficiency_proven=False))
    (out/'EVIDENCE_RAW_AUDITED.txt').write_text('Reference-only Profile and bounded hardware evidence audited; no candidate, capacity or high-efficiency conclusion.\n')
    print('model1 reference evidence audited.',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--result',type=Path);a.add_argument('--output',type=Path);x=a.parse_args()
    if x.result:audit(x.result.resolve(),x.output.resolve())
    elif x.preflight_only:
        _,assets=preflight(x.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True)))
    else:collect(x.study.resolve())
