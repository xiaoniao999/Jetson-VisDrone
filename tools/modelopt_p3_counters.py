#!/usr/bin/env python3
"""Bounded P3 layout-copy hardware diagnostics, separate from local timing."""
from pathlib import Path
import argparse,json,math,os,re,shutil,subprocess,sys,threading,time
import fp16_engine_profile as fp
from modelopt_capacity_collect import monitored,policy
from modelopt_p3_local import preflight

SCOPE='single_batch_p3_layout_copy_hardware_not_capacity'


def own_runner(args,runner,case):
    return len(args)==5 and args[0]==str(runner) and args[4]=='--diagnostic' and Path(args[3]).resolve().is_relative_to((case/'passes').resolve())


def cleanup(runner,case):
    killed=[]
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=[x.decode() for x in f.read_bytes().split(b'\0') if x]
        except (OSError,UnicodeDecodeError):continue
        if not own_runner(args,runner,case):continue
        record=dict(pid=int(f.parent.name),args=args);killed.append(record)
        for sig in ['-TERM','-KILL']:
            try:current=[x.decode() for x in f.read_bytes().split(b'\0') if x]
            except (OSError,UnicodeDecodeError):break
            if not own_runner(current,runner,case):break
            q=subprocess.run(['sudo','-n','/bin/kill',sig,f.parent.name],capture_output=True,text=True);record[sig]=q.returncode
            if sig=='-TERM':
                deadline=time.monotonic()+3
                while f.exists() and time.monotonic()<deadline:time.sleep(.1)
    return killed


def command(ncu,runner,launcher,case,metrics,mapping,kernel=None):
    cmd=['sudo','-n','/usr/bin/env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','MKL_NUM_THREADS=4','OPENCV_FOR_THREADS_NUM=4','LC_ALL=C',
         '/usr/bin/timeout','--signal=TERM','--kill-after=10s','240s',str(ncu),'--config-file','off',
         '--target-processes','all','--target-processes-filter',runner.name,'--devices','0',
         '--replay-mode','application','--app-replay-mode','strict','--app-replay-match','grid',
         '--clock-control','none','--pipeline-boost-state','dynamic','--cache-control','none','--profile-from-start','on',
         '--launch-count','64' if mapping else '1','--section','LaunchStats','--nvtx','--nvtx-include','P3Diagnostic/',
         '--kernel-name-base','demangled','--rename-kernels','off','--import-sass','off',
         '--export',str(case/'report'),'--metrics',','.join(metrics)]
    if kernel:cmd+=['--kernel-name','regex:^'+re.escape(kernel)+'$']
    return cmd+['/bin/bash',str(launcher)]


def selected_mapping(records,selector):
    matches=[v for v in records if (selector.get('kernel_contains','') in v['kernel_name']) and
             (selector.get('layer_contains','') in v['nvtx_layer'])]
    fp.require(len(matches)==1,'Target mapping not unique: '+str(selector))
    row=matches[0];fp.require(any('P3Diagnostic' in d['ranges'] for d in row['nvtx_domains']),'Outside diagnostic range')
    fp.require(sum(v['kernel_name']==row['kernel_name'] for v in records)==1,
               'Function filter would select multiple layers; require a separately qualified range filter')
    return row


def software_metrics(action):
    numeric=[];metadata={}
    for name in action.metric_names():
        if not (name.startswith('launch__') or name.startswith('device__attribute_')):continue
        metric=action.metric_by_name(name)
        if metric is None or not metric.has_value():
            metadata[name]=dict(status='unavailable');continue
        value=metric.value()
        if not isinstance(value,bool) and isinstance(value,(int,float)) and math.isfinite(value) and value>=0:
            numeric.append(name)
        else:
            metadata[name]=dict(status='separate_non_numeric_or_out_of_numeric_domain_metadata',value=str(value),value_type=type(value).__name__,unit=metric.unit())
    return numeric,metadata


def export_api(report,out,module_dir,metrics):
    sys.path.insert(0,str(module_dir));import ncu_report
    from export_ncu_report import export
    obj=ncu_report.load_report(str(report));fp.require(obj.num_ranges()==1 and obj.range_by_idx(0).num_actions()>0,'Empty report')
    action=obj.range_by_idx(0).action_by_idx(0)
    names,metadata=software_metrics(action)
    export(report,out,module_dir,list(dict.fromkeys(metrics+names)))
    fp.write_json(out/'software_metadata.json',dict(scope='Non-numeric/unavailable software attributes preserved separately; requested hardware metrics remain strict numeric payloads.',attributes=metadata))


def replay_audit(case,expected):
    sessions=sorted((case/'passes').glob('pass.*'));fp.require(sessions,'No application replay evidence')
    records=[]
    for d in sessions:
        x=fp.read(d/'stdout.json');fp.require(x['diagnostic'] and x['formal_batches']==1 and x['warm_batches']>=50 and x['warm_RAW_seconds']>=2,'Wrong replay batch/warmup')
        fp.require(set(expected)=={'cls','reg','neck'},'Wrong three replay outputs');fp.require(all(fp.sha256(d/('out.'+name+'.bin'))==digest for name,digest in expected.items()),'Replay output differs');records.append(str(d.relative_to(case)))
    return records


def capture(root,study,plan,label,name,metrics,mapping=False,kernel=None):
    d=root/name;runner=Path(plan['runner']);ncu=Path(plan['binary']);launcher=study/'ncu_launchers'/(name+'.sh')
    fp.require(launcher.is_file(),'Missing prebound launcher');cmd=command(ncu,runner,launcher,d,metrics,mapping,kernel)
    try:monitored(cmd,d)
    finally:
        if d.exists():
            fp.write_json(d/'leftover_cleanup.json',cleanup(runner,d));q=subprocess.run(['sudo','-n','chown','-R',f'{os.getuid()}:{os.getgid()}',str(d)],capture_output=True,text=True);fp.require(q.returncode==0,'Cannot normalize own artifacts')
    c=[sys.executable,str(Path(__file__)),'--export-report',str(d/'report.ncu-rep'),'--output',str(d/'canonical'),'--module-dir',str(ncu.parent/'extras/python'),'--metrics',','.join(metrics)]
    fp.write_json(d/'export_command.json',c)
    with (d/'export.log').open('x') as out,(d/'export.stderr').open('x') as err:q=subprocess.run(c,stdout=out,stderr=err,timeout=90)
    fp.require(q.returncode==0,'Report API extraction failed');api=fp.read(d/'canonical/report_api.json');fp.require(api['report_sha256']==fp.sha256(d/'report.ncu-rep') and not api['missing_requested_metrics'],'Incomplete actual metric payload')
    fp.require(api['action_count']<=64 if mapping else api['action_count']==1,'Unexpected action count')
    for row in api['records']:
        fp.require(any('P3Diagnostic' in x['ranges'] for x in row['nvtx_domains']),'Captured warmup/outside batch')
        for metric in metrics:fp.require(metric in row['metrics'],'Missing metric:'+metric)
    if kernel:fp.require(api['records'][0]['kernel_name']==kernel,'Wrong actual function')
    replays=replay_audit(d,plan['diagnostic_cases'][label]['output_sha256']);e=fp.read(d/'execution.json');fp.require(e['returncode']==0,'NCU exit failed');power=fp.read_power_mode(d/'power_before.txt');fp.require(power==fp.read_power_mode(d/'power_after.txt') and power['id']==1 and '25W' in power['name'],'Power changed')
    fp.require(not (d/'monitor_errors.txt').read_text().strip(),'Monitoring failed');resources=fp.diagnostic_resources(d,e);t=resources['telemetry'];proc={k:resources[k] for k in ['rss_mib','observed_lifetime_hwm_mib']};proc['scope']='Independent diagnostic wrapper process; not target Runtime RSS.'
    for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(t['metrics'][key]['count']>0,'Missing diagnostic resource:'+key)
    result=dict(label=label,status='payload_audited',action_count=api['action_count'],records=api['records'],report_sha256=api['report_sha256'],replays=replays,telemetry=t,wrapper_process=proc,power_mode=power,scope='Independent C1 application-replay diagnostics. Whole-process resources include loading/warmup/replay; wrapper RSS is not target Runtime RSS. Not formal FPS, DRAM bandwidth or C2 contention.')
    fp.write_json(d/'payload_review.json',result);return result


def validate_counter_plan(plan):
    fp.require(plan['scope']==SCOPE and len(plan['metrics'])==len(set(plan['metrics']))==30,'Wrong P3 metric set')
    fp.require(list(plan['diagnostic_cases'])==['reference','packed'],'Wrong cases')
    fp.require([(x['id'],x['label']) for x in plan['targets']]==[('reference_memory_schedule','reference'),('packed_memory_schedule','packed')],'Wrong bounded targets')
    fp.require(plan['targets'][0]['selector']=={'layer_contains':'Reformatting CopyNode for Input Tensor 0 to model.23.cv3.0.0.0.conv.weight'} and plan['targets'][1]['selector']=={'kernel_contains':'visdrone_p3_layout::transposeC32ToHWC16'},'Wrong actual copy selectors')
    fp.require(plan['metrics'][:26]==plan['original_twenty_six_metrics'] and plan['metrics'][26:]==['l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum','l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum','l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum','l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum'],'Changed bank/transaction evidence')

def counter_preflight(study,*,after_local=False):
    identity,assets=preflight(study,after_local=after_local);plan=fp.read(study/'ncu_plan.json');validate_counter_plan(plan)
    for n,h in plan['assets_sha256'].items():fp.require(fp.sha256(Path(n))==h,'Hardware asset changed:'+n)
    for n in [plan['binary'],plan['runner']]:fp.require(os.access(n,os.X_OK),'Missing executable mode')
    fp.require(plan['runner']==identity['checker_path'] and plan['LD_PRELOAD']==identity['LD_PRELOAD'],'Wrong hardware runner/preload')
    for label,x in plan['diagnostic_cases'].items():
        e=identity['engines'][label];fp.require(x['engine']==e['path'] and x['engine_sha256']==e['sha256'],'Wrong diagnostic Engine')
        fp.require(x['input_directory']==str(study/'real_neighborhood') and x['inputs_sha256']=={name:fp.sha256(study/'real_neighborhood'/(name+'.bin')) for name in ['a','b']},'Wrong real inputs')
        fp.require(x['meta']['diagnostic'] and x['meta']['formal_batches']==1 and x['meta']['warm_batches']>=50 and x['meta']['warm_RAW_seconds']>=2 and x['meta']['output_bytes']==8140800,'Missing bounded diagnostic qualification')
        fp.require(x['output_sha256']=={name:fp.sha256(study/'qualified_outputs'/('real_'+label+'.'+name+'.bin')) for name in ['cls','reg','neck']},'Wrong diagnostic outputs')
    return plan,assets


def collect(study):
    plan,assets=counter_preflight(study,after_local=True);subprocess.run(['sudo','-n','true'],check=True)
    root=study/'counter_measurement';root.mkdir(exist_ok=False);fp.write_json(root/'plan.json',plan);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy());stop=threading.Event();auth=[];completed={}
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    thread=threading.Thread(target=keep,daemon=True);thread.start()
    try:
        c=['sudo','-n',plan['binary'],'--query-metrics','--devices','0','--query-metrics-mode','all'];fp.write_json(root/'query_command.json',c)
        with (root/'metric_query.log').open('x') as out,(root/'metric_query.stderr').open('x') as err:q=subprocess.run(c,stdout=out,stderr=err,timeout=60)
        text=(root/'metric_query.log').read_text()+(root/'metric_query.stderr').read_text();fp.require(q.returncode==0 and '==ERROR==' not in text,'Actual privileged device metric query failed')
        available=set(re.findall(r'^([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+)\s',text,re.M));fp.require(set(plan['metrics'])<=available,'Actual target lacks requested metrics')
        fp.write_json(root/'metric_inventory.json',dict(source='Current privileged actual-device query',available_count=len(available),requested=plan['metrics'],unavailable_direct_DRAM=plan['unavailable_direct_DRAM']))
        for spec in plan['targets']:
            fp.require(not auth,'Authentication expired');label=spec['label'];print('P3 layout single-batch map '+label+'; logs retained.',flush=True)
            mapping=capture(root,study,plan,label,'map_'+label,['gpu__time_duration.sum'],True);fp.require(0<mapping['action_count']<=64,'Expected bounded full-neighborhood actual mapping')
            completed['map_'+label]=mapping;target=selected_mapping(mapping['records'],spec['selector'])
            print('P3 layout hardware payload '+label+'; logs retained.',flush=True)
            result=capture(root,study,plan,label,spec['id'],plan['metrics'],kernel=target['kernel_name']);result['source_mapping_action_id']=target['id'];completed[spec['id']]=result;fp.write_json(root/'progress.json',completed)
            # First mapping and all30 real metrics/identity/replays/resources pass before second target.
        fp.write_json(root/'summary.json',dict(status='all_selected_payloads_audited',scope=SCOPE,cases=completed,direct_DRAM_counters=False,formal_capacity_claim_allowed=False))
    finally:
        stop.set();thread.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
    fp.require(not auth and fp.read(root/'assets_before.json')==fp.read(root/'assets_after.json'),'Counter inputs/auth changed');fp.require(fp.read(root/'policy_before.json')==fp.read(root/'policy_after.json'),'Counter policy changed');audit(root,root/'review')

def audit(raw,out):
    manifest=fp.read(raw/'artifact_sha256.json')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'Counter raw changed:'+n)
    s=fp.read(raw/'summary.json');plan=fp.read(raw/'plan.json');validate_counter_plan(plan)
    names=['map_reference','reference_memory_schedule','map_packed','packed_memory_schedule']
    fp.require(s['status']=='all_selected_payloads_audited' and list(s['cases'])==names,'Missing/incorrect bounded cases')
    fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json') and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json') and not fp.read(raw/'monitor_auth_errors.json'),'Counter assets/policy/auth changed')
    totals=dict(reports=0,mapping_actions=0,target_actions=0,replay_processes=0,requested_target_metrics=0);last=0
    for name in names:
        d=raw/name;case=s['cases'][name];e=fp.read(d/'execution.json');fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlapping hardware process');last=e['exit_unix_ns']
        fp.require(not fp.read(d/'leftover_cleanup.json') and not (d/'monitor_errors.txt').read_text().strip(),'Cleanup/monitoring failure')
        c=fp.read(d/'command.json')
        for flag,value in [('--config-file','off'),('--replay-mode','application'),('--app-replay-mode','strict'),('--app-replay-match','grid'),('--clock-control','none'),('--pipeline-boost-state','dynamic'),('--cache-control','none'),('--nvtx-include','P3Diagnostic/')]:fp.require(c[c.index(flag)+1]==value,'Changed replay option')
        fp.require(c[c.index('--launch-count')+1]==('64' if name.startswith('map_') else '1'),'Unbounded launches')
        mode=fp.read_power_mode(d/'power_before.txt');fp.require(mode==fp.read_power_mode(d/'power_after.txt')==case['power_mode'] and mode['id']==1 and mode['name']=='25W','Hardware power mode changed')
        api=fp.read(d/'canonical/report_api.json');fp.require(api['records']==case['records'] and api['action_count']==case['action_count'] and (0<api['action_count']<=64 if name.startswith('map_') else api['action_count']==1) and not api['missing_requested_metrics'] and api['report_sha256']==case['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Actual report payload mismatch')
        needed=['gpu__time_duration.sum'] if name.startswith('map_') else plan['metrics']
        for row in case['records']:
            fp.require(not row['missing_requested_metrics'] and any('P3Diagnostic' in v['ranges'] for v in row['nvtx_domains']),'Wrong range/missing metrics')
            for key in needed:
                value=row['metrics'][key]['value'];fp.require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>=0,'Invalid metric payload')
            fp.require(row['metrics']['launch__sm_count']['value']==8,'Wrong device')
        sessions=sorted((d/'passes').glob('pass.*'));fp.require([str(x.relative_to(d)) for x in sessions]==case['replays'],'Wrong replay list')
        for folder in sessions:
            x=fp.read(folder/'stdout.json');fp.require(x['diagnostic'] and x['formal_batches']==1 and x['warm_batches']>=50 and x['warm_RAW_seconds']>=2,'Wrong replay work')
            fp.require(set(plan['diagnostic_cases'][case['label']]['output_sha256'])=={'cls','reg','neck'} and all(fp.sha256(folder/('out.'+outname+'.bin'))==digest for outname,digest in plan['diagnostic_cases'][case['label']]['output_sha256'].items()),'Replay output changed')
        actual=fp.diagnostic_resources(d,e);fp.require(actual['telemetry']==case['telemetry'],'Diagnostic resources differ')
        for key in ['rss_mib','observed_lifetime_hwm_mib']:fp.require(actual[key]==case['wrapper_process'][key],'Wrapper memory differs')
        totals['reports']+=1;totals['replay_processes']+=len(sessions);totals['mapping_actions' if name.startswith('map_') else 'target_actions']+=api['action_count']
        if name.startswith('map_'):continue
        totals['requested_target_metrics']+=len(needed);spec=next(x for x in plan['targets'] if x['id']==name)
        match=selected_mapping(s['cases']['map_'+spec['label']]['records'],spec['selector']);fp.require(case['records'][0]['kernel_name']==match['kernel_name'] and case['source_mapping_action_id']==match['id'],'Kernel identity does not match actual mapping')
    fp.require(totals['reports']==4 and 2<=totals['mapping_actions']<=128 and totals['target_actions']==2 and totals['requested_target_metrics']==60 and totals['replay_processes']>=4,'Wrong totals')
    out.mkdir(exist_ok=False);fp.write_json(out/'summary.json',dict(status='all_four_p3_cases_raw_replay_resource_audit_pass',scope=SCOPE,raw_files_verified=len(manifest),totals=totals,source_summary_sha256=fp.sha256(raw/'summary.json'),original_raw_manifest_sha256=fp.sha256(raw/'artifact_sha256.json'),binary_report_API_extracted_on_board=True,host_binary_API_reexport=False,direct_DRAM_counters=False,full_model_performance_qualified=False,high_hardware_efficiency_proven=False))
    (out/'COUNTER_RAW_AUDITED.txt').write_text('Four bounded mapping/metric cases independently audited; no capacity/high-efficiency claim.\n');print('P3 layout hardware raw/replay/resources audited.',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--export-report',type=Path);a.add_argument('--output',type=Path);a.add_argument('--module-dir',type=Path);a.add_argument('--metrics');a.add_argument('--result',type=Path);x=a.parse_args()
    if x.export_report:export_api(x.export_report.resolve(),x.output.resolve(),x.module_dir.resolve(),x.metrics.split(','))
    elif x.result:audit(x.result.resolve(),x.output.resolve())
    elif x.preflight_only:
        plan,assets=counter_preflight(x.study.resolve());print(json.dumps(dict(status='counter_preflight_pass',assets_verified=len(assets),hardware_cases=4,metrics=len(plan['metrics']),no_inference=True,no_sudo=True)))
    else:collect(x.study.resolve())
