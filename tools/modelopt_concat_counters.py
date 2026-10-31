#!/usr/bin/env python3
"""Bounded Concat/input-pack hardware diagnostics, separate from local timing."""
from pathlib import Path
import argparse,json,math,os,re,shutil,subprocess,sys,threading,time
import fp16_engine_profile as fp
from modelopt_capacity_collect import monitored,policy
from modelopt_concat_local import preflight

SCOPE='single_batch_concat_input_pack_hardware_evidence_not_capacity'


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
         '--launch-count','64' if mapping else '1','--section','LaunchStats','--nvtx','--nvtx-include','ConcatDiagnostic/',
         '--kernel-name-base','demangled','--rename-kernels','off','--import-sass','off',
         '--export',str(case/'report'),'--metrics',','.join(metrics)]
    if kernel:cmd+=['--kernel-name','regex:^'+re.escape(kernel)+'$']
    return cmd+['/bin/bash',str(launcher)]


def selected_mapping(records,selector):
    matches=[v for v in records if (selector.get('kernel_contains','') in v['kernel_name']) and
             (selector.get('layer_contains','') in v['nvtx_layer'])]
    fp.require(len(matches)==1,'Target mapping not unique: '+str(selector))
    row=matches[0];fp.require(any('ConcatDiagnostic' in d['ranges'] for d in row['nvtx_domains']),'Outside diagnostic range')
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
        fp.require(fp.sha256(d/'out.bin')==expected,'Replay output differs');records.append(str(d.relative_to(case)))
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
        fp.require(any('ConcatDiagnostic' in x['ranges'] for x in row['nvtx_domains']),'Captured warmup/outside batch')
        for metric in metrics:fp.require(metric in row['metrics'],'Missing metric:'+metric)
    if kernel:fp.require(api['records'][0]['kernel_name']==kernel,'Wrong actual function')
    replays=replay_audit(d,plan['diagnostic_cases'][label]['output_sha256']);e=fp.read(d/'execution.json');fp.require(e['returncode']==0,'NCU exit failed');power=fp.read_power_mode(d/'power_before.txt');fp.require(power==fp.read_power_mode(d/'power_after.txt') and power['id']==1 and '25W' in power['name'],'Power changed')
    fp.require(not (d/'monitor_errors.txt').read_text().strip(),'Monitoring failed');window={'start_unix_ns':e['launch_unix_ns'],'end_unix_ns':e['exit_unix_ns']};t,proc,_,_=fp.resource_stats(d,window)
    for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(t['metrics'][key]['count']>0,'Missing diagnostic resource:'+key)
    result=dict(label=label,status='payload_audited',action_count=api['action_count'],records=api['records'],report_sha256=api['report_sha256'],replays=replays,telemetry=t,wrapper_process=proc,power_mode=power,scope='Independent C1 application-replay diagnostics. Whole-process resources include loading/warmup/replay; wrapper RSS is not target Runtime RSS. Not formal FPS, DRAM bandwidth or C2 contention.')
    fp.write_json(d/'payload_review.json',result);return result


def collect(study):
    _,assets=preflight(study);plan=fp.read(study/'ncu_plan.json');fp.require(plan['scope']==SCOPE,'Wrong counter plan')
    fp.require((study/'local_measurement/review/LOCAL_RAW_AUDITED.txt').is_file(),'Local timing audit required first')
    for n,h in plan['assets_sha256'].items():fp.require(fp.sha256(Path(n))==h,'Changed diagnostic asset:'+n)
    root=study/'counter_measurement';root.mkdir(exist_ok=False);fp.write_json(root/'plan.json',plan);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy());stop=threading.Event();auth=[];completed={}
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    thread=threading.Thread(target=keep,daemon=True);thread.start()
    try:
        c=['sudo','-n',plan['binary'],'--query-metrics','--devices','0','--query-metrics-mode','all'];fp.write_json(root/'query_command.json',c)
        with (root/'metric_query.log').open('x') as out,(root/'metric_query.stderr').open('x') as err:q=subprocess.run(c,stdout=out,stderr=err,timeout=60)
        text=(root/'metric_query.log').read_text()+(root/'metric_query.stderr').read_text();fp.require(q.returncode==0 and '==ERROR==' not in text,'Privileged metric inventory failed')
        available=set(re.findall(r'^([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+)\s',text,re.M))
        fp.require(set(plan['metrics'])<=available,'Current target lacks required metrics');fp.write_json(root/'metric_inventory.json',dict(source='Actual privileged device query, no capability inferred from chip database alone',available_count=len(available),requested=plan['metrics'],unavailable_direct_DRAM=plan['unavailable_direct_DRAM']))
        fp.require(len(plan['targets'])==2 and plan['targets'][0]['label']=='input_pack' and plan['targets'][1]['label']=='packed','Changed bounded target set')
        def target_capture(spec):
            fp.require(not auth,'Sudo expired');mapping=completed['map_'+spec['label']];target=selected_mapping(mapping['records'],spec['selector']);print('Bounded hardware target '+spec['id']+'; logs retained.',flush=True)
            completed[spec['id']]=capture(root,study,plan,spec['label'],spec['id'],plan['metrics'],kernel=target['kernel_name'])
            completed[spec['id']]['source_mapping_action_id']=target['id'];fp.write_json(root/'progress.json',completed)
        for label in ['input_pack','reference','packed']:
            fp.require(not auth,'Sudo expired');print('Bounded hardware mapping '+label+'; logs retained.',flush=True)
            completed['map_'+label]=capture(root,study,plan,label,'map_'+label,['gpu__time_duration.sum'],True)
            if label=='input_pack':
                fp.require(completed['map_'+label]['action_count']==1,'Expected one input-pack kernel')
                # Validate one real complete metric payload before any other mapping/target.
                target_capture(plan['targets'][0])
        target_capture(plan['targets'][1])
        fp.write_json(root/'summary.json',dict(status='all_selected_payloads_audited',scope=SCOPE,cases=completed,direct_DRAM_counters=False,formal_capacity_claim_allowed=False))
    finally:
        stop.set();thread.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
    fp.require(not auth and fp.read(root/'assets_before.json')==fp.read(root/'assets_after.json'),'Counter inputs/auth changed');fp.require(fp.read(root/'policy_before.json')==fp.read(root/'policy_after.json'),'Counter policy changed');print('Bounded hardware payloads audited; assistant must interpret with local performance.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path);p.add_argument('--export-report',type=Path);p.add_argument('--output',type=Path);p.add_argument('--module-dir',type=Path);p.add_argument('--metrics');a=p.parse_args()
    if a.export_report:export_api(a.export_report.resolve(),a.output.resolve(),a.module_dir.resolve(),a.metrics.split(','))
    else:collect(a.study.resolve())
