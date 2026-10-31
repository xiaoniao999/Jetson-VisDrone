#!/usr/bin/env python3
"""Bounded model3 spatial reuse Tensor Core Tactic diagnostics, separate from local timing."""
from pathlib import Path
import argparse,collections,csv,io,json,math,os,re,shutil,subprocess,sys,threading,time
import fp16_engine_profile as fp
from modelopt_capacity_collect import monitored,policy
from modelopt_conv3_reuse_local import preflight

SCOPE='single_batch_model3_spatial_reuse_tensor_pipeline_not_capacity'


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


def command(ncu,runner,launcher,case,metrics,mapping,kernel=None,nvtx_filter=None):
    cmd=['sudo','-n','/usr/bin/env','OMP_NUM_THREADS=4','OPENBLAS_NUM_THREADS=4','MKL_NUM_THREADS=4','OPENCV_FOR_THREADS_NUM=4','LC_ALL=C',
         '/usr/bin/timeout','--signal=TERM','--kill-after=10s','240s',str(ncu),'--config-file','off',
         '--target-processes','all','--target-processes-filter',runner.name,'--devices','0',
         '--replay-mode','application','--app-replay-mode','strict','--app-replay-match','grid',
         '--clock-control','none','--pipeline-boost-state','dynamic','--cache-control','none','--profile-from-start','off',
         '--launch-count','64' if mapping else '1','--section','LaunchStats','--nvtx','--nvtx-include',nvtx_filter or 'ConcatDiagnostic/',
         '--kernel-name-base','demangled','--rename-kernels','off','--import-sass','off' if mapping else 'on',
         '--export',str(case/'report'),'--metrics',','.join(metrics)]
    if kernel:cmd+=['--kernel-name','regex:^'+re.escape(kernel)+'$']
    return cmd+['/bin/bash',str(launcher)]


TARGET_PREFIX='model.3.conv.weight'
NVTX_TARGET='regex:.*@model\\.3\\.conv\\.weight.*/'
EXTRA_METRICS=[
 'sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed',
 'sm__inst_executed_pipe_tensor_op_imma.sum',
 'sm__inst_executed_pipe_tensor_op_hmma.sum',
 'smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct',
 'smsp__warp_issue_stalled_barrier_per_warp_active.pct',
 'smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct',
 'smsp__warp_issue_stalled_wait_per_warp_active.pct',
 'smsp__warp_issue_stalled_not_selected_per_warp_active.pct']


def selected_mapping(records,selector):
    matches=[v for v in records if v['nvtx_layer'].startswith(selector['layer_prefix'])]
    fp.require(len(matches)==1,'Target layer mapping must be unique')
    row=matches[0]
    fp.require(row['kernel_name']==selector['expected_kernel'] if selector['expected_kernel'] else row['kernel_name'].startswith(selector['kernel_prefix']),'Actual target function differs')
    fp.require(('/model.3/conv/Conv' in row['nvtx_layer']) if selector['layer_prefix']==TARGET_PREFIX else row['nvtx_layer'].startswith('Model3SpatialReusePlugin'),'Wrong target layer')
    fp.require(any('ConcatDiagnostic' in d['ranges'] for d in row['nvtx_domains']),'Outside diagnostic range')
    # Same CUDA function is used by other Convs: layer scope + exact function are both required.
    fp.require(selector['nvtx_filter']==(NVTX_TARGET if selector['layer_prefix']==TARGET_PREFIX else 'regex:.*@Model3SpatialReusePlugin.*/'),'Unqualified layer filter')
    return row


def verify_target(record,selector,mapped):
    fp.require(record['nvtx_layer']==mapped['nvtx_layer'] and record['kernel_name']==mapped['kernel_name'] and (not selector['expected_kernel'] or record['kernel_name']==selector['expected_kernel']),'Target layer/function differs from actual mapping')
    fp.require(any('ConcatDiagnostic' in d['ranges'] for d in record['nvtx_domains']),'Target outside formal one-batch range')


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


SASS_OPS=r'(?:IMMA|HMMA|LDGSTS|LDG|STG|LDS|STS|LDC|DEPBAR|BAR|IADD3|IMAD|LOP3|LEA|SHF|SHL|SHR|MOV|S2R|ISETP|PLOP3|FADD|FMUL|FFMA|MUFU|F2I|I2F|I2I|PRMT|BRA|EXIT|NOP)(?:\.[A-Za-z0-9_]+)*'


def parse_sass(text,kernel):
    fp.require(kernel in text and 'Sass source is not available' not in text and '==ERROR==' not in text,'Missing/wrong SASS source')
    # Read the complete CSV instruction column, including uniform and PT predicates.
    # An opcode whitelist and a wrapped CLI table both lost valid rows previously.
    rows=list(csv.reader(io.StringIO(text)))
    fp.require(rows and rows[0]==['Kernel Name',kernel],'Expected exact unwrapped CSV Kernel Name')
    instructions=[]
    for row in rows:
        if not row or not re.fullmatch(r'0x[0-9a-fA-F]+',row[0].strip()):continue
        fp.require(len(row)>=2,'Missing instruction source')
        line=row[1].strip()
        match=re.match(r'(?:@!?U?P(?:\d+|T)\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Za-z0-9_]+)*)\b',line)
        fp.require(match is not None,'Unparsed actual instruction row')
        instructions.append(dict(address=row[0].strip(),opcode=match[1],text=line))
    fp.require(len(instructions)>=16 and any(v['opcode'].startswith('IMMA.') for v in instructions),'No actual Tensor Core SASS instructions')
    addresses=[int(v['address'],16) for v in instructions]
    fp.require(len(set(addresses))==len(addresses) and all(b-a==16 for a,b in zip(addresses,addresses[1:])),'Incomplete/noncontiguous SASS listing')
    counts={op:sum(v['opcode']==op for v in instructions) for op in sorted({v['opcode'] for v in instructions})}
    return dict(kernel=kernel,recognized_static_instructions=len(instructions),static_opcode_counts=counts,instructions=instructions,scope='Actual imported report SASS, static instruction listing, not dynamic execution counts or per-PC stall evidence. Vendor CUDA source unavailable; complete unparsed listing retained.')


def review_sass(case,kernel):
    q=fp.read(case/'sass_execution.json');fp.require(q['returncode']==0,'SASS export failed')
    result=parse_sass((case/'sass.stdout').read_text(),kernel)
    return dict(result,report_sha256=fp.sha256(case/'report.ncu-rep'),source_stdout_sha256=fp.sha256(case/'sass.stdout'),source_stderr_sha256=fp.sha256(case/'sass.stderr'))


def export_sass(ncu,case,kernel):
    c=[str(ncu),'--import',str(case/'report.ncu-rep'),'--page','source','--print-source','sass','--print-units','base','--metrics','smsp__inst_executed.sum','--csv'];fp.write_json(case/'sass_command.json',c)
    with (case/'sass.stdout').open('x') as out,(case/'sass.stderr').open('x') as err:q=subprocess.run(c,stdout=out,stderr=err,timeout=90)
    fp.write_json(case/'sass_execution.json',dict(returncode=q.returncode));result=review_sass(case,kernel);fp.write_json(case/'sass_review.json',result);return result


def replay_audit(case,expected):
    sessions=sorted((case/'passes').glob('pass.*'));fp.require(sessions,'No application replay evidence')
    records=[]
    for d in sessions:
        x=fp.read(d/'stdout.json');fp.require(x['diagnostic'] and x['formal_batches']==1 and x['warm_batches']>=50 and x['warm_RAW_seconds']>=2,'Wrong replay batch/warmup')
        fp.require(set(expected)=={'out'},'Wrong replay output');fp.require(all(fp.sha256(d/'out.bin')==digest for name,digest in expected.items()),'Replay output differs');records.append(str(d.relative_to(case)))
    return records


def capture(root,study,plan,label,name,metrics,mapping=False,kernel=None,selector=None,mapped=None):
    d=root/name;runner=Path(plan['runner']);ncu=Path(plan['binary']);launcher=study/'ncu_launchers'/(name+'.sh')
    fp.require(launcher.is_file(),'Missing prebound launcher');cmd=command(ncu,runner,launcher,d,metrics,mapping,kernel,None if mapping else selector['nvtx_filter'])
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
    if kernel:verify_target(api['records'][0],selector,mapped)
    sass=None if mapping else export_sass(ncu,d,api['records'][0]['kernel_name'])
    replays=replay_audit(d,plan['diagnostic_cases'][label]['output_sha256']);e=fp.read(d/'execution.json');fp.require(e['returncode']==0,'NCU exit failed');power=fp.read_power_mode(d/'power_before.txt');fp.require(power==fp.read_power_mode(d/'power_after.txt') and power['id']==1 and '25W' in power['name'],'Power changed')
    fp.require(not (d/'monitor_errors.txt').read_text().strip(),'Monitoring failed');resources=fp.diagnostic_resources(d,e);t=resources['telemetry'];proc={k:resources[k] for k in ['rss_mib','observed_lifetime_hwm_mib']};proc['scope']='Independent diagnostic wrapper process; not target Runtime RSS.'
    for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(t['metrics'][key]['count']>0,'Missing diagnostic resource:'+key)
    result=dict(label=label,status='payload_audited',action_count=api['action_count'],records=api['records'],report_sha256=api['report_sha256'],replays=replays,telemetry=t,wrapper_process=proc,power_mode=power,sass=sass,scope='Independent C1 application-replay diagnostics. Whole-process resources include loading/warmup/replay; wrapper RSS is not target Runtime RSS. Not formal FPS, DRAM bandwidth or C2 contention.')
    fp.write_json(d/'payload_review.json',result);return result


def validate_counter_plan(plan):
    fp.require(plan['scope']==SCOPE and len(plan['metrics'])==len(set(plan['metrics']))==38,'Wrong conv3 metric set')
    fp.require(list(plan['diagnostic_cases'])==['reference','packed'],'Wrong cases')
    fp.require([(x['id'],x['label']) for x in plan['targets']]==[('reference_tensor_schedule','reference'),('packed_tensor_schedule','packed')],'Wrong bounded targets')
    fp.require(plan['metrics'][:30]==plan['original_thirty_metrics'] and plan['metrics'][30:]==EXTRA_METRICS,'Changed memory/Tensor/pipeline evidence')
    for label,spec in zip(['reference','packed'],plan['targets']):
        fp.require(spec['selector']==dict(expected_kernel=plan['expected_kernels'][label],kernel_prefix=None if label=='reference' else 'spatial3::conv3SpatialReuse(',layer_prefix=TARGET_PREFIX if label=='reference' else 'Model3SpatialReusePlugin',nvtx_filter=NVTX_TARGET if label=='reference' else 'regex:.*@Model3SpatialReusePlugin.*/'),'Changed layer/function filter')
    fp.require(plan['protocol']['target_import_sass'] and plan['protocol']['first_actual_payload_gate_before_second_target'],'SASS/first-payload gate removed')


def counter_preflight(study,*,after_local=False):
    identity,assets=preflight(study,after_local=after_local);plan=fp.read(study/'ncu_plan.json');validate_counter_plan(plan)
    for n,h in plan['assets_sha256'].items():fp.require(fp.sha256(Path(n))==h,'Hardware asset changed:'+n)
    for n in [plan['binary'],plan['runner']]:fp.require(os.access(n,os.X_OK),'Missing executable mode')
    fp.require(plan['runner']==identity['checker_path'] and plan['LD_PRELOAD']==identity['LD_PRELOAD'],'Wrong hardware runner/preload')
    for label,x in plan['diagnostic_cases'].items():
        e=identity['engines'][label];fp.require(x['engine']==e['path'] and x['engine_sha256']==e['sha256'],'Wrong diagnostic Engine')
        fp.require(x['input_directory']==str(study/'real_neighborhood') and x['inputs_sha256']=={name:fp.sha256(study/'real_neighborhood'/(name+'.bin')) for name in ['images']},'Wrong real inputs')
        fp.require(x['meta']['diagnostic'] and x['meta']['formal_batches']==1 and x['meta']['warm_batches']>=50 and x['meta']['warm_RAW_seconds']>=2 and x['meta']['output_bytes']==19660800,'Missing bounded diagnostic qualification')
        fp.require(x['output_sha256']=={'out':fp.sha256(study/'plugin_v1/outputs'/('real_'+('reference' if label=='reference' else 'candidate')+'.bin'))},'Wrong diagnostic outputs')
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
            fp.require(not auth,'Authentication expired');label=spec['label'];print('model3 spatial reuse single-batch map '+label+'; logs retained.',flush=True)
            mapping=capture(root,study,plan,label,'map_'+label,['gpu__time_duration.sum'],True);fp.require(0<mapping['action_count']<=64,'Expected bounded full-neighborhood actual mapping')
            completed['map_'+label]=mapping;target=selected_mapping(mapping['records'],spec['selector'])
            print('model3 spatial reuse hardware payload '+label+'; logs retained.',flush=True)
            result=capture(root,study,plan,label,spec['id'],plan['metrics'],kernel=target['kernel_name'],selector=spec['selector'],mapped=target);result['source_mapping_action_id']=target['id'];completed[spec['id']]=result;fp.write_json(root/'progress.json',completed)
            # First mapping and all38 real metrics/identity/replays/resources pass before second target.
        fp.write_json(root/'summary.json',dict(status='all_selected_payloads_audited',scope=SCOPE,cases=completed,direct_DRAM_counters=False,formal_capacity_claim_allowed=False))
    finally:
        stop.set();thread.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
    fp.require(not auth and fp.read(root/'assets_before.json')==fp.read(root/'assets_after.json'),'Counter inputs/auth changed');fp.require(fp.read(root/'policy_before.json')==fp.read(root/'policy_after.json'),'Counter policy changed');audit(root,root/'review')

def audit(raw,out):
    manifest=fp.read(raw/'artifact_sha256.json')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'Counter raw changed:'+n)
    s=fp.read(raw/'summary.json');plan=fp.read(raw/'plan.json');validate_counter_plan(plan)
    names=['map_reference','reference_tensor_schedule','map_packed','packed_tensor_schedule']
    fp.require(s['status']=='all_selected_payloads_audited' and list(s['cases'])==names,'Missing/incorrect bounded cases')
    fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json') and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json') and not fp.read(raw/'monitor_auth_errors.json'),'Counter assets/policy/auth changed')
    totals=dict(reports=0,mapping_actions=0,target_actions=0,replay_processes=0,requested_target_metrics=0);last=0
    for name in names:
        d=raw/name;case=s['cases'][name];e=fp.read(d/'execution.json');fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlapping hardware process');last=e['exit_unix_ns']
        fp.require(not fp.read(d/'leftover_cleanup.json') and not (d/'monitor_errors.txt').read_text().strip(),'Cleanup/monitoring failure')
        c=fp.read(d/'command.json')
        for flag,value in [('--config-file','off'),('--replay-mode','application'),('--app-replay-mode','strict'),('--app-replay-match','grid'),('--clock-control','none'),('--pipeline-boost-state','dynamic'),('--cache-control','none'),('--profile-from-start','off')]:fp.require(c[c.index(flag)+1]==value,'Changed replay option')
        spec=None if name.startswith('map_') else next(x for x in plan['targets'] if x['id']==name)
        fp.require(c[c.index('--nvtx-include')+1]==('ConcatDiagnostic/' if spec is None else spec['selector']['nvtx_filter']),'Wrong qualified layer filter')
        fp.require(c[c.index('--import-sass')+1]==('off' if spec is None else 'on'),'Changed SASS import')
        if spec:fp.require(c[c.index('--kernel-name')+1]=='regex:^'+re.escape(case['records'][0]['kernel_name'])+'$','Changed exact function filter')
        fp.require(c[c.index('--launch-count')+1]==('64' if name.startswith('map_') else '1'),'Unbounded launches')
        mode=fp.read_power_mode(d/'power_before.txt');fp.require(mode==fp.read_power_mode(d/'power_after.txt')==case['power_mode'] and mode['id']==1 and mode['name']=='25W','Hardware power mode changed')
        api=fp.read(d/'canonical/report_api.json');fp.require(api['records']==case['records'] and api['action_count']==case['action_count'] and (0<api['action_count']<=64 if name.startswith('map_') else api['action_count']==1) and not api['missing_requested_metrics'] and api['report_sha256']==case['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Actual report payload mismatch')
        needed=['gpu__time_duration.sum'] if name.startswith('map_') else plan['metrics']
        for row in case['records']:
            fp.require(not row['missing_requested_metrics'] and any('ConcatDiagnostic' in v['ranges'] for v in row['nvtx_domains']),'Wrong range/missing metrics')
            for key in needed:
                value=row['metrics'][key]['value'];fp.require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>=0,'Invalid metric payload')
            fp.require(row['metrics']['launch__sm_count']['value']==8,'Wrong device')
        sessions=sorted((d/'passes').glob('pass.*'));fp.require([str(x.relative_to(d)) for x in sessions]==case['replays'],'Wrong replay list')
        for folder in sessions:
            x=fp.read(folder/'stdout.json');fp.require(x['diagnostic'] and x['formal_batches']==1 and x['warm_batches']>=50 and x['warm_RAW_seconds']>=2,'Wrong replay work')
            fp.require(set(plan['diagnostic_cases'][case['label']]['output_sha256'])=={'out'} and all(fp.sha256(folder/'out.bin')==digest for outname,digest in plan['diagnostic_cases'][case['label']]['output_sha256'].items()),'Replay output changed')
        actual=fp.diagnostic_resources(d,e);fp.require(actual['telemetry']==case['telemetry'],'Diagnostic resources differ')
        for key in ['rss_mib','observed_lifetime_hwm_mib']:fp.require(actual[key]==case['wrapper_process'][key],'Wrapper memory differs')
        totals['reports']+=1;totals['replay_processes']+=len(sessions);totals['mapping_actions' if name.startswith('map_') else 'target_actions']+=api['action_count']
        if name.startswith('map_'):continue
        totals['requested_target_metrics']+=len(needed);spec=next(x for x in plan['targets'] if x['id']==name)
        match=selected_mapping(s['cases']['map_'+spec['label']]['records'],spec['selector']);verify_target(case['records'][0],spec['selector'],match);fp.require(case['source_mapping_action_id']==match['id'],'Mapping action differs');fp.require(case['sass']==review_sass(d,match['kernel_name']),'SASS differs')
    fp.require(totals['reports']==4 and 2<=totals['mapping_actions']<=128 and totals['target_actions']==2 and totals['requested_target_metrics']==76 and totals['replay_processes']>=4,'Wrong totals')
    out.mkdir(exist_ok=False);fp.write_json(out/'summary.json',dict(status='all_four_conv3_spatial_cases_raw_replay_resource_sass_audit_pass',scope=SCOPE,raw_files_verified=len(manifest),totals=totals,source_summary_sha256=fp.sha256(raw/'summary.json'),original_raw_manifest_sha256=fp.sha256(raw/'artifact_sha256.json'),binary_report_API_extracted_on_board=True,host_binary_API_reexport=False,direct_DRAM_counters=False,full_model_performance_qualified=False,high_hardware_efficiency_proven=False))
    (out/'COUNTER_RAW_AUDITED.txt').write_text('Four bounded mapping/metric cases independently audited; no capacity/high-efficiency claim.\n');print('model3 spatial reuse hardware raw/replay/resources audited.',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--export-report',type=Path);a.add_argument('--output',type=Path);a.add_argument('--module-dir',type=Path);a.add_argument('--metrics');a.add_argument('--result',type=Path);x=a.parse_args()
    if x.export_report:export_api(x.export_report.resolve(),x.output.resolve(),x.module_dir.resolve(),x.metrics.split(','))
    elif x.result:audit(x.result.resolve(),x.output.resolve())
    elif x.preflight_only:
        plan,assets=counter_preflight(x.study.resolve());print(json.dumps(dict(status='counter_preflight_pass',assets_verified=len(assets),hardware_cases=4,metrics=len(plan['metrics']),no_inference=True,no_sudo=True)))
    else:collect(x.study.resolve())
