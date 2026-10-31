#!/usr/bin/env python3
"""Current accepted full Engine: one bounded map and DW/SiLU evidence only.

Uses the project's existing monitor, canonical NCU API exporter and replay audit.
Unlike Tensor-only studies, the SASS audit deliberately does not require IMMA.
"""
from pathlib import Path
import argparse,collections,csv,io,json,math,os,re,shlex,subprocess,sys,threading
import fp16_engine_profile as fp
import modelopt_conv3_counters as old
from modelopt_capacity_collect import monitored,policy

SCOPE='accepted_s2d_full_B4_C1_P3_DW_SiLU_evidence_not_capacity'
ENGINE='28c61090fec243982b9f056ad8b6ed00a5da473b9695d83d9472fd6fed5ec787'
THREADS=['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']

def launcher(p,name):
    case=Path(p['study_on_board'])/'evidence_measurement'/name
    return '\n'.join(['#!/usr/bin/env bash','set -euo pipefail','case='+shlex.quote(str(case)),
        'mkdir -p "$case/passes"','pass=$(mktemp -d "$case/passes/pass.XXXXXX")',
        'export LD_PRELOAD='+shlex.quote(p['LD_PRELOAD']),
        'exec '+shlex.join([p['runner'],p['engine']['path'],p['diagnostic_case']['input_directory']])+' "$pass/out.bin" --diagnostic > "$pass/stdout.json" 2> "$pass/stderr.log"',''])

def parse_sass(text,kernel):
    rows=list(csv.reader(io.StringIO(text)))
    fp.require(rows and rows[0]==['Kernel Name',kernel] and '==ERROR==' not in text,'Wrong/unavailable SASS')
    instructions=[]
    for row in rows:
        if not row or not re.fullmatch(r'0x[0-9a-fA-F]+',row[0].strip()):continue
        fp.require(len(row)>=2,'Missing instruction')
        line=row[1].strip();m=re.match(r'(?:@!?U?P(?:\d+|T)\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Za-z0-9_]+)*)\b',line)
        fp.require(m is not None,'Unparsed SASS row');instructions.append(dict(address=row[0].strip(),opcode=m[1],text=line))
    fp.require(len(instructions)>=8,'Missing actual SASS')
    pcs=[int(v['address'],16) for v in instructions]
    fp.require(len(set(pcs))==len(pcs) and all(b-a==16 for a,b in zip(pcs,pcs[1:])),'Incomplete SASS PCs')
    return dict(kernel=kernel,recognized_static_instructions=len(instructions),static_opcode_counts=dict(sorted(collections.Counter(v['opcode'] for v in instructions).items())),instructions=instructions,scope='Complete actual report static SASS; no forced Tensor Core assumption, dynamic count or per-PC cause claim.')

def review_sass(d,kernel):
    fp.require(fp.read(d/'sass_execution.json')['returncode']==0,'SASS export failed')
    return dict(parse_sass((d/'sass.stdout').read_text(),kernel),report_sha256=fp.sha256(d/'report.ncu-rep'),source_stdout_sha256=fp.sha256(d/'sass.stdout'),source_stderr_sha256=fp.sha256(d/'sass.stderr'))

def command(plan,study,name,metrics,mapped=None,spec=None):
    cmd=old.command(Path(plan['binary']),Path(plan['runner']),study/'ncu_launchers'/(name+'.sh'),study/'evidence_measurement'/name,metrics,mapped is None,None if mapped is None else mapped['kernel_name'],None if spec is None else spec['nvtx_filter'])
    cmd[cmd.index('--launch-count')+1]='1024' if mapped is None else '1'
    return cmd

def validate_plan(p):
    fp.require(p['scope']==SCOPE and p['C1_primary'] and not p['candidate_selected'],'Changed study')
    fp.require(p['engine']['sha256']==ENGINE and p['engine']['builder_level']==5 and p['engine']['batch']==4,'Wrong Engine')
    fp.require(p['metrics']==p['original_thirty_metrics']+old.EXTRA_METRICS and len(set(p['metrics']))==38,'Changed metric set')
    fp.require([x['id'] for x in p['targets']]==['native_depthwise','native_silu'],'Wrong targets')
    fp.require(p['targets'][0]['layer_name'].startswith('model.23.cv3.0.0.0.conv.weight + '),'Wrong DW')
    fp.require(p['targets'][1]['layer_name']=='__myl_CastMulTanhMulAddMulCast_myl312_0','Wrong SiLU')
    fp.require(p['targets'][0]['nvtx_filter']==r'regex:.*@model\.23\.cv3\.0\.0\.0\.conv\.weight.*/' and p['targets'][1]['nvtx_filter']==r'regex:.*@__myl_CastMulTanhMulAddMulCast_myl312_0/','Wrong NVTX layer filters')
    fp.require(p['LD_PRELOAD']==':'.join(x['path'] for x in p['libraries'].values()) and len(p['libraries'])==6,'Wrong preload')
    fp.require(p['no_new_Profile_or_Engine_or_capacity'] and p['original_full_scope_Conv_count']==10,'Scope/previous work changed')
    q=p['diagnostic_case'];m=q['meta']
    fp.require(m['diagnostic'] and m['formal_batches']==1 and m['warm_batches']>=50 and m['warm_RAW_seconds']>=2 and m['output_bytes']==2016000,'Unqualified diagnostic')
    fp.require(set(q['output_sha256'])=={'out'} and set(q['inputs_sha256'])=={'images'},'Wrong IO')
    fp.require(p['protocol']['mapping_max_launches']==1024 and p['protocol']['first_payload_gate_before_second'],'Unbounded/ungated captures')

def mapped_target(records,spec):
    matches=[r for r in records if r['nvtx_layer']==spec['layer_name']]
    fp.require(len(matches)==1,'Exact native layer must map to one actual kernel')
    row=matches[0]
    fp.require(any('ConcatDiagnostic' in d['ranges'] for d in row['nvtx_domains']),'Outside formal batch')
    if spec.get('expected_kernel'):fp.require(row['kernel_name']==spec['expected_kernel'],'Actual DW Tactic/kernel differs')
    return row

def target_identity(row,mapped,spec):
    fp.require(row['nvtx_layer']==mapped['nvtx_layer']==spec['layer_name'] and row['kernel_name']==mapped['kernel_name'],'Wrong actual function/layer')
    fp.require(any('ConcatDiagnostic' in v['ranges'] for v in row['nvtx_domains']),'Outside formal range')

def preflight(study):
    ready=fp.read(study/'EVIDENCE_READY.json');p=fp.read(study/'ncu_plan.json');validate_plan(p)
    needed={'ncu_plan.json','OFFLINE_SCOPE.json','graph/derivation.json','graph/neighborhood.onnx','selected_parent.json','original_runner_identity.json','board_property_probe.json','FIXTURES.json','NATIVE_INPUTS.json','native_reference/COMPLETE.json','TOOL_TESTS.json','native_src/check_native.cpp','WORK_LEDGER.json','NATIVE_CONTEXT_BINDING.json','reused_metric_inventory.json','CALLER_CLOSURE.json','fixtures/real0/images.bin','fixtures/real0/expected.bin','native_reference/diagnostic/out.bin','native_reference/diagnostic/out.bin.layers.json'}
    needed|={'callers/'+n for n in ready['callers']};needed|={'ncu_launchers/'+n+'.sh' for n in ['map_reference','native_depthwise','native_silu']}
    fp.require(needed<=set(ready['board_files']),'Missing required input');assets={}
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(f.is_file() and fp.sha256(f)==h,'Changed input:'+n);assets[str(f)]=h
    for n,h in p['external_assets'].items():fp.require(fp.sha256(Path(n))==h,'Changed external:'+n);assets[n]=h
    scope=fp.read(study/'OFFLINE_SCOPE.json');fp.require(scope['original_Conv_count']==10 and scope['graph_sha256']==fp.sha256(study/'graph/neighborhood.onnx') and scope['graph_byteexact_prior_P3_layout_candidate'],'Original complete neighborhood changed')
    for n,h in fp.read(study/'original_runner_identity.json')['source_sha256'].items():
        f=study.parents[1]/n;fp.require(fp.sha256(f)==h,'Core changed:'+n);assets[str(f)]=h
    parent=fp.read(study/'selected_parent.json');fp.require(parent['engine']==p['engine'] and parent['LD_PRELOAD']==p['LD_PRELOAD'],'Wrong accepted parent')
    bound=fp.read(study/'NATIVE_CONTEXT_BINDING.json');fp.require(bound['engine_sha256']==ENGINE and bound['original_ten_Conv_scope_fixed'],'Context not qualified')
    native=fp.read(study/'native_reference/diagnostic/out.bin.layers.json')['Layers'];names={v['Name']:v for v in native}
    fp.require([names[v['Name']] for v in bound['actual_chain']]==bound['actual_chain'],'Native contracts changed')
    dw=bound['actual_chain'][0];silu=bound['actual_chain'][2]
    fp.require(dw['LayerType']=='CaskConvolution' and dw['Groups']==384 and dw['Activation']=='NONE' and silu['LayerType']=='kgen','Changed native operations')
    fp.require(p['targets'][0]['layer_name']==dw['Name'] and p['targets'][0]['expected_kernel']==dw['TacticName']+'_execute_kernel_trt' and p['targets'][1]['layer_name']==silu['Name'],'Plan does not match current native implementation')
    q=p['diagnostic_case'];complete=fp.read(study/'native_reference/COMPLETE.json');fp.require(complete['checker']==dict(path=p['runner'],sha256=p['external_assets'][p['runner']]) and complete['engine_sha256']==ENGINE,'Caller not qualified')
    fp.require(q['meta']==complete['results']['diagnostic']['meta'] and q['output_sha256']=={'out':complete['results']['diagnostic']['output_sha256']},'Diagnostic qualification changed')
    fp.require(q['inputs_sha256']=={'images':fp.sha256(Path(q['input_directory'])/'images.bin')} and fp.sha256(Path(p['engine']['path']))==ENGINE,'Wrong actual input/Engine')
    for name in ['map_reference','native_depthwise','native_silu']:fp.require((study/'ncu_launchers'/(name+'.sh')).read_text()==launcher(p,name),'Changed executable launcher semantics')
    inventory=fp.read(Path(p['reused_inventory']));fp.require(inventory['requested']==p['metrics'],'Existing actual inventory differs')
    fp.require(inventory==fp.read(study/'reused_metric_inventory.json'),'Inventory lineage differs')
    for n in [p['binary'],p['runner']]:fp.require(os.access(n,os.X_OK),'Missing executable mode')
    startup=subprocess.run([p['runner']],capture_output=True,text=True,timeout=10);fp.require(startup.returncode==1 and 'Usage: check_p3_dw' in startup.stderr,'Actual caller startup failed')
    prop=fp.read(study/'board_property_probe.json');fp.require(json.loads(subprocess.check_output([prop['path']],text=True))==prop['accepted_properties'],'Board environment changed')
    fp.require(os.environ.get('LD_PRELOAD')==p['LD_PRELOAD'] and all(os.environ.get(k)=='4' for k in THREADS),'Wrong actual environment')
    banned={'ncu','trtexec','p3_cache_builder','optimization_runner','nsys','check_p3_dw','check_cv2'}
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=[v.decode() for v in f.read_bytes().split(b'\0') if v]
        except (OSError,UnicodeDecodeError):continue
        fp.require(not args or Path(args[0]).name not in banned,'Other GPU process active')
    fp.require(not (study/'evidence_measurement').exists(),'Already started;inspect instead of repeating')
    return p,assets

def capture(root,study,p,name,mapped=None,spec=None):
    metrics=['gpu__time_duration.sum'] if mapped is None else p['metrics'];d=root/name
    cmd=command(p,study,name,metrics,mapped,spec)
    try:monitored(cmd,d)
    finally:
        if d.exists():
            fp.write_json(d/'leftover_cleanup.json',old.cleanup(Path(p['runner']),d))
            subprocess.run(['sudo','-n','chown','-R',f'{os.getuid()}:{os.getgid()}',str(d)],check=True,capture_output=True,text=True)
    c=[sys.executable,str(Path(__file__)),'--export-report',str(d/'report.ncu-rep'),'--output',str(d/'canonical'),'--module-dir',str(Path(p['binary']).parent/'extras/python'),'--metrics',','.join(metrics)]
    fp.write_json(d/'export_command.json',c)
    with (d/'export.log').open('x') as out,(d/'export.stderr').open('x') as err:q=subprocess.run(c,stdout=out,stderr=err,timeout=90)
    fp.require(q.returncode==0,'Canonical API export failed');a=fp.read(d/'canonical/report_api.json')
    fp.require(a['report_sha256']==fp.sha256(d/'report.ncu-rep') and not a['missing_requested_metrics'],'Incomplete report')
    fp.require(0<a['action_count']<1024 if mapped is None else a['action_count']==1,'Unexpected/truncated count')
    for row in a['records']:
        fp.require(any('ConcatDiagnostic' in v['ranges'] for v in row['nvtx_domains']),'Captured warmup')
        for k in metrics:
            value=row['metrics'][k]['value'];fp.require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>=0,'Invalid metric:'+k)
        fp.require(row['metrics']['launch__sm_count']['value']==8,'Wrong device')
    if mapped is not None:target_identity(a['records'][0],mapped,spec)
    sass=None
    if mapped is not None:
        c=[p['binary'],'--import',str(d/'report.ncu-rep'),'--page','source','--print-source','sass','--print-units','base','--metrics','smsp__inst_executed.sum','--csv'];fp.write_json(d/'sass_command.json',c)
        with (d/'sass.stdout').open('x') as out,(d/'sass.stderr').open('x') as err:q=subprocess.run(c,stdout=out,stderr=err,timeout=90)
        fp.write_json(d/'sass_execution.json',dict(returncode=q.returncode));sass=review_sass(d,mapped['kernel_name']);fp.write_json(d/'sass_review.json',sass)
    replay=old.replay_audit(d,p['diagnostic_case']['output_sha256']);e=fp.read(d/'execution.json');fp.require(e['returncode']==0,'NCU failed')
    resources=fp.diagnostic_resources(d,e);power=fp.read_power_mode(d/'power_before.txt')
    fp.require(power==fp.read_power_mode(d/'power_after.txt') and power['id']==1 and power['name']=='25W','Wrong power mode')
    fp.require(not fp.read(d/'leftover_cleanup.json') and not (d/'monitor_errors.txt').read_text().strip(),'Leftover/monitor failure')
    for k in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(resources['telemetry']['metrics'][k]['count']>0,'Missing resource:'+k)
    result=dict(status='payload_audited',action_count=a['action_count'],records=a['records'],report_sha256=a['report_sha256'],replays=replay,sass=sass,telemetry=resources['telemetry'],wrapper_process={k:resources[k] for k in ['rss_mib','observed_lifetime_hwm_mib']},power_mode=power,scope='Independent accepted full Engine C1 one-formal-batch replay. Whole-process resources include loading/warm/replays; wrapper RSS is not target Runtime RSS. No formal capacity/direct DRAM/high-efficiency claim.')
    if mapped is not None:result['source_mapping_action_id']=mapped['id']
    fp.write_json(d/'payload_review.json',result);return result

def collect(study):
    p,assets=preflight(study);subprocess.run(['sudo','-n','true'],check=True)
    root=study/'evidence_measurement';root.mkdir(exist_ok=False);fp.write_json(root/'plan.json',p);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy())
    stop=threading.Event();auth=[];done={}
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    keeper=threading.Thread(target=keep,daemon=True);keeper.start()
    try:
        print('Accepted full Engine bounded map; no capacity/Profile/build.',flush=True)
        mapping=capture(root,study,p,'map_reference');done['map_reference']=mapping
        bindings={s['id']:mapped_target(mapping['records'],s) for s in p['targets']};fp.write_json(root/'actual_target_bindings.json',bindings)
        for spec in p['targets']:
            fp.require(not auth,'Authentication expired');print('P3 native hardware/SASS: '+spec['id'],flush=True)
            done[spec['id']]=capture(root,study,p,spec['id'],bindings[spec['id']],spec);fp.write_json(root/'progress.json',done)
        fp.write_json(root/'summary.json',dict(status='current_native_P3_DW_SiLU_evidence_collected',scope=SCOPE,cases=done,candidate_selected=False))
    finally:
        stop.set();keeper.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
    audit(root,root/'review')

def audit(raw,out):
    manifest=fp.read(raw/'artifact_sha256.json')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'Raw changed:'+n)
    p=fp.read(raw/'plan.json');validate_plan(p);s=fp.read(raw/'summary.json');names=['map_reference','native_depthwise','native_silu']
    fp.require(s['status']=='current_native_P3_DW_SiLU_evidence_collected' and list(s['cases'])==names,'Incomplete captures')
    fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json') and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json') and not fp.read(raw/'monitor_auth_errors.json'),'Assets/policy/auth changed')
    totals=dict(reports=0,mapping_actions=0,target_actions=0,replay_processes=0,target_metrics=0);last=0
    bindings={spec['id']:mapped_target(s['cases']['map_reference']['records'],spec) for spec in p['targets']}
    fp.require(fp.read(raw/'actual_target_bindings.json')==bindings,'Actual bindings changed')
    for name in names:
        d=raw/name;case=s['cases'][name];e=fp.read(d/'execution.json');fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlapping process');last=e['exit_unix_ns']
        spec=None if name=='map_reference' else next(x for x in p['targets'] if x['id']==name);mapped=None if spec is None else bindings[name];metrics=['gpu__time_duration.sum'] if spec is None else p['metrics']
        expected=command(p,Path(p['study_on_board']),name,metrics,mapped,spec);fp.require(fp.read(d/'command.json')==expected,'Exact command differs')
        a=fp.read(d/'canonical/report_api.json');fp.require(a['records']==case['records'] and a['action_count']==case['action_count'] and not a['missing_requested_metrics'] and a['report_sha256']==case['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Actual report differs')
        fp.require(0<a['action_count']<1024 if spec is None else a['action_count']==1,'Truncated/wrong actions')
        for row in a['records']:
            fp.require(any('ConcatDiagnostic' in v['ranges'] for v in row['nvtx_domains']) and not row['missing_requested_metrics'],'Wrong range')
            for k in metrics:
                v=row['metrics'][k]['value'];fp.require(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0,'Invalid metric')
            fp.require(row['metrics']['launch__sm_count']['value']==8,'Wrong device')
        if spec:
            target_identity(a['records'][0],mapped,spec);fp.require(case['source_mapping_action_id']==mapped['id'] and case['sass']==review_sass(d,mapped['kernel_name']),'SASS/identity changed');totals['target_metrics']+=len(metrics)
        fp.require(case['replays']==old.replay_audit(d,p['diagnostic_case']['output_sha256']),'Replay differs')
        power=fp.read_power_mode(d/'power_before.txt');fp.require(power==fp.read_power_mode(d/'power_after.txt')==case['power_mode'] and power['id']==1 and power['name']=='25W','Power changed')
        resources=fp.diagnostic_resources(d,e);fp.require(resources['telemetry']==case['telemetry'] and {k:resources[k] for k in ['rss_mib','observed_lifetime_hwm_mib']}==case['wrapper_process'],'Resource mismatch')
        for k in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(resources['telemetry']['metrics'][k]['count']>0,'Missing resource')
        fp.require(not fp.read(d/'leftover_cleanup.json') and not (d/'monitor_errors.txt').read_text().strip(),'Cleanup/monitor failed')
        totals['reports']+=1;totals['replay_processes']+=len(case['replays']);totals['mapping_actions' if spec is None else 'target_actions']+=a['action_count']
    fp.require(totals['reports']==3 and totals['target_actions']==2 and totals['target_metrics']==76,'Wrong totals')
    out.mkdir(exist_ok=False);fp.write_json(out/'summary.json',dict(status='current_native_P3_three_report_raw_audit_pass',scope=SCOPE,raw_files_verified=len(manifest),totals=totals,source_summary_sha256=fp.sha256(raw/'summary.json'),candidate_selected=False,formal_capacity_claim_allowed=False,high_hardware_efficiency_proven=False))
    (out/'EVIDENCE_RAW_AUDITED.txt').write_text('Current native full Engine P3 DW/SiLU bounded evidence audited. No candidate/capacity/high-efficiency claim.\n');print('P3 native evidence raw/replay/SASS/resources audited.',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--export-report',type=Path);a.add_argument('--output',type=Path);a.add_argument('--module-dir',type=Path);a.add_argument('--metrics');a.add_argument('--result',type=Path);x=a.parse_args()
    if x.export_report:old.export_api(x.export_report.resolve(),x.output.resolve(),x.module_dir.resolve(),x.metrics.split(','))
    elif x.result:audit(x.result.resolve(),x.output.resolve())
    elif x.preflight_only:
        _,assets=preflight(x.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True,reports=3)))
    else:collect(x.study.resolve())
