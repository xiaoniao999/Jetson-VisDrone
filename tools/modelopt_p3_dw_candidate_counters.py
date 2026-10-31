#!/usr/bin/env python3
"""Only failed fusion candidate's bounded map and one hardware/SASS report."""
from pathlib import Path
import argparse,json,math,os,subprocess,threading
import fp16_engine_profile as fp
import modelopt_p3_counters as pc
import modelopt_p3_dw_evidence as generic
from modelopt_capacity_collect import policy

SCOPE='failed_P3_DW_SiLU_fusion_candidate_single_batch_diagnostics_not_capacity'
NAMES=['map_candidate','candidate_hardware']
SELECTOR=dict(kernel_contains='visdrone_p3_dw::depthwiseSilu8x8C32(',layer_contains='P3DepthwiseSiLUFusionPlugin')
BASE_COMMAND=pc.command

def actual_binding(records):
    row=pc.selected_mapping(records,SELECTOR)
    fp.require(row['nvtx_layer']=='P3DepthwiseSiLUFusionPlugin','Wrong exact fusion layer')
    return row

def command(*args,**kwargs):
    c=BASE_COMMAND(*args,**kwargs)
    if c[c.index('--launch-count')+1]=='1':c[c.index('--import-sass')+1]='on'
    return c

def validate(p):
    fp.require(p['scope']==SCOPE and p['candidate_local_screen_failed'] and not p['new_reference_capture'] and not p['new_optimization_variant'],'Changed diagnostic-only scope')
    fp.require(p['metrics']==p['original_thirty_metrics']+generic.old.EXTRA_METRICS and len(set(p['metrics']))==38,'Changed metric set')
    fp.require(p['selector']==SELECTOR and len(p['libraries'])==7 and p['LD_PRELOAD']==':'.join(v['path'] for v in p['libraries'].values()),'Wrong target/preload')
    fp.require(list(p['diagnostic_cases'])==['packed'] and p['original_semantic_Conv_count']==10,'Unrequested extra case/scope')
    case=p['diagnostic_cases']['packed'];x=case['meta'];fp.require(x['diagnostic'] and x['formal_batches']==1 and x['warm_batches']>=50 and x['warm_RAW_seconds']>=2 and x['output_bytes']==8140800,'Unbounded diagnostic')
    fp.require(case['engine']==p['engine']['path'] and case['engine_sha256']==p['engine']['sha256'],'Different candidate Engine')
    fp.require(set(case['output_sha256'])=={'cls','reg','neck'} and set(case['inputs_sha256'])=={'a','b'},'Wrong diagnostic ports')
    fp.require(p['protocol']['mapping_launch_cap']==64 and p['protocol']['target_launch_cap']==1 and p['protocol']['target_import_sass'],'Unbounded or missing SASS')

def launcher(p,name):
    import shlex
    case=Path(p['study_on_board'])/'measurement'/name;c=p['diagnostic_cases']['packed']
    return '\n'.join(['#!/usr/bin/env bash','set -euo pipefail','case='+shlex.quote(str(case)),'mkdir -p "$case/passes"','pass=$(mktemp -d "$case/passes/pass.XXXXXX")','export LD_PRELOAD='+shlex.quote(p['LD_PRELOAD']),'exec '+shlex.join([p['runner'],c['engine'],c['input_directory']])+' "$pass/out" --diagnostic > "$pass/stdout.json" 2> "$pass/stderr.log"',''])

def preflight(study):
    ready=fp.read(study/'COUNTERS_READY.json');p=fp.read(study/'ncu_plan.json');validate(p);assets={}
    required={'ncu_plan.json','DIAGNOSTIC_COMPLETE.json','negative_local_summary.json','DEVICE_CODE_IDENTITY.json','original_runner_identity.json','board_property_probe.json','TOOL_TESTS.json','CALLER_CLOSURE.json'}|{'callers/'+n for n in ready['callers']}|{'ncu_launchers/'+n+'.sh' for n in NAMES}|{'diagnostic_qualified/out.'+n+'.bin' for n in ['cls','reg','neck']}
    fp.require(required<=set(ready['board_files']),'Missing required candidate diagnostic asset')
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(fp.sha256(f)==h,'Changed study asset:'+n);assets[str(f)]=h
    for n,h in p['external_assets'].items():fp.require(fp.sha256(Path(n))==h,'Changed external asset:'+n);assets[n]=h
    source=fp.read(Path(p['source_local_summary']));fp.require(source==fp.read(study/'negative_local_summary.json') and not source['eligible_for_full_engine_build'] and all(v>1 for v in source['comparison']['paired_packed_over_reference']),'Wrong failed formal source')
    c=p['diagnostic_cases']['packed'];q=fp.read(study/'DIAGNOSTIC_COMPLETE.json');fp.require(q['case']==c and q['engine_sha256']==p['engine']['sha256'],'Unqualified caller/Engine')
    for n,h in c['output_sha256'].items():fp.require(fp.sha256(study/'diagnostic_qualified'/('out.'+n+'.bin'))==h,'Diagnostic output changed')
    fp.require(c['inputs_sha256']=={n:fp.sha256(Path(c['input_directory'])/(n+'.bin')) for n in ['a','b']},'Real inputs changed')
    code=fp.read(study/'DEVICE_CODE_IDENTITY.json');fp.require(code['status']=='production_and_numerical_probe_full128bit_SASS_equal' and code['instructions']==656 and code['library_sha256']==p['libraries']['p3_dw_fused']['sha256'],'Wrong production device code')
    inventory=fp.read(Path(p['reused_inventory']));fp.require(inventory['requested']==p['metrics'],'Actual inventory differs')
    for name in NAMES:fp.require((study/'ncu_launchers'/(name+'.sh')).read_text()==launcher(p,name),'Changed launcher semantics')
    runner=Path(p['runner']);fp.require(os.access(runner,os.X_OK) and os.access(p['binary'],os.X_OK),'Missing execute mode')
    q=subprocess.run([str(runner)],capture_output=True,text=True,timeout=10);fp.require(q.returncode==1 and 'Usage: check_p3' in q.stderr,'Actual checker startup failed')
    prop=fp.read(study/'board_property_probe.json');fp.require(json.loads(subprocess.check_output([prop['path']],text=True))==prop['accepted_properties'],'Device changed')
    for n,h in fp.read(study/'original_runner_identity.json')['source_sha256'].items():
        f=study.parents[2]/n;fp.require(fp.sha256(f)==h,'Core changed:'+n);assets[str(f)]=h
    fp.require(os.environ.get('LD_PRELOAD')==p['LD_PRELOAD'] and all(os.environ.get(k)=='4' for k in generic.THREADS),'Actual environment changed')
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:a=[x.decode() for x in f.read_bytes().split(b'\0') if x]
        except (OSError,UnicodeDecodeError):continue
        fp.require(not a or Path(a[0]).name not in ['ncu','trtexec','nsys','optimization_runner','p3_cache_builder','check_p3','check_p3_dw'],'Other GPU work active')
    fp.require(not(study/'measurement').exists(),'Already started;inspect instead of repeating')
    return p,assets

def capture(root,study,p,name,mapping=False,kernel=None):
    # Reuse the qualified multi-output replay/monitor/API exporter. Only target
    # import-sass changes; original frozen module files remain unchanged.
    saved=pc.command;pc.command=command
    try:x=pc.capture(root,study,p,'packed',name,['gpu__time_duration.sum'] if mapping else p['metrics'],mapping,kernel)
    finally:pc.command=saved
    fp.require(0<x['action_count']<64 if mapping else x['action_count']==1,'Truncated/wrong action count')
    for row in x['records']:
        for k in ['gpu__time_duration.sum'] if mapping else p['metrics']:
            v=row['metrics'][k]['value'];fp.require(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0,'Invalid actual metric')
        fp.require(row['metrics']['launch__sm_count']['value']==8,'Wrong SM count')
    return x

def export_sass(study,p,row):
    d=study/'measurement/candidate_hardware';cmd=[p['binary'],'--import',str(d/'report.ncu-rep'),'--page','source','--print-source','sass','--print-units','base','--metrics','smsp__inst_executed.sum','--csv'];fp.write_json(d/'sass_command.json',cmd)
    with (d/'sass.stdout').open('x') as out,(d/'sass.stderr').open('x') as err:q=subprocess.run(cmd,stdout=out,stderr=err,timeout=90)
    fp.write_json(d/'sass_execution.json',dict(returncode=q.returncode));x=generic.review_sass(d,row['kernel_name']);fp.write_json(d/'sass_review.json',x);return x

def collect(study):
    p,assets=preflight(study);subprocess.run(['sudo','-n','true'],check=True);root=study/'measurement';root.mkdir(exist_ok=False);fp.write_json(root/'plan.json',p);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy());stop=threading.Event();auth=[];done={}
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:auth.append(q.stderr)
    keeper=threading.Thread(target=keep,daemon=True);keeper.start()
    try:
        print('Failed candidate only: bounded one-batch map; formal/native reference work reused.',flush=True)
        done[NAMES[0]]=capture(root,study,p,NAMES[0],True);mapped=actual_binding(done[NAMES[0]]['records']);fp.write_json(root/'actual_binding.json',mapped)
        fp.require(not auth,'Authentication expired');print('Failed candidate only:38metrics and full SASS.',flush=True)
        done[NAMES[1]]=capture(root,study,p,NAMES[1],kernel=mapped['kernel_name']);row=done[NAMES[1]]['records'][0]
        fp.require(row['nvtx_layer']==mapped['nvtx_layer'] and row['kernel_name']==mapped['kernel_name'],'Target identity changed');sass=export_sass(study,p,row)
        fp.write_json(root/'summary.json',dict(status='failed_candidate_two_reports_collected',scope=SCOPE,cases=done,target_source_action_id=mapped['id'],target_sass=sass,candidate_adopted=False,formal_screen_failed=True))
    finally:
        stop.set();keeper.join(5);fp.write_json(root/'monitor_auth_errors.json',auth);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
    audit(root,root/'review')

def audit(raw,out):
    manifest=fp.read(raw/'artifact_sha256.json')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'Raw changed:'+n)
    p=fp.read(raw/'plan.json');validate(p);s=fp.read(raw/'summary.json');fp.require(s['status']=='failed_candidate_two_reports_collected' and list(s['cases'])==NAMES,'Missing/unexpected report')
    fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json') and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json') and not fp.read(raw/'monitor_auth_errors.json'),'Assets/policy/auth mismatch')
    mapped=actual_binding(s['cases'][NAMES[0]]['records']);fp.require(fp.read(raw/'actual_binding.json')==mapped and s['target_source_action_id']==mapped['id'],'Mapping identity differs')
    totals=dict(reports=0,mapping_actions=0,target_actions=0,target_metrics=0,replays=0);last=0
    for name in NAMES:
        d=raw/name;x=s['cases'][name];mapping=name==NAMES[0];e=fp.read(d/'execution.json');fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlapping process');last=e['exit_unix_ns']
        metrics=['gpu__time_duration.sum'] if mapping else p['metrics'];kernel=None if mapping else mapped['kernel_name'];expected=command(Path(p['binary']),Path(p['runner']),Path(p['study_on_board'])/'ncu_launchers'/(name+'.sh'),Path(p['study_on_board'])/'measurement'/name,metrics,mapping,kernel)
        fp.require(fp.read(d/'command.json')==expected,'Actual command differs');a=fp.read(d/'canonical/report_api.json')
        fp.require(a['records']==x['records'] and a['action_count']==x['action_count'] and not a['missing_requested_metrics'] and a['report_sha256']==x['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Actual report differs')
        fp.require(0<a['action_count']<64 if mapping else a['action_count']==1,'Wrong/truncated actions')
        for row in a['records']:
            fp.require(any('P3Diagnostic' in v['ranges'] for v in row['nvtx_domains']) and not row['missing_requested_metrics'],'Wrong range/incomplete metrics')
            for k in metrics:
                v=row['metrics'][k]['value'];fp.require(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0,'Invalid metric')
            fp.require(row['metrics']['launch__sm_count']['value']==8,'Wrong device')
        if not mapping:
            fp.require(row['nvtx_layer']==mapped['nvtx_layer']=='P3DepthwiseSiLUFusionPlugin' and row['kernel_name']==mapped['kernel_name'],'Wrong exact target');fp.require(s['target_sass']==generic.review_sass(d,mapped['kernel_name']),'SASS mismatch');totals['target_metrics']+=len(metrics)
        fp.require(x['replays']==pc.replay_audit(d,p['diagnostic_cases']['packed']['output_sha256']),'Replay output/work differs')
        resources=fp.diagnostic_resources(d,e);fp.require(resources['telemetry']==x['telemetry'] and all(resources[k]==x['wrapper_process'][k] for k in ['rss_mib','observed_lifetime_hwm_mib']),'Resource mismatch')
        for k in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(resources['telemetry']['metrics'][k]['count']>0,'Missing diagnostic resource')
        power=fp.read_power_mode(d/'power_before.txt');fp.require(power==fp.read_power_mode(d/'power_after.txt')==x['power_mode']==dict(id=1,name='25W'),'Power mismatch');fp.require(not fp.read(d/'leftover_cleanup.json') and not(d/'monitor_errors.txt').read_text().strip(),'Leftover/monitor failure')
        totals['reports']+=1;totals['replays']+=len(x['replays']);totals['mapping_actions' if mapping else 'target_actions']+=x['action_count']
    fp.require(totals['reports']==2 and totals['target_actions']==1 and totals['target_metrics']==38,'Wrong totals')
    out.mkdir(exist_ok=False);fp.write_json(out/'summary.json',dict(status='failed_candidate_map_and38SASS_audited',raw_files_verified=len(manifest),totals=totals,scope=SCOPE,source_summary_sha256=fp.sha256(raw/'summary.json'),adopt=False,formal_screen_failed=True,high_hardware_efficiency_proven=False));(out/'COUNTER_RAW_AUDITED.txt').write_text('Only failed fusion candidate hardware evidence audited;no new optimization or adoption.\n');print('Failed candidate hardware raw independently audited.',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--study',type=Path);a.add_argument('--preflight-only',action='store_true');a.add_argument('--result',type=Path);a.add_argument('--output',type=Path);x=a.parse_args()
    if x.result:audit(x.result.resolve(),x.output.resolve())
    elif x.preflight_only:
        _,assets=preflight(x.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_inference=True,no_sudo=True,reports=2,formal_failed=True)))
    else:collect(x.study.resolve())
