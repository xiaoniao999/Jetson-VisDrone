#!/usr/bin/env python3
"""Same C96 candidate: one full-engine map and one fused-kernel38/SASS payload.

Reuses the qualified full-engine capture, replay audit, API exporter and sampler.
No native reference recapture, metric requery, build or optimization variant.
"""
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import threading
import fp16_engine_profile as fp
import modelopt_p3_dw_evidence as common
from modelopt_capacity_collect import policy

SCOPE='quality_qualified_m4_full_candidate_C96_one_kernel_not_capacity'
NAMES=['map_candidate','linear96']
LAYER='/model.4/m.0/m/m.0/Residual96LinearPlugin'
KERNEL='visdrone_m4_linear::residualLinear96('
FILTER='regex:TensorRT@'+re.escape(LAYER).replace('/','.')+'/'


def validate(p):
    fp.require(p['scope']==SCOPE and p['C1_primary'] and p['reference_hardware_reused'],'Changed diagnostic scope')
    fp.require(p['engine']['batch']==4 and p['engine']['builder_level']==5 and p['candidate_quality_pass'],'Unqualified candidate')
    fp.require(p['metrics']==p['original_thirty_metrics']+common.old.EXTRA_METRICS and len(set(p['metrics']))==38,'Changed metrics')
    fp.require(len(p['libraries'])==7 and p['LD_PRELOAD']==':'.join(v['path'] for v in p['libraries'].values()),'Changed libraries')
    fp.require(p['target']==dict(layer_name=LAYER,kernel_contains=KERNEL,nvtx_filter=FILTER),'Wrong target/filter')
    c=p['diagnostic_case'];m=c['meta']
    fp.require(m['diagnostic'] and m['formal_batches']==1 and m['warm_batches']>=50 and m['warm_RAW_seconds']>=2 and m['output_bytes']==2016000,'Unbounded replay')
    fp.require(set(c['output_sha256'])=={'out'} and set(c['inputs_sha256'])=={'images'},'Wrong full-engine IO')
    fp.require(not p['new_reference_report'] and not p['new_metric_query'] and not p['new_optimization_variant'],'Unrequested repeated work')


def mapped(records):
    rows=[x for x in records if x['nvtx_layer']==LAYER]
    fp.require(len(rows)==1 and KERNEL in rows[0]['kernel_name'],'Candidate exact layer/function not unique')
    r=rows[0];fp.require(any('ConcatDiagnostic' in x['ranges'] for x in r['nvtx_domains']),'Outside one formal batch')
    return r


def preflight(study):
    ready=fp.read(study/'COUNTERS_READY.json');p=fp.read(study/'ncu_plan.json');validate(p);assets={}
    required={'ncu_plan.json','DIAGNOSTIC_COMPLETE.json','quality_gate.json','DEVICE_CODE_IDENTITY.json','ADDRESS_LEDGER.json','original_runner_identity.json','board_property_probe.json','TOOL_TESTS.json','CALLER_CLOSURE.json','diagnostic_qualified/out.bin','diagnostic_qualified/out.bin.layers.json'}
    required|={'callers/'+n for n in ready['callers']}|{'ncu_launchers/'+n+'.sh' for n in NAMES}
    fp.require(required<=set(ready['board_files']),'Missing candidate hardware input')
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(fp.sha256(f)==h,'Changed input:'+n);assets[str(f)]=h
    for n,h in p['external_assets'].items():fp.require(fp.sha256(Path(n))==h,'External asset changed:'+n);assets[n]=h
    q=fp.read(study/'quality_gate.json')['models']['m4_linear_l5']['enqueue']
    fp.require(q['quality_pass'] and q['engine_sha256']==p['engine']['sha256'] and q['runtime_extension_assets']=={v['path']:v['sha256'] for v in p['libraries'].values()},'Full quality/Engine mismatch')
    c=p['diagnostic_case'];proof=fp.read(study/'DIAGNOSTIC_COMPLETE.json')
    fp.require(proof['engine_sha256']==p['engine']['sha256'] and proof['case']==c and proof['RAW_smoke_byteexact'],'Caller not qualified')
    fp.require(fp.sha256(study/'diagnostic_qualified/out.bin')==c['output_sha256']['out'] and fp.sha256(Path(c['input_directory'])/'images.bin')==c['inputs_sha256']['images'],'Replay IO changed')
    layers=fp.read(study/'diagnostic_qualified/out.bin.layers.json')['Layers'];target=[v for v in layers if v['Name']==LAYER]
    fp.require(len(target)==1 and target[0]['LayerType']=='PluginV3','Actual Engine has no selected Plugin')
    code=fp.read(study/'DEVICE_CODE_IDENTITY.json');fp.require(code['status']=='production_and_numerical_probe_full128bit_SASS_equal' and code['instructions']==200 and code['library_sha256']==p['libraries']['m4_linear96']['sha256'],'Device code changed')
    ledger=fp.read(study/'ADDRESS_LEDGER.json');fp.require(ledger['elements']==2457600 and ledger['warps']==19200 and ledger['device_object_sha256']==code['object_sha256'],'Address/resource budget changed')
    inventory=fp.read(Path(p['reused_inventory']));fp.require(inventory['requested']==p['metrics'],'Wrong actual metric inventory')
    for name in NAMES:fp.require((study/'ncu_launchers'/(name+'.sh')).read_text()==common.launcher(p,name),'Launcher differs')
    for f in [p['runner'],p['binary']]:fp.require(os.access(f,os.X_OK),'Missing execute mode')
    x=subprocess.run([p['runner']],capture_output=True,text=True,timeout=10);fp.require(x.returncode==1 and 'Usage: check_p3_dw' in x.stderr,'Actual caller startup failed')
    prop=fp.read(study/'board_property_probe.json');fp.require(json.loads(subprocess.check_output([prop['path']],text=True))==prop['accepted_properties'],'Device changed')
    for n,h in fp.read(study/'original_runner_identity.json')['source_sha256'].items():
        f=study.parents[2]/n;fp.require(fp.sha256(f)==h,'Core changed:'+n);assets[str(f)]=h
    fp.require(os.environ.get('LD_PRELOAD')==p['LD_PRELOAD'] and all(os.environ.get(k)=='4' for k in common.THREADS),'Actual environment differs')
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:a=[v.decode() for v in f.read_bytes().split(b'\0') if v]
        except (OSError,UnicodeDecodeError):continue
        fp.require(not a or Path(a[0]).name not in ['ncu','trtexec','nsys','optimization_runner','check_p3_dw','p3_cache_builder'],'Other GPU work active')
    fp.require(not(study/'evidence_measurement').exists(),'Already started; inspect, do not repeat')
    return p,assets


def collect(study):
    p,assets=preflight(study);subprocess.run(['sudo','-n','true'],check=True)
    root=study/'evidence_measurement';root.mkdir(exist_ok=False)
    fp.write_json(root/'plan.json',p);fp.write_json(root/'assets_before.json',assets);fp.write_json(root/'policy_before.json',policy())
    stop=threading.Event();errors=[]
    def keep():
        while not stop.wait(45):
            q=subprocess.run(['sudo','-n','-v'],capture_output=True,text=True)
            if q.returncode:errors.append(q.stderr)
    t=threading.Thread(target=keep,daemon=True);t.start()
    try:
        print('Same full candidate: bounded one-batch map, native425 map reused.',flush=True)
        mapping=common.capture(root,study,p,NAMES[0]);mapping['scope']='Independent quality-qualified candidate full Engine; not adopted. One formal batch, whole-process resources; no capacity or directDRAM claim.';fp.write_json(root/NAMES[0]/'payload_review.json',mapping)
        binding=mapped(mapping['records']);fp.write_json(root/'actual_binding.json',binding)
        fp.require(not errors,'Authentication expired');print('C96 fused kernel only:38 metrics/fullSASS.',flush=True)
        target=common.capture(root,study,p,NAMES[1],binding,p['target'])
        target['scope']=mapping['scope'];fp.write_json(root/NAMES[1]/'payload_review.json',target)
        fp.require(target['sass']['recognized_static_instructions']==200,'Actual SASS differs from qualified production kernel')
        fp.write_json(root/'summary.json',dict(status='same_m4_full_candidate_two_reports_collected',cases=dict(zip(NAMES,[mapping,target])),scope=SCOPE,reference_hardware_reused=True))
    finally:
        stop.set();t.join(5);fp.write_json(root/'monitor_auth_errors.json',errors);fp.write_json(root/'assets_after.json',{n:fp.sha256(Path(n)) for n in assets});fp.write_json(root/'policy_after.json',policy());fp.freeze_artifacts(root)
    audit(root,root/'review')


def audit(raw,out):
    manifest=fp.read(raw/'artifact_sha256.json')
    for n,h in manifest.items():fp.require(fp.sha256(fp.local_path(raw,n))==h,'Raw changed:'+n)
    p=fp.read(raw/'plan.json');validate(p);s=fp.read(raw/'summary.json')
    fp.require(s['status']=='same_m4_full_candidate_two_reports_collected' and list(s['cases'])==NAMES,'Incomplete reports')
    fp.require(fp.read(raw/'assets_before.json')==fp.read(raw/'assets_after.json') and fp.read(raw/'policy_before.json')==fp.read(raw/'policy_after.json') and not fp.read(raw/'monitor_auth_errors.json'),'Assets/policy/auth changed')
    binding=mapped(s['cases'][NAMES[0]]['records']);fp.require(fp.read(raw/'actual_binding.json')==binding,'Mapping changed')
    totals=dict(reports=0,mapping_actions=0,target_actions=0,target_metrics=0,replays=0);last=0
    for name in NAMES:
        d=raw/name;x=s['cases'][name];is_map=name==NAMES[0];e=fp.read(d/'execution.json')
        fp.require(e['returncode']==0 and e['launch_unix_ns']>=last,'Failed/overlapping capture');last=e['exit_unix_ns']
        metrics=['gpu__time_duration.sum'] if is_map else p['metrics']
        expected=common.command(p,Path(p['study_on_board']),name,metrics,None if is_map else binding,None if is_map else p['target'])
        fp.require(fp.read(d/'command.json')==expected,'Changed actual command')
        api=fp.read(d/'canonical/report_api.json')
        fp.require(api['records']==x['records'] and api['action_count']==x['action_count'] and not api['missing_requested_metrics'] and api['report_sha256']==x['report_sha256']==fp.sha256(d/'report.ncu-rep'),'Payload mismatch')
        fp.require(0<api['action_count']<1024 if is_map else api['action_count']==1,'Wrong/truncated action count')
        for row in api['records']:
            fp.require(any('ConcatDiagnostic' in v['ranges'] for v in row['nvtx_domains']) and row['metrics']['launch__sm_count']['value']==8,'Wrong batch/device')
            for key in metrics:fp.require(isinstance(row['metrics'][key]['value'],(int,float)) and 0<=row['metrics'][key]['value']<float('inf'),'Invalid metric')
        if not is_map:
            common.target_identity(api['records'][0],binding,p['target'])
            fp.require(x['sass']==common.review_sass(d,binding['kernel_name']) and x['sass']['recognized_static_instructions']==200,'SASS differs')
            fp.require(x['source_mapping_action_id']==binding['id'],'Wrong target mapping source');totals['target_metrics']+=len(metrics)
        fp.require(x['replays']==common.old.replay_audit(d,p['diagnostic_case']['output_sha256']),'Replay output differs')
        resources=fp.diagnostic_resources(d,e);fp.require(resources['telemetry']==x['telemetry'] and all(resources[k]==x['wrapper_process'][k] for k in ['rss_mib','observed_lifetime_hwm_mib']),'Resources differ')
        for key in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max','gpu_mhz_min','gpu_mhz_max','emc_mhz']:fp.require(resources['telemetry']['metrics'][key]['count']>0,'Missing resource:'+key)
        fp.require(fp.read_power_mode(d/'power_before.txt')==fp.read_power_mode(d/'power_after.txt')==x['power_mode']==dict(name='25W',id=1),'Power changed')
        fp.require(not fp.read(d/'leftover_cleanup.json') and not(d/'monitor_errors.txt').read_text().strip(),'Cleanup/monitor failure')
        totals['reports']+=1;totals['mapping_actions' if is_map else 'target_actions']+=x['action_count'];totals['replays']+=len(x['replays'])
    out.mkdir(exist_ok=False);fp.write_json(out/'summary.json',dict(status='same_full_C96_candidate_map38SASS_audited',scope=SCOPE,raw_files_verified=len(manifest),totals=totals,source_summary_sha256=fp.sha256(raw/'summary.json'),formal_capacity_claim_allowed=False,hardware_efficiency_proven=False));(out/'COUNTER_RAW_AUDITED.txt').write_text('Same candidate only;one full map and one C96 kernel,old native evidence reused.\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--study',type=Path);ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--result',type=Path);ap.add_argument('--output',type=Path);a=ap.parse_args()
    if a.result:audit(a.result.resolve(),a.output.resolve())
    elif a.preflight_only:
        _,assets=preflight(a.study.resolve());print(json.dumps(dict(status='pass',assets_verified=len(assets),no_sudo=True,no_inference=True,reports=2)))
    else:collect(a.study.resolve())
