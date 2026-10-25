#!/usr/bin/env python3
"""Native quality-gated pure/application comparison; immutable input evidence.

Uses the original application binary and the original strict timing validator.
This tool does not fix or waive historical failures. Warnings and new failures
remain explicit; no deployment or long-term acceptance is inferred.
"""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess

import fp16_engine_profile as fp
import trt_quality as tq
import visdrone_contract as vc
from analyze_cuda_benchmark import analyze_round
from modelopt_sensitivity_board import load_engine as load_qdq

LABELS=['legacy_fp16','fresh_fp16','A','B']
ORDER=['legacy_fp16','fresh_fp16','A','B','B','A','fresh_fp16','legacy_fp16',
       'fresh_fp16','legacy_fp16','B','A','A','B','legacy_fp16','fresh_fp16']


def validate_gate(gate):
    tq.require(gate['scope']=='current_native_full_val' and gate['image_count']==548,
               'Current native full val required')
    tq.require(gate['fresh_fp16_equivalence_pass'] is True and abs(gate['fresh_fp16_ap_delta_pp'])<=.1,
               'New FP16 reference is not equivalent')
    tq.require(set(gate['engines'])==set(LABELS),'Wrong quality Engine set')
    for label in ['A','B']:
        for reference in ['legacy_fp16','fresh_fp16']:
            q=gate['comparisons'][label][reference]
            tq.require(all(math.isfinite(x) for x in [q['AP_delta_pp'],q['AP50_delta_pp'],*q['class_ap_delta_pp']]),
                       'Non-finite quality metric')
            tq.require(q['AP_delta_pp']>=-.5 and q['AP50_delta_pp']>=-1 and
                       len(q['class_ap_delta_pp'])==10 and all(x>=-2 for x in q['class_ap_delta_pp']),
                       'Native candidate quality target failed: '+label+'/'+reference)


def monitored_application(command,directory):
    original=fp.validate_command
    fp.validate_command=lambda actual,profile:tq.require(actual==command and not profile,'Application command changed')
    try:fp.monitored(command,directory)
    finally:fp.validate_command=original
    shutil.copyfile(directory/'run.log',directory/'run.txt')
    shutil.copyfile(directory/'timezone.txt',directory/'telemetry_timezone.txt')
    execution=fp.read(directory/'execution.json')
    for side,key in [('start','launch_unix_ns'),('end','exit_unix_ns')]:
        (directory/(side+'.txt')).write_text(datetime.fromtimestamp(execution[key]/1e9,timezone.utc).isoformat())
    (directory/'command.txt').write_text(shlex.join(command)+'\n')


def collect(a):
    tq.PROJECT=a.project.resolve();vc.PROJECT=a.project.resolve()
    config=fp.read(a.config);gate=fp.read(a.quality_gate);validate_gate(gate)
    tq.require(config['labels']==LABELS and config['order']==ORDER,'Frozen order changed')
    environment={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']}
    tq.require(set(environment.values())=={'4'},'Four thread settings required')
    device=tq.device_info(a.project/'build-jetson/cuda_device_info')
    records={};engines={};paths=[a.config,a.quality_gate]
    property_probe=Path(config['full_device_property_probe'])
    tq.require(vc.sha256(property_probe)==config['full_device_probe_sha256'],'Full device probe changed')
    full_properties=json.loads(subprocess.check_output([str(property_probe)],text=True))
    tq.require(full_properties==config['accepted_full_device_properties'],
               'Current full device properties differ from fresh native builds')
    paths.append(property_probe)
    for label in ['fresh_fp16','A','B']:
        evidence=gate['native_exports'][label];er=Path(evidence['path'])
        tq.require((er/'EXPORT_COMPLETE.txt').is_file(),'Current native full export missing')
        for name in ['run.json','images.jsonl']:
            tq.require(vc.sha256(er/name)==evidence['sha256'][name],'Native quality export changed')
            paths.append(er/name)
        run=fp.read(er/'run.json')
        tq.require(run['scope']=='full_split' and run['image_count']==548 and
                   run['identity']['engine_sha256']==gate['engines'][label],
                   'Native export and quality Engine differ')
    for label in LABELS:
        ep=Path(config['engine_records'][label]);er,record=(load_qdq(ep) if label in ['A','B'] else tq.load_engine_record(ep))
        engine=er/'model.engine';tq.require(vc.sha256(engine)==record['engine_sha256']==gate['engines'][label],
                                          'Engine/quality identity mismatch: '+label)
        tq.require(device==record['device'],'Device/runtime changed')
        tq.verify_sources(record['source_sha256']);records[label]=record;engines[label]=engine
        paths.extend([ep,engine])
    runner=a.project/'build-jetson/detect_images'
    tq.require(vc.sha256(runner)==gate['runner_sha256'],'Quality runner differs')
    workload=fp.read(a.workload/'manifest.json');tq.require(workload['image_count']==16 and
        workload['confidence_threshold']==.25 and workload['iou_threshold']==.7 and workload['max_detections']==300,
        'Application workload changed')
    images=[a.workload/c['image'] for c in workload['cases']]
    for path,c in zip(images,workload['cases']):tq.require(vc.sha256(path)==c['image_sha256'],'JPEG changed')
    scene=next(c for c in fp.read(a.bundle/'manifest.json')['cases'] if c['name']=='scene')
    tensor=a.bundle/'scene.input.bin';tq.require(vc.sha256(tensor)==scene['input_sha256'],'Pure tensor changed')
    callers=[p for p in Path(__file__).parent.iterdir() if p.is_file()]
    paths.extend([runner,*images,tensor,a.bundle/'manifest.json',a.workload/'manifest.json',*callers])
    paths.extend(a.project/p for p in records['A']['source_sha256'])
    root=a.output.resolve();root.mkdir(parents=True,exist_ok=False)
    for scope in ['pure','application']:(root/scope).mkdir()
    app=dict(warmup=50,repeat=25,image_count=16,requests_per_round=400,
             image_filenames=[p.name for p in images],tegrastats_interval_ms=100)
    plan=dict(labels=LABELS,order=ORDER,baseline='fresh_fp16',quality_gate=gate,
       engines={k:dict(path=str(p),sha256=records[k]['engine_sha256']) for k,p in engines.items()},
       runner=str(runner),runner_sha256=vc.sha256(runner),tensor=str(tensor),
       application=app,pure=dict(fp.SETTINGS),environment=environment,device=device,
       full_device_properties=full_properties,
       caller_sha256={p.name:vc.sha256(p) for p in callers},
       historical_application_failure_resolved=config['historical_application_failure_resolved'],
       compatibility_status=config['compatibility_status'])
    vc.write_json(root/'plan.json',plan)
    before={str(p):vc.sha256(p) for p in paths};vc.write_json(root/'assets_before.json',before)
    try:
        for scope in ['pure','application']:
            for i,label in enumerate(ORDER,1):
                print(scope,i,'/',len(ORDER),label,flush=True);d=root/scope/f'{i:02d}_{label}'
                if scope=='pure':fp.monitored(fp.command_for('/usr/bin/trtexec',engines[label],tensor,d),d)
                else:
                    cmd=list(map(str,[runner,engines[label],d/'session',*images,'--preprocess','cuda',
                                      '--warmup','50','--repeat','25','--benchmark']))
                    monitored_application(cmd,d)
        for label in ['A','B']:
            print('Separate instrumented Profile',label,flush=True)
            d=root/(label+'_profile')
            fp.monitored(fp.command_for('/usr/bin/trtexec',engines[label],tensor,d,True),d)
    finally:
        after={str(p):vc.sha256(p) for p in paths};vc.write_json(root/'assets_after.json',after)
        current_properties=json.loads(subprocess.check_output([str(property_probe)],text=True))
        vc.write_json(root/'full_device_properties_after.json',current_properties)
        vc.write_json(root/'artifact_sha256.json',{str(p.relative_to(root)):vc.sha256(p)
          for p in sorted(root.rglob('*')) if p.is_file() and p.name!='artifact_sha256.json'})
    tq.require(before==after,'Measurement asset changed')
    tq.require(current_properties==full_properties,'Full device properties changed during measurement')
    audit(root,root/'review')


def audit(root,output):
    plan=fp.read(root/'plan.json');tq.require(plan['labels']==LABELS and plan['order']==ORDER,'Round order changed')
    validate_gate(plan['quality_gate'])
    for name,h in fp.read(root/'artifact_sha256.json').items():
        tq.require(vc.sha256(root/name)==h,'Raw artifact changed: '+name)
    tq.require(fp.read(root/'assets_before.json')==fp.read(root/'assets_after.json'),'Assets changed')
    tq.require(fp.read(root/'full_device_properties_after.json')==plan['full_device_properties'],
               'Full device properties changed')
    for n,h in plan['caller_sha256'].items():
        tq.require(vc.sha256(root.parent/'callers'/n)==h,'Frozen caller changed: '+n)
    tq.require(plan['caller_sha256'][Path(__file__).name]==vc.sha256(Path(__file__)),'Auditor changed')
    rounds=[];latencies=defaultdict(list);samples=defaultdict(list);processes=defaultdict(list);powers=[]
    issues=[]
    for scope in ['pure','application']:
        for i,label in enumerate(ORDER,1):
            d=root/scope/f'{i:02d}_{label}';cmd=fp.read(d/'command.json');execution=fp.read(d/'execution.json')
            tq.require(execution['returncode']==0,'Process failed')
            if scope=='pure':
                fp.validate_command(cmd,False)
                tq.require('--loadEngine='+plan['engines'][label]['path'] in cmd and
                           '--loadInputs=images:'+plan['tensor'] in cmd,'Wrong pure Engine/input')
                fp.validate_runtime_bindings((d/'run.log').read_text(),plan['tensor'])
                data=fp.read(d/'times.json');result=fp.trace_metrics(data);window=fp.formal_core(execution,result)
                latency=[x['computeMs'] for x in data]
            else:
                tq.require(cmd[0]==plan['runner'] and cmd[1]==plan['engines'][label]['path'] and
                    cmd[-7:]==['--preprocess','cuda','--warmup','50','--repeat','25','--benchmark'] and
                    [Path(p).name for p in cmd[3:-7]]==plan['application']['image_filenames'],'Wrong application command')
                entry=dict(id=d.name,backend='cuda',path=str(d.relative_to(root)))
                # Original validator: no tolerance changes, no omitted rows.
                result,values,_=analyze_round(root,entry,plan['application'])
                latency=values['request_ms'];s=fp.read(d/'session/summary.json')
                window=dict(start_unix_ns=math.ceil(s['measured_loop_start_unix_ns']/1e9+.25)*10**9,
                            end_unix_ns=math.floor(s['measured_loop_end_unix_ns']/1e9-.25)*10**9,
                            scope='Conservative complete-second interior of formal application loop')
                tq.require(window['end_unix_ns']>window['start_unix_ns'],'Empty formal monitoring window')
            power=[fp.read_power_mode(d/f'power_{x}.txt') for x in ['before','after']]
            tq.require(power[0]==power[1],'Power mode changed');powers.append(power[0])
            resources,process,selected,proc_selected=fp.resource_stats(d,window)
            latencies[(scope,label)].extend(latency);samples[(scope,label)].extend(selected);processes[(scope,label)].extend(proc_selected)
            warning='across different models of devices' in (d/'run.log').read_text()
            if warning:issues.append(dict(scope=scope,round=d.name,warning='device compatibility'))
            rounds.append(dict(scope=scope,label=label,id=d.name,result=result,window=window,
                               resources=resources,process=process,compatibility_warning=warning))
    tq.require(all(x==powers[0] for x in powers) and powers[0]==dict(name='25W',id=1),'Power mode differs from 25W/id1')
    grouped={}
    for scope in ['pure','application']:
        grouped[scope]={}
        for label in LABELS:
            ss=samples[(scope,label)];pp=processes[(scope,label)]
            m={k:fp.numeric_stats([x[k] for x in ss]) for k in ss[0] if k!='epoch_second'}
            for k in ['cpu_temperature_c','gpu_temperature_c','board_power_w','cpu_mhz_min','cpu_mhz_max',
                      'gpu_mhz_min','gpu_mhz_max','emc_mhz']:
                tq.require(m[k]['count']>0,'Formal resource unavailable: '+k)
            grouped[scope][label]=dict(latency=fp.stats(latencies[(scope,label)]),telemetry=m,
                telemetry_samples=len(ss),process_rss_mib=fp.numeric_stats([x['rss_mib'] for x in pp]),power_mode=powers[0])
    comparisons={}
    for label in ['A','B']:
        comparisons[label]={}
        for baseline in ['fresh_fp16','legacy_fp16']:
            pure=(1-grouped['pure'][label]['latency']['mean_ms']/grouped['pure'][baseline]['latency']['mean_ms'])*100
            app={k:grouped['application'][label]['latency'][k]<=grouped['application'][baseline]['latency'][k]
                 for k in ['mean_ms','p95_ms']}
            comparisons[label][baseline]=dict(pure_mean_latency_reduction_percent=pure,
                pure_target_pass=pure>=10,application_nonregression=app,
                application_target_pass=all(app.values()))
    profiles={};profile_resources={}
    for label in ['A','B']:
        d=root/(label+'_profile');cmd=fp.read(d/'command.json');fp.validate_command(cmd,True)
        tq.require('--loadEngine='+plan['engines'][label]['path'] in cmd and
                   '--loadInputs=images:'+plan['tensor'] in cmd,'Wrong separate Profile Engine/input')
        fp.validate_runtime_bindings((d/'run.log').read_text(),plan['tensor'])
        tq.require(fp.read(d/'execution.json')['returncode']==0,'Separate Profile failed')
        tq.require([fp.read_power_mode(d/f'power_{x}.txt') for x in ['before','after']]==[powers[0],powers[0]],
                   'Profile power mode changed')
        profiles[label]=fp.profile_layers(fp.read(d/'profile.json'),fp.read(d/'layers.json'))
        profile_resources[label]=fp.diagnostic_resources(d,fp.read(d/'execution.json'))
    output.mkdir(parents=True,exist_ok=False)
    result=dict(status='new_measurement_data_audited',plan=plan,rounds=rounds,grouped=grouped,
        comparisons=comparisons,compatibility_warnings=issues,profiles=profiles,profile_resources=profile_resources,
        historical_failure_resolved=plan['historical_application_failure_resolved'],
        deployment_accepted=False,long_term_stability_accepted=False,
        caveats=['Pure trtexec fixed tensor and enqueue-ahead are distinct from blocking application requests.',
                 'Application repeats sixteen warm-cache JPEGs, decoded each request; not video FPS.',
                 'Formal monitoring covers conservative interior subsets; CPU/GPU load and RAM are system-wide.',
                 'Four short rounds do not establish statistical significance, long-term stability or no throttling.',
                 'Instrumented profiles are separate; whole-process diagnostic resource windows include setup/warmup.',
                 'Data audit does not waive unresolved historical timing or compatibility issues.'])
    vc.write_json(output/'summary.json',result)
    (output/'DATA_AUDIT_COMPLETE.txt').write_text('PASS: new raw data audited with unchanged strict timing checks; deployment and unresolved historical issues are separate.\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    c=sub.add_parser('collect')
    for n in ['project','config','quality-gate','workload','bundle','output']:c.add_argument('--'+n,type=Path,required=True)
    c=sub.add_parser('audit');c.add_argument('--result',type=Path,required=True);c.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='collect':collect(a)
    else:audit(a.result,a.output)

if __name__=='__main__':main()
