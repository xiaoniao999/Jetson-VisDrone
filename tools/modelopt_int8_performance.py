#!/usr/bin/env python3
"""Paired FP16/ModelOpt INT8 on Orin; pure trtexec and application scopes separate."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shlex
import shutil

import fp16_engine_profile as fp
import trt_quality as tq
import visdrone_contract as contract
from analyze_cuda_benchmark import analyze_round, numeric_stats, read_power_mode, stats
from modelopt_int8_quality import load_qdq_engine
from trt_quality import device_info, load_engine_record, read_json, require, verify_sources
from visdrone_contract import sha256, write_json

ORDER=['fp16','int8','int8','fp16','int8','fp16','fp16','int8']


def application_command(runner,engine,directory,images):
    return list(map(str,[runner,engine,directory/'session',*images,
                        '--preprocess','cuda','--warmup','50','--repeat','25','--benchmark']))


def monitor_application(command,directory):
    # Reuse the identical monitor/process sampler. Replace only its trtexec-specific
    # argument validator, with an exact equality check against this round's frozen command.
    original=fp.validate_command
    fp.validate_command=lambda actual,profile: require(actual==command and not profile,
                                                       'Application monitor command differs')
    try:
        fp.monitored(command,directory)
    finally:
        fp.validate_command=original
    shutil.copyfile(directory/'run.log',directory/'run.txt')
    shutil.copyfile(directory/'timezone.txt',directory/'telemetry_timezone.txt')
    execution=read_json(directory/'execution.json')
    for side,key in [('start','launch_unix_ns'),('end','exit_unix_ns')]:
        (directory/(side+'.txt')).write_text(datetime.fromtimestamp(execution[key]/1e9,timezone.utc).isoformat())
    (directory/'command.txt').write_text(shlex.join(command))


def collect(args):
    tq.PROJECT=args.project.resolve(); contract.PROJECT=args.project.resolve()
    root=args.output
    require(not root.exists(),'Use a new measurement batch')
    require(args.quality.is_file(),'Separate full quality record is required')
    quality=read_json(args.quality)
    require(quality['status'] in ['pass','review_required'],'Quality comparison incomplete')
    require(quality['status']=='pass' or args.diagnostic_quality_failed,
            'Quality failed; only explicitly labelled diagnostic speed allowed')
    half_root,half=load_engine_record(args.fp16_record)
    int_root,quant=load_qdq_engine(args.int8_record)
    require(half['engine_sha256']=='561dc85a3f279875dcf8751236ed4c09bebba2f6b5d860daa54961e7fc07870b',
            'Accepted FP16 identity differs')
    require(quality['engine_sha256']==dict(fp16=half['engine_sha256'],int8=quant['engine_sha256']),
            'Quality does not apply to these Engines')
    engines={'fp16':half_root/'model.engine','int8':int_root/'model.engine'}
    records={'fp16':half,'int8':quant}
    require(all(sha256(engines[k])==r['engine_sha256'] for k,r in records.items()),'Engine changed')
    device=device_info(args.project/'build-jetson/cuda_device_info')
    require(device==half['device']==quant['device'],'Build/run device differs')
    verify_sources(half['source_sha256']); verify_sources(quant['source_sha256'])
    manifest=read_json(args.workload/'manifest.json')
    require(manifest['image_count']==16 and manifest['confidence_threshold']==.25
            and manifest['iou_threshold']==.7 and manifest['max_detections']==300,'Wrong application workload')
    images=[args.workload/c['image'] for c in manifest['cases']]
    require(len(images)==16,'Sixteen JPEGs required')
    for path,case in zip(images,manifest['cases']):
        require(sha256(path)==case['image_sha256'],'Workload image changed')
    bundle=read_json(args.bundle/'manifest.json')
    scene=next(c for c in bundle['cases'] if c['name']=='scene')
    require(sha256(args.bundle/'scene.input.bin')==scene['input_sha256'],'Pure inference tensor changed')
    root.mkdir(parents=True)
    for kind in ['pure','application']:(root/kind).mkdir()
    plan=dict(order=ORDER,application=dict(warmup=50,repeat=25,image_count=16,requests_per_round=400,
              image_filenames=[p.name for p in images],tegrastats_interval_ms=100),
              pure=dict(warmup_ms=2000,minimum_iterations=400,infStreams=1,noDataTransfers=True),
              quality=quality,engines={k:dict(path=str(p),sha256=records[k]['engine_sha256']) for k,p in engines.items()},
              runner=str(args.project/'build-jetson/detect_images'),pure_tensor=str(args.bundle/'scene.input.bin'),
              environment={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS',
                'MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM']})
    write_json(root/'plan.json',plan)
    paths=[*engines.values(),args.fp16_record,args.int8_record,args.quality,args.workload/'manifest.json',
           args.bundle/'scene.input.bin',args.project/'build-jetson/detect_images',*images]
    before={str(p):sha256(p) for p in paths}
    write_json(root/'assets_before.json',before)
    for kind in ['pure','application']:
        for index,label in enumerate(ORDER,1):
            directory=root/kind/f'{index:02d}_{label}'
            print(f'{kind} {index}/{len(ORDER)} {label}',flush=True)
            if kind=='pure':
                command=fp.command_for('/usr/bin/trtexec',engines[label],args.bundle/'scene.input.bin',directory)
                fp.monitored(command,directory)
            else:
                command=application_command(args.project/'build-jetson/detect_images',engines[label],directory,images)
                monitor_application(command,directory)
    after={str(p):sha256(p) for p in paths}
    write_json(root/'assets_after.json',after)
    require(before==after,'Measurement assets changed')
    verify_sources(half['source_sha256']); verify_sources(quant['source_sha256'])
    write_json(root/'artifact_sha256.json',{str(p.relative_to(root)):sha256(p)
               for p in sorted(root.rglob('*')) if p.is_file()})
    audit(root)


def audit(root, output=None):
    # Explicit partial review writes to a NEW sibling directory. It never changes
    # failed raw evidence or creates the full paired-measurement completion marker.
    scopes=['pure'] if output is not None else ['pure','application']
    for name,digest in read_json(root/'artifact_sha256.json').items():
        require(sha256(root/name)==digest,'Raw measurement artifact changed: '+name)
    plan=read_json(root/'plan.json')
    require(read_json(root/'assets_before.json')==read_json(root/'assets_after.json'),'Asset snapshots differ')
    require(plan['order']==ORDER,'Round order differs')
    rounds=[]; values=defaultdict(list); telemetry=defaultdict(list); process=defaultdict(list)
    powers=[]
    for kind in scopes:
        for index,label in enumerate(ORDER,1):
            directory=root/kind/f'{index:02d}_{label}'
            power=[read_power_mode(directory/f'power_{s}.txt') for s in ['before','after']]
            require(power[0]==power[1],'Power mode changed within round'); powers.append(power[0])
            execution=read_json(directory/'execution.json')
            if kind=='pure':
                command=read_json(directory/'command.json'); fp.validate_command(command,False)
                require('--loadEngine='+plan['engines'][label]['path'] in command,'Wrong pure Engine')
                require('--loadInputs=images:'+plan['pure_tensor'] in command,'Wrong pure input')
                fp.validate_runtime_bindings((directory/'run.log').read_text(),plan['pure_tensor'])
                trace=read_json(directory/'times.json'); result=fp.trace_metrics(trace)
                window=fp.formal_core(execution,result)
                values[(kind,label)].extend(r['computeMs'] for r in trace)
            else:
                command=read_json(directory/'command.json')
                require(command[0]==plan['runner'] and command[1]==plan['engines'][label]['path']
                        and command[-7:]==['--preprocess','cuda','--warmup','50','--repeat','25','--benchmark'],
                        'Wrong application Engine or settings')
                require([Path(p).name for p in command[3:-7]]==plan['application']['image_filenames'],
                        'Application images differ')
                entry=dict(id=directory.name,backend='cuda',path=str(directory.relative_to(root)))
                result,raw,_=analyze_round(root,entry,plan['application'])
                summary=read_json(directory/'session/summary.json')
                window=dict(start_unix_ns=math.ceil(summary['measured_loop_start_unix_ns']/1e9+.25)*10**9,
                            end_unix_ns=math.floor(summary['measured_loop_end_unix_ns']/1e9-.25)*10**9,
                            scope='Conservative complete-second interior of the application formal loop')
                require(window['end_unix_ns']>window['start_unix_ns'],'Empty application window')
                values[(kind,label)].extend(raw['request_ms'])
            resources,proc,samples,selected=fp.resource_stats(directory,window)
            telemetry[(kind,label)].extend(samples); process[(kind,label)].extend(selected)
            rounds.append(dict(kind=kind,precision=label,id=directory.name,power_mode=power[0],
                result=result,window=window,telemetry=resources,process=proc))
    require(all(p==powers[0] for p in powers),'Power mode differs between rounds')
    grouped={}
    for kind in scopes:
        grouped[kind]={}
        for label in ['fp16','int8']:
            samples=telemetry[(kind,label)]; selected=process[(kind,label)]
            metrics={k:numeric_stats([s[k] for s in samples]) for k in samples[0] if k!='epoch_second'}
            grouped[kind][label]=dict(latency=stats(values[(kind,label)]),samples=len(values[(kind,label)]),
                telemetry_samples=len(samples),telemetry=metrics,
                process_rss_mib=numeric_stats([s['rss_mib'] for s in selected]),power_mode=powers[0])
        base=grouped[kind]['fp16']['latency']['mean_ms']; candidate=grouped[kind]['int8']['latency']['mean_ms']
        grouped[kind]['mean_latency_reduction_percent']=(1-candidate/base)*100
    result=dict(status='pure_scope_audited_application_not_accepted' if output is not None
                else 'paired_measurements_audited',plan=plan,rounds=rounds,grouped=grouped,
                scope='Four short rounds per Engine per scope; no long-term stability/significance/no-throttling claim',
                caveats=['Pure trtexec uses a fixed real tensor, managed I/O and enqueue-ahead; not blocking application throughput',
                         'Application uses sixteen warm-cache JPEGs decoded each request; not video FPS',
                         'Formal monitoring covers conservative interior subsets only; system RAM/load is not process-exclusive memory',
                         'Quantization quality is recorded separately; speed does not imply quality acceptance'])
    if output is not None:
        output.mkdir(parents=True,exist_ok=False)
        result['application_status']='not_accepted_strict_audit_failed; original raw files retained'
        result['raw_artifact_manifest_sha256']=sha256(root/'artifact_sha256.json')
        write_json(output/'summary.json',result)
        (output/'PURE_REVIEW_COMPLETE.txt').write_text('PASS: pure scope only; application has NOT passed strict audit.\n')
    else:
        write_json(root/'summary.json',result)
        (root/'PAIRED_MEASUREMENT_COMPLETE.txt').write_text('PASS: paired pure and application timing/resources audited; quality status remains separate.\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('collect')
    for name in ['project','quality','fp16-record','int8-record','workload','bundle','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--diagnostic-quality-failed',action='store_true')
    p=sub.add_parser('audit'); p.add_argument('--result',type=Path,required=True)
    p=sub.add_parser('audit-pure'); p.add_argument('--result',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='collect':collect(args)
    elif args.command=='audit-pure':audit(args.result,args.output)
    else:audit(args.result)


if __name__=='__main__':main()
