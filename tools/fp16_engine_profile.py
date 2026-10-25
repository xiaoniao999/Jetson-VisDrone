#!/usr/bin/env python3
"""Reuse a quality-accepted FP16 engine: trtexec-only baseline, separate profile, portable audit.

Standard library only on Jetson. Never builds an engine or changes clocks/power.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

from analyze_cuda_benchmark import (analyze_telemetry, local_path, numeric_stats,
    parse_telemetry_line, parse_timezone, read_power_mode, stats)
from analyze_fp16_project import extended_telemetry
from trt_quality import device_info, load_engine_record, require
from visdrone_contract import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = dict(version=1, rounds=3, minimum_iterations=400, warmup_ms=2000,
    duration_seconds=0, inference_streams=1, telemetry_interval_ms=100,
    cuda_graph=False, spin_wait=False, data_transfers=False, input_shape=[1,3,640,640],
    input_name='images', percentile_method='nearest-rank',
    workload='one fixed real-image FP32 tensor repeated; no JPEG decode, preprocessing, NMS or per-request transfers')
COMPLETE = 'PROFILE_COMPLETE.txt'
SOURCE_FILES = ('fp16_engine_profile.py','analyze_cuda_benchmark.py','analyze_fp16_project.py',
                'compare_cuda_preprocess.py','compare_multi_image.py','compare_image_detection.py',
                'trt_quality.py','visdrone_contract.py','run_fp16_engine_profile.sh')


def read(path):
    return json.loads(Path(path).read_text())


def run_log(command, path):
    with path.open('w') as stream:
        subprocess.run(list(map(str,command)),stdout=stream,stderr=subprocess.STDOUT,check=True)


def csv_write(path, rows):
    import csv
    require(bool(rows),f'No rows for {path}')
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v
                         for k,v in row.items()} for row in rows)


def finite(value, label, positive=False):
    require(type(value) in (int,float) and math.isfinite(value) and value >= 0,
            f'Invalid {label}: {value!r}')
    require(not positive or value>0,f'{label} must be positive')
    return value


def command_for(binary, engine, tensor, directory, profile=False):
    # No --onnx/--saveEngine/precision flags: existing serialized engine only.
    command=[str(binary),f'--loadEngine={engine}',f'--loadInputs=images:{tensor}',
        '--noDataTransfers','--infStreams=1','--warmUp=2000','--duration=0','--iterations=400',
        '--avgRuns=100','--percentile=50,95',f'--exportTimes={directory / "times.json"}']
    if profile:
        command+=['--dumpProfile','--separateProfileRun',f'--exportProfile={directory / "profile.json"}',
                  '--dumpLayerInfo',f'--exportLayerInfo={directory / "layers.json"}']
    return command


def validate_command(command, profile):
    expected={'--loadEngine','--loadInputs','--noDataTransfers','--infStreams','--warmUp','--duration',
        '--iterations','--avgRuns','--percentile','--exportTimes'}
    if profile:
        expected|={'--dumpProfile','--separateProfileRun','--exportProfile','--dumpLayerInfo','--exportLayerInfo'}
    require(isinstance(command,list) and len(command)>1,'Missing trtexec command')
    keys=[x.split('=')[0] for x in command[1:]]
    require(len(keys)==len(set(keys)) and set(keys)==expected,'Unexpected trtexec options or profiling in formal run')
    for flag in ('--noDataTransfers','--infStreams=1','--warmUp=2000','--duration=0','--iterations=400',
                 '--avgRuns=100','--percentile=50,95'):
        require(flag in command,f'Wrong benchmark setting: {flag}')


def validate_bindings(inspection):
    require(inspection.get('Bindings')==['images','output0'],'Unexpected Engine binding names')
    tensors=[t for layer in inspection['Layers'] for t in layer.get('Inputs',[])+layer.get('Outputs',[])]
    for name in ('images','output0'):
        matching=[v for v in tensors if v.get('Name')==name]
        require(matching and all(re.search(r'\b(?:Float|FP32)\b',v.get('Format/Datatype','')) for v in matching),
            f'Expected FP32 {name}')
        if name=='images':require(all(v.get('Dimensions')==[1,3,640,640] for v in matching),'Expected static input shape')
    # Optimized Concat can expose output0 as [1,11,8400] and [1,4,8400] alias slices.
    # Layer Inspector dimensions are not authoritative binding dimensions. Check the actual runtime log below.


def validate_runtime_bindings(log, input_path):
    for direction,name,shape in [('Input','images','1x3x640x640'),('Output','output0','1x15x8400')]:
        found=re.findall(r'\b'+direction+r' binding for '+name+r' with dimensions ([0-9x]+)\b',log)
        require(found and all(v==shape for v in found),f'Runtime binding dimensions differ: {name}')
    require('Using values loaded from '+input_path+' for input images' in log
            and 'Using random values for input images' not in log,'Runtime did not load the fixed real input')


def preflight(args):
    project=args.project.resolve()
    require(abs(time.time()-args.host_unix_time)<=600,'Jetson and host clocks differ by over 10 minutes')
    root,record=load_engine_record(args.engine_record)
    engine=root/record['engine_file']
    require(record['build_profile']=='fp16_mixed_fp32_io_no_tf32','Expected existing accepted mixed FP16 engine')
    validate_bindings(read(root/'layers.json'))
    require(sha256(engine)==record['engine_sha256'],'Engine binary SHA256 differs')
    binary=Path(shutil.which(str(args.trtexec)) or str(args.trtexec)).resolve()
    require(binary.is_file() and sha256(binary)==record['trtexec_sha256'],
            'trtexec binary differs from recorded builder; review runtime/version before this controlled experiment')
    device=device_info(args.device_probe)
    require(device==record['device'],'Device/CUDA runtime differs from existing engine evidence; review compatibility')
    gate=read(args.quality_gate)
    require(gate.get('full_quality_passed') is True and gate.get('splits')==['val','test-dev']
            and gate['engine_sha256']['fp16']==record['engine_sha256']
            and gate['onnx_sha256']==record['onnx_sha256'] and gate['device']==device,
            'Existing full-quality gate does not match this FP16 engine/device')
    for relative,digest in gate['source_sha256'].items():
        require(sha256(local_path(project,relative))==digest,f'Quality core source differs: {relative}')
    bundle=args.bundle.resolve()
    reference=read(bundle/'manifest.json')
    cases=[v for v in reference['cases'] if v['name']=='scene']
    require(len(cases)==1 and reference['onnx_sha256']==record['onnx_sha256'],'Wrong fixed real input reference')
    tensor=bundle/'scene.input.bin'
    require(tensor.stat().st_size==3*640*640*4 and sha256(tensor)==cases[0]['input_sha256'],
            'Real-image FP32 input bytes/SHA256 differ')
    from array import array
    values=array('f');values.frombytes(tensor.read_bytes())
    require(sys.byteorder=='little' and values.itemsize==4 and all(math.isfinite(v) and 0<=v<=1 for v in values),
            'Expected finite little-endian normalized FP32 input')
    help_result=subprocess.run([str(binary),'--help'],capture_output=True,text=True)
    help_text=help_result.stdout+help_result.stderr
    for flag in ('--loadEngine','--loadInputs','--exportTimes','--exportProfile','--exportLayerInfo',
                 '--noDataTransfers','--separateProfileRun','--infStreams','--percentile'):
        require(flag in help_text,f'Installed trtexec does not expose {flag}')
    for tool in ('tegrastats','nvpmodel','sudo'):
        require(shutil.which(tool),f'Missing board monitor command: {tool}')
    installed=subprocess.run(['dpkg-query','-W','-f=${Package} ${Version}\n','libnvinfer*'],capture_output=True,text=True)
    result=dict(version=1,device=device,engine_sha256=record['engine_sha256'],onnx_sha256=record['onnx_sha256'],
        trtexec_sha256=sha256(binary),input_sha256=sha256(tensor),input_bytes=tensor.stat().st_size,
        input_reference=cases[0]['name'],source_image_sha256=reference.get('source_image_sha256'),
        input_shape=[1,3,640,640],settings=SETTINGS,host_clock_offset_seconds=time.time()-args.host_unix_time,
        python=platform.python_version(),system=list(platform.uname()),
        optional_tools={name:shutil.which(name) for name in ('nsys','ncu')},
        installed_tensorrt_packages=installed.stdout.strip(),
        environment={key:__import__('os').environ.get(key) for key in
                     ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM')},
        caller_source_sha256={name:sha256(Path(__file__).parent/name) for name in SOURCE_FILES},
        compatibility='GPU/runtime/binary/asset identity checked; actual deserialization confirmed only after real trtexec runs')
    require(all(value=='4' for value in result['environment'].values()),'Expected all four thread environment values = 4')
    return result,dict(engine_root=root,record=record,engine=engine,binary=binary,tensor=tensor,
                       help=help_text,gate=gate,reference=reference)


def proc_sample(pid):
    """RSS/HWM are process values, distinct from shared board RAM; CPU ticks include threads."""
    directory=Path('/proc')/str(pid)
    try:
        status=(directory/'status').read_text()
        tail=(directory/'stat').read_text().rsplit(')',1)[1].split()
        rss=re.search(r'^VmRSS:\s+(\d+) kB$',status,re.M)
        hwm=re.search(r'^VmHWM:\s+(\d+) kB$',status,re.M)
        if not rss or not hwm:return None
        return dict(unix_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),rss_mib=int(rss[1])/1024,
                    observed_lifetime_hwm_mib=int(hwm[1])/1024,cpu_ticks=int(tail[11])+int(tail[12]))
    except (FileNotFoundError,ProcessLookupError):
        return None


def monitored(command, directory):
    validate_command(command, '--dumpProfile' in command)
    directory.mkdir()
    write_json(directory/'command.json',command)
    (directory/'timezone.txt').write_text(datetime.now().astimezone().strftime('%z'))
    run_log(['nvpmodel','-q'],directory/'power_before.txt')
    pid_file=directory/'monitor.pid'
    with (directory/'monitor_errors.txt').open('w') as errors:
        monitor=subprocess.Popen(['sudo','-n','/bin/sh','-c',
            'umask 022; printf "%s\\n" "$$" > "$1"; shift; exec "$@"','monitor',str(pid_file),
            shutil.which('tegrastats'),'--interval','100','--logfile',str(directory/'tegrastats.txt')],
            stdout=errors,stderr=errors)
        try:
            time.sleep(.4)
            require(monitor.poll() is None,'Telemetry exited before trtexec')
            with (directory/'run.log').open('w') as log:
                launch_wall,launch_mono=time.time_ns(),time.monotonic_ns()
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                samples=[]
                try:
                    while process.poll() is None:
                        sample=proc_sample(process.pid)
                        if sample:samples.append(sample)
                        time.sleep(.1)
                    exit_code=process.wait()
                except BaseException:
                    process.terminate()
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
                    raise
                exit_mono,exit_wall=time.monotonic_ns(),time.time_ns()
            require(monitor.poll() is None,'Telemetry exited during trtexec; incomplete monitoring')
            write_json(directory/'process_samples.json',samples)
            write_json(directory/'execution.json',dict(launch_unix_ns=launch_wall,launch_monotonic_ns=launch_mono,
                exit_unix_ns=exit_wall,exit_monotonic_ns=exit_mono,returncode=exit_code,
                clock_ticks_per_second=__import__('os').sysconf('SC_CLK_TCK')))
            run_log(['nvpmodel','-q'],directory/'power_after.txt')
            require(exit_code==0,f'trtexec failed ({exit_code}); see {directory}/run.log')
        finally:
            if monitor.poll() is None:
                if pid_file.is_file() and pid_file.read_text().strip().isdigit() and int(pid_file.read_text())>1:
                    subprocess.run(['sudo','-n','/bin/kill','-TERM',pid_file.read_text().strip()],check=False)
                else:monitor.terminate()
            try:monitor.wait(timeout=10)
            except subprocess.TimeoutExpired:monitor.kill();monitor.wait()


def trace_metrics(rows):
    require(isinstance(rows,list) and len(rows)>=SETTINGS['minimum_iterations'],'Too few formal trtexec iterations')
    required=('startEnqMs','endEnqMs','startComputeMs','endComputeMs','h2dMs','computeMs','d2hMs','latencyMs')
    for index,row in enumerate(rows):
        for key in required:finite(row[key],f'trace {index} {key}',positive=key=='computeMs')
        require(row['startComputeMs']>=SETTINGS['warmup_ms']-.01,'Exported trace includes warmup')
        require(row['endComputeMs']>row['startComputeMs'] and row['endEnqMs']>=row['startEnqMs'],
                'Reversed trtexec timing interval')
        # NVIDIA's JSON export uses rounded decimal timestamps; tolerate its rounding, not missing transfers.
        require(math.isclose(row['endComputeMs']-row['startComputeMs'],row['computeMs'],abs_tol=.2,rel_tol=.001),
                'computeMs differs from GPU event timestamps')
        require(row['h2dMs']<=.001 and row['d2hMs']<=.001,'Expected --noDataTransfers pure inference')
        require(math.isclose(row['latencyMs'],row['computeMs'],abs_tol=.01,rel_tol=.001),'Pure GPU latency scope differs')
        if index:
            require(row['startComputeMs']>=rows[index-1]['startComputeMs'],'GPU trace moves backwards')
    span=max(r['endComputeMs'] for r in rows)-min(r['startComputeMs'] for r in rows)
    require(span>0,'Empty formal GPU timing span')
    return dict(iterations=len(rows),compute=stats([r['computeMs'] for r in rows]),
        enqueue=stats([r['endEnqMs']-r['startEnqMs'] for r in rows]),
        gpu_timeline_span_ms=span,throughput_requests_per_second=len(rows)*1000/span,
        first_compute_ms=min(r['startComputeMs'] for r in rows),last_compute_ms=max(r['endComputeMs'] for r in rows))


def formal_core(execution, trace):
    """Conservative inner window using launch/exit bounds, not an invented absolute GPU-zero anchor.

    GPU event zero is after process launch. Last formal GPU work finishes before
    process exit. With measured duration D, formal start <= exit-D and formal end
    >= launch+last_relative_event. Their intersection is inside the formal run.
    Round inward to full telemetry seconds, with an additional 250 ms guard.
    """
    launch,exit=execution['launch_unix_ns'],execution['exit_unix_ns']
    wall=exit-launch
    mono=execution['exit_monotonic_ns']-execution['launch_monotonic_ns']
    require(wall>0 and abs(wall-mono)<=100_000_000,'Wall clock stepped during measurement')
    start=math.ceil((exit-trace['gpu_timeline_span_ms']*1e6)/1e9+.25)*1_000_000_000
    end=math.floor((launch+trace['last_compute_ms']*1e6)/1e9-.25)*1_000_000_000
    require(launch<start<end<exit and end-start>=2_000_000_000,
            'No >=2s conservative formal monitoring window; retain data and review startup/export overhead')
    return dict(start_unix_ns=start,end_unix_ns=end,
        method='Conservative inner subset of formal GPU interval using process launch/exit bounds and GPU elapsed timestamps; rounded inward to full seconds plus 250ms guard',
        assumptions='CUDA event milliseconds represent elapsed wall duration; no wall-clock step; not an exact absolute GPU timeline mapping',
        scope='Formal interior subset only; not all formal iterations and not startup/warmup')


def resource_stats(directory, window):
    start,end=window['start_unix_ns'],window['end_unix_ns']
    offset=(directory/'timezone.txt').read_text()
    summary=analyze_telemetry(directory/'tegrastats.txt',start,end,offset,100)
    samples=[]
    for line in (directory/'tegrastats.txt').read_text().splitlines():
        parsed=parse_telemetry_line(line,parse_timezone(offset))
        if parsed and start/1e9<=parsed['epoch_second'] and parsed['epoch_second']+1<=end/1e9:
            samples.append(dict(epoch_second=parsed['epoch_second'],**parsed['values'],**extended_telemetry(line)))
    require(len(samples)==summary['selected_samples'],'Formal monitoring window selection differs')
    summary['metrics'].update({k:numeric_stats([r[k] for r in samples]) for k in samples[0] if k!='epoch_second'})
    process=read(directory/'process_samples.json')
    for entry in process:
        finite(entry['rss_mib'],'process RSS')
        finite(entry['observed_lifetime_hwm_mib'],'process observed HWM')
        require(type(entry['cpu_ticks']) is int and entry['cpu_ticks']>=0,'Invalid process CPU ticks')
    selected=[v for v in process if start<=v['unix_ns']<end]
    require(all(v['rss_mib']>0 and v['observed_lifetime_hwm_mib']>0 for v in selected),
            'No resident process memory observed during formal core')
    require(len(selected)>=max(2,math.floor((end-start)/1e9*5)),'Missing process samples in formal window')
    require(all(a['monotonic_ns']<b['monotonic_ns'] and a['unix_ns']<=b['unix_ns'] for a,b in zip(process,process[1:])),
            'Process sample clock moves backwards')
    require(selected[0]['unix_ns']<=start+250_000_000 and selected[-1]['unix_ns']>=end-250_000_000,
            'Process samples do not cover both ends of formal core')
    require(all(b['unix_ns']-a['unix_ns']<=350_000_000 for a,b in zip(selected,selected[1:])),
            'Process sampling has a gap inside formal core')
    cpu=[]
    execution=read(directory/'execution.json')
    for a,b in zip(selected,selected[1:]):
        require(b['cpu_ticks']>=a['cpu_ticks'],'Process CPU ticks move backwards')
        cpu.append((b['cpu_ticks']-a['cpu_ticks'])/execution['clock_ticks_per_second'] /
                   ((b['monotonic_ns']-a['monotonic_ns'])/1e9)*100)
    proc=dict(selected_samples=len(selected),rss_mib=numeric_stats([v['rss_mib'] for v in selected]),
        cpu_percent_one_core=numeric_stats(cpu),
        observed_lifetime_hwm_mib=numeric_stats([v['observed_lifetime_hwm_mib'] for v in process]),
        scope='RSS/CPU sampled within formal interior; CPU 100%=one core, can exceed100%; HWM observations cover process lifetime including startup/warmup')
    return summary,proc,samples,selected


def diagnostic_resources(directory, execution):
    """Profile process has two internal runs; report its whole-process scope separately."""
    start,end=execution['launch_unix_ns'],execution['exit_unix_ns']
    offset=(directory/'timezone.txt').read_text()
    telemetry=analyze_telemetry(directory/'tegrastats.txt',start,end,offset,100)
    rows=[]
    for line in (directory/'tegrastats.txt').read_text().splitlines():
        parsed=parse_telemetry_line(line,parse_timezone(offset))
        if parsed and parsed['epoch_second']<end/1e9 and parsed['epoch_second']+1>start/1e9:
            rows.append(extended_telemetry(line))
    require(len(rows)==telemetry['selected_samples'],'Profile diagnostic telemetry selection differs')
    telemetry['metrics'].update({key:numeric_stats([row[key] for row in rows]) for key in rows[0]})
    process=read(directory/'process_samples.json')
    require(len(process)>1,'Missing profile process memory samples')
    for row in process:
        finite(row['rss_mib'],'diagnostic RSS');finite(row['observed_lifetime_hwm_mib'],'diagnostic HWM')
    return dict(scope='Entire separate profile process, including engine loading, warmup, unprofiled and instrumented passes; <=1 second telemetry boundary uncertainty. Not formal baseline resources.',
        telemetry=telemetry,rss_mib=numeric_stats([v['rss_mib'] for v in process]),
        observed_lifetime_hwm_mib=numeric_stats([v['observed_lifetime_hwm_mib'] for v in process]))


def profile_layers(data, inspection):
    require(isinstance(data,list) and len(data)>1 and type(data[0].get('count')) is int and data[0]['count']>0,
            'Missing real profiler invocation count')
    count=data[0]['count']
    layers=inspection.get('Layers')
    require(isinstance(layers,list) and layers,'Missing runtime Engine Inspector layers')
    lookup={v['Name']:v for v in layers}
    require(len(lookup)==len(layers),'Duplicate Engine Inspector layer names')
    rows=[];seen=set()
    for value in data[1:]:
        name=value['name']
        require(name not in seen,'Duplicate profiler layer name');seen.add(name)
        for key in ('timeMs','averageMs','medianMs','percentage'):finite(value[key],f'{name} {key}')
        # NVIDIA averages over each layer's own callback vector, not the global header count.
        # Retain that value and use global-count amortization for additive module/type groups.
        require(value['averageMs']<=value['timeMs']+.001 and
                ((value['averageMs']>0)==(value['timeMs']>0)), 'Invalid profiler per-layer average')
        info=lookup.get(name,{})
        modules=sorted(set(re.findall(r'/model\.(\d+)(?=/|\b)',name)),key=int)
        rows.append(dict(name=name,layer_type=info.get('LayerType','unmapped'),
            module_group='+'.join('model.'+m for m in modules) or 'unattributed',
            average_ms=value['timeMs']/count,reported_average_ms=value['averageMs'],
            median_ms=value['medianMs'],total_ms=value['timeMs'],
            percentage=value['percentage'],tactic=info.get('TacticName',''),
            input_formats=sorted({t.get('Format/Datatype','unknown') for t in info.get('Inputs',[])}),
            output_formats=sorted({t.get('Format/Datatype','unknown') for t in info.get('Outputs',[])})))
    total=math.fsum(v['average_ms'] for v in rows)
    require(total>0 and abs(math.fsum(v['percentage'] for v in rows)-100)<=1,'Empty/inconsistent per-layer profile')
    def group(key):
        groups=defaultdict(list)
        for r in rows:groups[r[key]].append(r)
        return sorted([dict(group=name,layers=len(values),average_ms=math.fsum(v['average_ms'] for v in values),
                            percentage=math.fsum(v['average_ms'] for v in values)/total*100)
                       for name,values in groups.items()],key=lambda v:v['average_ms'],reverse=True)
    return dict(invocations=count,sum_layer_average_ms=total,
        layers=sorted(rows,key=lambda v:v['average_ms'],reverse=True),by_type=group('layer_type'),
        by_module=group('module_group'),unmapped_layers=sum(v['layer_type']=='unmapped' for v in rows),
        unmapped_time_percentage=math.fsum(v['percentage'] for v in rows if v['layer_type']=='unmapped'),
        scope='Separate instrumented run; average_ms=timeMs/global invocation count for additive attribution; '
              'reported_average_ms retains NVIDIA mean over that layer\'s own callbacks. '
              'Fused engine layer attribution, not primitive-op isolation. '
              'Cross-module fusions remain joint groups. Summed layer time may differ from unprofiled inference, especially with auxiliary streams.')


def memory_log_observations(text):
    return [line for line in text.splitlines() if 'MemUsageChange' in line or
            re.search(r'(?:engine|context|activation|device).*memory|memory.*(?:engine|context|activation)',line,re.I)]


def freeze_artifacts(output):
    write_json(output/'artifact_sha256.json',{str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*'))
        if p.is_file() and p.name not in ('artifact_sha256.json','summary.json','report.md',COMPLETE,'INCOMPLETE.txt')
        and not p.name.endswith('.derived.csv')})


def collect(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    (output/'INCOMPLETE.txt').write_text('Collection/audit not complete; no real performance acceptance implied.\n')
    check,assets=preflight(args)
    write_json(output/'preflight.json',check)
    write_json(output/'plan.json',SETTINGS)
    write_json(output/'quality_gate.json',assets['gate'])
    write_json(output/'reference.json',assets['reference'])
    (output/'trtexec_help.txt').write_text(assets['help'])
    inputs=output/'input';inputs.mkdir();shutil.copy2(assets['tensor'],inputs/'scene.input.bin')
    evidence=output/'engine_evidence';evidence.mkdir()
    for name in ('engine.json','command.json','build.log','layers.json','ENGINE_COMPLETE.txt'):
        shutil.copy2(assets['engine_root']/name,evidence/name)
    sources=output/'source_snapshot';sources.mkdir()
    for name in SOURCE_FILES:shutil.copy2(Path(__file__).parent/name,sources/name)
    paths=[assets['engine'],assets['binary'],assets['tensor'],inputs/'scene.input.bin',args.engine_record.resolve(),args.quality_gate.resolve(),
           args.device_probe.resolve(),args.bundle.resolve()/'manifest.json']
    paths += [local_path(args.project,p) for p in assets['gate']['source_sha256']]
    paths += [Path(__file__).parent/n for n in SOURCE_FILES]
    before={str(p.resolve()):sha256(p) for p in paths}
    write_json(output/'assets_before.json',before)
    subprocess.run(['sudo','-v'],check=True)
    for i in range(1,4):
        directory=output/f'{i:02}_baseline'
        print(f'[2/4] FP16 pure inference round {i}/3; log: {directory}/run.log',flush=True)
        monitored(command_for(assets['binary'],assets['engine'],inputs/'scene.input.bin',directory),directory)
    directory=output/'04_profile'
    print(f'[3/4] Separate per-layer profile; log: {directory}/run.log',flush=True)
    monitored(command_for(assets['binary'],assets['engine'],inputs/'scene.input.bin',directory,True),directory)
    require(device_info(args.device_probe)==check['device'],'GPU/runtime changed during experiment')
    after={str(p.resolve()):sha256(p) for p in paths}
    write_json(output/'assets_after.json',after)
    require(before==after,'Engine/input/core source/binary changed during experiment')
    freeze_artifacts(output)
    print('[4/4] Audit real timings, formal-window resources and measured layer profile',flush=True)
    audit(output)


def audit(output):
    output=Path(output).resolve()
    # Never leave a stale success marker after a failed re-audit.
    (output/COMPLETE).unlink(missing_ok=True)
    manifest=read(output/'artifact_sha256.json')
    required={'plan.json','preflight.json','quality_gate.json','reference.json','assets_before.json','assets_after.json',
              'engine_evidence/engine.json','input/scene.input.bin','04_profile/profile.json','04_profile/layers.json'}
    required|={'source_snapshot/'+name for name in SOURCE_FILES}
    for name in ['01_baseline','02_baseline','03_baseline','04_profile']:
        required|={f'{name}/{file}' for file in ('command.json','execution.json','times.json','run.log',
                    'process_samples.json','tegrastats.txt','timezone.txt','power_before.txt','power_after.txt')}
    require(required<=manifest.keys(),'Missing required audit evidence')
    for name,digest in manifest.items():
        require(sha256(local_path(output,name))==digest,f'Profile artifact changed: {name}')
    require(read(output/'plan.json')==SETTINGS,'Unexpected experiment plan')
    pre=read(output/'preflight.json');gate=read(output/'quality_gate.json')
    _,engine=load_engine_record(output/'engine_evidence/engine.json')
    validate_bindings(read(output/'engine_evidence/layers.json'))
    require(gate['full_quality_passed'] is True and gate['splits']==['val','test-dev'] and gate['device']==pre['device']
        and engine['device']==pre['device'] and engine['build_profile']=='fp16_mixed_fp32_io_no_tf32'
        and engine['engine_sha256']==gate['engine_sha256']['fp16']==pre['engine_sha256']
        and engine['onnx_sha256']==pre['onnx_sha256']==gate['onnx_sha256'],'Wrong engine, quality or device identity')
    require((output/'input/scene.input.bin').stat().st_size==pre['input_bytes']==3*640*640*4
            and sha256(output/'input/scene.input.bin')==pre['input_sha256'],'Fixed input changed')
    before,after=read(output/'assets_before.json'),read(output/'assets_after.json')
    require(before==after,'Inputs/source/binary changed during measurement')
    require(set(pre['caller_source_sha256'])==set(SOURCE_FILES),'Missing caller source identity')
    for name,digest in pre['caller_source_sha256'].items():
        require(sha256(output/'source_snapshot'/name)==digest and any(
            Path(key).name==name and value==digest for key,value in before.items()),
            f'Captured source differs: {name}')
    rounds=[];samples=[];all_compute=[];last_exit=0;global_power=None
    for index in range(1,5):
        name=f'{index:02}_'+('baseline' if index<4 else 'profile')
        directory=output/name
        command=read(directory/'command.json');validate_command(command,index==4)
        flags=dict(v.split('=',1) if '=' in v else (v,'') for v in command[1:])
        require(before.get(command[0])==pre['trtexec_sha256'] and before.get(flags['--loadEngine'])==pre['engine_sha256'],
                'Command binary/engine differs from preflight')
        input_path=flags['--loadInputs'].removeprefix('images:')
        require(flags['--loadInputs'].startswith('images:') and Path(input_path).name=='scene.input.bin',
                'Command does not use fixed images tensor')
        require(before.get(input_path)==pre['input_sha256'],'Command input SHA256 differs from fixed tensor')
        require(Path(flags['--exportTimes']).parent.name==name and Path(flags['--exportTimes']).name=='times.json',
                'Timing export path differs')
        execution=read(directory/'execution.json')
        require(execution['returncode']==0 and execution['launch_unix_ns']>=last_exit,'Failed/overlapping run')
        last_exit=execution['exit_unix_ns']
        power=read_power_mode(directory/'power_before.txt')
        require(power==read_power_mode(directory/'power_after.txt'),'Power mode changed during run')
        if global_power is None:global_power=power
        require(power==global_power,'Power mode changed between rounds')
        trace=trace_metrics(read(directory/'times.json'))
        log=(directory/'run.log').read_text()
        require('&&&& PASSED TensorRT.trtexec' in log,'Missing successful trtexec completion log')
        validate_runtime_bindings(log,input_path)
        if index==4:
            require(Path(flags['--exportProfile']).name=='profile.json' and Path(flags['--exportLayerInfo']).name=='layers.json',
                    'Profile export paths differ')
            diagnostic=diagnostic_resources(directory,execution)
            continue
        window=formal_core(execution,trace)
        telemetry,process,selected,proc_selected=resource_stats(directory,window)
        rounds.append(dict(id=name,metrics=trace,window=window,telemetry=telemetry,process=process,
            power_mode=power,trt_memory_log_observations=memory_log_observations(log)))
        csv_write(directory/'telemetry.derived.csv',selected)
        csv_write(directory/'process.derived.csv',proc_selected)
        samples.extend(selected)
        all_compute.extend(r['computeMs'] for r in read(directory/'times.json'))
    profile=profile_layers(read(output/'04_profile/profile.json'),read(output/'04_profile/layers.json'))
    resources={key:numeric_stats([row[key] for row in samples]) for key in samples[0] if key!='epoch_second'}
    throughput=len(all_compute)*1000/math.fsum(r['metrics']['gpu_timeline_span_ms'] for r in rounds)
    summary=dict(status='complete_measured_existing_fp16_engine_profile',settings=SETTINGS,preflight=pre,
        formal=dict(compute=stats(all_compute),throughput_requests_per_second=throughput,rounds=rounds),
        resource_metrics=resources,power_mode=global_power,layer_profile=profile,profile_process_resources=diagnostic,
        limitations=['One fixed real input tensor, not the 16-image full pipeline or video FPS.',
            'trtexec may enqueue ahead; pure GPU throughput is distinct from blocking application request throughput.',
            'TensorRT10.16 trtexec selects managed I/O buffers on integrated GPUs when transfers are skipped; this differs from the application allocator.',
            'Warmup is 2000ms, iterations are at least400; actual exported counts are recorded.',
            'Monitoring covers conservative formal interior subsets; not all formal iterations.',
            'CPU/GPU load and RAM are system-wide; process RSS is separate, HWM includes startup/warmup.',
            'GPU memory log observations are reported allocation changes, not isolated GPU allocation peaks; unavailable if not logged.',
            'Profile is instrumented and separate; fused layer percentages do not isolate primitive operations.',
            'Three short rounds do not establish long-term stability, statistical significance or no throttling.'])
    write_json(output/'summary.json',summary)
    csv_write(output/'layers.derived.csv',profile['layers'])
    csv_write(output/'layer_types.derived.csv',profile['by_type'])
    csv_write(output/'modules.derived.csv',profile['by_module'])
    write_report(output,summary)
    (output/'INCOMPLETE.txt').unlink(missing_ok=True)
    (output/COMPLETE).write_text('PASS: existing FP16 pure inference, separate per-layer profile and formal-interior monitoring audited.\n')
    print(f'PASS: {output/COMPLETE}',flush=True)


def write_report(output,result):
    lines=['# 现有 FP16 Engine 独立测速与逐层分析','',
        '真实板端 trtexec 运行；复用已验收 Engine，无 ONNX 导出或 Engine 重建。',
        '固定单张真实图片的 FP32 预处理张量，batch1/640；禁用传输，单 inference stream；'
        '不启用 CUDA Graph/spin wait。3 轮，各预热 2000ms、至少400次，使用实际导出次数。','',
        '| 正式轮次 | 实际次数 | GPU 平均 ms | P50 ms | P95 ms | GPU 请求/秒 |',
        '|---|---:|---:|---:|---:|---:|']
    for row in result['formal']['rounds']:
        m=row['metrics'];c=m['compute']
        lines.append(f'| {row["id"]} | {m["iterations"]} | {c["mean_ms"]:.6f} | {c["p50_ms"]:.6f} | {c["p95_ms"]:.6f} | {m["throughput_requests_per_second"]:.6f} |')
    f=result['formal'];c=f['compute']
    lines += [f'| 合并 | {c["count"]} | {c["mean_ms"]:.6f} | {c["p50_ms"]:.6f} | {c["p95_ms"]:.6f} | {f["throughput_requests_per_second"]:.6f} |','',
        'P50/P95 用逐次 computeMs 的 nearest-rank 重算。GPU 吞吐来自正式 GPU 时间跨度，包含 enqueue ahead 的执行方式，'
        '不能直接和应用端到端请求/秒相减归因；预处理/NMS、JPEG 和逐请求传输均不在本项内。','',
        '## 正式窗口内资源','',
        '采集100ms；tegrastats 时间戳1秒。正式资源窗口取保守内部子集：'
        '起点取“进程退出时刻−正式GPU跨度”的上界，终点取“进程启动时刻+最后GPU相对时间”的下界，'
        '再内缩250ms并向内取整到完整秒；避免假设GPU零点等于进程启动。'
        '假设CUDA事件毫秒代表经过时间，检测到墙钟跳变或不足2秒窗口即停止验收。','',
        '| 轮次 | CPU °C 最小/均值/最大 | GPU °C 最小/均值/最大 | 板级 W 最小/均值/最大 | 样本数 |',
        '|---|---:|---:|---:|---:|']
    def triple(v):return f'{v["minimum"]:.3f} / {v["mean"]:.3f} / {v["maximum"]:.3f}'
    entries=[(r['id'],r['telemetry']['metrics'],r['telemetry']['selected_samples']) for r in result['formal']['rounds']]
    entries.append(('合并',result['resource_metrics'],result['resource_metrics']['board_power_w']['count']))
    for name,m,count in entries:
        lines.append(f'| {name} | {triple(m["cpu_temperature_c"])} | {triple(m["gpu_temperature_c"])} | {triple(m["board_power_w"])} | {count} |')
    lines+=['','| 轮次 | 活跃 CPU MHz | GPU MHz | EMC MHz | 功耗模式 |','|---|---:|---:|---:|---|']
    power=result['power_mode']
    for name,m,_ in entries:
        lines.append(f'| {name} | {m["cpu_mhz_min"]["minimum"]:.0f}–{m["cpu_mhz_max"]["maximum"]:.0f} | '
            f'{m["gpu_mhz_min"]["minimum"]:.0f}–{m["gpu_mhz_max"]["maximum"]:.0f} | '
            f'{m["emc_mhz"]["minimum"]:.0f}–{m["emc_mhz"]["maximum"]:.0f} | {power["name"]} (id {power["id"]}) |')
    lines+=['','| 指标 | 最小/均值/最大 |','|---|---:|']
    for key,label in [('cpu_util_percent','系统 CPU %（列出核心平均）'),('gpu_util_percent','GPU %'),
        ('ram_used_mb','系统共享 RAM 已用 MB'),('ram_total_mb','系统 RAM 总量 MB')]:
        lines.append(f'| {label} | {triple(result["resource_metrics"][key])} |')
    lines+=['','| 轮次 | 进程 RSS MiB 最小/均值/最大 | 进程 CPU %（100%=一核） | 观测生命周期 VmHWM 最大 MiB |',
        '|---|---:|---:|---:|']
    for r in result['formal']['rounds']:
        p=r['process'];lines.append(f'| {r["id"]} | {triple(p["rss_mib"])} | {triple(p["cpu_percent_one_core"])} | {p["observed_lifetime_hwm_mib"]["maximum"]:.3f} |')
    lines+=['','功耗为板级输入观测值，与功耗模式分开。系统 RAM 是 CPU/GPU 共享内存，不能作为独立显存或模型占用。'
        '频率为观测范围，没有锁频、无降频或长期稳定性结论。VmHWM 包含启动/预热。'
        'Engine/context 的日志内存分配信息保存在 summary.json 的 trt_memory_log_observations；未记录则为空，不能填成零显存。','',
        '## Profile 诊断进程的独立资源范围','',result['profile_process_resources']['scope'],'',
        '| 指标 | 最小/均值/最大 |','|---|---:|']
    diagnostic=result['profile_process_resources'];m=diagnostic['telemetry']['metrics']
    for key,label in [('cpu_temperature_c','诊断 CPU °C'),('gpu_temperature_c','诊断 GPU °C'),('board_power_w','诊断板级 W'),
        ('cpu_util_percent','诊断系统 CPU %'),('gpu_util_percent','诊断 GPU %'),('ram_used_mb','诊断共享 RAM MB')]:
        lines.append(f'| {label} | {triple(m[key])} |')
    lines.append(f'| 诊断进程 RSS MiB | {triple(diagnostic["rss_mib"])} |')
    lines += ['',f'诊断样本数 {diagnostic["telemetry"]["selected_samples"]}，100ms；观测 CPU '
        f'{m["cpu_mhz_min"]["minimum"]:.0f}–{m["cpu_mhz_max"]["maximum"]:.0f} MHz、GPU '
        f'{m["gpu_mhz_min"]["minimum"]:.0f}–{m["gpu_mhz_max"]["maximum"]:.0f} MHz、EMC '
        f'{m["emc_mhz"]["minimum"]:.0f}–{m["emc_mhz"]["maximum"]:.0f} MHz；'
        f'功耗模式 {power["name"]} (id {power["id"]})。这组数据不合入正式基线的资源均值。','',
        '## 独立逐层 Profile','',result['layer_profile']['scope'],'',
        f'Profiler 回调统计次数 {result["layer_profile"]["invocations"]}，未匹配 Inspector 的层 {result["layer_profile"]["unmapped_layers"]} 个，'
        f'其时间占比 {result["layer_profile"]["unmapped_time_percentage"]:.3f}%。未匹配时不能把未显示的算子类型当作零开销。',
        '| 排名 | 融合层名 | 类型 | 模块归属 | 平均 ms | 占逐层和 % |', '|---:|---|---|---|---:|---:|']
    for i,r in enumerate(result['layer_profile']['layers'][:20],1):
        lines.append(f'| {i} | {r["name"].replace("|","/")} | {r["layer_type"]} | {r["module_group"]} | {r["average_ms"]:.6f} | {r["percentage"]:.3f} |')
    for title,key in [('按 Engine 类型汇总','by_type'),('按模块汇总（跨模块融合保留联合归属）','by_module')]:
        lines+=['',f'### {title}','','| 分组 | 层数 | 平均时间和 ms | 占比 % |','|---|---:|---:|---:|']
        for r in result['layer_profile'][key]:
            lines.append(f'| {r["group"]} | {r["layers"]} | {r["average_ms"]:.6f} | {r["percentage"]:.3f} |')
    lines+=['','Reformat 代价以本次 Reformat 类型条目的实测汇总为准；融合层包含多个原始算子，不能把其时间都归给名称中的某个算子。'
        '完整 tactic、输入输出格式及排名见 layers.derived.csv。先核对运行条件和重现性，再选择单因素优化，不从层数量推断收益。','',
        '## 适用边界','',*['- '+v for v in result['limitations']],'',
        '[NVIDIA 10.16 trtexec 选项](https://github.com/NVIDIA/TensorRT/blob/release/10.16/samples/common/sampleOptions.cpp)、'
        '[时间与Profile导出实现](https://github.com/NVIDIA/TensorRT/blob/release/10.16/samples/common/sampleReporting.cpp)。','']
    (output/'report.md').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for action in ('check','run'):
        p=sub.add_parser(action)
        p.add_argument('--project',type=Path,default=ROOT)
        p.add_argument('--engine-record',type=Path,required=True)
        p.add_argument('--quality-gate',type=Path,required=True)
        p.add_argument('--bundle',type=Path,required=True)
        p.add_argument('--device-probe',type=Path,required=True)
        p.add_argument('--trtexec',type=Path,default=Path('/usr/bin/trtexec'))
        p.add_argument('--host-unix-time',type=int,required=True)
        if action=='run':p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('audit');p.add_argument('result',type=Path)
    p=sub.add_parser('plan')
    args=parser.parse_args()
    try:
        if args.action=='plan':
            print(json.dumps(SETTINGS,indent=2));print('PLAN ONLY: no SSH, GPU or experiment started.')
        elif args.action=='check':
            result,_=preflight(args);print(json.dumps(result,indent=2));print('PASS: existing FP16 assets/device/options checked; no inference started.')
        elif args.action=='run':
            print('[1/4] Validate existing FP16 assets, GPU/runtime and real input',flush=True);collect(args)
        else:audit(args.result)
    except Exception as error:
        print(f'FAIL: {error}; existing outputs retained.',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
