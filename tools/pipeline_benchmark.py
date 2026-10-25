#!/usr/bin/env python3
"""Reuse Python, C++ and CUDA inference in a measured optimization sequence.

Prepare the real-image workload on the host. Check/run on Jetson; audit after
pulling. No dependency installation, power/clock changes or SSH are performed.
"""
import argparse
import csv
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from benchmark_environment import summarize_environment, environment_markdown

from analyze_cuda_benchmark import (analyze_round, analyze_telemetry, close, local_path,
    read_power_mode, read_rows, stats)
from precision_benchmark import checked, input_gate, validate_cache
from trt_quality import (device_info, load_engine_record, new_output, read_json, require,
                         select_records, source_hashes, validate_job, verify_sources)
from visdrone_contract import PROJECT, WEIGHTS_SHA256, default_assets, sha256, write_json

LABELS = dict(python='A Python / PyTorch FP32', cpp='B C++ / TensorRT FP32 / CPU preprocess',
              cuda='C C++ / TensorRT FP32 / CUDA preprocess', fp16='D C++ / TensorRT mixed FP16 / CUDA preprocess')
PYTHON_COLUMNS = ('request_index', 'repeat_index', 'image_index', 'image_path',
                  'decode_ms', 'predict_and_cpu_results_ms', 'request_ms')


def prepare(args):
    job = validate_job(args.job)
    require(job['split'] == 'val', 'Use a fixed val workload; keep test-dev for final quality comparisons')
    selected = select_records(job['records'], 16)
    dataset = args.assets / 'data/DET/VisDrone2019-DET-val/images'
    require(len(selected) == 16, 'Expected sixteen real val images')
    output = new_output(args.output)
    for record in selected:
        require(sha256(dataset / record['image']) == record['image_sha256'], 'Workload source changed')
        shutil.copy2(dataset / record['image'], output / record['image'])
    manifest = dict(version=1, kind='fixed_real_val_workload', image_count=16,
        source_job_sha256=sha256(args.job), selection='cover image dimensions then spread through sorted val; no timing-based selection',
        onnx_sha256=job['model_contract']['onnx_sha256'], confidence_threshold=.25, iou_threshold=.7,
        max_detections=300, input_shape=[1,3,640,640],
        cases=[dict(r, name=Path(r['image']).stem) for r in selected])
    write_json(output / 'manifest.json', manifest)
    print(f'PASS: 16 real images prepared: {output}')


def plan_for(include_fp16):
    stages = ['python', 'cpp', 'cuda'] + (['fp16'] if include_fp16 else [])
    order = stages + stages[::-1]
    return dict(version=1, stages=stages, order=order, warmup=50, repeat=25, image_count=16,
        requests_per_round=400, tegrastats_interval_ms=100, cache_policy='warm_file_cache_decode_each_request',
        rounds=[dict(id=f'{i:02}_{stage}', path=f'{i:02}_{stage}', stage=stage,
                     backend='python' if stage == 'python' else ('cpu' if stage == 'cpp' else 'cuda'))
                for i, stage in enumerate(order, 1)])


def baseline_check(baseline, record):
    require(baseline['status'] == 'full_fp32_quality_passed'
            and baseline['engine']['engine_sha256'] == record['engine_sha256']
            and record['build_profile'] == 'fp32_io_no_tf32', 'FP32 engine must match the archived full-quality baseline')
    for split, count in (('val', 548), ('test-dev', 1610)):
        require(baseline['splits'][split]['image_count'] == count, 'Incomplete archived FP32 quality')
    current = source_hashes()
    for name, digest in baseline['implementation_sha256'].items():
        if name == 'CMakeLists.txt' or name.startswith(('src/', 'runtime/', 'include/')):
            require(current.get(name) == digest, f'Inference implementation changed since full FP32 quality: {name}')


def preflight(args):
    require(all(os.environ.get(k)=='4' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM')),
            'Set the four CPU thread environment variables to 4, or use run_pipeline_benchmark.sh')
    require(abs(time.time() - args.host_unix_time) <= 600,
            'Jetson clock differs from the host by over ten minutes; synchronize it before benchmarking')
    root, engine = load_engine_record(args.fp32_engine)
    baseline = read_json(args.baseline)
    baseline_check(baseline, engine)
    device = device_info(args.device_probe)
    require(device == engine['device'], 'Device/runtime differs from the archived quality engine')
    require(sha256(root / 'model.engine') == engine['engine_sha256'], 'FP32 engine bytes changed')
    validate_cache(device, (args.runner.parent / 'CMakeCache.txt').read_text())
    manifest = read_json(args.workload / 'manifest.json')
    require(manifest['kind'] == 'fixed_real_val_workload' and manifest['image_count'] == len(manifest['cases']) == 16
            and manifest['input_shape'] == [1,3,640,640]
            and manifest['onnx_sha256'] == engine['onnx_sha256'], 'Wrong real-image workload')
    names = [r['image'] for r in manifest['cases']]
    require(len(set(names)) == 16 and all(Path(n).name == n and Path(n).suffix == '.jpg' for n in names), 'Invalid workload filenames')
    for item in manifest['cases']:
        require(sha256(args.workload / item['image']) == item['image_sha256'], 'Real image hash changed')
    bundle = read_json(args.bundle / 'manifest.json')
    require(bundle['onnx_sha256'] == engine['onnx_sha256'], 'Four-image reference model differs')
    for item in bundle['cases']:
        for extension, key in (('png','image_sha256'), ('input.bin','input_sha256')):
            require(sha256(args.bundle / (item['name']+'.'+extension)) == item[key], 'Four-image reference changed')
    export = read_json(args.export_contract)
    require(export['weights_sha256'] == sha256(args.weights) == WEIGHTS_SHA256
            and export['onnx_sha256'] == engine['onnx_sha256']
            and export['head'] == 'raw_one_to_many_external_class_aware_nms', 'Checkpoint/ONNX relationship differs')
    from benchmark_python import source_record
    upstream=source_record(args.upstream_source)
    require(subprocess.check_output([str(args.runner), '--capabilities'], text=True).strip() == 'preprocess=cpu,cuda', 'CUDA runner required')
    result = subprocess.run([str(args.python), str(PROJECT/'tools/benchmark_python.py'), 'check'],
                            capture_output=True, text=True)
    require(result.returncode == 0, 'Python dependency check failed:\n' + result.stdout + result.stderr)
    import json
    versions = json.loads(result.stdout)
    require(versions['cuda_architecture'] == device['cuda_architecture'], 'Python and C++ target different GPUs')
    if args.fp16_engine:
        require(args.quality_gate is not None, 'FP16 requires the accepted two-split full-quality gate')
        gate = read_json(args.quality_gate)
        _, half = load_engine_record(args.fp16_engine)
        verify_sources(gate['source_sha256'])
        require(gate['full_quality_passed'] is True and gate['splits'] == ['val','test-dev']
                and gate['engine_sha256'] == dict(fp32=engine['engine_sha256'], fp16=half['engine_sha256'])
                and gate['runner_sha256'] == sha256(args.runner) and gate['device'] == device
                and half['build_profile'] == 'fp16_mixed_fp32_io_no_tf32'
                and half['device'] == device and half['onnx_sha256'] == engine['onnx_sha256']
                and sha256(args.fp16_engine.parent / 'model.engine') == half['engine_sha256'], 'FP16 quality gate or engine differs')
    return dict(device=device, python=versions, weights_sha256=WEIGHTS_SHA256,
                fp32_engine_sha256=engine['engine_sha256'], runner_sha256=sha256(args.runner),
                python_executable_sha256=sha256(args.python),
                python_adapter_sha256=sha256(PROJECT/'tools/benchmark_python.py'),
                upstream_source=upstream,
                workload=manifest, fp16_enabled=bool(args.fp16_engine),
                environment={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS',
                    'MKL_NUM_THREADS','OPENCV_FOR_THREADS_NUM','CUDA_VISIBLE_DEVICES','CUDA_MODULE_LOADING')})


def monitored(command, directory):
    directory.mkdir()
    checked(['nvpmodel','-q'], directory/'power_before.txt')
    (directory/'telemetry_timezone.txt').write_text(datetime.now().astimezone().strftime('%z'))
    write_json(directory/'command.json', list(map(str,command)))
    (directory/'command.txt').write_text(str(command))
    pid = directory/'monitor.pid'
    with (directory/'monitor_errors.txt').open('w') as errors:
        monitor = subprocess.Popen(['sudo','-n','/bin/sh','-c',
            'umask 022; printf "%s\\n" "$$" > "$1"; shift; exec "$@"', 'monitor', str(pid),
            shutil.which('tegrastats'), '--interval','100','--logfile',str(directory/'tegrastats.txt')], stdout=errors,stderr=errors)
        try:
            time.sleep(.5)
            require(monitor.poll() is None, 'Telemetry exited before inference')
            (directory/'start.txt').write_text(datetime.now(timezone.utc).isoformat())
            checked(command, directory/'run.txt')
            (directory/'end.txt').write_text(datetime.now(timezone.utc).isoformat())
            checked(['nvpmodel','-q'], directory/'power_after.txt')
        finally:
            if pid.is_file() and pid.read_text().strip().isdigit() and int(pid.read_text()) > 1:
                subprocess.run(['sudo','-n','/bin/kill','-TERM',pid.read_text().strip()], check=False)
            else:
                monitor.terminate()
            try:
                monitor.wait(timeout=10)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()


def collect(args):
    check = preflight(args)
    for command in ('sudo','nvpmodel','tegrastats'):
        require(shutil.which(command), f'Missing {command}')
    output = new_output(args.output)
    write_json(output/'preflight.json', check)
    shutil.copy2(args.workload/'manifest.json', output/'workload.json')
    shutil.copy2(args.baseline, output/'fp32_quality.json')
    shutil.copy2(args.export_contract, output/'export_contract.json')
    shutil.copy2(args.bundle/'manifest.json', output/'four_image_reference.json')
    shutil.copy2(args.runner.parent/'CMakeCache.txt', output/'CMakeCache.txt')
    plan = plan_for(bool(args.fp16_engine))
    plan['image_filenames'] = [r['image'] for r in check['workload']['cases']]
    write_json(output/'plan.json', plan)
    engines = {'cpp':args.fp32_engine.parent/'model.engine', 'cuda':args.fp32_engine.parent/'model.engine'}
    if args.fp16_engine:
        engines['fp16'] = args.fp16_engine.parent/'model.engine'
        shutil.copy2(args.quality_gate, output/'fp16_quality_gate.json')
    files = [args.runner, args.python, args.device_probe, args.runner.parent/'CMakeCache.txt', args.weights, args.upstream_source,
             args.export_contract, args.baseline, *engines.values(), *[args.workload/n for n in plan['image_filenames']],
             args.workload/'manifest.json',
             *[PROJECT/n for n in source_hashes()], *sorted((PROJECT/'tools').glob('*.py')),
             *sorted((PROJECT/'tools').glob('*.sh')), *[p for p in args.bundle.iterdir() if p.is_file()]]
    for path in [args.fp32_engine] + ([args.fp16_engine] if args.fp16_engine else []):
        files += [path.parent/n for n in ('engine.json','ENGINE_COMPLETE.txt','command.json','layers.json','build.log')]
    if args.quality_gate:files.append(args.quality_gate)
    # Model, code, reference and workload hashes are retained independently of timestamps.
    before = {str(p):sha256(p) for p in files}
    write_json(output/'assets_before.json',before)
    for label, path in [('fp32',args.fp32_engine)] + ([('fp16',args.fp16_engine)] if args.fp16_engine else []):
        target=output/'engines'/label
        target.mkdir(parents=True)
        for name in ('engine.json','ENGINE_COMPLETE.txt','command.json','layers.json','build.log'):
            shutil.copy2(path.parent/name,target/name)
    print('[1/3] Check Python, C++ CPU and CUDA against the unchanged four-image reference',flush=True)
    python_base=[str(args.python),str(PROJECT/'tools/benchmark_python.py')]
    python_flags=['--weights',str(args.weights),'--upstream-source',str(args.upstream_source)]
    checked([*python_base,'smoke',*python_flags,'--bundle',str(args.bundle),'--output',str(output/'correctness/python')],output/'python_smoke.log')
    smoke=read_json(output/'correctness/python/correctness.json')
    require(smoke['settings']['versions'] == check['python'], 'Python environment changed since preflight')
    from compare_image_detection import compare_detections
    reference=read_json(args.bundle/'manifest.json')
    images=[args.bundle/(r['name']+'.png') for r in reference['cases']]
    for label,backend in (('cpp','cpu'),('cuda','cuda')):
        directory=output/'correctness'/label
        directory.mkdir()
        # Reuse the actual runner; default helper is CUDA, CPU uses the same dump command explicitly.
        if backend == 'cuda':
            input_gate(args.runner,engines[label],images,args.bundle,directory)
        else:
            checked([args.runner,engines[label],directory/'session',*images,'--preprocess','cpu','--warmup','8','--repeat','1','--dump-input'],directory/'run.txt')
        from compare_image_detection import read_floats, INPUT_ATOL
        for i,item in enumerate(reference['cases']):
            compare_detections(item['reference'],read_json(directory/'session'/f'{i:04}'/'detections.json'))
            actual=read_floats(directory/'session'/f'{i:04}'/'input.bin')
            wanted=read_floats(args.bundle/(item['name']+'.input.bin'))
            require(len(actual)==len(wanted) and all(math.isfinite(v) for v in actual)
                    and max(abs(a-b) for a,b in zip(actual,wanted))<=INPUT_ATOL,'C++ actual input differs')
    if args.fp16_engine:
        directory=output/'correctness/fp16'
        directory.mkdir()
        input_gate(args.runner,engines['fp16'],images,args.bundle,directory)
    write_json(output/'correctness.json',dict(passed=True,stages=plan['stages'],
        python_full_dataset_quality_verified=False, scope='four-image input/detection regression; FP16 input check plus separate full quality gate'))
    print('[2/3] Forward/reverse stage rounds, 50 warmups and 400 measured requests each',flush=True)
    subprocess.run(['sudo','-v'],check=True)
    for entry in plan['rounds']:
        directory=output/entry['path']
        if entry['stage']=='python':
            command=[*python_base,'run',*python_flags,'--bundle',str(args.workload),
                     '--warmup','50','--repeat','25','--output',str(directory/'session')]
        else:
            command=[args.runner,engines[entry['stage']],directory/'session',
                *[args.workload/n for n in plan['image_filenames']], '--preprocess',entry['backend'],
                '--warmup','50','--repeat','25','--benchmark']
        print('Running '+entry['id'],flush=True)
        monitored(command,directory)
    after={str(p):sha256(p) for p in files}
    write_json(output/'assets_after.json',after)
    require(before==after and device_info(args.device_probe)==check['device'],'Source/assets/device changed during measurement')
    write_json(output/'artifact_sha256.json',{str(p.relative_to(output)):sha256(p) for p in sorted(output.rglob('*')) if p.is_file()})
    print('[3/3] Audit and build the optimization history table',flush=True)
    audit(argparse.Namespace(result=output))


def audit_python(root,entry,plan):
    directory=root/entry['path']
    summary=read_json(directory/'session/summary.json')
    for key,value in dict(implementation='python_pytorch',executor_load_count=1,benchmark_mode=True,
        output_policy='timing_only',warmup_iterations=50,repeat=25,image_count=16,measured_requests=400,
        tf32_enabled=False,weights_sha256=WEIGHTS_SHA256).items():
        require(summary.get(key)==value,f'Python timing contract differs: {key}')
    from benchmark_python import OPTIONS
    require(summary['prediction_options']==OPTIONS and summary['versions']['cuda_available'] is True,'Python options or device differ')
    rows=read_rows(directory/'session/timings.csv',PYTHON_COLUMNS)
    require(len(rows)==400,'Incomplete Python timing rows')
    values={k:[] for k in PYTHON_COLUMNS[4:]}
    for index,row in enumerate(rows):
        require(row['request_index']==str(index) and row['repeat_index']==str(index//16)
                and row['image_index']==str(index%16) and Path(row['image_path']).name==plan['image_filenames'][index%16], 'Python request order differs')
        for key in values:
            v=float(row[key])
            require(math.isfinite(v) and v>=0,'Nonfinite/negative Python timing')
            values[key].append(v)
        close(values['request_ms'][-1],values['decode_ms'][-1]+values['predict_and_cpu_results_ms'][-1],'Python wall stages')
    for key in values:
        for stat,value in stats(values[key]).items():
            if stat!='count':close(summary['metrics'][key][stat],value,'Python '+key+'.'+stat)
    loop=summary['measured_loop_ms']
    start,end=summary['measured_loop_start_unix_ns'],summary['measured_loop_end_unix_ns']
    require(loop>0 and loop+.1>=math.fsum(values['request_ms']) and end>start
            and math.isclose((end-start)/1e6,loop,rel_tol=.01,abs_tol=5),'Python clock or loop bounds differ')
    close(summary['throughput_requests_per_second'],400000/loop,'Python throughput')
    before,after=(read_power_mode(directory/f'power_{s}.txt') for s in ('before','after'))
    require(before==after,'Python power mode changed')
    telemetry=analyze_telemetry(directory/'tegrastats.txt',start,end,(directory/'telemetry_timezone.txt').read_text(),100)
    return dict(id=entry['id'],stage='python',requests=400,measured_loop_ms=loop,
        measured_loop_start_unix_ns=start,measured_loop_end_unix_ns=end,power_mode=before,telemetry=telemetry,
        metrics={k:stats(v) for k,v in values.items()},python_settings=summary),values


def audit(args):
    root=args.result.resolve()
    artifacts=read_json(root/'artifact_sha256.json')
    require({'plan.json','preflight.json','correctness.json','assets_before.json','assets_after.json'}<=artifacts.keys(),'Missing audit evidence')
    for name,digest in artifacts.items():
        require(sha256(local_path(root,name))==digest,f'Artifact changed: {name}')
    assets=read_json(root/'assets_before.json')
    require(assets==read_json(root/'assets_after.json'),'Assets changed')
    plan,check=read_json(root/'plan.json'),read_json(root/'preflight.json')
    expected=plan_for(check['fp16_enabled'])
    require({k:v for k,v in plan.items() if k!='image_filenames'}==expected,'Wrong forward/reverse stage plan')
    require(plan['image_filenames']==[r['image'] for r in check['workload']['cases']],'Workload order differs')
    correctness=read_json(root/'correctness.json')
    require(correctness['passed'] is True and correctness['stages']==plan['stages'],'Correctness failed')
    validate_cache(check['device'],(root/'CMakeCache.txt').read_text())
    baseline=read_json(root/'fp32_quality.json')
    _,engine=load_engine_record(root/'engines/fp32/engine.json')
    require(engine['engine_sha256']==baseline['engine']['engine_sha256']==check['fp32_engine_sha256'],'Wrong FP32 quality engine')
    require(engine['build_profile']=='fp32_io_no_tf32' and engine['device']==check['device'],'Wrong FP32 profile/device')
    if check['fp16_enabled']:
        gate=read_json(root/'fp16_quality_gate.json')
        _,half=load_engine_record(root/'engines/fp16/engine.json')
        require(gate['full_quality_passed'] is True and gate['splits']==['val','test-dev']
            and gate['engine_sha256']==dict(fp32=engine['engine_sha256'],fp16=half['engine_sha256'])
            and gate['runner_sha256']==check['runner_sha256'] and gate['device']==check['device']
            and half['build_profile']=='fp16_mixed_fp32_io_no_tf32'
            and half['device']==check['device'] and half['onnx_sha256']==engine['onnx_sha256'],'Wrong FP16 quality gate')
    rounds,samples=[],[]
    for entry in plan['rounds']:
        command=read_json(root/entry['path']/'command.json')
        if entry['stage']=='python':
            result,values=audit_python(root,entry,plan)
            require(result['python_settings']['versions']==check['python'],'Python environment changed between rounds')
            require(command[2]=='run' and assets.get(command[0])==check['python_executable_sha256']
                and assets.get(command[1])==check['python_adapter_sha256']
                and command[command.index('--warmup')+1]=='50' and command[command.index('--repeat')+1]=='25', 'Python command differs')
            bundle=Path(command[command.index('--bundle')+1])
            require(assets.get(str(bundle/'manifest.json'))==sha256(root/'workload.json')
                and all(assets.get(str(bundle/r['image']))==r['image_sha256'] for r in check['workload']['cases']), 'Python workload differs')
            for option,digest in (('--weights',WEIGHTS_SHA256),('--upstream-source',result['python_settings']['upstream_source']['sha256'])):
                require(assets.get(command[command.index(option)+1])==digest,'Python command asset differs')
        else:
            result,values,_=analyze_round(root,entry,plan)
            _,record=load_engine_record(root/'engines'/('fp16' if entry['stage']=='fp16' else 'fp32')/'engine.json')
            require(assets.get(command[0])==check['runner_sha256'] and assets.get(command[1])==record['engine_sha256']
                    and command[-7:]==['--preprocess',entry['backend'],'--warmup','50','--repeat','25','--benchmark'], 'Wrong C++ command/engine')
            require([Path(p).name for p in command[3:-7]]==plan['image_filenames']
                and all(assets.get(p)==r['image_sha256'] for p,r in zip(command[3:-7],check['workload']['cases'])),'C++ image hashes differ')
        result['stage']=entry['stage']
        rounds.append(result)
        samples.append(values)
    require(all(r['power_mode']==rounds[0]['power_mode'] for r in rounds),'Power mode differs between stages')
    require(all(a['measured_loop_end_unix_ns']<=b['measured_loop_start_unix_ns'] for a,b in zip(rounds,rounds[1:])),'Round clocks/order differ')
    grouped={}
    first=None
    previous=None
    for stage in plan['stages']:
        indices=[i for i,r in enumerate(rounds) if r['stage']==stage]
        timing=stats([v for i in indices for v in samples[i]['request_ms']])
        loop=math.fsum(rounds[i]['measured_loop_ms'] for i in indices)
        rate=800000/loop
        if first is None:first=timing['mean_ms']
        grouped[stage]=dict(label=LABELS[stage],requests=800,request=timing,throughput_requests_per_second=rate,
            speedup_vs_python=first/timing['mean_ms'],speedup_vs_previous=previous/timing['mean_ms'] if previous else None,
            mean_reduction_vs_previous_percent=(previous-timing['mean_ms'])/previous*100 if previous else None)
        previous=timing['mean_ms']
    summary=dict(status='complete',scope='16 fixed real val images, batch=1, sequential warm file cache; decode to CPU detections',
        stages=grouped,rounds=rounds,measured_environment=summarize_environment(rounds,'stage'),
        python_full_dataset_quality_verified=False,
        attribution='A to B combines Python/PyTorch to C++/TensorRT, backend, postprocess and memory changes; B to C changes preprocessing; C to D changes engine precision.',
        limitations=['Only two rounds per stage; no statistical significance or long-term stability claim.',
            'Python library preprocessing and NMS may run on GPU; Python denotes the application implementation.',
            'Detailed Python stage timers and C++ stage timers have different boundaries; only common end-to-end timings are compared.',
            'The workload is not full-dataset throughput or video FPS. Python full-split AP remains unverified.',
            'Fixed thread environment is recorded; OpenCV/PyTorch/TensorRT versions and threading implementations can differ.'])
    write_json(root/'optimization_summary.json',summary)
    lines=['# Python → C++ → CUDA → FP16 optimization comparison','',summary['scope'],'',
        '| Stage | Mean ms | P50 ms | P95 ms | Requests/s | vs Python | vs previous |', '|---|---:|---:|---:|---:|---:|---:|']
    for stage,g in grouped.items():
        m=g['request']
        prev=f'{g["speedup_vs_previous"]:.3f}×' if g['speedup_vs_previous'] is not None else '—'
        lines.append(f'| {g["label"]} | {m["mean_ms"]:.3f} | {m["p50_ms"]:.3f} | {m["p95_ms"]:.3f} | {g["throughput_requests_per_second"]:.3f} | {g["speedup_vs_python"]:.3f}× | {prev} |')
    lines+=environment_markdown(summary['measured_environment'],LABELS)
    lines+=['',summary['attribution'],'',*summary['limitations']]
    (root/'optimization_report.md').write_text('\n'.join(lines)+'\n')
    (root/'PERFORMANCE_COMPLETE.txt').write_text('PASS: forward/reverse optimization stages audited; see attribution and quality limits.\n')
    print(f'PASS: {root/"optimization_report.md"}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare')
    p.add_argument('--job',type=Path,required=True)
    p.add_argument('--assets',type=Path,default=default_assets())
    p.add_argument('--output',type=Path,required=True)
    for action in ('check','run'):
        p=sub.add_parser(action)
        for flag in ('fp32-engine','weights','upstream-source','workload'):
            p.add_argument('--'+flag,type=Path,required=True)
        p.add_argument('--fp16-engine',type=Path)
        p.add_argument('--quality-gate',type=Path)
        p.add_argument('--python',type=Path,default=Path(sys.executable))
        p.add_argument('--runner',type=Path,default=PROJECT/'build-jetson/detect_images')
        p.add_argument('--device-probe',type=Path,default=PROJECT/'build-jetson/cuda_device_info')
        p.add_argument('--bundle',type=Path,default=PROJECT/'outputs/image_inputs')
        p.add_argument('--baseline',type=Path,default=PROJECT/'docs/results/tensorrt-fp32-quality-2026-10-19.json')
        p.add_argument('--export-contract',type=Path,default=PROJECT/'models/visdrone-yolo26x.json')
        p.add_argument('--host-unix-time',type=int,required=True)
        if action=='run':p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('audit')
    p.add_argument('result',type=Path)
    args=parser.parse_args()
    try:
        if args.action=='prepare':prepare(args)
        elif args.action=='check':
            import json
            result=preflight(args)
            print(json.dumps({k:result[k] for k in ('device','python','weights_sha256',
                'fp32_engine_sha256','fp16_enabled','environment')},indent=2))
            print('PASS: 16 fixed real images and the original Python source verified')
        elif args.action=='run':collect(args)
        else:audit(args)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,ImportError,subprocess.SubprocessError) as error:
        print(f'FAIL: {error}',file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    sys.exit(main())
