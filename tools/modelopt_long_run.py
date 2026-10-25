#!/usr/bin/env python3
"""Quality-gated long image runs using the unchanged accepted application.

No clock writes, Engine rebuilds, tolerance changes, or video-FPS claims.
Request windows conservatively bound unknown inter-request bookkeeping rather
than inventing individual absolute timestamps absent from the original CSV.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import fp16_engine_profile as fp
import trt_quality as tq
import visdrone_contract as vc
from analyze_cuda_benchmark import analyze_round, stats
from modelopt_application_performance import monitored_application
from modelopt_sensitivity_board import load_engine as load_qdq

ORDER = [('01_fp16_before', 'fresh_fp16', 900),
         ('02_B', 'B', 1800), ('03_fp16_after', 'fresh_fp16', 900)]


def validate_gate(g):
    tq.require(g['scope'] == 'frozen_current_native_testdev' and g['image_count'] == 1610,
               'Full native test-dev required')
    tq.require(g['fresh_fp16_equivalence_pass'] is True and abs(g['fresh_fp16_ap_delta_pp']) <= .1,
               'Current FP16 test-dev equivalence failed')
    for label in ['fresh_fp16', 'A', 'B']:
        tq.require(g['counts'][label] == 1610 and len(g['smoke_input_max_abs'][label]) == 8
                   and all(x == 0 for x in g['smoke_input_max_abs'][label]), 'Missing complete native quality')
    q = g['comparisons']['B']
    tq.require(q['AP_delta_pp'] >= -.5 and q['AP50_delta_pp'] >= -1
               and len(q['class_AP_delta_pp']) == 10 and min(q['class_AP_delta_pp']) >= -2,
               'B test-dev quality failed; do not start long run')


def safe_indices(durations, loop_ms, start_ms, end_ms):
    """All bookkeeping could precede any request; retain only guaranteed members."""
    tq.require(0 <= start_ms < end_ms <= loop_ms, 'Window outside formal loop')
    tq.require(all(math.isfinite(x) and x > 0 for x in durations), 'Invalid request duration')
    slack = loop_ms - math.fsum(durations)
    tq.require(slack >= -.01, 'Loop shorter than serial requests')
    slack = max(slack, 0) + .01  # Existing summary rounding allowance, not a CUDA tolerance.
    indices = []; elapsed = 0.0
    for i, duration in enumerate(durations):
        lower_start = elapsed
        upper_end = elapsed + duration + slack
        if lower_start >= start_ms + 250 and upper_end <= end_ms - 250:
            indices.append(i)
        elapsed += duration
    tq.require(bool(indices), 'No guaranteed request interval inside window')
    return indices, slack


def strict_failures(base, cuda):
    tq.require(len(base) == len(cuda), 'CUDA/base row count differs')
    failures = []
    for i, (b, c) in enumerate(zip(base, cuda)):
        tq.require(b['request_index'] == c['request_index'] == str(i), 'Request order differs')
        stage, infer, d2h, wall = [float(x) for x in
            [c['input_stage_ms'], b['inference_ms'], b['d2h_ms'], b['transfer_inference_ms']]]
        tq.require(all(math.isfinite(x) and x >= 0 for x in [stage, infer, d2h, wall]), 'Invalid timing')
        gap = math.fsum([stage, infer, d2h]) - wall
        if gap > .01:
            failures.append(dict(request=i, gap_ms=gap, cpu_wall_ms=wall,
                                 cuda_sum_ms=math.fsum([stage, infer, d2h])))
    return failures


def policy():
    paths = [Path('/sys/devices/system/cpu/online')]
    for root, patterns in [('/sys/class/devfreq', ['*/governor', '*/min_freq', '*/max_freq']),
                           ('/sys/devices/system/cpu/cpufreq', ['policy*/scaling_governor',
                               'policy*/scaling_min_freq', 'policy*/scaling_max_freq'])]:
        for pattern in patterns:
            paths.extend(Path(root).glob(pattern))
    result = {}
    for path in paths:
        try: result[str(path)] = path.read_text().strip()
        except OSError as e: result[str(path)] = dict(unavailable=str(e))
    return result


def collect(a):
    tq.PROJECT = a.project.resolve(); vc.PROJECT = tq.PROJECT
    gate = fp.read(a.quality_gate); validate_gate(gate)
    config = fp.read(a.config)
    env = {k: os.environ.get(k) for k in
           ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM']}
    tq.require(set(env.values()) == {'4'}, 'Four thread settings required')
    # Evidence records are already hashes of complete host scores and native exports.
    for label in ['fresh_fp16', 'B']:
        evidence = gate['native_exports'][label]
        root = Path(evidence['path'])
        tq.require((root/'EXPORT_COMPLETE.txt').is_file(), 'Full test-dev export missing')
        for name, h in evidence['sha256'].items():
            tq.require(vc.sha256(root/name) == h, 'Native quality evidence changed')
    runner = a.project/'build-jetson/detect_images'
    tq.require(vc.sha256(runner) == gate['runner_sha256'], 'Quality runner changed')
    probe = Path(config['full_device_property_probe'])
    tq.require(vc.sha256(probe) == config['full_device_probe_sha256'], 'Property probe changed')
    properties = json.loads(subprocess.check_output([str(probe)], text=True))
    tq.require(properties == config['accepted_full_device_properties'], 'Device properties differ')
    assets = [a.quality_gate, a.config, runner, probe]; engines = {}
    for label in ['fresh_fp16', 'B']:
        record_path = Path(config['engine_records'][label])
        root, record = (load_qdq(record_path) if label == 'B' else tq.load_engine_record(record_path))
        engine = root/'model.engine'; tq.verify_sources(record['source_sha256'])
        tq.require(vc.sha256(engine) == record['engine_sha256'] == gate['engines'][label], 'Engine differs')
        engines[label] = engine; assets.extend([record_path, engine])
    workload = fp.read(a.workload/'manifest.json')
    tq.require(workload['image_count'] == 16 and workload['confidence_threshold'] == .25
               and workload['iou_threshold'] == .7 and workload['max_detections'] == 300, 'Workload differs')
    images = [a.workload/x['image'] for x in workload['cases']]
    for image, record in zip(images, workload['cases']):
        tq.require(vc.sha256(image) == record['image_sha256'], 'Image changed')
    assets.extend([*images, a.workload/'manifest.json'])
    for name,h in fp.read(a.accepted_sources).items():
        tq.require(vc.sha256(a.project/name)==h,'Accepted source changed: '+name)
        assets.append(a.project/name)
    assets.extend([a.accepted_sources,a.prior_means])
    callers = [x for x in Path(__file__).parent.iterdir() if x.is_file()]
    assets.extend(callers)
    root = a.output.resolve(); root.mkdir(parents=True, exist_ok=False)
    (root/'source_snapshot').mkdir()
    for caller in callers:shutil.copyfile(caller,root/'source_snapshot'/caller.name)
    vc.write_json(root/'policy_before.json', policy())
    plan = dict(scope='bounded_continuous_warm_JPEG_image_stability', order=ORDER,
        models={k: dict(path=str(v), sha256=gate['engines'][k]) for k,v in engines.items()},
        runner=str(runner), runner_sha256=gate['runner_sha256'], quality_gate=gate,
        warmup_requests=50, images=list(map(str, images)), window_seconds=300,
        comparison_window_seconds=300, minimum_seconds={'fresh_fp16':900,'B':1800},
        mean_p95_increase_limit_percent=5, rss_growth_limit_mib=16,
        repeat_sizing_margin=1.1, prior_request_mean_ms=fp.read(a.prior_means),
        environment=env, full_device_properties=properties,
        caller_sha256={x.name:vc.sha256(x) for x in callers},
        historical_timing_cause_resolved=False, deployment_accepted=False)
    vc.write_json(root/'plan.json', plan)
    before = {str(x): vc.sha256(x) for x in assets}; vc.write_json(root/'assets_before.json', before)
    stop = threading.Event(); auth_errors = []
    def keep_auth():
        while not stop.wait(60):
            result = subprocess.run(['sudo','-n','-v'], capture_output=True, text=True)
            if result.returncode: auth_errors.append(result.stderr)
    subprocess.run(['sudo','-n','true'], check=True)
    keeper = threading.Thread(target=keep_auth, daemon=True); keeper.start()
    try:
        for name, label, seconds in ORDER:
            mean = plan['prior_request_mean_ms'][label]
            repeat = math.ceil(seconds * 1000 / (16 * mean) * 1.1)
            tq.require(not auth_errors, 'Sudo monitoring credential expired')
            print('Long run start:', name, 'minimum seconds:', seconds, 'repeat:', repeat, flush=True)
            directory = root/name
            command = list(map(str, [runner, engines[label], directory/'session', *images,
                '--preprocess','cuda','--warmup','50','--repeat',str(repeat),'--benchmark']))
            monitored_application(command, directory)
            actual = fp.read(directory/'session/summary.json')['measured_loop_ms']/1000
            vc.write_json(directory/'duration_review.json', dict(minimum_seconds=seconds,
                actual_seconds=actual, sufficient_duration=actual >= seconds))
            print('Long run collected:', name, 'actual seconds:', actual, flush=True)
    finally:
        stop.set(); keeper.join(timeout=5)
        vc.write_json(root/'monitor_auth_errors.json', auth_errors)
        vc.write_json(root/'assets_after.json', {str(x):vc.sha256(x) for x in assets})
        vc.write_json(root/'policy_after.json', policy())
        vc.write_json(root/'full_device_properties_after.json',
            json.loads(subprocess.check_output([str(probe)], text=True)))
        vc.write_json(root/'artifact_sha256.json', {str(x.relative_to(root)):vc.sha256(x)
            for x in sorted(root.rglob('*')) if x.is_file() and x.name != 'artifact_sha256.json'})
    tq.require(before == fp.read(root/'assets_after.json'), 'Measurement assets changed')
    audit(root, root/'review')


def audit(root, output):
    for name,h in fp.read(root/'artifact_sha256.json').items():
        tq.require(vc.sha256(root/name)==h, 'Raw artifact changed: '+name)
    plan=fp.read(root/'plan.json'); validate_gate(plan['quality_gate'])
    tq.require(plan['order']==[list(x) for x in ORDER], 'Wrong continuous-run order')
    tq.require(fp.read(root/'assets_before.json')==fp.read(root/'assets_after.json'), 'Assets changed')
    tq.require(fp.read(root/'policy_before.json')==fp.read(root/'policy_after.json'), 'Frequency policy changed')
    tq.require(fp.read(root/'full_device_properties_after.json')==plan['full_device_properties'], 'Device changed')
    tq.require(not fp.read(root/'monitor_auth_errors.json'), 'Monitoring authentication failed')
    for name,h in plan['caller_sha256'].items():
        tq.require(vc.sha256(root/'source_snapshot'/name)==h,'Caller snapshot changed')
    tq.require(vc.sha256(Path(__file__))==plan['caller_sha256'][Path(__file__).name], 'Auditor changed')
    for label in ['fresh_fp16','B']:
        tq.require(plan['models'][label]['sha256']==plan['quality_gate']['engines'][label]
                   and fp.read(root/'assets_before.json')[plan['models'][label]['path']]==plan['models'][label]['sha256'],
                   'Quality/performance Engine identity differs')
    results=[]; all_failures=[]; audit_errors=[]
    for name,label,seconds in ORDER:
        directory=root/name; summary=fp.read(directory/'session/summary.json')
        command=fp.read(directory/'command.json'); repeat=int(command[-2])
        expected=[plan['runner'], plan['models'][label]['path'], str(directory/'session')]
        # Result directories may have moved from board to host; original output
        # path is a recorded label, while binary, inputs and options stay exact.
        tq.require(command[:2]==expected[:2] and Path(command[2]).name=='session'
            and Path(command[2]).parent.name==name and command[3:-7]==plan['images'] and
            command[-7:]==['--preprocess','cuda','--warmup','50','--repeat',str(repeat),'--benchmark'], 'Wrong command')
        execution=fp.read(directory/'execution.json'); tq.require(execution['returncode']==0,'Process failed')
        tq.require(summary['measured_loop_ms']>=seconds*1000, 'Insufficient continuous duration')
        app=dict(warmup=50,repeat=repeat,image_count=16,requests_per_round=repeat*16,
            image_filenames=[Path(x).name for x in plan['images']],tegrastats_interval_ms=100)
        with (directory/'session/timings.csv').open() as f:base=list(csv.DictReader(f))
        with (directory/'session/cuda_timings.csv').open() as f:cuda=list(csv.DictReader(f))
        failures=strict_failures(base,cuda); all_failures.extend(dict(round=name,**x) for x in failures)
        try:analyze_round(root,dict(id=name,backend='cuda',path=name),app)
        except (ValueError,KeyError,OSError) as e:audit_errors.append(dict(round=name,error=str(e)))
        duration=summary['measured_loop_ms']; request=[float(x['request_ms']) for x in base]
        def window(start,end):
            indices,slack=safe_indices(request,duration,start,end)
            origin=summary['measured_loop_start_unix_ns']
            epoch_delta=abs((summary['measured_loop_end_unix_ns']-origin)/1e6-duration)
            tq.require(epoch_delta<=100, 'Wall/monotonic drift exceeds resource alignment guard')
            lower=math.ceil((origin/1e9+start/1000+.25+.1))*10**9
            upper=math.floor((origin/1e9+end/1000-.25-.1))*10**9
            resource,proc,_,_=fp.resource_stats(directory,dict(start_unix_ns=lower,end_unix_ns=upper))
            return dict(start_seconds=start/1000,end_seconds=end/1000,
                resource_window_unix_ns=[lower,upper],guaranteed_request_count=len(indices),
                bookkeeping_bound_ms=slack,latency=stats([request[i] for i in indices]),
                telemetry=resource,process=proc)
        windows=[window(x,min(x+300000,duration)) for x in range(0,int(duration)-299999,300000)]
        compare_ms=plan['comparison_window_seconds']*1000
        tq.require(duration>=2*compare_ms,'First/last comparison windows overlap')
        first=window(0,compare_ms); last=window(duration-compare_ms,duration)
        ratios={k:(last['latency'][k]/first['latency'][k]-1)*100 for k in ['mean_ms','p95_ms']}
        rss=last['process']['rss_mib']['mean']-first['process']['rss_mib']['mean']
        power=fp.read_power_mode(directory/'power_before.txt')
        tq.require(power['id']==1 and '25W' in power['name'], 'Expected 25W mode id1')
        results.append(dict(id=name,label=label,duration_seconds=duration/1000,requests=len(base),
            latency=stats(request),windows=windows,first_5_minutes=first,last_5_minutes=last,
            latency_increase_percent=ratios,rss_growth_mib=rss,
            engineering_guards_pass=all(x<=5 for x in ratios.values()) and rss<=16,
            power_mode=power,strict_interval_failures=len(failures)))
    output.mkdir(parents=True,exist_ok=False)
    passed=not audit_errors and not all_failures and all(x['engineering_guards_pass'] for x in results)
    vc.write_json(output/'summary.json',dict(status='bounded_stability_guards_pass' if passed else 'review_required',
        rounds=results,strict_failures=all_failures,audit_errors=audit_errors,
        historical_timing_cause_resolved=False,deployment_accepted=False,
        limitations=['Finite duration and repeated warm-cache JPEGs; not video or indefinite stability',
            'Request windows conservatively bound all unrecorded loop bookkeeping; no exact per-request epoch timestamps',
            '5 percent and 16 MiB are declared engineering guards, not statistical or leak-free proof',
            'Adaptive CPU/EMC behavior prevents isolating kernel-only performance contributions']))
    (output/('BOUNDED_STABILITY_COMPLETE.txt' if passed else 'REVIEW_REQUIRED.txt')).write_text(
        'Bounded stability evidence checked; see explicit scope and historical open limits.\n')
    tq.require(passed,'Stability evidence requires review; preserve all raw data')


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    x=sub.add_parser('collect')
    for name in ['project','quality-gate','config','workload','accepted-sources','prior-means','output']:
        x.add_argument('--'+name,type=Path,required=True)
    x=sub.add_parser('audit');x.add_argument('--result',type=Path,required=True);x.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='collect':collect(a)
    else:audit(a.result,a.output)


if __name__=='__main__':main()
