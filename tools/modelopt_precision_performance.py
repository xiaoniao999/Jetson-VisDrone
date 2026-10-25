#!/usr/bin/env python3
"""Quality-gated native precision candidate: paired pure inference and separate profile.

This batch deliberately has no application measurement/acceptance. The historical
application CPU/CUDA inclusion failure remains an independent open issue.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import fp16_engine_profile as fp
import trt_quality as tq
import visdrone_contract as contract
from modelopt_sensitivity_board import load_engine
from visdrone_contract import sha256, write_json

ORDER = ['fp16', 'candidate', 'candidate', 'fp16', 'candidate', 'fp16', 'fp16', 'candidate']
THREE_ORDER = ['fp16','candidate','comparison','comparison','candidate','fp16',
               'candidate','fp16','comparison','comparison','fp16','candidate']
HALF = '561dc85a3f279875dcf8751236ed4c09bebba2f6b5d860daa54961e7fc07870b'


def quality_gate(quality, candidate_sha):
    tq.require(quality['status'] == 'quality_target_pass', 'Native full-val quality targets must pass')
    tq.require(quality['scope'] == 'native_jetson_full_val_only', 'Full native val quality required')
    tq.require(quality['engine_sha256'] == candidate_sha and quality['reference_engine_sha256'] == HALF,
               'Quality does not apply to benchmark Engines')
    d = quality['candidate_minus_reference_pp']
    tq.require(d['AP'] >= -.5 and d['AP50'] >= -1 and all(
        c['AP_delta_pp'] >= -2 for c in quality['per_class'].values()), 'Quality target record contradicts metrics')
    tq.require(len(quality['per_class']) == 10, 'Ten evaluated classes required')


def freeze(root):
    write_json(root/'artifact_sha256.json', {str(p.relative_to(root)): sha256(p)
               for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'artifact_sha256.json'})


def collect(a):
    tq.PROJECT = a.project.resolve(); contract.PROJECT = a.project.resolve()
    hr, half = tq.load_engine_record(a.fp16_record)
    cr, can = load_engine(a.candidate_record)
    tq.require(half['engine_sha256'] == HALF, 'Accepted FP16 identity differs')
    quality = fp.read(a.quality)
    quality_gate(quality, can['engine_sha256'])
    tq.require(bool(a.comparison_record) == bool(a.comparison_quality), 'Comparison Engine and quality must be supplied together')
    records = dict(fp16=half, candidate=can)
    engines = dict(fp16=hr/'model.engine', candidate=cr/'model.engine')
    comparison_quality = None
    if a.comparison_record:
        other_root, other = load_engine(a.comparison_record)
        comparison_quality = fp.read(a.comparison_quality)
        quality_gate(comparison_quality, other['engine_sha256'])
        records['comparison'] = other; engines['comparison'] = other_root/'model.engine'
    device = tq.device_info(a.project/'build-jetson/cuda_device_info')
    tq.require(all(device == r['device'] for r in records.values()), 'Build/run device differs')
    for record in records.values(): tq.verify_sources(record['source_sha256'])
    environment = {k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM']}
    tq.require(set(environment.values()) == {'4'}, 'Expected four thread settings = 4')
    scene = next(x for x in fp.read(a.bundle/'manifest.json')['cases'] if x['name'] == 'scene')
    tensor = a.bundle/'scene.input.bin'
    tq.require(sha256(tensor) == scene['input_sha256'], 'Fixed real tensor changed')
    tq.require(all(sha256(engines[k]) == r['engine_sha256'] for k, r in records.items()),
               'Engine bytes changed')
    root = a.output.resolve(); root.mkdir(parents=True, exist_ok=False)
    (root/'pure').mkdir()
    order = THREE_ORDER if comparison_quality else ORDER
    plan = dict(order=order, engines={k: dict(path=str(v), sha256=sha256(v)) for k, v in engines.items()},
                tensor=str(tensor), tensor_sha256=sha256(tensor), quality=quality, comparison_quality=comparison_quality,
                scope='Paired pure inference only; application not measured or accepted',
                environment=environment, device=device, settings=dict(fp.SETTINGS, rounds=len(order), rounds_per_engine=4),
                caller_sha256={p.name: sha256(p) for p in Path(__file__).parent.iterdir() if p.is_file()})
    write_json(root/'plan.json', plan)
    paths = [*engines.values(), a.fp16_record, a.candidate_record, a.quality, tensor, a.bundle/'manifest.json']
    if a.comparison_record: paths += [a.comparison_record, a.comparison_quality]
    paths += [a.project/p for p in can['source_sha256']]
    paths += [p for p in Path(__file__).parent.iterdir() if p.is_file()]
    before = {str(p): sha256(p) for p in paths}; write_json(root/'assets_before.json', before)
    for i, label in enumerate(order, 1):
        print(f'Pure {i}/{len(order)} {label}', flush=True)
        directory = root/'pure'/f'{i:02d}_{label}'
        fp.monitored(fp.command_for('/usr/bin/trtexec', engines[label], tensor, directory), directory)
    for label in engines:
        if label == 'fp16': continue
        print(f'Separate {label} instrumented Profile', flush=True)
        directory = root/(label+'_profile')
        fp.monitored(fp.command_for('/usr/bin/trtexec', engines[label], tensor, directory, True), directory)
    after = {str(p): sha256(p) for p in paths}; write_json(root/'assets_after.json', after)
    tq.require(before == after, 'Measurement assets changed')
    for record in records.values(): tq.verify_sources(record['source_sha256'])
    freeze(root)
    audit(root, root/'review')


def audit(root, output):
    manifest = fp.read(root/'artifact_sha256.json')
    for name, digest in manifest.items():
        tq.require(sha256(root/name) == digest, 'Raw measurement changed: ' + name)
    tq.require(fp.read(root/'assets_before.json') == fp.read(root/'assets_after.json'), 'Asset snapshots differ')
    plan = fp.read(root/'plan.json')
    order = THREE_ORDER if plan.get('comparison_quality') else ORDER
    tq.require(plan['order'] == order, 'Counterbalanced order differs')
    tq.require(plan['caller_sha256'][Path(__file__).name] == sha256(Path(__file__)), 'Performance caller changed')
    for name, digest in plan['caller_sha256'].items():
        tq.require(sha256(root.parent/'callers'/name) == digest, 'Frozen measurement caller changed: '+name)
    quality_gate(plan['quality'], plan['engines']['candidate']['sha256'])
    if plan.get('comparison_quality'):
        quality_gate(plan['comparison_quality'], plan['engines']['comparison']['sha256'])
    rounds = []; values = defaultdict(list); samples = defaultdict(list); processes = defaultdict(list); powers = []
    for i, label in enumerate(order, 1):
        d = root/'pure'/f'{i:02d}_{label}'
        command = fp.read(d/'command.json'); fp.validate_command(command, False)
        tq.require('--loadEngine='+plan['engines'][label]['path'] in command and
                   '--loadInputs=images:'+plan['tensor'] in command, 'Wrong Engine/tensor')
        fp.validate_runtime_bindings((d/'run.log').read_text(), plan['tensor'])
        execution = fp.read(d/'execution.json'); tq.require(execution['returncode'] == 0, 'Inference failed')
        data = fp.read(d/'times.json'); timings = fp.trace_metrics(data); window = fp.formal_core(execution, timings)
        power = [fp.read_power_mode(d/f'power_{s}.txt') for s in ['before', 'after']]
        tq.require(power[0] == power[1], 'Power mode changed within round'); powers.append(power[0])
        resource, process, selected, proc_selected = fp.resource_stats(d, window)
        values[label].extend(r['computeMs'] for r in data); samples[label].extend(selected); processes[label].extend(proc_selected)
        rounds.append(dict(label=label, id=d.name, timing=timings, window=window, resources=resource, process=process))
    tq.require(all(p == powers[0] for p in powers), 'Power modes differ between rounds')
    grouped = {}
    for label in plan['engines']:
        metrics = {k: fp.numeric_stats([v[k] for v in samples[label]]) for k in samples[label][0] if k != 'epoch_second'}
        for key in ['cpu_temperature_c', 'gpu_temperature_c', 'board_power_w', 'cpu_mhz_min', 'cpu_mhz_max',
                    'gpu_mhz_min', 'gpu_mhz_max', 'emc_mhz']:
            tq.require(metrics[key]['count'] > 0, 'Required monitoring unavailable: '+key)
        grouped[label] = dict(latency=fp.stats(values[label]), iterations=len(values[label]),
                              telemetry=metrics, telemetry_samples=len(samples[label]), power_mode=powers[0],
                              process_rss_mib=fp.numeric_stats([v['rss_mib'] for v in processes[label]]))
    profiles = {}; profile_resources = {}
    for label in plan['engines']:
        if label == 'fp16': continue
        d = root/(label+'_profile'); command = fp.read(d/'command.json'); fp.validate_command(command, True)
        tq.require('--loadEngine='+plan['engines'][label]['path'] in command and
                   '--loadInputs=images:'+plan['tensor'] in command, 'Wrong Profile Engine/tensor')
        tq.require(fp.read(d/'execution.json')['returncode'] == 0, 'Profile failed')
        profile_power = [fp.read_power_mode(d/f'power_{s}.txt') for s in ['before','after']]
        tq.require(profile_power == [powers[0], powers[0]], 'Profile power mode differs')
        fp.validate_runtime_bindings((d/'run.log').read_text(), plan['tensor'])
        profiles[label] = fp.profile_layers(fp.read(d/'profile.json'), fp.read(d/'layers.json'))
        profile_resources[label] = fp.diagnostic_resources(d, fp.read(d/'execution.json'))
    reduction = (1 - grouped['candidate']['latency']['mean_ms']/grouped['fp16']['latency']['mean_ms'])*100
    result = dict(status='pure_measurement_and_separate_profile_audited', plan=plan, rounds=rounds,
                  grouped=grouped, mean_latency_reduction_percent=reduction, pure_latency_target_pass=reduction >= 10,
                  profiles=profiles, profile_resources=profile_resources,
                  per_candidate_latency_reduction_percent={k:(1-v['latency']['mean_ms']/grouped['fp16']['latency']['mean_ms'])*100
                    for k,v in grouped.items() if k != 'fp16'},
                  application_status='not_measured_in_this_batch; historical_85_inclusion_anomalies_unresolved',
                  deployment_accepted=False, artifact_manifest_sha256=sha256(root/'artifact_sha256.json'),
                  caveats=['One fixed real tensor; no image pipeline/video FPS.',
                           'trtexec may enqueue ahead and use managed I/O on integrated GPU with transfers skipped.',
                           'Warmup 2000ms and at least 400 exported iterations per round; actual counts recorded.',
                           'Monitoring uses conservative formal interior subsets, not every iteration.',
                           'System RAM/load are shared; process RSS is separate. HWM includes startup/warmup.',
                           'Memory log allocation changes are not isolated GPU allocation peaks.',
                           'Separate instrumented fused-layer Profile does not isolate primitive operations.',
                           'Four short rounds do not establish significance, long-term stability or no throttling.'])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'summary.json', result)
    for name, digest in manifest.items(): tq.require(sha256(root/name) == digest, 'Raw evidence changed during audit')
    (output/'PURE_BUDGET_MEASUREMENT_COMPLETE.txt').write_text('PASS: paired pure inference and separate Profile only; application/deployment NOT accepted.\n')
    print(f'Pure mean latency reduction {reduction:.6f}%; application remains unaccepted', flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command', required=True)
    x=sub.add_parser('collect')
    for n in ['project','fp16-record','candidate-record','quality','bundle','output']: x.add_argument('--'+n,type=Path,required=True)
    x.add_argument('--comparison-record',type=Path); x.add_argument('--comparison-quality',type=Path)
    x=sub.add_parser('audit'); x.add_argument('--result',type=Path,required=True); x.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command == 'collect': collect(a)
    else: audit(a.result,a.output)


if __name__ == '__main__': main()
