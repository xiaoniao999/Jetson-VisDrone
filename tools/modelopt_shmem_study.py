#!/usr/bin/env python3
"""One-factor TensorRT tactic shared-memory cap and independent RAW audit."""
import argparse
import shlex
from pathlib import Path

import fp16_engine_profile as fp
from modelopt_capacity import require
from modelopt_tactic_study import TIMING, audit as paired_audit

SCOPE = 'native_tactic_shared_memory_default_64KiB_not_video'
LABELS = ['default_l5', 'shmem64_l5']
QUALITY_SCOPE = 'native_shmem_full_val_and_context_smoke'
STAGED_ROOT_INPUTS = {
    'approved_plan.json', 'prior_control.json', 'engine_manifest.json', 'runner_identity.json',
    'quality_gate.json', 'quality_summary.json', 'QUALITY_REVIEWED.txt', 'board_property_probe.json',
    'input4.bin', 'ncu_plan.json', 'prepare_counter_after_formal.py', 'counters/ncu_plan.json',
    'counters/diagnostic_runner.json', 'counters/mapping_reuse.json', 'counters/READY_COUNTER_RETRY.json',
}
CALLER_MODULES = [
    'analyze_cuda_benchmark', 'analyze_fp16_project', 'compare_cuda_preprocess',
    'compare_image_detection', 'compare_multi_image', 'fp16_engine_profile', 'modelopt_capacity',
    'modelopt_capacity_collect', 'modelopt_capacity_trace', 'modelopt_clock_observer',
    'modelopt_optimization', 'modelopt_optimization_collect', 'modelopt_tactic_collect',
    'modelopt_tactic_study', 'modelopt_shmem_study', 'modelopt_shmem_collect',
    'modelopt_counter_retry', 'modelopt_shmem_counters', 'export_ncu_report', 'trt_quality', 'visdrone_contract',
]


def validate_ready_files(study, ready, required):
    """A matching manifest is insufficient unless it covers every runtime input."""
    files = ready['board_files']
    require(set(required) <= files.keys(), 'Required inputs absent from READY: ' + ', '.join(sorted(set(required) - files.keys())))
    for name, expected in files.items():
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts, 'Unsafe staged path: ' + name)
        require((study/path).is_file(), 'Missing staged input: ' + name)
        require(fp.sha256(study/path) == expected, 'Staged input changed: ' + name)


def validate_staged_inputs(study):
    """Validate both stages before sudo or creation of any measurement output."""
    ready = fp.read(study/'READY_FOR_TERMINAL.json')
    require(ready['scope'] == 'approved_native_shared_memory_default_64KiB', 'Wrong READY scope')
    required = STAGED_ROOT_INPUTS | {
        folder+'/'+name+'.py' for folder in ['measurement_callers', 'counters/callers'] for name in CALLER_MODULES}
    validate_ready_files(study, ready, required)
    identity = fp.read(study/'runner_identity.json')
    gate = fp.read(study/'quality_gate.json')
    require(gate['scope'] == QUALITY_SCOPE, 'Wrong quality gate scope')
    require(set(gate['models']) == set(LABELS), 'Incomplete model qualification')
    required |= set(identity['new_source_sha256'])
    for label, modes in gate['models'].items():
        q = modes['enqueue']
        require(q['quality_pass'] and q['input_checks_pass'], 'Unqualified input/accuracy')
        required |= set(q['evidence_files'])
    formal = fp.read(study/'ncu_plan.json')
    counters = fp.read(study/'counters/ncu_plan.json')
    require(formal['cases'] == [] and formal['mapping_cases'] == [], 'Formal stage must exclude counter work')
    require(formal['metrics'] == counters['metrics'] and len(counters['metrics']) == 14, 'Counter metrics differ')
    require(formal['binary_sha256'] == counters['binary_sha256'], 'Profiler identities differ')
    require(len(counters['cases']) == 6 and len(counters['mapping_cases']) == 1, 'Counter budget differs')
    require(counters['first_case_payload_gate'] and counters['diagnostic_single_batch_runner'], 'Missing counter safety gates')
    require(counters['mapping_cases'][0]['label'] == 'shmem64_l5', 'Wrong new mapping Engine')
    diagnostic = fp.read(study/'counters/diagnostic_runner.json')
    engines = fp.read(study/'engine_manifest.json')
    require(set(diagnostic['checked_models']) == set(engines) == set(LABELS), 'Diagnostic coverage differs')
    for label, engine in engines.items():
        require(diagnostic['checked_models'][label]['engine_sha256'] == engine['sha256'], 'Diagnostic Engine binding differs')
    for spec in counters['cases'] + counters['mapping_cases']:
        required.add('counters/'+spec['launcher'])
    validate_ready_files(study, ready, required)
    for spec in counters['cases'] + counters['mapping_cases']:
        text = (study/'counters'/spec['launcher']).read_text()
        commands = [shlex.split(line)[1:] for line in text.splitlines() if line.startswith('exec ')]
        require(len(commands) == 1, 'Missing/ambiguous counter entry')
        command = commands[0]
        require(command[:2] == [diagnostic['runner_path'], engines[spec['label']]['path']], 'Counter runner/Engine differs')
        require(command[3:] == ['--mode', 'counter', '--batch', '4', '--contexts', '1', '--launch', 'enqueue',
                '--input', str(Path(engines['shmem64_l5']['path']).parents[2]/'input4.bin'),
                '--warmup-ms', '2000', '--nvtx', 'detailed', '--trace-range', 'on'], 'Counter count/warmup/policy differs')
    return dict(required_inputs_verified=len(required), manifest_files_verified=len(ready['board_files']))


def validate_build_commands(control, candidate):
    """Reject changed graph-independent build flags, units and pool selection."""
    paths = ('--onnx=', '--saveEngine=', '--exportLayerInfo=')
    require(control[0] == candidate[0] == '/usr/bin/trtexec', 'Builder binary changed')
    require([s for s in control if s.startswith('--memPoolSize=')] ==
            ['--memPoolSize=workspace:2048M'], 'Control pool differs')
    require([s for s in candidate if s.startswith('--memPoolSize=')] ==
            ['--memPoolSize=workspace:2048M,tacticSharedMem:64K'], 'Wrong cap units or workspace')
    normalize = lambda command: [s for s in command if not s.startswith(paths + ('--memPoolSize=',))]
    require(normalize(control) == normalize(candidate), 'Extra build factor changed')
    for s in ['--stronglyTyped', '--noTF32', '--skipInference', '--profilingVerbosity=detailed',
              '--avgTiming=8', '--builderOptimizationLevel=5', '--tilingOptimizationLevel=0', '--maxAuxStreams=0']:
        require(control.count(s) == candidate.count(s) == 1, 'Fixed build setting differs: ' + s)


def validate_plan(plan):
    require(plan['scope'] == SCOPE, 'Wrong shared-memory scope')
    require(plan['timing_policy'] == TIMING, 'Wrong primary clock policy')
    keys = [(n, c) for c in [1, 2] for n in LABELS]
    require([(x['label'], x['contexts']) for x in plan['configurations']] == keys, 'Wrong cap matrix')
    require([(x['label'], x['contexts']) for x in plan['rounds']] == keys + list(reversed(keys)), 'Unbalanced matrix')
    require(len({x['id'] for x in plan['rounds']}) == 8, 'Missing/duplicate round')
    require((plan['minimum_batches'], plan['minimum_duration_ms'], plan['warmup_ms']) == (400, 10000, 2000), 'Formal settings changed')
    engines = plan['engines']
    require(set(engines) == set(LABELS), 'Engine labels differ')
    require(engines['default_l5']['tactic_shared_memory_limit_bytes'] is None and
            engines['shmem64_l5']['tactic_shared_memory_limit_bytes'] == 65536, 'Wrong cap')
    require(len({x['onnx_sha256'] for x in engines.values()}) == 1, 'Quantized graph changed')
    for n, e in engines.items():
        require((e['batch'], e['builder_level'], e['tiling_level'], e['workspace_mib'], e['max_aux_streams']) ==
                (4, 5, 0, 2048, 0), 'Extra build factor changed')
        q = plan['quality_gate']['models'][n]['enqueue']
        require(q['engine_sha256'] == e['sha256'], 'Wrong Engine/quality binding')
        require(q['quality_pass'] or (n == 'shmem64_l5' and plan['diagnostic_quality_failed_allowed']), 'Unqualified accuracy')
    for x in plan['rounds']:
        q = plan['quality_gate']['models'][x['label']]['enqueue']
        require(x['batch'] == 4 and x['launch'] == 'enqueue', 'Wrong batch/launch')
        require(q['input_checks_pass'] and q['context_checks'][str(x['contexts'])]['pass_check'], 'Unqualified inputs/context')
        require(x['quality_pass'] == q['quality_pass'], 'Wrong accuracy status')
    require([x['label'] for x in plan['profiles']] == LABELS, 'Separate paired Profiles required')


def audit(root, output):
    paired_audit(root, output, plan_validator=validate_plan,
                 scope='Native level5 default/64KiB one-factor device-resident comparison; counters separate. Failed-quality timings are diagnostic only; no video or final compatibility acceptance.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.result.resolve(), args.output.resolve())
