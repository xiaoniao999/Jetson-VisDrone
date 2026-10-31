#!/usr/bin/env python3
"""Counter-only repair of a completed study; never repeat formal capacity."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import traceback

import fp16_engine_profile as fp
from modelopt_capacity_collect import policy
from modelopt_capacity import require
from modelopt_tactic_collect import capture_ncu, mapping_rows, verified_target
from modelopt_tactic_study import counter_audit

SCOPES = {'counter_only_target_tracking_repair_no_formal_rerun',
          'native_shmem_paired_counters_no_formal_rerun'}

def formal_reference(study, reference):
    root = study / 'measurement'
    require(fp.sha256(root / 'artifact_sha256.json') == reference['raw_manifest_sha256'], 'Original raw manifest changed')
    require(fp.sha256(root / 'review/summary.json') == reference['summary_sha256'], 'Original formal summary changed')
    manifest = fp.read(root / 'artifact_sha256.json')
    for name, expected in manifest.items():
        require(fp.sha256(root / name) == expected, 'Original formal artifact changed: ' + name)
    return dict(raw_manifest_sha256=reference['raw_manifest_sha256'], summary_sha256=reference['summary_sha256'],
                verified_files=len(manifest))

def reuse_mapping(root, label, info):
    source = Path(info['source_directory']); destination = root / 'ncu' / ('map_' + label)
    for name, expected in info['source_files_sha256'].items():
        require(fp.sha256(source / name) == expected, 'Source mapping changed: ' + name)
    canonical = Path(info['canonical_directory'])
    for name, expected in info['canonical_files_sha256'].items():
        require(fp.sha256(canonical / name) == expected, 'Canonical mapping changed: ' + name)
    api = fp.read(canonical / 'report_api.json')
    require(api['report_sha256'] == fp.sha256(source / 'report.ncu-rep'), 'Report/API mapping differs')
    require(api['action_count'] == 512 and not api['missing_requested_metrics'], 'Incomplete mapping')
    shutil.copytree(source, destination)
    for name in ['metrics', 'nvtx_names']:
        (destination / (name + '.csv')).rename(destination / (name + '_source_cli.csv'))
        command = destination / (name + '_command.json')
        if command.is_file(): command.rename(destination / (name + '_source_cli_command.json'))
    for name in ['metrics.csv', 'nvtx_names.csv', 'report_api.json']:
        shutil.copyfile(canonical / name, destination / name)
    fp.write_json(destination / 'mapping_reuse.json', info)
    return dict(status='exported', label=label, target='mapping',
        source='Immutable existing binary report via NVIDIA report API; no new mapping GPU run',
        source_report_sha256=api['report_sha256'], source_action_count=api['action_count'])

def first_payload_gate(root, plan, counters, name):
    """Do not spend the remaining GPU budget on an unvalidated collection path."""
    require(counters[name]['status'] == 'exported', 'First capture did not finish')
    fp.write_json(root/'ncu_review.json', counters)
    first_review = counter_audit(root, plan)[name]
    require(first_review['status'] == 'counter_payload_audited',
            'First payload failed metrics/identity/resources audit: '+str(first_review.get('error')))

def audit(root, output):
    manifest = fp.read(root / 'artifact_sha256.json')
    required = {'plan.json', 'runner_identity.json', 'quality_gate.json', 'ncu_review.json', 'ncu_mapping_review.json', 'monitor_auth_errors.json'}
    required |= {name + '_' + phase + '.json' for name in ['assets', 'policy', 'properties', 'root_properties', 'original_formal_checked'] for phase in ['before', 'after']}
    require(required <= manifest.keys(), 'Missing required counter-repair evidence')
    for name, expected in manifest.items():
        require(fp.sha256(root / name) == expected, 'Counter artifact changed: ' + name)
    for name in ['assets', 'policy', 'properties', 'original_formal_checked']:
        require(fp.read(root / (name + '_before.json')) == fp.read(root / (name + '_after.json')), name + ' changed')
    require(fp.read(root / 'root_properties_before.json') == fp.read(root / 'root_properties_after.json') == fp.read(root / 'properties_before.json'), 'Root device differs')
    require(fp.read(root / 'monitor_auth_errors.json') == [], 'Monitoring authentication expired')
    plan = fp.read(root / 'plan.json')
    require(plan['scope'] in SCOPES, 'Wrong retry scope')
    if plan.get('diagnostic_runner_sha256'):
        diagnostic = fp.read(root/'diagnostic_runner.json')
        require(fp.sha256(root/'diagnostic_runner.json') == plan['diagnostic_runner_sha256'], 'Diagnostic qualification changed')
        require(diagnostic['capacity_claim_allowed'] is False and diagnostic['GPU_counter_support_accepted'] is False, 'Diagnostic scope widened')
        require(diagnostic['original_runner_sha256'] == fp.read(root/'runner_identity.json')['sha256'], 'Diagnostic parent runner differs')
        for name, expected in diagnostic['source_sha256'].items():
            require(fp.sha256(root/'diagnostic_source'/name) == expected, 'Diagnostic source changed')
    for name, expected in plan['source_sha256'].items():
        require(fp.sha256(root / 'source_snapshot' / name) == expected, 'Caller snapshot changed')
    identity = fp.read(root / 'runner_identity.json')
    for d in (root / 'ncu').iterdir():
        if not (d / 'command.json').is_file(): continue
        command = fp.read(d / 'command.json')
        require(command[command.index('--target-processes') + 1] == 'all', 'Launcher tracking disabled')
        require(command[command.index('--target-processes-filter') + 1] == Path(identity['path']).name, 'Wrong process filter')
    counters = counter_audit(root, plan)
    replay_checks = []
    if plan['scope'] == 'native_shmem_paired_counters_no_formal_rerun':
        require(plan.get('diagnostic_runner_sha256'), 'Single-batch qualification required')
        qualified = fp.read(root/'diagnostic_runner.json')['checked_models']
        for spec in plan['counter_cases']:
            if counters[spec['id']]['status'] != 'counter_payload_audited': continue
            d = root/'ncu'/spec['id']
            if not (d/'command.json').exists(): continue
            sessions = sorted(d.glob('passes/*/session'))
            require(bool(sessions), 'Counter capture has no replay output')
            for session in sessions:
                summary = fp.read(session/'summary.json')
                require(summary.get('scope') == 'single_batch_counter_diagnostic_not_capacity' and
                        summary.get('measured_batches') == 1 and summary.get('warmup_batches', 0) >= 50 and
                        summary.get('warmup_ms', 0) >= 2000, 'Counter replay count/warmup differs')
                require(fp.sha256(session/'counter_output.bin') == qualified[spec['label']]['reference_raw_sha256'],
                        'Counter replay raw differs from this Engine quality reference')
                replay_checks.append(str(session.relative_to(root)))
    good = sum(x['status'] == 'counter_payload_audited' for x in counters.values())
    planned = len(plan['counter_cases'])
    status = 'all_selected_counter_payloads_audited' if planned and good == planned else 'counter_payloads_partially_available' if good else 'counter_collection_unavailable'
    result = dict(status=status, scope=plan['scope'], counters=counters,
        mapping=fp.read(root / 'ncu_mapping_review.json'), audited_counter_cases=good, planned_counter_cases=planned,
        original_formal_reference=fp.read(root / 'original_formal_checked_after.json'),
        original_formal_rerun=False, full_val_rerun=False, native_build_repeated=False,
        direct_DRAM_counters=False, compatibility_warning_resolved=False,
        source_sha256=plan['source_sha256'], artifacts_verified=len(fp.read(root / 'artifact_sha256.json')),
        single_batch_raw_replays_verified=replay_checks,
        limitations=['Selected single-kernel C1/application-replay diagnostics only; no whole-module or C2 contention claim.',
                     'Whole-process resources include loading/warmup/replays; wrapper RSS is not target Runtime memory.',
                     'No direct DRAM counters or new formal FPS; missing/invalid counters remain explicit.'])
    output.mkdir(parents=True, exist_ok=False)
    fp.write_json(output / 'summary.json', result)
    (output / 'COUNTER_RETRY_REVIEWED.txt').write_text('Counter-only repair reviewed; actual payload status is in summary.json. No formal FPS or compatibility acceptance.\n')
    print(status, flush=True)

def collect(project, study, retry, *, scope='counter_only_target_tracking_repair_no_formal_rerun'):
    require(scope in SCOPES, 'Wrong counter study scope')
    root = retry / 'measurement'
    require(not root.exists(), 'Retry already started; inspect existing evidence')
    require(all(os.environ.get(k) == '4' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM']), 'Four-thread environment required')
    reference = fp.read(retry / 'formal_reference.json')
    original = formal_reference(study, reference)
    require(fp.sha256(study / 'quality_gate.json') == reference['quality_gate_sha256'], 'Original quality gate changed')
    require(fp.sha256(study / 'runner_identity.json') == reference['runner_identity_sha256'], 'Original runner record changed')
    gate = fp.read(study / 'quality_gate.json'); identity = fp.read(study / 'runner_identity.json')
    engines = fp.read(study / 'engine_manifest.json'); prep = fp.read(retry / 'ncu_plan.json')
    require(all(gate['models'][n]['enqueue']['quality_pass'] for n in engines), 'Original quality failed')
    runner = Path(identity['path']); ncu = Path(prep['binary'])
    require(fp.sha256(runner) == identity['sha256'] == gate['runner_sha256'], 'Runner changed')
    original_runner = runner
    diagnostic_path = retry/'diagnostic_runner.json'
    diagnostic = fp.read(diagnostic_path) if diagnostic_path.is_file() else None
    diagnostic_sources = []
    if diagnostic:
        require(diagnostic['status'] == 'private_single_batch_entry_four_raw_outputs_bitexact_not_full_val_qualification', 'Invalid diagnostic qualification')
        require(diagnostic['original_runner_sha256'] == identity['sha256'], 'Diagnostic parent changed')
        require(diagnostic['original_27_core_unchanged'] and diagnostic['engines_unchanged'], 'Diagnostic changed model/core')
        require(not diagnostic['capacity_claim_allowed'] and not diagnostic['GPU_counter_support_accepted'], 'Diagnostic scope widened')
        require(set(diagnostic['checked_models']) == set(engines), 'Diagnostic model checks incomplete')
        for label, check in diagnostic['checked_models'].items():
            require(check['engine_sha256'] == engines[label]['sha256'] and check['four_inputs_bitexact'] and check['four_outputs_bitexact'], 'Diagnostic raw qualification differs')
            require(check['measured_batches'] == 1 and check['warmup_batches'] >= 50 and check['warmup_ms'] >= 2000, 'Diagnostic count/warmup differs')
        runner = Path(diagnostic['runner_path'])
        require(fp.sha256(runner) == diagnostic['runner_sha256'], 'Diagnostic runner changed')
        for name, expected in diagnostic['source_sha256'].items():
            source=runner.parent.parent/name
            require(fp.sha256(source) == expected, 'Diagnostic source changed')
            diagnostic_sources.append((name,source))
    require(fp.sha256(ncu.resolve()) == prep['binary_sha256'], 'NCU changed')
    probe = fp.read(study / 'board_property_probe.json')
    require(fp.sha256(Path(probe['path'])) == probe['sha256'], 'Property probe changed')
    properties = json.loads(subprocess.check_output([probe['path']], text=True))
    require(properties == probe['accepted_properties'], 'Device snapshot changed')
    subprocess.run(['sudo', '-n', 'true'], check=True)
    root_properties = json.loads(subprocess.check_output(['sudo', '-n', probe['path']], text=True))
    require(root_properties == properties, 'Root device differs')
    assets = [runner, original_runner, ncu.resolve(), Path(probe['path']), study / 'input4.bin', study / 'quality_gate.json',
              study / 'engine_manifest.json', study / 'runner_identity.json', study / 'board_property_probe.json',
              retry / 'formal_reference.json', retry / 'ncu_plan.json', retry / 'READY_COUNTER_RETRY.json']
    for name, expected in identity['source_sha256'].items():
        require(fp.sha256(project / name) == expected, 'Original core changed'); assets.append(project / name)
    for item in engines.values():
        require(fp.sha256(Path(item['path'])) == item['sha256'], 'Engine changed'); assets.append(Path(item['path']))
    require(fp.sha256(study / 'input4.bin') == gate['input4_sha256'], 'Input changed')
    for x in prep['cases'] + prep['mapping_cases']: assets.append(retry / x['launcher'])
    reuse_path = retry / 'mapping_reuse.json'
    reuse = fp.read(reuse_path) if reuse_path.is_file() else None
    if reuse:
        assets.append(reuse_path)
        if scope == 'native_shmem_paired_counters_no_formal_rerun':
            for label, info in reuse['maps'].items():
                require(info.get('engine_sha256') == engines[label]['sha256'], 'Reused mapping Engine differs')
        for key in ['source_manifest', 'source_summary']:
            require(fp.sha256(Path(reuse[key]['path'])) == reuse[key]['sha256'], 'Source retry changed')
            assets.append(Path(reuse[key]['path']))
        for info in reuse['maps'].values():
            assets += [Path(info['source_directory']) / n for n in info['source_files_sha256']]
            assets += [Path(info['canonical_directory']) / n for n in info['canonical_files_sha256']]
    for name, expected in prep.get('report_api_modules_sha256', {}).items():
        require(fp.sha256(Path(name)) == expected, 'NVIDIA report API module changed'); assets.append(Path(name))
    root.mkdir(); (root / 'ncu').mkdir(); (root / 'source_snapshot').mkdir()
    if diagnostic:
        assets.append(diagnostic_path)
        shutil.copyfile(diagnostic_path,root/'diagnostic_runner.json')
        for name, source in diagnostic_sources:
            assets.append(source); destination=root/'diagnostic_source'/name
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,destination)
    callers = [x for x in Path(__file__).parent.iterdir() if x.is_file()]
    for f in callers: shutil.copyfile(f, root / 'source_snapshot' / f.name); assets.append(f)
    for name in ['runner_identity.json', 'quality_gate.json']: shutil.copyfile(study / name, root / name)
    plan = dict(scope=scope, counter_cases=prep['cases'],
        counter_metrics=prep['metrics'], source_sha256={f.name: fp.sha256(f) for f in callers}, original_formal_reference=reference,
        existing_mapping_reused=reuse is not None, GPU_mapping_recollected=bool(prep['mapping_cases']),
        first_case_payload_gate=bool(prep.get('first_case_payload_gate')),
        diagnostic_runner_sha256=fp.sha256(diagnostic_path) if diagnostic else None)
    fp.write_json(root / 'plan.json', plan)
    for name, value in [('original_formal_checked', original), ('properties', properties), ('root_properties', root_properties),
                        ('policy', policy()), ('assets', {str(f): fp.sha256(f) for f in assets})]:
        fp.write_json(root / (name + '_before.json'), value)
    stop = threading.Event(); auth = []; mappings = {}; counters = {}; fatal = None
    def keep():
        while not stop.wait(60):
            q = subprocess.run(['sudo', '-n', '-v'], capture_output=True, text=True)
            if q.returncode: auth.append(q.stderr)
    keeper = threading.Thread(target=keep, daemon=True); keeper.start()
    try:
        if reuse:
            for label, info in reuse['maps'].items():
                mappings[label] = reuse_mapping(root, label, info)
            for original_case in prep['cases']:
                if original_case['label'] not in mappings: continue
                d = root / 'ncu' / ('map_' + original_case['label'])
                verified_target(original_case, mapping_rows(d / 'metrics.csv'), mapping_rows(d / 'nvtx_names.csv'))
            print('Reused immutable mappings:', len(mappings), '; target bindings verified before GPU work.', flush=True)
        mapping_failed = False
        for spec in prep['mapping_cases']:
            require(spec['label'] not in mappings, 'Refusing to recollect an unchanged reused mapping')
            require(not auth, 'Authentication expired')
            print('Counter-only actual mapping:', spec['id'], flush=True)
            mappings[spec['label']] = capture_ncu(root, retry, spec, runner, ncu, [])
            if mappings[spec['label']]['status'] != 'exported':
                print('Mapping unavailable; stop remaining GPU diagnostics and retain explicit gaps.', flush=True)
                mapping_failed = True
                break
        if not mapping_failed:
            try:
                for original_case in prep['cases']:
                    require(mappings.get(original_case['label'], {}).get('status') == 'exported', 'Missing actual mapping')
                    d = root / 'ncu' / ('map_' + original_case['label'])
                    verified_target(original_case, mapping_rows(d / 'metrics.csv'), mapping_rows(d / 'nvtx_names.csv'))
            except Exception as error:
                mapping_failed = True
                fp.write_json(root/'target_mapping_failure.json', dict(error=str(error)))
                print('Target mapping gate failed; stop all remaining GPU diagnostics.', flush=True)
        for case_index, original_case in enumerate(prep['cases']):
            if mapping_failed: break
            require(not auth, 'Authentication expired')
            try:
                require(mappings.get(original_case['label'], {}).get('status') == 'exported', 'No valid actual mapping')
                d = root / 'ncu' / ('map_' + original_case['label'])
                spec = verified_target(original_case, mapping_rows(d / 'metrics.csv'), mapping_rows(d / 'nvtx_names.csv'))
                print('Counter-only selected hotspot:', spec['id'], flush=True)
                counters[spec['id']] = capture_ncu(root, retry, spec, runner, ncu, prep['metrics'])
            except Exception as error:
                counters[original_case['id']] = dict(status='target_mapping_or_capture_unavailable', error=str(error),
                    label=original_case['label'], target=original_case['target'])
            if prep.get('first_case_payload_gate') and case_index == 0:
                try:
                    first_payload_gate(root, plan, counters, original_case['id'])
                except Exception as error:
                    print('First counter payload incomplete; stop remaining GPU work:', str(error), flush=True)
                    break
    except BaseException:
        fatal = traceback.format_exc()
    finally:
        stop.set(); keeper.join(timeout=5)
        fp.write_json(root / 'ncu_review.json', counters); fp.write_json(root / 'ncu_mapping_review.json', mappings)
        fp.write_json(root / 'monitor_auth_errors.json', auth)
        for d in (root / 'ncu').iterdir():
            if not (d / 'run.log').is_file(): continue
            detail = {}
            for name in set(re.findall(r'/tmp/nsight-compute-[a-f0-9-]+\.log', (d / 'run.log').read_text(errors='replace'))):
                try: detail[name] = Path(name).read_text(errors='replace')
                except Exception as error: detail[name] = str(error)
            fp.write_json(d / 'driver_logs.json', detail)
        for name, value in [('original_formal_checked', formal_reference(study, reference)),
                            ('properties', json.loads(subprocess.check_output([probe['path']], text=True))),
                            ('root_properties', json.loads(subprocess.check_output(['sudo', '-n', probe['path']], text=True))),
                            ('policy', policy()), ('assets', {str(f): fp.sha256(f) for f in assets})]:
            fp.write_json(root / (name + '_after.json'), value)
        if fatal: (root / 'COLLECT_FAILED.txt').write_text(fatal)
        fp.write_json(root / 'artifact_sha256.json', {str(f.relative_to(root)): fp.sha256(f)
            for f in sorted(root.rglob('*')) if f.is_file() and f.name != 'artifact_sha256.json'})
    require(fatal is None, fatal or 'Collection failed')
    audit(root, root / 'review')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path); parser.add_argument('--study', type=Path); parser.add_argument('--retry', type=Path)
    parser.add_argument('--audit', type=Path); parser.add_argument('--output', type=Path)
    a = parser.parse_args()
    if a.audit:
        require(a.output is not None, '--output required'); audit(a.audit.resolve(), a.output.resolve())
    else:
        require(all(x is not None for x in [a.project, a.study, a.retry]), 'Collection paths required')
        collect(a.project.resolve(), a.study.resolve(), a.retry.resolve())
