#!/usr/bin/env python3
"""Reject confounded build experiments and invalid cap units before GPU work."""
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from modelopt_shmem_study import validate_build_commands, validate_plan, validate_ready_files, SCOPE, LABELS
from modelopt_tactic_study import TIMING


def commands():
    base = ['/usr/bin/trtexec', '--onnx=/old/model.onnx', '--saveEngine=/old/model.engine',
            '--stronglyTyped', '--noTF32', '--skipInference', '--profilingVerbosity=detailed',
            '--exportLayerInfo=/old/layers.json', '--memPoolSize=workspace:2048M', '--avgTiming=8',
            '--builderOptimizationLevel=5', '--tilingOptimizationLevel=0', '--maxAuxStreams=0']
    candidate = [x.replace('/old/', '/new/').replace('--memPoolSize=workspace:2048M',
                  '--memPoolSize=workspace:2048M,tacticSharedMem:64K') for x in base]
    return base, candidate


def plan():
    models = {n: {'enqueue': dict(quality_pass=True, input_checks_pass=True, engine_sha256=n,
              context_checks={str(c): dict(pass_check=True) for c in [1, 2]})} for n in LABELS}
    configs = [dict(label=n, contexts=c, batch=4, launch='enqueue', quality_pass=True) for c in [1, 2] for n in LABELS]
    engines = {n: dict(batch=4, builder_level=5, tiling_level=0, workspace_mib=2048, max_aux_streams=0,
               onnx_sha256='a'*64, sha256=n, tactic_shared_memory_limit_bytes=None if n == LABELS[0] else 65536) for n in LABELS}
    return dict(scope=SCOPE, timing_policy=TIMING, configurations=configs,
                rounds=[dict(x, id=str(i)) for i, x in enumerate(configs + list(reversed(configs)))],
                minimum_batches=400, minimum_duration_ms=10000, warmup_ms=2000,
                quality_gate=dict(models=models), engines=engines, profiles=[dict(label=n) for n in LABELS],
                diagnostic_quality_failed_allowed=True)


class SharedMemoryStudyTests(unittest.TestCase):
    def test_matching_partial_manifest_cannot_omit_runtime_plan(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/'other.json').write_text('{}')
            ready = dict(board_files={'other.json': hashlib.sha256(b'{}').hexdigest()})
            with self.assertRaisesRegex(ValueError, 'absent from READY: ncu_plan.json'):
                validate_ready_files(root, ready, {'other.json', 'ncu_plan.json'})

    def test_listed_input_must_exist_and_match_hash(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            ready = dict(board_files={'ncu_plan.json': hashlib.sha256(b'{}').hexdigest()})
            with self.assertRaisesRegex(ValueError, 'Missing staged input'):
                validate_ready_files(root, ready, {'ncu_plan.json'})
            (root/'ncu_plan.json').write_text('{}')
            validate_ready_files(root, ready, {'ncu_plan.json'})
            (root/'ncu_plan.json').write_text('{"other":true}')
            with self.assertRaisesRegex(ValueError, 'Staged input changed'):
                validate_ready_files(root, ready, {'ncu_plan.json'})

    def test_counter_launcher_cannot_be_missing_from_manifest(self):
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaisesRegex(ValueError, 'absent from READY: counters/launcher.sh'):
                validate_ready_files(Path(name), dict(board_files={}), {'counters/launcher.sh'})

    def test_staged_paths_cannot_escape_snapshot(self):
        for path in ['/tmp/ncu_plan.json', '../ncu_plan.json']:
            with tempfile.TemporaryDirectory() as name:
                with self.assertRaisesRegex(ValueError, 'Unsafe staged path'):
                    validate_ready_files(Path(name), dict(board_files={path: '0'*64}), {path})

    def test_actual_preflight_entry_rejects_missing_inputs_before_measurement(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/'READY_FOR_TERMINAL.json').write_text(json.dumps(dict(scope='approved_native_shared_memory_default_64KiB', board_files={})))
            script = Path(__file__).resolve().parents[1]/'tools/modelopt_shmem_collect.py'
            q = subprocess.run([sys.executable, '-E', '-S', str(script), '--project', str(root), '--study', str(root), '--preflight-only'],
                               capture_output=True, text=True, timeout=10)
            self.assertNotEqual(q.returncode, 0)
            self.assertIn('Required inputs absent from READY:', q.stderr)
            self.assertIn('ncu_plan.json', q.stderr)
            self.assertFalse((root/'measurement').exists())

    def test_formal_matrix_is_balanced_and_profiles_separate(self):
        p = plan()
        validate_plan(p)
        p['rounds'][-1] = dict(p['rounds'][1], id='last')
        with self.assertRaisesRegex(ValueError, 'Unbalanced'):
            validate_plan(p)

    def test_engine_and_context_qualification_cannot_be_inherited(self):
        for change in ['engine', 'context', 'graph']:
            p = plan()
            if change == 'engine': p['engines'][LABELS[1]]['sha256'] = 'other'
            if change == 'context': p['quality_gate']['models'][LABELS[1]]['enqueue']['context_checks']['2']['pass_check'] = False
            if change == 'graph': p['engines'][LABELS[1]]['onnx_sha256'] = 'other'
            with self.assertRaises(ValueError): validate_plan(p)

    def test_failed_accuracy_is_explicitly_diagnostic(self):
        p = plan()
        p['quality_gate']['models'][LABELS[1]]['enqueue']['quality_pass'] = False
        with self.assertRaisesRegex(ValueError, 'accuracy status'): validate_plan(p)
        for x in p['rounds']:
            if x['label'] == LABELS[1]: x['quality_pass'] = False
        validate_plan(p)
        p['diagnostic_quality_failed_allowed'] = False
        with self.assertRaisesRegex(ValueError, 'Unqualified accuracy'): validate_plan(p)

    def test_extra_native_factor_and_missing_profile_rejected(self):
        p = plan()
        p['engines'][LABELS[1]]['builder_level'] = 3
        with self.assertRaisesRegex(ValueError, 'Extra build'): validate_plan(p)
        p = plan()
        p['profiles'].pop()
        with self.assertRaisesRegex(ValueError, 'paired Profiles'): validate_plan(p)

    def test_one_factor_with_private_output_paths(self):
        validate_build_commands(*commands())

    def test_ambiguous_unit_and_wrong_pool_rejected(self):
        for pool in ['workspace:64K', 'workspace:2048M,tacticSharedMem:64',
                     'workspace:2048M,tacticSharedMem:64M', 'workspace:2048M,tacticSharedMem:65536K']:
            a, b = commands()
            b = [('--memPoolSize=' + pool) if x.startswith('--memPoolSize=') else x for x in b]
            with self.assertRaisesRegex(ValueError, 'units or workspace'):
                validate_build_commands(a, b)

    def test_extra_build_changes_rejected(self):
        for old, new in [('--avgTiming=8', '--avgTiming=1'), ('--builderOptimizationLevel=5', '--builderOptimizationLevel=3'),
                         ('--tilingOptimizationLevel=0', '--tilingOptimizationLevel=1'), ('--maxAuxStreams=0', '--maxAuxStreams=2')]:
            a, b = commands()
            with self.assertRaises(ValueError):
                validate_build_commands(a, [new if s == old else s for s in b])

    def test_precision_and_extra_tactic_flags_rejected(self):
        for extra in ['--fp16', '--int8', '--hardwareCompatibilityLevel=ampere+', '--timingCacheFile=shared.cache']:
            a, b = commands()
            with self.assertRaises(ValueError):
                validate_build_commands(a, b + [extra])


if __name__ == '__main__':
    unittest.main()
