"""Full model16 scope gates and the real file-launched clock readiness guards."""
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import hashlib,json,sys,tempfile,unittest
P=Path(__file__).resolve().parents[1];R=P/'outputs/modelopt_m613_20261031_v1'
sys.path.insert(0,str(R/'full_model/measurement_callers'))
import modelopt_m613_full_study as full
import modelopt_m4_recovery_support as support
read=lambda f:json.loads(f.read_text())

def fixture():
    p=deepcopy(read(P/'outputs/modelopt_m2_20261031_v1/full_raw_qualified/plan.json'))
    rename={'m16_linear_l5':'m2_fused_l5','m2_fused_l5':'m613_fused_l5'}
    p['scope']=full.SCOPE
    for section in ['configurations','rounds','profiles']:
        for row in p[section]:row['label']=rename[row['label']]
    p['engines']={rename[k]:v for k,v in p['engines'].items()}
    for label,digest,graph in [('m2_fused_l5',full.CONTROL_ENGINE,full.CONTROL_GRAPH),('m613_fused_l5','ab'*32,full.CANDIDATE_GRAPH)]:
        p['engines'][label].update(sha256=digest,onnx_sha256=graph)
    gate=p['quality_gate'];gate['scope']=full.QUALITY_SCOPE
    gate['models']={rename[k]:v for k,v in gate['models'].items()}
    assets=dict(p['runtime_extension_assets']);assets['/qualified/libm6.so']='cd'*32;assets['/qualified/libm13.so']='ef'*32
    p['runtime_extension_assets']=assets;gate['runtime_extension_assets']=assets
    gate['LD_PRELOAD']=':'.join(assets);p['runtime_environment']={'LD_PRELOAD':gate['LD_PRELOAD']}
    for label in full.LABELS:
        gate['models'][label]['enqueue']['engine_sha256']=p['engines'][label]['sha256']
        gate['models'][label]['enqueue']['runtime_extension_assets']=assets
    return p

class Protocol(unittest.TestCase):
    def reject(self,change):
        p=fixture();change(p)
        with self.assertRaises((ValueError,AssertionError)):full.validate_plan(p)
    def test_original_16_round_protocol_accepts_scope(self):full.validate_plan(fixture())
    def test_unbalanced_rounds_stop(self):self.reject(lambda p:p['rounds'].append(p['rounds'].pop(0)))
    def test_missing_round_stops(self):self.reject(lambda p:p['rounds'].pop())
    def test_shortened_formal_duration_stops(self):self.reject(lambda p:p.update(minimum_duration_ms=5000))
    def test_changed_control_graph_stops(self):self.reject(lambda p:p['engines']['m2_fused_l5'].update(onnx_sha256='00'*32))
    def test_changed_candidate_graph_stops(self):self.reject(lambda p:p['engines']['m613_fused_l5'].update(onnx_sha256='00'*32))
    def test_extra_builder_factor_stops(self):self.reject(lambda p:p['engines']['m613_fused_l5'].update(builder_level=4))
    def test_failed_quality_requires_explicit_diagnostic(self):self.reject(lambda p:p['quality_gate']['models']['m613_fused_l5']['enqueue'].update(quality_pass=False))
    def test_unrequested_NCU_stops(self):self.reject(lambda p:p.update(counter_metrics=['gpu__time_duration.sum']))
    def test_unqualified_C2_stops(self):self.reject(lambda p:p['quality_gate']['models']['m613_fused_l5']['enqueue']['context_checks']['2'].update(pass_check=False))

class Clock(unittest.TestCase):
    def test_missing_observer_rejected_before_GPU(self):
        with tempfile.TemporaryDirectory()as d:
            with self.assertRaisesRegex(ValueError,'Missing required subprocess'):support.probe_observer(Path(d))
    def test_early_exit_stops_before_GPU(self):
        with self.assertRaisesRegex(ValueError,'exited before formal'):support.wait_observer_ready(SimpleNamespace(poll=lambda:2),Path('/tmp/unused-m16-clock'),timeout=.01)
    def test_without_NTP_is_not_ready(self):
        with tempfile.TemporaryDirectory()as d:
            (Path(d)/'samples.jsonl').write_text('{}\n{}\n')
            with self.assertRaisesRegex(ValueError,'not ready'):support.wait_observer_ready(SimpleNamespace(poll=lambda:None),Path(d),timeout=.01)
    def test_two_samples_and_NTP_are_ready(self):
        with tempfile.TemporaryDirectory()as d:
            (Path(d)/'samples.jsonl').write_text('{"ntp_properties":{}}\n{}\n')
            self.assertEqual(support.wait_observer_ready(SimpleNamespace(poll=lambda:None),Path(d),timeout=.01),2)
    def test_explicit_clock_and_exporter_file_dependencies(self):
        found=support.check_process_dependencies(R/'full_model/measurement_callers')
        self.assertEqual(set(found),{'modelopt_clock_observer.py','export_ncu_report.py'})

class Source(unittest.TestCase):
    def test_strict_RAW_auditor_unchanged(self):
        self.assertEqual((R/'full_model/measurement_callers/modelopt_tactic_study.py').read_bytes(),(P/'tools/modelopt_tactic_study.py').read_bytes())
    def test_clock_readiness_precedes_first_formal_job(self):
        source=(R/'full_model/measurement_callers/modelopt_tactic_collect.py').read_text()
        self.assertLess(source.index("wait_observer_ready(observer,root/'clock_observation')"),source.index('        for spec in rounds:'))
        self.assertIn("require(observer.poll() is None,'Clock observer stopped during formal capture')",source)
    def test_RAW_binary_and_fixed_build_arguments_unchanged(self):
        identity=read(R/'full_model/runner_identity.json')
        self.assertEqual(identity['sha256'],'7bf4bc8e2450ffa932b8830d659c005f147ab6cd9f833efaec53f61c04e56f9f')
        old=read(P/'outputs/modelopt_m2_20261031_v1/full_model/build_plan.json')['build_command']
        new=read(R/'full_model/build_plan.json')['build_command']
        self.assertEqual(old,[x.replace('/modelopt_m613_20261031_v1/full_model/','/modelopt_m2_20261031_v1/full_model/').replace('/engines/m613_fused_l5/','/engines/m2_fused_l5/')for x in new])

if __name__=='__main__':unittest.main()
