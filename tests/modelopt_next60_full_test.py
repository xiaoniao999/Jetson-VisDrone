"""Negative tests for independent model/launch factors and strict Graph capture gates."""
from pathlib import Path
from copy import deepcopy
from types import SimpleNamespace
import json,sys,tempfile,unittest
P=Path(__file__).resolve().parents[1];R=P/'outputs/modelopt_next60_20261031_v1'
sys.path.insert(0,str(P/'outputs/modelopt_m613_20261031_v1/full_model/measurement_callers'))
sys.path.insert(0,str(P/'tools'))
import modelopt_next60_full_study as full
import modelopt_m4_recovery_support as support
read=lambda f:json.loads(f.read_text())
def fixture():
    p=deepcopy(read(P/'outputs/modelopt_m613_20261031_v1/full_raw_qualified/plan.json'))
    rename={'m2_fused_l5':'m19_fused_l5','m613_fused_l5':'m8_m2unary_l5'};p['scope']=full.SCOPE
    p['engines']={rename[k]:v for k,v in p['engines'].items()}
    for label,h,g in [('m19_fused_l5',full.CONTROL_ENGINE,full.CONTROL_GRAPH),('m8_m2unary_l5','ab'*32,full.CANDIDATE_GRAPH)]:p['engines'][label].update(sha256=h,onnx_sha256=g)
    gate=p['quality_gate'];gate['scope']=full.QUALITY_SCOPE;gate['models']={rename[k]:v for k,v in gate['models'].items()}
    assets=dict(p['runtime_extension_assets']);assets['/qualified/libm19.so']='cd'*32;assets['/qualified/libm8.so']='ef'*32;assets['/qualified/libm2compact.so']='ab'*32
    gate['runtime_extension_assets']=p['runtime_extension_assets']=assets;gate['LD_PRELOAD']=':'.join(assets);p['runtime_environment']={'LD_PRELOAD':gate['LD_PRELOAD']}
    for label in full.LABELS:
        q=gate['models'][label]['enqueue'];q.update(engine_sha256=p['engines'][label]['sha256'],runtime_extension_assets=assets)
        gate['models'][label]['graph']=dict(deepcopy(q),full548_bitexact_to_enqueue=True)
    p['configurations']=[dict(label=n,launch=m,contexts=1,batch=4,quality_pass=True)for n in full.LABELS for m in ['graph']]
    p['rounds']=[dict(v,id=str(i))for i,v in enumerate((p['configurations']+list(reversed(p['configurations'])))*2)]
    for row in p['profiles']:row['label']=rename[row['label']]
    p['diagnostic_quality_failed_allowed']=False
    return p
class Protocol(unittest.TestCase):
    def reject(self,fn):
        p=fixture();fn(p)
        with self.assertRaises((ValueError,AssertionError,KeyError)):full.validate_plan(p)
    def test_balanced_Graph_pair_accepts(self):full.validate_plan(fixture())
    def test_round_reorder_stops(self):self.reject(lambda p:p['rounds'].append(p['rounds'].pop(0)))
    def test_duplicate_id_stops(self):self.reject(lambda p:p['rounds'][0].update(id=p['rounds'][1]['id']))
    def test_missing_graph_arm_stops(self):self.reject(lambda p:p['configurations'].pop())
    def test_c2_substitution_stops(self):self.reject(lambda p:p['rounds'][0].update(contexts=2))
    def test_timing_shortening_stops(self):self.reject(lambda p:p.update(minimum_batches=200))
    def test_changed_control_stops(self):self.reject(lambda p:p['engines'][full.LABELS[0]].update(sha256='00'*32))
    def test_changed_candidate_graph_stops(self):self.reject(lambda p:p['engines'][full.LABELS[1]].update(onnx_sha256='00'*32))
    def test_builder_factor_stops(self):self.reject(lambda p:p['engines'][full.LABELS[1]].update(builder_level=4))
    def test_failed_precision_stops(self):self.reject(lambda p:p['quality_gate']['models'][full.LABELS[1]]['enqueue'].update(quality_pass=False))
    def test_diagnostic_override_stops(self):self.reject(lambda p:p.update(diagnostic_quality_failed_allowed=True))
    def test_graph_parity_missing_stops(self):self.reject(lambda p:p['quality_gate']['models'][full.LABELS[1]]['graph'].update(full548_bitexact_to_enqueue=False))
    def test_graph_context_unqualified_stops(self):self.reject(lambda p:p['quality_gate']['models'][full.LABELS[0]]['graph']['context_checks']['1'].update(pass_check=False))
    def test_preload_order_stops(self):self.reject(lambda p:p['runtime_environment'].update(LD_PRELOAD='wrong'))
    def test_ncu_unrequested_stops(self):self.reject(lambda p:p.update(counter_cases=[{}]))
    def test_graph_capture_positive(self):full.validate_capture(dict(contexts=1,launch='graph'),'Prepared launch mode graph, captured nodes: 500\n')
    def test_graph_fallback_stops(self):
        with self.assertRaises(ValueError):full.validate_capture(dict(contexts=1,launch='graph'),'Prepared launch mode enqueue, captured nodes: 0\n')
    def test_empty_graph_stops(self):
        with self.assertRaises(ValueError):full.validate_capture(dict(contexts=1,launch='graph'),'Prepared launch mode graph, captured nodes: 0\n')
    def test_missing_capture_log_stops(self):
        with self.assertRaises(ValueError):full.validate_capture(dict(contexts=1,launch='graph'),'')
class Clock(unittest.TestCase):
    def test_early_exit_stops(self):
        with self.assertRaisesRegex(ValueError,'exited before formal'):support.wait_observer_ready(SimpleNamespace(poll=lambda:2),Path('/tmp/unused-m19-clock'),timeout=.01)
    def test_no_ntp_stops(self):
        with tempfile.TemporaryDirectory()as d:
            (Path(d)/'samples.jsonl').write_text('{}\n{}\n')
            with self.assertRaises(ValueError):support.wait_observer_ready(SimpleNamespace(poll=lambda:None),Path(d),timeout=.01)
    def test_ntp_ready(self):
        with tempfile.TemporaryDirectory()as d:
            (Path(d)/'samples.jsonl').write_text('{"ntp_properties":{}}\n{}\n')
            self.assertEqual(support.wait_observer_ready(SimpleNamespace(poll=lambda:None),Path(d),timeout=.01),2)
if __name__=='__main__':unittest.main()
