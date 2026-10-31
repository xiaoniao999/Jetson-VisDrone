"""Protect full C1/C2 protocol and the single new candidate hardware target."""
from pathlib import Path
from copy import deepcopy
import json
import sys
import unittest

P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P/'tools'))
import modelopt_m4_full_study as full
import modelopt_m4_candidate_counters as counter


def fixture():
    old=json.loads((P/'outputs/modelopt_conv0_20261029_v1/full_raw_qualified/plan.json').read_text())
    p=deepcopy(old);rename={'copy4_l5':'s2d_l5','s2d_l5':'m4_linear_l5'}
    p['scope']=full.SCOPE
    for section in ['configurations','rounds','profiles']:
        for row in p[section]:row['label']=rename[row['label']]
    p['engines']={rename[k]:v for k,v in p['engines'].items()}
    p['engines']['s2d_l5']['sha256']=full.CONTROL_ENGINE;p['engines']['s2d_l5']['onnx_sha256']=full.CONTROL_GRAPH
    p['engines']['m4_linear_l5']['sha256']='ab'*32;p['engines']['m4_linear_l5']['onnx_sha256']=full.CANDIDATE_GRAPH
    gate=p['quality_gate'];gate['scope']=full.QUALITY_SCOPE
    gate['models']={rename[k]:v for k,v in gate['models'].items()}
    assets=dict(p['runtime_extension_assets']);assets['/fixture/libm4_linear96.so']='cd'*32
    p['runtime_extension_assets']=assets;gate['runtime_extension_assets']=assets
    p['runtime_environment']={'LD_PRELOAD':':'.join(assets)};gate['LD_PRELOAD']=':'.join(assets)
    for label in full.LABELS:
        q=gate['models'][label]['enqueue'];q['engine_sha256']=p['engines'][label]['sha256'];q['runtime_extension_assets']=assets
    return p


class Protocol(unittest.TestCase):
    def test_existing_paired_protocol_accepts_new_scope(self):full.validate_plan(fixture())
    def reject(self,change):
        p=fixture();change(p)
        with self.assertRaises((ValueError,AssertionError)):full.validate_plan(p)
    def test_unbalanced_rounds_stop(self):self.reject(lambda p:p['rounds'].append(p['rounds'].pop(0)))
    def test_missing_round_stops(self):self.reject(lambda p:p['rounds'].pop())
    def test_shortened_formal_duration_stops(self):self.reject(lambda p:p.update(minimum_duration_ms=5000))
    def test_changed_original_graph_stops(self):self.reject(lambda p:p['engines']['s2d_l5'].update(onnx_sha256='00'*32))
    def test_changed_candidate_graph_stops(self):self.reject(lambda p:p['engines']['m4_linear_l5'].update(onnx_sha256='00'*32))
    def test_extra_builder_parameter_stops(self):self.reject(lambda p:p['engines']['m4_linear_l5'].update(builder_level=4))
    def test_failed_quality_needs_explicit_diagnostic(self):self.reject(lambda p:p['quality_gate']['models']['m4_linear_l5']['enqueue'].update(quality_pass=False))
    def test_unrequested_hardware_in_formal_stops(self):self.reject(lambda p:p.update(counter_metrics=['gpu__time_duration.sum']))
    def test_unqualified_C2_stops(self):self.reject(lambda p:p['quality_gate']['models']['m4_linear_l5']['enqueue']['context_checks']['2'].update(pass_check=False))


class Binding(unittest.TestCase):
    def row(self):
        return dict(id='fixture',nvtx_layer=counter.LAYER,kernel_name=counter.KERNEL+'fixture)',nvtx_domains=[dict(name='fixture',ranges=['ConcatDiagnostic'])])
    def test_exact_one_candidate_target(self):self.assertEqual(counter.mapped([self.row()])['id'],'fixture')
    def test_same_kernel_other_instance_stops(self):
        row=self.row();row['nvtx_layer']='/model.4/m.1/m/m.0/Residual96LinearPlugin'
        with self.assertRaises(ValueError):counter.mapped([row])
    def test_same_layer_wrong_function_stops(self):
        row=self.row();row['kernel_name']='other_kernel'
        with self.assertRaises(ValueError):counter.mapped([row])
    def test_duplicate_or_warmup_stops(self):
        row=self.row()
        with self.assertRaises(ValueError):counter.mapped([row,row])
        row['nvtx_domains'][0]['ranges']=[]
        with self.assertRaises(ValueError):counter.mapped([row])


if __name__=='__main__':unittest.main()
