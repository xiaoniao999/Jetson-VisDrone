"""Bind the numerical Plugin library and environment to native qualification."""
from pathlib import Path
import json
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_graph_study_test import plan as old_plan
from modelopt_address_study import validate_plan,SCOPE,QUALITY_SCOPE,validate_direct_sampler_probe


def plan():
    p=json.loads(json.dumps(old_plan()).replace('align64_l5','address_l5'))
    p['scope']=SCOPE
    e=dict(path='/private/study/build/libresidual_fixed.so',sha256='c'*64,
           plugin_name='VisDroneResidualQuantize',plugin_version='3',plugin_namespace='JetsonVisDrone')
    p['quality_gate'].update(scope=QUALITY_SCOPE,runtime_extension=e)
    p['runtime_extension_assets']={e['path']:e['sha256']};p['runtime_environment']={'LD_PRELOAD':e['path']}
    for row in p['quality_gate']['models'].values():row['enqueue']['runtime_extension_sha256']=e['sha256']
    return p


class ResidualStudyGuards(unittest.TestCase):
    def test_direct_sampler_probe(self):
        validate_direct_sampler_probe(dict(status='pass',process_rss_positive=True,lifetime_hwm_positive=True,requires_children_interface=False))
    def test_unverified_sampler_rejected(self):
        with self.assertRaises(ValueError):
            validate_direct_sampler_probe(dict(status='pass',process_rss_positive=False,lifetime_hwm_positive=True,requires_children_interface=False))
    def test_expected_plan(self):validate_plan(plan())
    def test_different_or_absent_preload_rejected(self):
        for value in [{},{'LD_PRELOAD':'/other/lib.so'}]:
            p=plan();p['runtime_environment']=value
            with self.assertRaises(ValueError):validate_plan(p)
    def test_library_identity_drift_rejected(self):
        p=plan();p['runtime_extension_assets']={next(iter(p['runtime_extension_assets'])):'d'*64}
        with self.assertRaises(ValueError):validate_plan(p)
    def test_stale_plugin_abi_rejected(self):
        p=plan();p['quality_gate']['runtime_extension']['plugin_version']='2'
        with self.assertRaises(ValueError):validate_plan(p)
    def test_quality_not_promoted_by_diagnostic_flag(self):
        p=plan();p['diagnostic_quality_failed_allowed']=True
        p['quality_gate']['models']['address_l5']['enqueue']['quality_pass']=False
        for row in p['configurations']+p['rounds']:
            if row['label']=='address_l5':row['quality_pass']=False
        validate_plan(p)
        p['rounds'][1]['quality_pass']=True
        with self.assertRaises(ValueError):validate_plan(p)
    def test_configuration_cannot_promote_failed_quality(self):
        p=plan();p['quality_gate']['models']['address_l5']['enqueue']['quality_pass']=False
        p['diagnostic_quality_failed_allowed']=True
        for row in p['rounds']:
            if row['label']=='address_l5':row['quality_pass']=False
        with self.assertRaises(ValueError):validate_plan(p)
    def test_default_control_must_pass(self):
        p=plan();p['diagnostic_quality_failed_allowed']=True;p['quality_gate']['models']['default_l5']['enqueue']['quality_pass']=False
        with self.assertRaises(ValueError):validate_plan(p)
    def test_unbalanced_repeats_rejected(self):
        p=plan();p['rounds'].pop()
        with self.assertRaises(ValueError):validate_plan(p)


if __name__=='__main__':unittest.main()
