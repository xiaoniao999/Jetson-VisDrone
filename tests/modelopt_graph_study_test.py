#!/usr/bin/env python3
"""Keep graph factor, original gates and16 balanced RAW rounds qualified."""
from pathlib import Path
import copy
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from modelopt_graph_study import validate_plan,SCOPE,TIMING,LABELS


def plan():
    configs=[dict(label=n,contexts=c,batch=4,launch='enqueue',quality_pass=True) for c in [1,2] for n in LABELS]
    engines={n:dict(batch=4,builder_level=5,tiling_level=0,workspace_mib=2048,max_aux_streams=0,tactic_shared_memory_limit_bytes=None,
        sha256=('3554358b27cb1b7130d2a2d59cad639e17d5e5c5e77f71e611539620c20f3343' if n=='default_l5' else 'b'*64),
        onnx_sha256=('b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224' if n=='default_l5' else 'a'*64)) for n in LABELS}
    models={n:{'enqueue':dict(engine_sha256=engines[n]['sha256'],quality_pass=True,input_checks_pass=True,context_checks={str(c):{'pass_check':True} for c in [1,2]})} for n in LABELS}
    return dict(scope=SCOPE,timing_policy=TIMING,configurations=configs,rounds=[dict(x,id=str(i)) for i,x in enumerate((configs+list(reversed(configs)))*2)],minimum_batches=400,minimum_duration_ms=10000,warmup_ms=2000,engines=engines,quality_gate={'models':models},profiles=[{'label':n} for n in LABELS],counter_cases=[])


class GraphStudyTests(unittest.TestCase):
    def test_expected_sixteen_balanced_rounds(self):validate_plan(plan())
    def test_missing_or_duplicate_repeat_rejected(self):
        for transform in [lambda x:x.pop(),lambda x:x.__setitem__(-1,x[0])]:
            p=plan();transform(p['rounds'])
            with self.assertRaises(ValueError):validate_plan(p)
    def test_failed_quality_cannot_be_production_qualified(self):
        p=plan();p['quality_gate']['models']['align64_l5']['enqueue']['quality_pass']=False
        with self.assertRaises(ValueError):validate_plan(p)
    def test_explicit_diagnostic_never_promotes_failed_quality(self):
        p=plan();p['diagnostic_quality_failed_allowed']=True
        p['quality_gate']['models']['align64_l5']['enqueue']['quality_pass']=False
        for x in p['rounds']:
            if x['label']=='align64_l5':x['quality_pass']=False
        validate_plan(p)
        p['rounds'][1]['quality_pass']=True
        with self.assertRaises(ValueError):validate_plan(p)
    def test_control_failure_is_never_diagnostic_qualified(self):
        p=plan();p['diagnostic_quality_failed_allowed']=True
        p['quality_gate']['models']['default_l5']['enqueue']['quality_pass']=False
        with self.assertRaises(ValueError):validate_plan(p)
    def test_additional_build_factor_rejected(self):
        for key,value in [('builder_level',3),('workspace_mib',4096),('max_aux_streams',1),('tactic_shared_memory_limit_bytes',65536)]:
            p=plan();p['engines']['align64_l5'][key]=value
            with self.assertRaises(ValueError):validate_plan(p)
    def test_original_control_or_gate_identity_rejected(self):
        for label in LABELS:
            p=plan();p['engines'][label]['sha256']='0'*64
            with self.assertRaises(ValueError):validate_plan(p)
    def test_unrequested_counter_work_rejected(self):
        p=plan();p['counter_cases']=[{'id':'extra'}]
        with self.assertRaises(ValueError):validate_plan(p)


if __name__=='__main__':unittest.main()
