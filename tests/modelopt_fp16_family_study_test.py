#!/usr/bin/env python3
"""Guard the new five-library study spec over an actual prior16-round schema."""
from copy import deepcopy
from pathlib import Path
import json,sys,unittest
p=Path(__file__).resolve().parents[1];sys.path.insert(0,str(p/'tools'))
import modelopt_fp16_family_study as m

def qualified_schema():
    plan=json.loads((p/'outputs/modelopt_stem_20261027_v1/pulled/measurement/plan.json').read_text())
    original=deepcopy(plan['engines']['packed_l5'])
    original.update(label='p3_l5',sha256=m.CONTROL_ENGINE,onnx_sha256=m.CONTROL_GRAPH)
    candidate=deepcopy(original);candidate.update(label='copy4_l5',sha256='b'*64,onnx_sha256=m.CANDIDATE_GRAPH)
    plan['engines']={'p3_l5':original,'copy4_l5':candidate}
    mapping={'default_l5':'p3_l5','packed_l5':'copy4_l5'}
    for category in ['configurations','rounds','profiles']:
        for row in plan[category]:
            old=row['label'];row['label']=mapping[old]
            if 'id' in row:row['id']=row['id'].replace(old,mapping[old])
    gate=plan['quality_gate'];gate['scope']=m.QUALITY_SCOPE
    gate['models']={mapping[k]:v for k,v in gate['models'].items()}
    ext=json.loads((p/'outputs/modelopt_fp16_family_20261029_v1/full_model/build_plan.json').read_text())
    assets={x['path']:x['sha256'] for x in ext['runtime_extensions'].values()}
    gate['runtime_extension_assets']=assets;gate['LD_PRELOAD']=ext['LD_PRELOAD']
    for label,modes in gate['models'].items():
        modes['enqueue'].update(engine_sha256=plan['engines'][label]['sha256'],runtime_extension_assets=assets)
    plan.update(scope=m.SCOPE,runtime_extension_assets=assets,runtime_environment={'LD_PRELOAD':ext['LD_PRELOAD']},counter_metrics=[],counter_cases=[])
    return plan

class FullModelProtocol(unittest.TestCase):
    def test_actual_balanced_schema_and_five_libraries(self):m.validate_plan(qualified_schema())
    def test_missing_round_rejected(self):
        x=qualified_schema();x['rounds'].pop()
        with self.assertRaises(ValueError):m.validate_plan(x)
    def test_wrong_parent_engine_rejected(self):
        x=qualified_schema();x['engines']['p3_l5']['sha256']='3554358b27cb1b7130d2a2d59cad639e17d5e5c5e77f71e611539620c20f3343'
        with self.assertRaises(ValueError):m.validate_plan(x)
    def test_changed_graph_rejected(self):
        x=qualified_schema();x['engines']['copy4_l5']['onnx_sha256']='0'*64
        with self.assertRaises(ValueError):m.validate_plan(x)
    def test_missing_library_rejected(self):
        x=qualified_schema();x['runtime_extension_assets']={k:v for i,(k,v) in enumerate(x['runtime_extension_assets'].items()) if i==0}
        with self.assertRaises(ValueError):m.validate_plan(x)
    def test_changed_preload_order_rejected(self):
        x=qualified_schema();x['runtime_environment']['LD_PRELOAD']=':'.join(reversed(x['runtime_environment']['LD_PRELOAD'].split(':')))
        with self.assertRaises(ValueError):m.validate_plan(x)
    def test_extra_builder_factor_rejected(self):
        x=qualified_schema();x['engines']['copy4_l5']['workspace_mib']=4096
        with self.assertRaises(ValueError):m.validate_plan(x)
    def test_failed_quality_requires_explicit_diagnostic(self):
        x=qualified_schema();x['quality_gate']['models']['copy4_l5']['enqueue']['quality_pass']=False
        for category in ['configurations','rounds','profiles']:
            for row in x[category]:
                if row['label']=='copy4_l5':row['quality_pass']=False
        x['diagnostic_quality_failed_allowed']=False
        with self.assertRaises(ValueError):m.validate_plan(x)
        x['diagnostic_quality_failed_allowed']=True;m.validate_plan(x)
    def test_old_ncu_repeat_rejected(self):
        x=qualified_schema();x['counter_cases']=[{'id':'unrequested'}]
        with self.assertRaises(ValueError):m.validate_plan(x)

if __name__=='__main__':unittest.main()
