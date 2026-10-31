#!/usr/bin/env python3
"""Input-quantize/CHW32-pack Plugin qualification over the existing native RAW protocol."""
from pathlib import Path
import argparse
import sys
import fp16_engine_profile as fp
from modelopt_capacity import require
from modelopt_tactic_study import TIMING, audit as paired_audit

SCOPE='native_input_quantize_pack_not_video'
QUALITY_SCOPE='native_input_pack_full_val_and_context_smoke'
LABELS=['default_l5','packed_l5']
PAIRED_CYCLES=2
REQUIRE_EXPLICIT_DIAGNOSTIC_QUALITY=True
MODULES=['analyze_cuda_benchmark','analyze_fp16_project','compare_cuda_preprocess','compare_image_detection',
    'compare_multi_image','fp16_engine_profile','modelopt_capacity','modelopt_capacity_collect','modelopt_capacity_trace',
    'modelopt_clock_observer','modelopt_optimization','modelopt_optimization_collect','modelopt_tactic_collect',
    'modelopt_tactic_study','modelopt_input_pack_study','trt_quality','visdrone_contract']


def runtime_assets(study):
    x=fp.read(study/'runtime_extension.json')
    require((x['plugin_name'],x['plugin_version'],x['plugin_namespace'])==('VisDroneInputQuantizePack','1','JetsonVisDrone'),'Wrong Plugin ABI')
    return {x['path']:x['sha256']}


def runtime_environment(study):
    return {'LD_PRELOAD':fp.read(study/'runtime_extension.json')['path']}


def validate_direct_sampler_probe(proof):
    require(proof['status']=='pass' and proof['process_rss_positive'] and
        proof['lifetime_hwm_positive'] and not proof['requires_children_interface'],
        'Direct-process memory sampler was not verified')


def validate_plan(plan):
    require(plan['scope']==SCOPE and plan['timing_policy']==TIMING,'Wrong input-pack scope/clock')
    keys=[(label,c) for c in [1,2] for label in LABELS]
    require([(x['label'],x['contexts']) for x in plan['configurations']]==keys,'Wrong configurations')
    require([(x['label'],x['contexts']) for x in plan['rounds']]==(keys+list(reversed(keys)))*2,'Unbalanced16 rounds')
    require(len({x['id'] for x in plan['rounds']})==16,'Missing/duplicate round')
    require((plan['minimum_batches'],plan['minimum_duration_ms'],plan['warmup_ms'])==(400,10000,2000),'Changed timing settings')
    require(not plan['counter_cases'],'Unrequested NCU')
    require([x['label'] for x in plan['profiles']]==LABELS,'Wrong separate Profiles')
    require(plan['quality_gate']['scope']==QUALITY_SCOPE,'Wrong qualification')
    extension=plan['quality_gate']['runtime_extension']
    require(plan['runtime_extension_assets']=={extension['path']:extension['sha256']},'Plugin qualification/measurement identity differs')
    require(plan['runtime_environment']=={'LD_PRELOAD':extension['path']},'Required Plugin preload differs')
    require((extension['plugin_name'],extension['plugin_version'],extension['plugin_namespace'])==('VisDroneInputQuantizePack','1','JetsonVisDrone'),'Wrong Plugin ABI')
    engines=plan['engines']
    require(set(engines)==set(LABELS),'Wrong Engine labels')
    require(engines['default_l5']['sha256']=='3554358b27cb1b7130d2a2d59cad639e17d5e5c5e77f71e611539620c20f3343','Changed control')
    require(engines['default_l5']['onnx_sha256']=='b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224','Changed control graph')
    require(engines['packed_l5']['onnx_sha256']!=engines['default_l5']['onnx_sha256'],'Candidate graph unchanged')
    for label,e in engines.items():
        require((e['batch'],e['builder_level'],e['tiling_level'],e['workspace_mib'],e['max_aux_streams'])==(4,5,0,2048,0),'Extra Builder factor')
        require(e.get('tactic_shared_memory_limit_bytes') is None,'Unexpected tactic cap')
        q=plan['quality_gate']['models'][label]['enqueue']
        require(e['sha256']==q['engine_sha256'] and q['runtime_extension_sha256']==extension['sha256'],'Wrong quality identity')
        require(q['quality_pass'] or (label=='packed_l5' and plan.get('diagnostic_quality_failed_allowed',False)),'Failed quality without diagnostic flag')
    for x in plan['configurations']+plan['rounds']:
        q=plan['quality_gate']['models'][x['label']]['enqueue']
        require((x['batch'],x['launch'],x['quality_pass'])==(4,'enqueue',q['quality_pass']),'Wrong round qualification')
        require(q['input_checks_pass'] and q['context_checks'][str(x['contexts'])]['pass_check'],'Input/context not qualified')


def validate_staged_inputs(study,*,diagnostic_quality_failed=False):
    ready=fp.read(study/'READY_FOR_TERMINAL.json')
    require(ready['scope']==SCOPE and ready['diagnostic_quality_failed_allowed']==diagnostic_quality_failed,'Wrong READY/mode')
    required={'runner_identity.json','engine_manifest.json','quality_gate.json','quality_summary.json','QUALITY_REVIEWED.txt',
        'input4.bin','ncu_plan.json','board_property_probe.json','runtime_extension.json','candidate_graph/derivation.json','candidate_original_MAC_budget.json',
        'plugin_src/input_quantize_pack.cu','build/libinput_pack.so','direct_sampler_probe.json'}
    required|={'measurement_callers/'+n+'.py' for n in MODULES}
    identity=fp.read(study/'runner_identity.json');required|=set(identity['new_source_sha256'])
    gate=fp.read(study/'quality_gate.json');require(gate['scope']==QUALITY_SCOPE and set(gate['models'])==set(LABELS),'Wrong quality scope')
    for label,modes in gate['models'].items():
        q=modes['enqueue'];require(q['input_checks_pass'],'Input failure')
        require(q['quality_pass'] or (label=='packed_l5' and diagnostic_quality_failed),'Quality failure')
        required|=set(q['evidence_files'])
    if diagnostic_quality_failed:required.add('DIAGNOSTIC_ONLY.txt')
    require(required<=set(ready['board_files']),'Required input missing from READY')
    for name,digest in ready['board_files'].items():
        path=Path(name);require(not path.is_absolute() and '..' not in path.parts,'Unsafe path')
        require((study/path).is_file() and fp.sha256(study/path)==digest,'Missing/changed staged input: '+name)
    extension=fp.read(study/'runtime_extension.json')
    validate_direct_sampler_probe(fp.read(study/'direct_sampler_probe.json'))
    require(fp.read(study/'direct_sampler_probe.json')['sampler_module_sha256']==fp.sha256(study/'measurement_callers/fp16_engine_profile.py'),'Sampler proof/source mismatch')
    require(fp.sha256(study/'build/libinput_pack.so')==extension['sha256'],'Staged Plugin changed')
    prep=fp.read(study/'ncu_plan.json');require(not prep['cases'] and not prep['mapping_cases'],'Unrequested counters')
    return dict(required_inputs_verified=len(required),manifest_files_verified=len(ready['board_files']))


def audit(root,output):
    plan=fp.read(root/'plan.json');before=fp.read(root/'assets_before.json');after=fp.read(root/'assets_after.json')
    for name,digest in plan['runtime_extension_assets'].items():require(before[name]==after[name]==digest,'Collected Plugin identity differs')
    paired_audit(root,output,plan_validator=validate_plan,scope='Input quantize/pack boundary comparison. Original binary and explicitly bound Plugin preload on both Engines; quality/performance separate; no video acceptance.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['project','study','result','output']:p.add_argument('--'+n,type=Path)
    p.add_argument('--preflight-only',action='store_true');p.add_argument('--diagnostic-quality-failed',action='store_true')
    a=p.parse_args()
    if a.result:
        require(a.output is not None,'Audit output required');audit(a.result.resolve(),a.output.resolve())
    else:
        require(a.project is not None and a.study is not None,'Project/study required')
        validate_staged_inputs(a.study.resolve(),diagnostic_quality_failed=a.diagnostic_quality_failed)
        from modelopt_tactic_collect import collect
        collect(a,study_spec=sys.modules[__name__])
