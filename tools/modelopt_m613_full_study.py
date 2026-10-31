#!/usr/bin/env python3
"""Full-model C192 residual study using the qualified native RAW paired protocol."""
from pathlib import Path
import argparse,sys
import fp16_engine_profile as fp
from modelopt_tactic_study import TIMING,audit as paired_audit

SCOPE='native_m613_fused_full_model_not_video'
QUALITY_SCOPE='native_m613_fused_full_val_and_context_smoke'
LABELS=['m2_fused_l5','m613_fused_l5']
PAIRED_CYCLES=2
REQUIRE_EXPLICIT_DIAGNOSTIC_QUALITY=True
CONTROL_ENGINE='53022e908906a091a0c869ba78bedabfb2538402342f843cb6c971ec01ab49e7'
CONTROL_GRAPH='b42ca6c01206068c564e1f2ac69d0591931741e0366b4bd6e2bdc1c567876f10'
CANDIDATE_GRAPH='4bd3cc55b60e89af20a8b82dfc5c5845e82605dafb0834e4ed0977f83cc69ed2'

def runtime_assets(study):
    value=fp.read(study/'runtime_extensions.json')
    assets={x['path']:x['sha256'] for x in value['extensions'].values()}
    fp.require(len(assets)==10 and value['LD_PRELOAD']==':'.join(assets),'Wrong ten-library identity/order')
    return assets

def runtime_environment(study):return {'LD_PRELOAD':fp.read(study/'runtime_extensions.json')['LD_PRELOAD']}

def validate_plan(plan):
    fp.require(plan['scope']==SCOPE and plan['timing_policy']==TIMING,'Wrong C192 scope/clock')
    keys=[(n,c) for c in [1,2] for n in LABELS]
    fp.require([(x['label'],x['contexts']) for x in plan['configurations']]==keys,'Wrong configuration matrix')
    fp.require([(x['label'],x['contexts']) for x in plan['rounds']]==(keys+list(reversed(keys)))*2,'Expected balanced16 rounds')
    fp.require(len({x['id'] for x in plan['rounds']})==16,'Missing/duplicate round')
    fp.require((plan['minimum_batches'],plan['minimum_duration_ms'],plan['warmup_ms'])==(400,10000,2000),'Changed formal timing')
    fp.require(not plan['counter_cases'] and not plan['counter_metrics'],'No repeated NCU in full-model capacity')
    fp.require([x['label'] for x in plan['profiles']]==LABELS,'Wrong independent Profiles')
    gate=plan['quality_gate'];fp.require(gate['scope']==QUALITY_SCOPE,'Wrong full-model qualification')
    assets=gate['runtime_extension_assets']
    fp.require(len(assets)==10 and assets==plan['runtime_extension_assets'],'Library identity differs')
    fp.require(plan['runtime_environment']=={'LD_PRELOAD':gate['LD_PRELOAD']} and gate['LD_PRELOAD']==':'.join(assets),'Library environment/order differs')
    engines=plan['engines'];fp.require(set(engines)==set(LABELS),'Wrong Engine set')
    fp.require(engines['m2_fused_l5']['sha256']==CONTROL_ENGINE and engines['m2_fused_l5']['onnx_sha256']==CONTROL_GRAPH,'Changed accepted s2d control')
    fp.require(engines['m613_fused_l5']['onnx_sha256']==CANDIDATE_GRAPH,'Changed C192 candidate')
    for label,item in engines.items():
        fp.require((item['batch'],item['builder_level'],item['tiling_level'],item['workspace_mib'],item['max_aux_streams'])==(4,5,0,2048,0),'Extra Builder factor')
        fp.require(item.get('tactic_shared_memory_limit_bytes') is None,'Unexpected tactic cap')
        q=gate['models'][label]['enqueue']
        fp.require(item['sha256']==q['engine_sha256'] and q['runtime_extension_assets']==assets,'Quality identity differs')
        fp.require(q['quality_pass'] or (label=='m613_fused_l5' and plan.get('diagnostic_quality_failed_allowed',False)),'Quality failed without diagnostic mode')
    for row in plan['configurations']+plan['rounds']:
        q=gate['models'][row['label']]['enqueue']
        fp.require((row['batch'],row['launch'],row['quality_pass'])==(4,'enqueue',q['quality_pass']),'Round qualification differs')
        fp.require(q['input_checks_pass'] and q['context_checks'][str(row['contexts'])]['pass_check'],'Input/context unqualified')

def validate_staged_inputs(study,*,diagnostic_quality_failed=False):
    ready=fp.read(study/'READY_FOR_TERMINAL.json')
    from modelopt_m4_recovery_support import check_process_dependencies
    check_process_dependencies(study/'measurement_callers')
    budget=fp.read(study/'candidate_original_MAC_budget.json');fp.require(budget['equivalent_graph_accounting']['inserted_zero_MACs_per_image']==206438400 and budget['equivalent_graph_accounting']['inserted_zeros_not_counted_as_useful_INT8'],'Wrong useful MAC accounting')
    fp.require(ready['scope']==SCOPE and ready['diagnostic_quality_failed_allowed']==diagnostic_quality_failed,'Wrong READY/mode')
    required={'runner_identity.json','engine_manifest.json','quality_gate.json','quality_summary.json','QUALITY_REVIEWED.txt',
        'input4.bin','ncu_plan.json','board_property_probe.json','runtime_extensions.json','graph_guard.json',
        'candidate_original_MAC_budget.json','direct_sampler_probe.json','measurement_callers/modelopt_m613_full_study.py'}
    identity=fp.read(study/'runner_identity.json');required|=set(identity['new_source_sha256'])
    gate=fp.read(study/'quality_gate.json');fp.require(gate['scope']==QUALITY_SCOPE and set(gate['models'])==set(LABELS),'Wrong gate')
    for label,modes in gate['models'].items():
        q=modes['enqueue'];fp.require(q['input_checks_pass'],'Input failed')
        fp.require(q['quality_pass'] or (label=='m613_fused_l5' and diagnostic_quality_failed),'Quality failed')
        required|=set(q['evidence_files'])
    fp.require(required<=set(ready['board_files']),'Missing required staged input')
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(f.is_file() and fp.sha256(f)==h,'Staged asset changed:'+n)
    probe=fp.read(study/'direct_sampler_probe.json')
    fp.require(probe['status']=='pass' and probe['process_rss_positive'] and probe['lifetime_hwm_positive'] and not probe['requires_children_interface'],'Direct sampler unqualified')
    fp.require(probe['sampler_module_sha256']==fp.sha256(study/'measurement_callers/fp16_engine_profile.py'),'Sampler proof differs')
    prep=fp.read(study/'ncu_plan.json');fp.require(not prep['cases'] and not prep['mapping_cases'] and not prep['metrics'],'Unrequested hardware work')
    return dict(required_inputs_verified=len(required),manifest_files_verified=len(ready['board_files']))

def audit(root,output):
    plan=fp.read(root/'plan.json');before=fp.read(root/'assets_before.json');after=fp.read(root/'assets_after.json')
    for n,h in plan['runtime_extension_assets'].items():fp.require(before[n]==after[n]==h,'Collected library changed')
    paired_audit(root,output,plan_validator=validate_plan,scope='Eight model6/model13 C192 residual postops in full model after two complete16Conv modules C1 gate; weights/scales and inherited phase2 stem unchanged, original useful MAC budget excludes inherited zero slots. Same original RAW binary and all ten qualified libraries on control/candidate; fullval and capacity separate; no video acceptance.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ['project','study','result','output']:parser.add_argument('--'+n,type=Path)
    parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--diagnostic-quality-failed',action='store_true')
    args=parser.parse_args()
    if args.result:audit(args.result.resolve(),args.output.resolve())
    else:
        validate_staged_inputs(args.study.resolve(),diagnostic_quality_failed=args.diagnostic_quality_failed)
        if not args.preflight_only:
            local=fp.read(args.study.resolve().parents[1]/'modelopt_m13_20261031_v1/local_v1/local_measurement/review/summary.json')
            fp.require(local['eligible_for_full_engine_build'] and local['comparison']['passes_screen'],'model13 monitored local gate must pass first')
        from modelopt_tactic_collect import collect
        collect(args,study_spec=sys.modules[__name__])
