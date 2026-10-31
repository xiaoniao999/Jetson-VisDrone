#!/usr/bin/env python3
"""Full-model C192 residual study using the qualified native RAW paired protocol."""
from pathlib import Path
import argparse,sys
import fp16_engine_profile as fp
from modelopt_tactic_study import TIMING,audit as paired_audit

SCOPE='native_next60_full_model_not_video'
QUALITY_SCOPE='native_next60_full_val_and_context_smoke'
LABELS=['m19_fused_l5','m8_m2unary_l5']
PAIRED_CYCLES=2
REQUIRE_EXPLICIT_DIAGNOSTIC_QUALITY=True
CONTROL_ENGINE='6b4a342266d7c2b794640cdf6cf26f9908c94113d60bc05821aa6adca452954d'
CONTROL_GRAPH='5ad5375381ae5d20b503539512a2fd469c5f07b65588ac809d2cd4b866051847'
CANDIDATE_GRAPH='d3df7ca85574b78f71f5fab32ba749e567ffb468c749d73bc6621a40d044f11e'

def runtime_assets(study):
    value=fp.read(study/'runtime_extensions.json')
    assets={x['path']:x['sha256'] for x in value['extensions'].values()}
    fp.require(len(assets)==13 and value['LD_PRELOAD']==':'.join(assets),'Wrong thirteen-library identity/order')
    return assets

def runtime_environment(study):return {'LD_PRELOAD':fp.read(study/'runtime_extensions.json')['LD_PRELOAD']}

def validate_plan(plan):
    fp.require(plan['scope']==SCOPE and plan['timing_policy']==TIMING,'Wrong C192 scope/clock')
    keys=[(n,m,1) for n in LABELS for m in ['graph']]
    fp.require([(x['label'],x['launch'],x['contexts']) for x in plan['configurations']]==keys,'Wrong configuration matrix')
    fp.require([(x['label'],x['launch'],x['contexts']) for x in plan['rounds']]==(keys+list(reversed(keys)))*2,'Expected balanced8 rounds')
    fp.require(len({x['id'] for x in plan['rounds']})==8,'Missing/duplicate round')
    fp.require((plan['minimum_batches'],plan['minimum_duration_ms'],plan['warmup_ms'])==(400,10000,2000),'Changed formal timing')
    fp.require(not plan['counter_cases'] and not plan['counter_metrics'],'No repeated NCU in full-model capacity')
    fp.require([x['label'] for x in plan['profiles']]==LABELS,'Wrong independent Profiles')
    gate=plan['quality_gate'];fp.require(gate['scope']==QUALITY_SCOPE,'Wrong full-model qualification')
    assets=gate['runtime_extension_assets']
    fp.require(len(assets)==13 and assets==plan['runtime_extension_assets'],'Library identity differs')
    fp.require(plan['runtime_environment']=={'LD_PRELOAD':gate['LD_PRELOAD']} and gate['LD_PRELOAD']==':'.join(assets),'Library environment/order differs')
    engines=plan['engines'];fp.require(set(engines)==set(LABELS),'Wrong Engine set')
    fp.require(engines['m19_fused_l5']['sha256']==CONTROL_ENGINE and engines['m19_fused_l5']['onnx_sha256']==CONTROL_GRAPH,'Changed accepted s2d control')
    fp.require(engines['m8_m2unary_l5']['onnx_sha256']==CANDIDATE_GRAPH,'Changed C192 candidate')
    for label,item in engines.items():
        fp.require((item['batch'],item['builder_level'],item['tiling_level'],item['workspace_mib'],item['max_aux_streams'])==(4,5,0,2048,0),'Extra Builder factor')
        fp.require(item.get('tactic_shared_memory_limit_bytes') is None,'Unexpected tactic cap')
        q=gate['models'][label]['enqueue']
        fp.require(item['sha256']==q['engine_sha256'] and q['runtime_extension_assets']==assets,'Quality identity differs')
        fp.require(q['quality_pass'] and not plan.get('diagnostic_quality_failed_allowed',False),'Quality failed or diagnostic mode requested')
        g=gate['models'][label]['graph']
        fp.require(g['quality_pass'] and g['full548_bitexact_to_enqueue'] and g['engine_sha256']==item['sha256'] and g['runtime_extension_assets']==assets,'Graph unqualified')
    for row in plan['configurations']+plan['rounds']:
        q=gate['models'][row['label']][row['launch']]
        fp.require((row['batch'],row['launch'],row['quality_pass'])==(4,row['launch'],True),'Round qualification differs')
        fp.require(q['input_checks_pass'] and q['context_checks'][str(row['contexts'])]['pass_check'],'Input/context unqualified')

def validate_staged_inputs(study,*,diagnostic_quality_failed=False):
    ready=fp.read(study/'READY_FOR_TERMINAL.json')
    from modelopt_m4_recovery_support import check_process_dependencies
    check_process_dependencies(study/'measurement_callers')
    budget=fp.read(study/'candidate_original_MAC_budget.json');fp.require(budget['equivalent_graph_accounting']['inserted_zero_MACs_per_image']==206438400 and budget['equivalent_graph_accounting']['inserted_zeros_not_counted_as_useful_INT8'],'Wrong useful MAC accounting')
    fp.require(ready['scope']==SCOPE and ready['diagnostic_quality_failed_allowed']==diagnostic_quality_failed,'Wrong READY/mode')
    required={'runner_identity.json','engine_manifest.json','quality_gate.json','quality_summary.json','QUALITY_REVIEWED.txt',
        'input4.bin','ncu_plan.json','board_property_probe.json','runtime_extensions.json','graph_guard.json',
        'candidate_original_MAC_budget.json','direct_sampler_probe.json','local_review.json','measurement_callers/modelopt_next60_full_study.py'}
    identity=fp.read(study/'runner_identity.json');required|=set(identity['new_source_sha256'])
    gate=fp.read(study/'quality_gate.json');fp.require(gate['scope']==QUALITY_SCOPE and set(gate['models'])==set(LABELS),'Wrong gate')
    for label,modes in gate['models'].items():
        q=modes['enqueue'];fp.require(q['input_checks_pass'],'Input failed')
        g=modes['graph'];fp.require(g['quality_pass'] and g['full548_bitexact_to_enqueue'],'Graph quality missing');required|=set(g['evidence_files'])
        fp.require(q['quality_pass'] and not diagnostic_quality_failed,'Quality failed or diagnostic mode requested')
        required|=set(q['evidence_files'])
    fp.require(required<=set(ready['board_files']),'Missing required staged input')
    for n,h in ready['board_files'].items():
        f=fp.local_path(study,n);fp.require(f.is_file() and fp.sha256(f)==h,'Staged asset changed:'+n)
    probe=fp.read(study/'direct_sampler_probe.json')
    fp.require(probe['status']=='pass' and probe['process_rss_positive'] and probe['lifetime_hwm_positive'] and not probe['requires_children_interface'],'Direct sampler unqualified')
    fp.require(probe['sampler_module_sha256']==fp.sha256(study/'measurement_callers/fp16_engine_profile.py'),'Sampler proof differs')
    prep=fp.read(study/'ncu_plan.json');fp.require(not prep['cases'] and not prep['mapping_cases'] and not prep['metrics'],'Unrequested hardware work')
    return dict(required_inputs_verified=len(required),manifest_files_verified=len(ready['board_files']))

def validate_capture(row,log):
    import re
    found=re.findall(r'Prepared launch mode (graph|enqueue), captured nodes: (\d+)',log)
    fp.require(len(found)==row['contexts'] and all(m==row['launch'] and (int(n)>0 if m=='graph' else int(n)==0)for m,n in found),'Missing graph capture or fallback')

def audit(root,output):
    plan=fp.read(root/'plan.json');before=fp.read(root/'assets_before.json');after=fp.read(root/'assets_after.json')
    for n,h in plan['runtime_extension_assets'].items():fp.require(before[n]==after[n]==h,'Collected library changed')
    for row in plan['rounds']:
        validate_capture(row,(root/row['id']/'run.log').read_text())
    paired_audit(root,output,plan_validator=validate_plan,scope='Four model8 residual postops and two model2 unary compact maps, balanced Graph C1 comparison after exact16Conv and19Conv local validation; weights/scales and inherited phase2 stem unchanged, original useful MAC budget excludes inherited zero slots. Same original RAW binary and all thirteen qualified libraries on control/candidate; fullval and capacity separate; no video acceptance.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ['project','study','result','output']:parser.add_argument('--'+n,type=Path)
    parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--diagnostic-quality-failed',action='store_true')
    args=parser.parse_args()
    if args.result:audit(args.result.resolve(),args.output.resolve())
    else:
        validate_staged_inputs(args.study.resolve(),diagnostic_quality_failed=args.diagnostic_quality_failed)
        if not args.preflight_only:
            local=fp.read(args.study.resolve()/'local_review.json')
            fp.require(local['eligible_for_full_engine_build'] and local['model8']['all_pairs_faster'] and local['model2_unary']['all_pairs_faster'],'Qualified local mechanisms required')
        from modelopt_tactic_collect import collect
        collect(args,study_spec=sys.modules[__name__])
