#!/usr/bin/env python3
"""Graph-alignment specification over the existing native RAW collector/auditor."""
import argparse
from pathlib import Path
import sys
import fp16_engine_profile as fp
from modelopt_capacity import require
from modelopt_tactic_study import TIMING,audit as paired_audit

SCOPE='native_single_block_channel_alignment_not_video'
QUALITY_SCOPE='native_graph_alignment_full_val_and_context_smoke'
LABELS=['default_l5','align64_l5']
PAIRED_CYCLES=2
REQUIRE_EXPLICIT_DIAGNOSTIC_QUALITY=True
MODULES=['analyze_cuda_benchmark','analyze_fp16_project','compare_cuda_preprocess','compare_image_detection',
    'compare_multi_image','fp16_engine_profile','modelopt_capacity','modelopt_capacity_collect','modelopt_capacity_trace',
    'modelopt_clock_observer','modelopt_optimization','modelopt_optimization_collect','modelopt_tactic_collect',
    'modelopt_tactic_study','modelopt_graph_study','trt_quality','visdrone_contract']


def validate_staged_inputs(study,*,diagnostic_quality_failed=False):
    ready=fp.read(study/'READY_FOR_TERMINAL.json')
    require(ready['scope']==SCOPE,'Wrong graph-study READY')
    require(bool(ready.get('diagnostic_quality_failed_allowed',False))==diagnostic_quality_failed,'Diagnostic mode must be explicitly matched by entry and READY')
    required={'runner_identity.json','engine_manifest.json','quality_gate.json','quality_summary.json',
        'QUALITY_REVIEWED.txt','input4.bin','ncu_plan.json','board_property_probe.json','graph/derivation.json',
        'candidate_original_MAC_budget.json','candidate_padded_MAC_budget.json'}
    required|={'measurement_callers/'+n+'.py' for n in MODULES}
    identity=fp.read(study/'runner_identity.json');gate=fp.read(study/'quality_gate.json')
    required|=set(identity['new_source_sha256'])
    require(gate['scope']==QUALITY_SCOPE and set(gate['models'])==set(LABELS),'Wrong qualification scope')
    for label,modes in gate['models'].items():
        q=modes['enqueue'];require(q['input_checks_pass'],'Unqualified inputs: '+label)
        require(q['quality_pass'] or (label=='align64_l5' and diagnostic_quality_failed),'Unqualified model: '+label)
        required|=set(q['evidence_files'])
    if diagnostic_quality_failed:required.add('DIAGNOSTIC_ONLY.txt')
    require(required<=set(ready['board_files']),'Required runtime inputs missing from READY: '+str(sorted(required-set(ready['board_files']))))
    for n,h in ready['board_files'].items():
        path=Path(n);require(not path.is_absolute() and '..' not in path.parts,'Unsafe staged path')
        require((study/path).is_file() and fp.sha256(study/path)==h,'Missing/changed staged input: '+n)
    prep=fp.read(study/'ncu_plan.json')
    require(not prep['cases'] and not prep['mapping_cases'],'Unrequested counter sampling')
    return dict(required_inputs_verified=len(required),manifest_files_verified=len(ready['board_files']))


def validate_plan(plan):
    require(plan['scope']==SCOPE and plan['timing_policy']==TIMING,'Wrong scope/clock policy')
    keys=[(n,c) for c in [1,2] for n in LABELS]
    require([(x['label'],x['contexts']) for x in plan['configurations']]==keys,'Wrong graph matrix')
    require([(x['label'],x['contexts']) for x in plan['rounds']]==(keys+list(reversed(keys)))*PAIRED_CYCLES,'Unbalanced repeats')
    require(len({x['id'] for x in plan['rounds']})==16,'Missing/duplicate round')
    require((plan['minimum_batches'],plan['minimum_duration_ms'],plan['warmup_ms'])==(400,10000,2000),'Changed measurement settings')
    engines=plan['engines'];require(set(engines)==set(LABELS),'Wrong Engine labels')
    require(engines['default_l5']['sha256']=='3554358b27cb1b7130d2a2d59cad639e17d5e5c5e77f71e611539620c20f3343','Control Engine changed')
    require(engines['default_l5']['onnx_sha256']=='b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224','Control graph changed')
    require(engines['align64_l5']['onnx_sha256']!=engines['default_l5']['onnx_sha256'],'Candidate graph not changed')
    for label,e in engines.items():
        require((e['batch'],e['builder_level'],e['tiling_level'],e['workspace_mib'],e['max_aux_streams'])==(4,5,0,2048,0),'Extra build factor changed')
        require(e.get('tactic_shared_memory_limit_bytes') is None,'Unwanted tactic cap')
        q=plan['quality_gate']['models'][label]['enqueue']
        require(q['engine_sha256']==e['sha256'],'Wrong Engine gate')
        require(q['quality_pass'] or (label=='align64_l5' and plan.get('diagnostic_quality_failed_allowed',False)),'Unqualified Engine gate')
    for x in plan['rounds']:
        q=plan['quality_gate']['models'][x['label']]['enqueue']
        require(x['batch']==4 and x['launch']=='enqueue' and x['quality_pass']==q['quality_pass'],'Wrong formal qualification')
        require(q['input_checks_pass'] and q['context_checks'][str(x['contexts'])]['pass_check'],'Input/context qualification differs')
    require([x['label'] for x in plan['profiles']]==LABELS,'Paired separate Profiles required')
    require(not plan['counter_cases'],'Counter matrix not part of graph experiment')


def audit(root,output):
    paired_audit(root,output,plan_validator=validate_plan,scope='One-block48->64 zero-padding graph comparison using qualified RAW runner; original useful MAC and extra padded work separate. Failed-quality candidate timings remain diagnostic only and cannot qualify deployment. Not video capacity/E2E or final compatibility acceptance.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path);p.add_argument('--study',type=Path)
    p.add_argument('--preflight-only',action='store_true');p.add_argument('--result',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--diagnostic-quality-failed',action='store_true',help='Keep failed candidate unqualified; timings are diagnostic only')
    a=p.parse_args()
    if a.result:
        require(a.output is not None,'Audit output required');audit(a.result.resolve(),a.output.resolve())
    else:
        require(a.project is not None and a.study is not None,'Project/study required')
        validate_staged_inputs(a.study.resolve(),diagnostic_quality_failed=a.diagnostic_quality_failed)
        from modelopt_tactic_collect import collect
        collect(a,study_spec=sys.modules[__name__])
