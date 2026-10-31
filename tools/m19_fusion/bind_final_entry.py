"""Bind complete, qualified assets for one local+2x2 monitored session."""
from pathlib import Path
import json,hashlib,shutil
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';D=R/'full_model'
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    gate=read(D/'quality_gate.json');assert all(q['quality_pass'] and q['input_checks_pass']for modes in gate['models'].values()for q in modes.values())
    assert read(R/'FULL_PREPARATION_ANALYSIS.json')['original_precision_gates_pass']
    screen=read(R/'LAUNCH_SCREEN_REVIEW.json');assert screen['status']=='exploratory_2x2_RAW_readback_pass'
    assert next(x for x in screen['comparisons']if x['name']=='combined_two_factors')['all_pairs_faster']
    logs=[('full_protocol_tests.log',22),('final_launcher_tests_v2.log',16),('unchanged_raw_tests.log',14)]
    for name,count in logs:
        text=(R/'logs'/name).read_text();assert f'Ran {count} tests'in text and text.rstrip().endswith('OK')
    tests=['tests/modelopt_m19_full_test.py','tests/modelopt_m19_launcher_test.py','tests/modelopt_m2_full_launcher_test.py','tests/modelopt_optimization_test.py']
    (D/'TOOL_TESTS.json').write_text(json.dumps(dict(status='pass',tests=52,protocol_and_clock=22,combined_and_prior_owned_TTY=16,unchanged_strict_RAW=14,source_sha256={n:sha(P/n)for n in tests}),indent=2))
    shutil.copy2(P/'tools/m19_fusion/final_launcher.sh',R/'run_final.sh');(R/'run_final.sh').chmod(0o755)
    shutil.copy2(R/'BUILD_PLAN_PROVENANCE_NOTE.json',D/'BUILD_PLAN_PROVENANCE_NOTE.json')
    required={'runner_identity.json','engine_manifest.json','quality_gate.json','quality_summary.json','QUALITY_REVIEWED.txt','input4.bin','ncu_plan.json','board_property_probe.json','runtime_extensions.json','graph_guard.json','candidate_original_MAC_budget.json','direct_sampler_probe.json','TOOL_TESTS.json','measurement_dependency_closure.json','GRAPH_QUALITY_REVIEW.json','BUILD_PLAN_PROVENANCE_NOTE.json'}
    required|=set(read(D/'runner_identity.json')['new_source_sha256'])
    for modes in gate['models'].values():
        for q in modes.values():required|=set(q['evidence_files'])
    required|={'measurement_callers/'+f.name for f in(D/'measurement_callers').glob('*.py')}
    assert all((D/n).is_file()for n in required)
    board={n:sha(D/n)for n in sorted(required)};host={str((D/n).relative_to(P)):h for n,h in board.items()}
    for f in [P/'tools/modelopt_m19_full_study.py',P/'tools/modelopt_m19_quality_review.py',*list((P/'tools/m19_fusion').glob('*.py')),P/'tools/m19_fusion/final_launcher.sh',*[P/n for n in tests],R/'run_final.sh',R/'FULL_PREPARATION_ANALYSIS.json',R/'GRAPH_REVIEW.json',R/'LAUNCH_SCREEN_REVIEW.json']:
        host[str(f.relative_to(P))]=sha(f)
    ready=dict(scope='native_m19_fused_full_model_not_video',diagnostic_quality_failed_allowed=False,board_files=board,host_files=host,callers=sorted(f.name for f in(D/'measurement_callers').glob('*.py')),explicit_file_subprocess_dependencies=['modelopt_clock_observer.py','export_ncu_report.py'],independent_fresh_Profiles=2,hardware_reports=0,primary_contexts=1,secondary_contexts=None,formal_matrix='2models x 2launch_modes x C1; balanced16 rounds',model19_monitored_gate_required_before_full=True)
    with(D/'READY_FOR_TERMINAL.json').open('x')as f:json.dump(ready,f,indent=2)
    print('Combined terminal entry bound',len(board),'full board files,52 negative/RAW/TTY tests')
if __name__=='__main__':main()
