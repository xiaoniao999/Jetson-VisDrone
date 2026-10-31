"""Freeze complete reviewable inputs for one terminal authentication."""
from pathlib import Path
import json,hashlib,shutil
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m613_20261031_v1';D=R/'full_model'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    gate=read(D/'quality_gate.json');assert all(x['enqueue']['quality_pass']for x in gate['models'].values())
    assert read(R/'FULL_PREPARATION_ANALYSIS.json')['original_precision_gates_pass']
    for name,count in [('full_protocol_tests.log',18),('final_launcher_tests.log',14)]:
        text=(R/'logs'/name).read_text();assert f'Ran {count} tests'in text and text.rstrip().endswith('OK')
    tests=['tests/modelopt_m613_full_test.py','tests/modelopt_m613_launcher_test.py','tests/modelopt_m2_full_launcher_test.py']
    (D/'TOOL_TESTS.json').write_text(json.dumps(dict(status='pass',tests=32,full_protocol_and_clock=18,combined_and_prior_owned_TTY=14,source_sha256={n:sha(P/n)for n in tests},no_GPU_or_network_in_TTY_tests=True),indent=2))
    shutil.copy2(P/'tools/m613_fusion/final_launcher.sh',R/'run_final.sh');(R/'run_final.sh').chmod(0o755)
    required={'runner_identity.json','engine_manifest.json','quality_gate.json','quality_summary.json','QUALITY_REVIEWED.txt','input4.bin','ncu_plan.json','board_property_probe.json','runtime_extensions.json','graph_guard.json','candidate_original_MAC_budget.json','direct_sampler_probe.json','TOOL_TESTS.json','measurement_dependency_closure.json'}
    required|=set(read(D/'runner_identity.json')['new_source_sha256'])
    for modes in gate['models'].values():required|=set(modes['enqueue']['evidence_files'])
    required|={'measurement_callers/'+f.name for f in(D/'measurement_callers').glob('*.py')}
    assert all((D/n).is_file()for n in required)
    board={n:sha(D/n)for n in sorted(required)};host={str((D/n).relative_to(P)):h for n,h in board.items()}
    for n in ['tools/modelopt_m613_full_study.py','tools/modelopt_m613_quality_review.py','tools/m613_fusion/final_launcher.sh',*tests,str((R/'run_final.sh').relative_to(P)),str((R/'FULL_PREPARATION_ANALYSIS.json').relative_to(P)),str((R/'GRAPH_REVIEW.json').relative_to(P))]:host[n]=sha(P/n)
    ready=dict(scope='native_m613_fused_full_model_not_video',diagnostic_quality_failed_allowed=False,board_files=board,host_files=host,callers=sorted(f.name for f in(D/'measurement_callers').glob('*.py')),explicit_file_subprocess_dependencies=['modelopt_clock_observer.py','export_ncu_report.py'],independent_fresh_Profiles=2,hardware_reports=0,primary_contexts=1,secondary_contexts=2,model13_monitored_gate_required_before_full=True)
    with(D/'READY_FOR_TERMINAL.json').open('x')as f:json.dump(ready,f,indent=2)
    print('Combined terminal entry bound',len(board),'full board files; model13 local assets checked separately')
if __name__=='__main__':main()
