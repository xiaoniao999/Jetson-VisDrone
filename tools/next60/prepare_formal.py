"""Stage the already-qualified eight-round Graph-only RAW protocol and entry."""
from pathlib import Path
import json,hashlib,shutil,sys
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_20261031_v1';D=R/'full_model';OLD=P/'outputs/modelopt_m19_20261031_v1/full_model'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 gate=read(D/'quality_gate.json');assert all(q['quality_pass']and q['input_checks_pass']for modes in gate['models'].values()for q in modes.values())
 screen=read(R/'ISOLATED_SCREEN_REVIEW.json')
 assert screen['all_pairs_faster'] and screen['first_screen_retained'] and screen['repeat_count']==1
 assert read(R/'SCREEN_INTERFERENCE_REVIEW.json')['original_results_retained']
 tests=read(R/'TOOL_TESTS.json');assert tests['status']=='pass'and tests['total']==31
 for n,h in tests['files_sha256'].items():assert sha(P/n)==h,n
 c=D/'measurement_callers';c.mkdir(exist_ok=False)
 for f in(OLD/'measurement_callers').glob('*.py'):
  if f.name!='modelopt_m19_full_study.py':shutil.copy2(f,c/f.name)
 p=c/'modelopt_tactic_collect.py';s=p.read_text();needle="for n in labels for m in ['enqueue','graph']";assert s.count(needle)==1;p.write_text(s.replace(needle,"for n in labels for m in ['graph']"))
 shutil.copy2(P/'tools/modelopt_next60_full_study.py',c/'modelopt_next60_full_study.py')
 for n in ['direct_sampler_probe.json','ncu_plan.json']:shutil.copy2(OLD/n,D/n)
 sys.path.insert(0,str(c));from modelopt_m4_recovery_support import check_process_dependencies
 deps=check_process_dependencies(c);assert (c/'modelopt_optimization.py').read_bytes()==(P/'tools/modelopt_optimization.py').read_bytes()
 (D/'measurement_dependency_closure.json').write_text(json.dumps(dict(status='pass',strict_RAW_reconciler_unchanged=True,observer_readiness_guard_retained=True,file_dependencies=deps,files_sha256={f.name:sha(f)for f in c.glob('*.py')}),indent=2))
 shutil.copy2(R/'TOOL_TESTS.json',D/'TOOL_TESTS.json');shutil.copy2(P/'tools/next60/final_launcher.sh',R/'run_final.sh');(R/'run_final.sh').chmod(0o755)
 required={'runner_identity.json','engine_manifest.json','quality_gate.json','quality_summary.json','QUALITY_REVIEWED.txt','input4.bin','ncu_plan.json','board_property_probe.json','runtime_extensions.json','graph_guard.json','candidate_original_MAC_budget.json','direct_sampler_probe.json','TOOL_TESTS.json','measurement_dependency_closure.json','GRAPH_QUALITY_REVIEW.json','local_review.json'}
 required|=set(read(D/'runner_identity.json')['new_source_sha256'])
 for modes in gate['models'].values():
  for q in modes.values():required|=set(q['evidence_files'])
 required|={'measurement_callers/'+f.name for f in c.glob('*.py')};assert all((D/n).is_file()for n in required)
 board={n:sha(D/n)for n in sorted(required)};host={str((D/n).relative_to(P)):h for n,h in board.items()}
 for f in [P/'tools/modelopt_next60_full_study.py',P/'tools/modelopt_next60_quality_review.py',*list((P/'tools/next60').glob('*.py')),P/'tools/next60/final_launcher.sh',P/'tests/modelopt_next60_full_test.py',P/'tests/modelopt_next60_launcher_test.py',R/'run_final.sh',R/'GRAPH_REVIEW.json',R/'LAUNCH_SCREEN_REVIEW.json',R/'ISOLATED_SCREEN_REVIEW.json',R/'SCREEN_INTERFERENCE_REVIEW.json',R/'run_isolated_screen.sh']:
  host[str(f.relative_to(P))]=sha(f)
 ready=dict(scope='native_next60_full_model_not_video',diagnostic_quality_failed_allowed=False,board_files=board,host_files=host,callers=sorted(f.name for f in c.glob('*.py')),explicit_file_subprocess_dependencies=['modelopt_clock_observer.py','export_ncu_report.py'],independent_fresh_Profiles=2,hardware_reports=0,primary_contexts=1,formal_matrix='2models x Graph x C1; balanced8 rounds',both_models_fresh548=True,full_acceptance_pending=True)
 with(D/'READY_FOR_TERMINAL.json').open('x')as f:json.dump(ready,f,indent=2)
 print('Formal entry bound:',len(board),'files;8 rounds,2 profiles,13 shared libraries.')
if __name__=='__main__':main()
