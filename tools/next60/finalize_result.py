"""Select only formally qualified improvements and bundle the exact runtime libraries."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,shutil
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_next60_20261031_v1';D=R/'full_model';OLD=P/'outputs/modelopt_m19_20261031_v1';BOARD=Path('/home/zhang/Jetson-VisDrone')
read=lambda p:json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 with p.open('x')as f:json.dump(v,f,indent=2)
def main():
 result=read(R/'FULL_RESULT.json');chosen=result['selected'];comparison=result['comparisons'][0];candidate='m8_m2unary_l5';adopt=chosen['label']==candidate
 gate=read(D/'quality_gate.json');assert all(q['quality_pass']for modes in gate['models'].values()for q in modes.values())
 overview=dict(status='formal_next60_study_complete',selected_label=chosen['label'],selected_launch='graph',batch=4,contexts=1,FPS=chosen['completed_images_per_second'],reference_same_round_FPS=result['configurations']['m19_fused_l5_graph_c1']['completed_images_per_second'],comparison=comparison,quality_rows=result['quality']['rows'],candidate_adopted=adopt,formal_60FPS_reached=result['formal_60FPS_reached'],remaining_ms_B4=result['remaining_capacity_ms_per_B4'],measured_images=result['actual_measured_images'],measured_batches=result['actual_measured_batches'],original_precision_gates_pass=True,RAW_errors=0,event_errors=0,deployment_replaced=False,video_accepted=False,actual_full_implementation_changes=read(R/'FULL_PREPARATION_ANALYSIS.json')['full_Cask_implementation_changes'])
 if adopt:
  assert comparison['adoption_criteria_pass'];extensions=read(D/'runtime_extensions.json');bundle=R/'runtime_delivery/board_project';bundle.mkdir(parents=True,exist_ok=False);assets={}
  for v in extensions['extensions'].values():
   relative=Path(v['path']).relative_to(BOARD);sources=[OLD/'runtime_delivery/board_project'/relative,P/'outputs/modelopt_m8_20261031_v1/native_pull/build'/Path(v['path']).name,P/'outputs/modelopt_m2_compact_20261031_v1/native_pull/build'/Path(v['path']).name];source=next((p for p in sources if p.is_file()and sha(p)==v['sha256']),None);assert source is not None,v
   dest=bundle/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest);assert sha(dest)==v['sha256'];assets[str(relative)]=v['sha256']
  assert len(assets)==13;delivery=dict(status='exact_thirteen_runtime_libraries_bundled',board_project_root=str(BOARD),files_sha256=assets,LD_PRELOAD=extensions['LD_PRELOAD'],deployment_replaced=False);write(R/'RUNTIME_DELIVERY.json',delivery)
  engine=deepcopy(result['selected_engine']);engine.update(quality_accepted=True,performance_accepted=True,accepted_contexts=[1],accepted_launch_modes=['graph'],adoption_scope='Resident B4 C1 research reference; production deployment unchanged')
  host=R/'full_pull/engines'/candidate/'model.engine';assert sha(host)==engine['sha256']
  selected=dict(status='selected_research_reference_after_both_fresh548_and_formal_Graph_RAW',label=candidate,launch='graph',contexts=1,batch=4,engine=engine,engine_sha256=engine['sha256'],onnx_sha256=engine['onnx_sha256'],host_engine_path=str(host),host_graph_path=str(D/'graph/model.onnx'),capacity_FPS=chosen['completed_images_per_second'],runner=read(D/'runner_identity.json'),runtime_extensions=extensions,quality=gate['models'][candidate]['graph'],full_result_sha256=sha(R/'FULL_RESULT.json'),runtime_delivery_sha256=sha(R/'RUNTIME_DELIVERY.json'),parent_reference_sha256=sha(OLD/'SELECTED_RESEARCH_REFERENCE.json'),deployment_replaced=False,video_accepted=False)
  write(R/'SELECTED_RESEARCH_REFERENCE.json',selected)
 write(R/'RESULT_OVERVIEW.json',overview);write(P/'docs/results/modelopt-next60-full-2026-10-31.json',overview)
 (R/'WORK_STATE.json').write_text(json.dumps(dict(status='finished',active_exec_session=None,candidate_adopted=adopt,formal_FPS=overview['FPS'],formal_60FPS_reached=overview['formal_60FPS_reached'],all_entries_finished_do_not_rerun=True,sudo_needed=False,deployment_replaced=False),indent=2))
 print(json.dumps({k:v for k,v in overview.items()if k not in ['actual_full_implementation_changes','comparison']},indent=2))
if __name__=='__main__':main()
