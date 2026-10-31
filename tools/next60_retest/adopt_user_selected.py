"""Record the user's final model choice without altering sealed experiments."""
from pathlib import Path
from copy import deepcopy
from datetime import datetime
import hashlib,json,shutil

P=Path(__file__).resolve().parents[2]
S=P/'outputs/modelopt_next60_20261031_v1';T=P/'outputs/modelopt_next60_retest_20261031_v1'
R=P/'outputs/modelopt_next60_adopt_20261031_v1'
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    with p.open('x')as f:json.dump(v,f,ensure_ascii=False,indent=2)

def main():
    parents={}
    for base in [S,T]:
        seal=read(base/'RESULT_FROZEN.json')
        for n,h in seal['files_sha256'].items():assert sha(base/n)==h,n
        for group in ['public_sources_sha256','public_results_sha256','original_core_sha256']:
            for n,h in seal[group].items():assert sha(P/n)==h,n
        parents[base.name]=dict(seal_sha256=sha(base/'RESULT_FROZEN.json'),verified_files=len(seal['files_sha256']))
    result=read(T/'RESULT_OVERVIEW.json');assert result['status']=='requested_retest_finished'
    label='m8_m2unary_l5';gate=read(S/'full_model/quality_gate.json');q=gate['models'][label]['graph']
    assert q['quality_pass']and q['full548_bitexact_to_enqueue']
    engine=deepcopy(read(S/'full_model/engine_manifest.json')[label])
    assert engine['sha256']==result['candidate_engine_sha256']==q['engine_sha256']
    R.mkdir(exist_ok=False);(R/'libraries').mkdir()
    source=S/'full_pull/engines'/label/'model.engine';assert sha(source)==engine['sha256']
    shutil.copy2(source,R/'model.engine');shutil.copy2(S/'full_model/graph/model.onnx',R/'model.onnx')
    assert sha(R/'model.engine')==engine['sha256']and sha(R/'model.onnx')==engine['onnx_sha256']
    extensions=read(S/'full_model/runtime_extensions.json');assets={};order=[]
    for v in extensions['extensions'].values():
        rel=Path(v['path']).relative_to('/home/zhang/Jetson-VisDrone')
        choices=[P/'outputs/modelopt_m19_20261031_v1/runtime_delivery/board_project'/rel,
            P/'outputs/modelopt_m8_20261031_v1/native_pull/build'/Path(v['path']).name,
            P/'outputs/modelopt_m2_compact_20261031_v1/native_pull/build'/Path(v['path']).name]
        source=next((p for p in choices if p.is_file()and sha(p)==v['sha256']),None);assert source is not None,v
        dest=R/'libraries'/source.name;assert not dest.exists();shutil.copy2(source,dest);assert sha(dest)==v['sha256']
        relative=str(dest.relative_to(R));assets[relative]=v['sha256'];order.append(relative)
    assert len(assets)==13
    write(R/'RUNTIME_DELIVERY.json',dict(status='exact_engine_graph_and13_libraries_bundled',engine='model.engine',graph='model.onnx',
        files_sha256={'model.engine':engine['sha256'],'model.onnx':engine['onnx_sha256'],**assets},
        library_preload_order_relative_to_bundle=order,original_verified_board_LD_PRELOAD=extensions['LD_PRELOAD'],
        target='Existing Jetson Orin Nano TensorRT environment; binary runtime libraries are for the board.',
        board_engine_already_present=engine['path'],deployment_service_changed=False))
    decision=dict(status='adopted_by_explicit_user_choice',user_instruction='就用这个模型了先不优化了',
        recorded_at=datetime.now().astimezone().isoformat(),candidate_adopted=True,optimization_status='stopped_at_user_request',
        acceptance_basis='Explicit user choice after both formal results and P99 limitations were disclosed.',
        automatic_performance_gate_pass=False,original_precision_gates_pass=True,precision_policy_unchanged=True,
        average_capacity_FPS=result['pooled_candidate_FPS'],repeat_FPS=result['repeat_candidate_FPS'],
        pooled_P99_GPU_delta_ms=result['pooled_P99_GPU_delta_ms'],pooled_P99_RAW_delta_ms=result['pooled_P99_RAW_delta_ms'],
        faster_pairs=result['faster_pairs'],total_pairs=result['paired_comparisons'],
        original_experiment_results_unchanged=True,parent_seals=parents,no_new_build_test_or_GPU_work=True,
        deployment_service_changed=False,video_accepted=False)
    write(R/'ADOPTION_DECISION.json',decision)
    engine.update(quality_accepted=True,performance_accepted=True,performance_acceptance_basis='explicit_user_choice',
        automatic_performance_gate_pass=False,accepted_contexts=[1],accepted_launch_modes=['graph'],
        adoption_scope='Current user-selected model; further optimization stopped. Running deployment service unchanged.')
    selected=dict(status='user_selected_current_model',label=label,batch=4,contexts=1,launch='graph',engine=engine,
        engine_sha256=engine['sha256'],onnx_sha256=engine['onnx_sha256'],host_engine_path=str(R/'model.engine'),host_graph_path=str(R/'model.onnx'),
        capacity_FPS=result['pooled_candidate_FPS'],capacity_evidence='All16 formal rounds pooled; B4 C1 resident model throughput.',
        quality=q,runner=read(S/'full_model/runner_identity.json'),runtime_extensions=extensions,
        runtime_delivery_sha256=sha(R/'RUNTIME_DELIVERY.json'),adoption_decision_sha256=sha(R/'ADOPTION_DECISION.json'),
        source_retest_result_sha256=sha(T/'RETEST_RESULT.json'),automatic_performance_gate_pass=False,
        accepted_by_user=True,optimization_status='stopped_at_user_request',deployment_replaced=False,video_accepted=False)
    write(R/'SELECTED_RESEARCH_REFERENCE.json',selected)
    write(P/'docs/results/modelopt-next60-user-selected-reference-2026-10-31.json',selected)
    write(P/'docs/results/modelopt-current-selected-reference.json',dict(status='current_user_selected_model',label=label,
        selected_reference_path=str(R/'SELECTED_RESEARCH_REFERENCE.json'),selected_reference_sha256=sha(R/'SELECTED_RESEARCH_REFERENCE.json'),
        engine_sha256=engine['sha256'],host_engine_path=str(R/'model.engine'),capacity_FPS=result['pooled_candidate_FPS'],
        optimization_status='stopped_at_user_request',accepted_by_user=True))
    write(R/'WORK_STATE.json',dict(status='adopted_optimization_stopped_by_user',label=label,no_active_GPU_work=True,
        no_pending_authentication=True,no_pending_optimization=True,selected_engine_sha256=engine['sha256']))
    print('Selected',label,'Engine',engine['sha256'],'13 libraries verified; no GPU work started.')

if __name__=='__main__':main()
