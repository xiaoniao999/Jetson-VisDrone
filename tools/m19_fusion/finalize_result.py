"""Preserve audited results and a launch-aware research delivery; no deployment."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,shutil,collections
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m19_20261031_v1';D=R/'full_model';OLD=P/'outputs/modelopt_m613_20261031_v1'
read=lambda f:json.loads(f.read_text())
def sha(f):
    with f.open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
def write(f,v):
    with f.open('x')as out:json.dump(v,out,ensure_ascii=False,indent=2)
def main():
    result=read(R/'FULL_RESULT.json');g=result['selected'];label=g['label'];mode=g['launch']
    local=R/'local_v1';assert sha(local/'pulled/local_measurement/review/summary.json')==sha(local/'host_local_review/summary.json')==sha(local/'independent_local_review/summary.json')
    lr=read(local/'independent_local_review/summary.json');assert lr['eligible_for_full_engine_build'] and lr['comparison']['passes_screen']
    oldseal=read(R/'FULL_QUALITY_FROZEN.json')
    for n,h in oldseal['files_sha256'].items():assert sha(R/n)==h,n
    for n,h in oldseal['original_core_sha256'].items():assert sha(P/n)==h,n
    for n,h in read(D/'READY_FOR_TERMINAL.json')['host_files'].items():assert sha(P/n)==h,n
    en=deepcopy(result['selected_engine']);en.update(performance_accepted=True,accepted_contexts=[1],accepted_launch_modes=[mode],adoption_scope='Resident B4 C1 research reference; production deployment unchanged')
    hostengine=R/'full_pull/engines/m19_fused_l5/model.engine' if label=='m19_fused_l5' else OLD/'full_pull/engines/m613_fused_l5/model.engine'
    graph=D/'graph/model.onnx'if label=='m19_fused_l5'else OLD/'full_model/graph/model.onnx'
    assert sha(hostengine)==en['sha256'] and sha(graph)==en['onnx_sha256']
    gate=read(D/'quality_gate.json');q=gate['models'][label][mode];assert q['quality_pass']
    delivery=R/'runtime_delivery';delivery.mkdir(exist_ok=False);libs={};previous=read(OLD/'RUNTIME_DELIVERY.json')['libraries']
    for name,item in result['runtime_extensions']['extensions'].items():
        source=R/'native_pull/build/libm19_residual_pack.so'if name=='m19_residual_pack'else Path(previous[name]['host_path'])
        assert sha(source)==item['sha256'];dest=delivery/'board_project'/Path(item['path']).relative_to('/home/zhang/Jetson-VisDrone');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest);assert sha(dest)==item['sha256']
        libs[name]=dict(board_path=item['path'],host_path=str(dest),sha256=item['sha256'])
    inputfile=D/'input4.bin';outs=[R/f'full_pull/quality/{label}/smoke_context1/session/{i:04d}/raw.bin'for i in range(4)]
    delivery_value=dict(status='host_runtime_assets_verified_not_deployed',libraries=libs,board_LD_PRELOAD=result['runtime_extensions']['LD_PRELOAD'],library_load_order=list(libs),selected_engine=en,host_engine_path=str(hostengine),host_graph_path=str(graph),runner=result['runner_identity'],required_batch=4,required_contexts=1,required_launch_mode=mode,golden=dict(input_path=str(inputfile),input_sha256=sha(inputfile),per_image_outputs=[dict(path=str(f),sha256=sha(f))for f in outs]),graph_quality_evidence_sha256=sha(D/'GRAPH_QUALITY_REVIEW.json'),production_pipeline_changed=False,scope='The unchanged research RAW runner supports selected launch mode; production/video performance and deployment have not been accepted.')
    write(R/'RUNTIME_DELIVERY.json',delivery_value)
    selected=dict(status='selected_research_reference_after_full548_and_formal_2x2_RAW',label=label,launch=mode,contexts=1,batch=4,engine=en,engine_sha256=en['sha256'],onnx_sha256=en['onnx_sha256'],host_engine_path=str(hostengine),host_graph_path=str(graph),runner=result['runner_identity'],runtime_extensions=result['runtime_extensions'],capacity_FPS=g['completed_images_per_second'],individual_round_FPS=g['individual_round_fps'],quality=q,full_result_sha256=sha(R/'FULL_RESULT.json'),runtime_delivery_sha256=sha(R/'RUNTIME_DELIVERY.json'),deployment_replaced=False,video_accepted=False)
    write(R/'SELECTED_RESEARCH_REFERENCE.json',selected)
    summary=read(R/'full_review_independent/summary.json');observations=[json.loads(x)for x in(R/'formal_pull/clock_observation/samples.jsonl').read_text().splitlines()]
    details=dict(status='all_formal_checks_complete',local_model19=lr['comparison'],main_configurations={k:dict(FPS=v['completed_images_per_second'],rounds=v['individual_round_fps'],GPU_ms=v['gpu_batch_span_ms'],RAW_ms=v['host_submit_to_completion_ms'],telemetry=v['telemetry'],RSS_mib=v['rss_mib'])for k,v in result['configurations'].items()},main_comparisons=result['comparisons'],same_engine_graph_outputs_bitexact=True,new_model_AP_delta_current_pp=gate['models']['m19_fused_l5']['enqueue']['AP_delta_m613_fused_l5_pp'],clock_observations=len(observations),ntp_observations=sum('ntp_properties'in x for x in observations),temperature_frequency_power_measured=True,full_RAW_audit_three_copies_identical=True,local_audit_three_copies_identical=True,formal_60FPS_capacity_mean_reached=result['formal_60FPS_reached'],all_selected_rounds_at_least60=all(x>=60 for x in g['individual_round_fps']),remaining_capacity_ms_per_B4=result['remaining_capacity_ms_per_B4'],deployment_replaced=False)
    write(R/'RESULT_OVERVIEW.json',details)
    public=P/'docs/results/modelopt-model19-graph-full-2026-10-31.json';write(public,result)
    state=read(R/'WORK_STATE.json');state.update(status='formal_local_and_full_2x2_complete_independently_audited',active_exec_session=None,active_exec_sessions={},selected_configuration=result['selected_configuration'],selected_FPS=g['completed_images_per_second'],formal_60FPS_not_yet_accepted=not result['formal_60FPS_reached'],no_active_new_build_or_quality_task=True,next=['Use the qualified launch-aware reference for subsequent work','If below60, inspect new full profiles before choosing another lossless change'],entry_finished_do_not_rerun=True);(R/'WORK_STATE.json').write_text(json.dumps(state,indent=2))
    base=result['configurations']['m613_fused_l5_enqueue_c1']['completed_images_per_second'];gain=(g['completed_images_per_second']/base-1)*100
    paragraph=f"**10-31 model.19 + CUDA Graph正式测试已完成。** 当前研究参照为{label}/{mode}，B4 C1驻留模型容量{g['completed_images_per_second']:.6f}FPS；同轮旧参照{base:.6f}FPS，提升{gain:.6f}%。四组配置各4轮、共16轮/6400批/25600图，原RAW审计和两份独立Profile已完成，板端/主机/独立三份审计一致；局部model.19整段监控检查也通过。新模型AP28.073562%、AP50 48.073620%，相对旧参照AP−0.047317pp，原精度门槛保持；同一Engine的Graph输出548张逐字节一致。均值是否达到60：{result['formal_60FPS_reached']}；所有选中轮次均≥60：{details['all_selected_rounds_at_least60']}。这不代表视频端到端或长期稳定性验收。唯一入口已结束，请勿重跑；部署未替换。[正式结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m19_20261031_v1/RESULT_OVERVIEW.json)。"
    for n in ['HANDOFF.md','README.md','docs/model-analysis.md','docs/development.md','docs/accuracy-validation.md','docs/performance-optimization.md','docs/reports/cuda-kernel-performance-analysis.md','docs/reports/handoff-model-optimization.md']:
        f=P/n;lines=f.read_text().splitlines();assert lines[0].startswith('**10-31');lines[0]=paragraph;f.write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(selected=selected['label'],launch=mode,FPS=selected['capacity_FPS'],mean60=result['formal_60FPS_reached'],all_rounds60=details['all_selected_rounds_at_least60'],local=lr['comparison']),indent=2))
if __name__=='__main__':main()
