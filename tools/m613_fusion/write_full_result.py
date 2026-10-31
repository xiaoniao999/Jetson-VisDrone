"""Publish only after full RAW three-way audit and same-round accounting."""
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m613_20261031_v1'
read=lambda f:json.loads(Path(f).read_text())
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
def write(f,x):
    assert not f.exists(),f
    f.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def triple(x):return '/'.join(f'{x[k]:.3f}'for k in ['minimum','mean','maximum'])
v=read(R/'full_analysis_review/result.json');accounts=read(R/'full_analysis_review/runtime_accounts.json')
s=read(R/'full_review_independent/summary.json');raw=R/'full_raw_qualified'
assert v['formal_RAW_physical_interval_failures']==v['event_state_errors']==0
clock=[json.loads(z)for z in(raw/'clock_observation/samples.jsonl').read_text().splitlines()]
assert read(raw/'clock_observer_exit.json')['returncode']==0 and(raw/'clock_observation/FINISHED.txt').is_file()and len(clock)>=2
starts=[read(raw/x['id']/'session/summary.json')['formal_start_raw_ns']for x in s['rounds']]
ends=[read(raw/x['id']/'session/summary.json')['formal_end_raw_ns']for x in s['rounds']]
assert clock[0]['raw_before_ns']<min(starts)and max(ends)-clock[-1]['raw_after_ns']<2_000_000_000
ntp=[q for z in clock for q in z.get('ntp_properties',{}).values()]
observer=dict(samples=len(clock),first_raw_ns=clock[0]['raw_before_ns'],last_raw_ns=clock[-1]['raw_after_ns'],
    first_formal_start_raw_ns=min(starts),last_formal_end_raw_ns=max(ends),
    last_formal_end_minus_last_observer_sample_ns=max(ends)-clock[-1]['raw_after_ns'],
    normal_exit=True,ntp_calls=len(ntp),ntp_success_count=sum(x['returncode']==0 for x in ntp),
    strictly_increasing_RAW=all(b['raw_before_ns']>a['raw_after_ns']for a,b in zip(clock,clock[1:])),
    scope='Original scoped observer covers formal interval;not clock adjustment or historical cause resolution.')
assert observer['strictly_increasing_RAW']
write(R/'CLOCK_OBSERVATION_REVIEW.json',observer)
label='m613_fused_l5'if v['adopt_candidate']else'm2_fused_l5'
v['clock_observation_review']=observer
write(R/'FULL_RESULT.json',v)
write(P/'docs/results/modelopt-model613-full-performance-2026-10-31.json',v)
engine=dict(v['engine_identity'][label]);engine['quality_accepted']=True
engine['performance_accepted']=True;engine['accepted_contexts']=[1]
engine['adoption_scope']='C1 research reference;C2 capacity comparison;deployment unchanged'
host=(R/'full_pull/engines/m613_fused_l5/model.engine')if label=='m613_fused_l5'else(P/'outputs/modelopt_m2_20261031_v1/full_pull/engines/m2_fused_l5/model.engine')
graph=(R/'full_model/graph/model.onnx')if label=='m613_fused_l5'else(P/'outputs/modelopt_m2_20261031_v1/full_model/graph/model.onnx')
assert sha(host)==engine['sha256']and sha(graph)==engine['onnx_sha256']
selected=dict(status='selected_research_reference_after_full548_and_original_C1_RAW_gates',
    label=label,engine=engine,engine_sha256=engine['sha256'],onnx_sha256=engine['onnx_sha256'],
    host_engine_path=str(host),host_graph_path=str(graph),actual_context_profile_layers=str(raw/('profile_'+label)/'layers.json'),
    runner=read(R/'full_model/runner_identity.json'),runtime_extensions=v['runtime_extensions'],
    host_runtime_delivery=read(R/'RUNTIME_DELIVERY.json'),
    primary_contexts=1,secondary_contexts=2,C1=v['selected_context1_reference'],
    full_result_sha256=sha(R/'FULL_RESULT.json'),quality_gate_sha256=sha(R/'full_model/quality_gate.json'),
    raw_manifest_sha256=sha(raw/'artifact_sha256.json'),no_new_full_CUDA_Kernel_mapping=True,deployment_replaced=False)
write(R/'SELECTED_RESEARCH_REFERENCE.json',selected)
write(P/'docs/results/modelopt-model613-selected-reference-2026-10-31.json',selected)
prep=read(R/'FULL_PREPARATION_ANALYSIS.json');gate=read(R/'full_model/quality_gate.json')
local6=read(P/'outputs/modelopt_m6_20261031_v1/LOCAL_RESULT.json')
local13=read(P/'outputs/modelopt_m13_20261031_v1/LOCAL_RESULT.json')
lines=['# model.6 / model.13 残差融合：完整验收结果（2026-10-31）','',
    ('采用m613_fused_l5为C1研究参照。'if v['adopt_candidate']else'合并候选未通过原C1采用条件，保留m2_fused_l5。')+'部署模型未替换。','',
    '## 修改与局部验证','',
    '按用户要求先完成model.6正式板端验证，再继续model.13。八处C192残差路径直接读写CHW32，合并残差DQ、原SiLU/Add和Q，减少中间转换与物化；末端Concat仍保留，model.13最终Half输出边界不变。166个原始卷积、权重、量化尺度、640输入和原精度门槛均保持。', '',
    '| 完整模块局部8轮配对 | 参考 ms/B4 | 候选 ms/B4 | 耗时降低 |',
    '| --- | ---: | ---: | ---: |']
for name,x in [('model.6',local6),('model.13',local13)]:
    lines.append(f"| {name} | {x['reference_mean_ms']:.6f} | {x['candidate_mean_ms']:.6f} | {x['reduction_percent']:.6f}% |")
lines+=['',
    '两个模块各四组尺度，分别覆盖全部16,252,928种有限Half×INT8组合/尺度，各103,219,200个oracle INT8输出完全一致；完整16Conv生成/历史真实输入各核对9,830,400个输出，model.6为INT8逐字节一致，model.13为Half逐位一致。原生数学计算DAG与整网一致，地址代码不同；证明域及具体边界见两个局部报告。', '',
    '局部8轮/2Profile均经板端、主机入口、独立回读三方一致审计。局部百分比不能相加后作为整网收益。','',
    '## 完整精度与实际构建','',
    '| Engine | AP % | AP50 % | 原整体及逐类门槛 |',
    '| --- | ---: | ---: | --- |']
for q in v['quality']['rows']:
    lines.append(f"| {q['label']} | {q['AP_percent']:.6f} | {q['AP50_percent']:.6f} | {q['quality_pass']} |")
lines+=['',
    f"548张完整验证已完成；候选与控制RAW逐字节相同{prep['raw548_bitexact_count']}/548，元数据相同{prep['metadata548_bitexact_count']}/548。C1/C2新鲜smoke输入和输出检查通过。保留原FP16 B1/B4 AP损失≤0.5个百分点、AP50≤1个百分点、各类AP≤2个百分点，不放宽门槛。",'',
    f"完整Builder5产生{len(prep['full_Cask_implementation_changes'])}处Cask实现变化，目标32Conv内{prep['original32Conv_changed_count']}、外{prep['outside_original32Conv_changed_count']}。因此局部无损不等于整网输出逐位一致，整网速度或AP变化也不能唯一归因八个插件。有用INT8计算占比保持，继承首层206,438,400零MAC/图另列。",'',
    '## 同轮整网板端性能','',
    '真实常驻B4输入，原CLOCK_MONOTONIC_RAW测器；C1主评估、C2容量对照，16平衡轮和2份独立Profile，25W/id1，100ms资源采样。FPS按完整正式墙钟含排空计算，不含视频解码、预处理、传输、NMS与组批等待。','',
    '| 配置 | 完成FPS | RAW Mean/P95/P99 ms/B4 | RSS均值MiB | 整板功耗均值W |',
    '| --- | ---: | --- | ---: | ---: |']
for x in v['configurations']:
    h=x['host_RAW_batch_submit_to_completion_ms']
    lines.append(f"| {x['id']} | {x['completed_images_per_second']:.6f} | {h['mean_ms']:.6f}/{h['p95_ms']:.6f}/{h['p99_ms']:.6f} | {x['rss_mib']['mean']:.3f} | {x['board_input_power_w']['mean']:.3f} |")
for x in v['single_factor_comparisons']:
    lines+=['',f"C{x['contexts']}吞吐变化{x['capacity_change_percent']:+.6f}%；四配对均提高={x['all_four_capacity_pairs_improve']}，RAW/GPU P95/P99不退化={x['tail_latency_nonregression']}，采用条件通过={x['adoption_criteria_pass']}。"]
lines+=['',
    f"三方摘要字节一致；核对原始{v['raw_artifacts_verified']}文件、{v['actual_measured_batches']}批/{v['actual_measured_images']}图，RAW物理间隔失败及Event错误均为0。时钟观察{observer['samples']}样本，NTP调用成功{observer['ntp_success_count']}/{observer['ntp_calls']}；保留历史时钟问题，不以本轮覆盖其根因。",'',
    '完整温度、CPU/GPU/EMC频率、系统RAM、RSS/HWM与功耗min/mean/max见FULL_RESULT.json。HWM包含预热启动，context设备内存要求不等于隔离GPU峰值；短配对不证明长期稳定或统计显著。','',
    '## 独立Profile分项','',
    '| Engine | 全层 ms | 八处残差后处理 ms | 目标32Conv自身 ms | Reformat数量/ms |',
    '| --- | ---: | ---: | ---: | --- |']
for name,x in accounts['engines'].items():
    lines.append(f"| {name} | {x['profile_sum_ms']:.6f} | {x['C192_residual_postops']['average_ms']:.6f} | {x['original32Conv_only_sum']['average_ms']:.6f} | {x['reformat']['entries']}/{x['reformat']['average_ms']:.6f} |")
a=v['profile_account']
lines+=['',f"Profile候选减参考：总计{a['total_profile_delta_ms']:+.6f}ms，目标后处理{a['eight_C192_postops_delta_ms']:+.6f}ms，32Conv自身{a['original32Conv_only_delta_ms']:+.6f}ms，其余层{a['all_other_layers_delta_ms']:+.6f}ms。",'',
    'Profile是独立插桩结果，不作为正式吞吐；融合卷积层不是pure Conv primitive时间，Reformat层数也不等于真实DRAM流量。本轮无新NCU或整网CUDA映射，不声称达到带宽/算力极限。','',
    '## 交付','',
    f"选定Engine `{engine['sha256']}`；图 `{engine['onnx_sha256']}`。SELECTED_RESEARCH_REFERENCE.json给出主机/板端路径、原RAW测器、原生环境和加载顺序；RUNTIME_DELIVERY.json绑定十个AArch64运行库及B4黄金输入/逐图输出。不能只复制Engine文件。",'',
    f"当前选定C1为{v['selected_context1_reference']['completed_images_per_second']:.6f} FPS，60 FPS目标{'已达到模型容量门槛'if v['selected_context1_reference']['completed_images_per_second']>=60 else '尚未达到'}；达到60所需吞吐倍率为{v['C1_required_throughput_multiplier_to_60']:.6f}。四路视频端到端与1h/24h长稳尚未验收。",'',
    '本轮所有native/local/full测量入口已完成，不可重跑。已按用户授权完成model.6和model.13，未自动开始其他模块、训练或部署替换。','']
with(R/'full_result.md').open('x')as f:f.write('\n'.join(lines))
print(json.dumps(dict(status='full_result_published',selected=label,adopt_candidate=v['adopt_candidate'],comparisons=v['single_factor_comparisons']),ensure_ascii=False,indent=2))
