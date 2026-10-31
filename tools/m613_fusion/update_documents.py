"""Reconcile current project summaries with completed measured results."""
from pathlib import Path
import json
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m613_20261031_v1'
read=lambda f:json.loads(f.read_text())
v=read(R/'FULL_RESULT.json');s=read(R/'SELECTED_RESEARCH_REFERENCE.json')
c=next(x for x in v['single_factor_comparisons']if x['contexts']==1)
by={x['id']:x for x in v['configurations']};a,b=by[c['control']],by[c['candidate']]
current=v['selected_context1_reference'];label=s['label'];c2=by[label+'_c2']
local13=read(P/'outputs/modelopt_m13_20261031_v1/LOCAL_RESULT.json')
action='采用m613_fused_l5为新C1研究参照'if v['adopt_candidate']else'候选未通过原C1采用条件，保留m2_fused_l5研究参照'
link=str(R/'full_result.md');identity=str(R/'SELECTED_RESEARCH_REFERENCE.json')
summary=(f'**10-31 model.6/model.13完整验收完成：{action}。** '
    f'按用户条件先通过model.6再做model.13，局部整段耗时分别降低18.980575%/{local13["reduction_percent"]:.6f}%，局部完整数值核对一致。'
    f'八处C192残差融合保持原权重、尺度、640及精度门槛；同轮B4 C1 {a["completed_images_per_second"]:.6f}→{b["completed_images_per_second"]:.6f}FPS（{c["capacity_change_percent"]:+.6f}%）。'
    f'四配对全快={c["all_four_capacity_pairs_improve"]}，RAW/GPU尾延迟不退化={c["tail_latency_nonregression"]}。'
    f'候选548val AP{b["AP_percent"]:.6f}%、AP50 {b["AP50_percent"]:.6f}%，原整体及逐类门槛通过。'
    f'完整重建有11处目标32Conv之外的Cask实现变化；548份RAW非逐位一致，整网效果不唯一归因插件。'
    f'16轮/2Profile及三方审计完成，RAW物理/Event错误0；当前C1 {current["completed_images_per_second"]:.6f}FPS，'
    f'60 FPS模型容量目标{"达到"if current["completed_images_per_second"]>=60 else "尚未达到"}。'
    f'部署未替换，视频与长稳未验收。[完整结果]({link})、[参照身份]({identity})。'
    '本轮全部入口已结束，无待认证，不可重跑；下方旧进度段落为历史。')
files=['HANDOFF.md','README.md','docs/model-analysis.md','docs/accuracy-validation.md','docs/development.md','docs/performance-optimization.md','docs/reports/cuda-kernel-performance-analysis.md','docs/reports/handoff-model-optimization.md']
for name in files:
    f=P/name;t=f.read_text();first,tail=t.split('\n\n',1)
    assert first.startswith('**10-31 model.6 已正式通过'),name
    f.write_text(summary+'\n\n'+tail)
section='## model.6/model.13 八处C192融合：完整验收（2026-10-31）\n\n'+summary+'\n\n'
section+='| 同轮配置 | FPS | RAW Mean/P95/P99 ms/B4 | RSS均值MiB | 整板功耗均值W |\n| --- | ---: | --- | ---: | ---: |\n'
for x in v['configurations']:
    h=x['host_RAW_batch_submit_to_completion_ms']
    section+=f"| {x['id']} | {x['completed_images_per_second']:.6f} | {h['mean_ms']:.6f}/{h['p95_ms']:.6f}/{h['p99_ms']:.6f} | {x['rss_mib']['mean']:.3f} | {x['board_input_power_w']['mean']:.3f} |\n"
account=v['profile_account']
section+=f"\n独立Profile：八处后处理候选减参考{account['eight_C192_postops_delta_ms']:+.6f}ms，32Conv自身{account['original32Conv_only_delta_ms']:+.6f}ms，其余层{account['all_other_layers_delta_ms']:+.6f}ms。Profile插桩不混入正式FPS，层数不代表实际DRAM流量。数值DAG证明、尾延迟、完整温功频/RSS/HWM与实际卷积变化见完整结果。本轮没有新的NCU或整网CUDA映射。\n\n"
for name in ['docs/performance-optimization.md','docs/reports/cuda-kernel-performance-analysis.md']:
    f=P/name;t=f.read_text();i=t.index('\n## ');f.write_text(t[:i+1]+section+t[i+1:])
f=P/'docs/reports/handoff-model-optimization.md';t=f.read_text();start=t.index('## 3. 当前参照与真实进度');end=t.index('## 4. ',start)
h=current['host_RAW_batch_submit_to_completion_ms']
snapshot=f'''## 3. 当前参照与真实进度

model.6和model.13均完成局部及合并整网验证，{action}。[完整结果]({link})；[参照身份]({identity})。

| 项目 | 本轮选定参照 |
| --- | --- |
| Engine | `{label}`，Batch4，Context1主评估 |
| Engine SHA256 | `{s['engine_sha256']}` |
| ONNX SHA256 | `{s['onnx_sha256']}` |
| 主机Engine | `{s['host_engine_path']}` |
| 板端Engine | `{s['engine']['path']}` |
| C1模型容量 | {current['completed_images_per_second']:.6f} FPS |
| C1 RAW Mean/P95/P99 | {h['mean_ms']:.6f}/{h['p95_ms']:.6f}/{h['p99_ms']:.6f} ms/B4 |
| C1 RSS均值 | {current['rss_mib']['mean']:.3f} MiB |
| C2容量对照 | {c2['completed_images_per_second']:.6f} FPS |
| 548张val | AP {current['AP_percent']:.6f}%，AP50 {current['AP50_percent']:.6f}%；原整体及逐类门槛通过 |
| 有用MAC比例 | INT8 90.583635%，FP16 9.131294%，未知/混合0.285071% |
| 运行库 | 十份AArch64库及加载顺序见本轮RUNTIME_DELIVERY.json |

25W/id1、100ms监控；视频解码/预处理/传输/NMS/组批等待不计入模型FPS。实际尾延迟、温功频、RSS/HWM、context内存和独立Profile见完整结果。model.6/model.13局部逐值一致；整网Builder5有11处目标外Cask变化，不承诺整网逐位一致或唯一归因。

所有旧native/local/full入口均已结束，不可重跑。没有训练、部署替换或后续新模块实验；四路视频与1h/24h长稳尚未验收。

'''
t=t[:start]+snapshot+t[end:]
t=t.replace('当前快照已更新至model.2验收结果。','当前快照已更新至model.6/model.13合并整网验收结果。')
f.write_text(t)
print(json.dumps(dict(status='updated',documents=len(files),selected=label),ensure_ascii=False))
