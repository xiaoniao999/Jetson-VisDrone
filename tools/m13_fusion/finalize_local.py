"""Publish monitored local results only after three independent RAW audits agree."""
from pathlib import Path
import json,hashlib,shutil
P=Path(__file__).resolve().parents[2];R=P/'outputs/modelopt_m13_20261031_v1'
def read(p):return json.loads(p.read_text())
def write(p,v):
    with p.open('x')as f:json.dump(v,f,ensure_ascii=False,indent=2)
summaries=[R/'local_v1/pulled/local_measurement/review/summary.json',R/'local_v1/host_local_review/summary.json',R/'local_independent_review/summary.json']
assert len({p.read_bytes()for p in summaries})==1
s=read(summaries[0]);a,b=[s['groups'][k]for k in ['reference','packed']]
assert s['eligible_for_full_engine_build']and s['comparison']['passes_screen']
n=read(R/'NATIVE_REVIEW.json');assert n['neighborhood_compared_half_values']==9830400
v=dict(status='model13_local_qualified_full_model_evaluated_separately',
    reference_mean_ms=a['compute']['mean_ms'],candidate_mean_ms=b['compute']['mean_ms'],
    reduction_percent=s['comparison']['packed_mean_reduction_percent'],
    paired_ratios=s['comparison']['paired_packed_over_reference'],
    all_pairs_faster=all(x<1 for x in s['comparison']['paired_packed_over_reference']),
    formal_local_gate_pass=True,numerics=n,raw_artifacts_verified=s['raw_artifacts_verified'],
    three_summary_sha256=hashlib.sha256(summaries[0].read_bytes()).hexdigest(),
    full_model_result='../modelopt_m613_20261031_v1/FULL_RESULT.json',deployment_replaced=False)
for label,g in [('reference',a),('candidate',b)]:
    for t in ['p95','p99']:v[label+'_'+t+'_ms']=g['compute'][t+'_ms']
    v[label+'_RSS_mean_mib']=g['rss_mib']['mean']
    v[label+'_gpu_mhz_mean']=g['resource_metrics']['gpu_mhz_min']['mean']
    v[label+'_board_power_mean_w']=g['resource_metrics']['board_power_w']['mean']
write(R/'LOCAL_RESULT.json',v);write(P/'docs/results/modelopt-m13-local-2026-10-31.json',v)
lines=['# model.13 四处 C192 残差融合：局部验收结果','',
    '按用户条件，在model.6正式局部收益确认后启动。原权重、尺度和INT8卷积保持；model.13最后的Half输出边界也保持。','',
    '| 监控八轮配对 | 参考 | 候选 |','| --- | ---: | ---: |',
    f"| Mean ms/B4 | {v['reference_mean_ms']:.6f} | {v['candidate_mean_ms']:.6f} |",
    f"| P95 ms | {v['reference_p95_ms']:.6f} | {v['candidate_p95_ms']:.6f} |",
    f"| P99 ms | {v['reference_p99_ms']:.6f} | {v['candidate_p99_ms']:.6f} |",
    f"| RSS均值MiB | {v['reference_RSS_mean_mib']:.3f} | {v['candidate_RSS_mean_mib']:.3f} |",
    f"| GPU均值MHz | {v['reference_gpu_mhz_mean']:.3f} | {v['candidate_gpu_mhz_mean']:.3f} |",
    f"| 整板功耗均值W | {v['reference_board_power_mean_w']:.3f} | {v['candidate_board_power_mean_w']:.3f} |",'',
    f"整段耗时降低{v['reduction_percent']:.6f}%，四组配对全部更快={v['all_pairs_faster']}。25W/id1、100ms温功频和RSS采样；板端、自动主机、独立主机摘要字节一致。两份独立Profile不混入正式计时。",'',
    '四个插件直接读写CHW32，将残差DQ、原SiLU/Add和Q合并。全部16个卷积实际tactic与现用53022整网匹配，参考/候选卷积实现签名一致。四组尺度各16,252,928种有限Half×INT8组合，共103,219,200个INT8输出完全一致；完整16Conv生成与历史真实输入的9,830,400个Half输出按位一致。', '',
    '小图保留Half诊断输出以固定原整网舍入边界；实际四份SASS数学text与model.6已验证的计算DAG证据匹配，地址代码不要求一致。有限卷积界与证明范围见MATH_IDENTITY.json、MATH_DAG_REVIEW.json、FINITE_DOMAIN.json。', '',
    '局部结果不外推完整FPS。合并model.6/13整网的548val、实际卷积变化与同轮RAW吞吐另见 ../modelopt_m613_20261031_v1/full_result.md。没有训练、精度门槛放宽或部署替换。', '',
    '本局部入口已经结束，不可重复运行。原始证据在local_v1/pulled/local_measurement；独立审计在local_independent_review。', '',
    '摘要的静态status与第一条limitations沿用了旧模块名称/INT8输出描述，属于文字错误；实际SCOPE、Engine、命令和数值核对均为本轮model.13的INT8输入→Half输出。LOCAL_AUDIT_SCOPE_ERRATUM.json绑定实际ONNX接口与原始摘要SHA；原始证据和三方审计均保留，不据此改写计时或资格。','']
with(R/'result.md').open('x')as f:f.write('\n'.join(lines))
d=R/'final_source';d.mkdir(exist_ok=False)
for f in [*sorted((P/'tools/m13_fusion').glob('*')),P/'tools/modelopt_m13_local.py']:
    if f.is_file():shutil.copy2(f,d/f.name)
print(json.dumps({k:v[k]for k in ['status','reduction_percent','paired_ratios']},ensure_ascii=False))
