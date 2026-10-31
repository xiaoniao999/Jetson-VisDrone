#!/usr/bin/env python3
"""Bind the three completed native reports to resources and a falsifiable budget."""
from pathlib import Path
import hashlib
import json


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);assert not p.exists(),p
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def main():
    study=Path('outputs/modelopt_m4_20261030_v1')
    raw=study/'evidence_raw_qualified'
    summaries=[raw/'review/summary.json',study/'host_evidence_review/summary.json',study/'independent_host_review/summary.json']
    assert len({sha(p) for p in summaries})==1
    summary=read(summaries[0]);assert summary['raw_files_verified']==239
    assert summary['totals']['target_metrics']==114 and summary['totals']['replay_processes']==39
    cases={}
    for name in ['native_copy96','native_silu_add96','native_cv2']:
        d=read(raw/name/'payload_review.json');r=d['records'][0];sass=read(raw/name/'sass_review.json')
        metrics={k:v['value'] for k,v in r['metrics'].items()}
        assert not r['missing_requested_metrics'] and len(d['replays'])==13
        hfma=[s for s in sass['instructions'] if s['opcode']=='HFMA2.MMA']
        cases[name]=dict(kernel=r['kernel_name'],layer=r['nvtx_layer'],mapping_action=d['source_mapping_action_id'],
            metrics=r['metrics'],static_opcodes=sass['static_opcode_counts'],
            SASS_static_instructions=sass['recognized_static_instructions'],HFMA2_MMA=hfma,
            resources=dict(scope='Separate NCU whole-process window: loading, warmup, application replays; <=1s timestamp uncertainty. Wrapper RSS/HWM is not application Runtime RSS or GPU peak.',
                telemetry=d['telemetry'],wrapper_process=d['wrapper_process'],power_mode=d['power_mode']),
            source_payload_sha256=sha(raw/name/'payload_review.json'),
            source_report_sha256=d['report_sha256'],replays=len(d['replays']),
            L1_read_sector_bytes=metrics['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum']*32,
            L1_write_sector_bytes=metrics['l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum']*32)
    count=4*96*80*80
    assert cases['native_copy96']['L1_read_sector_bytes']==count*2
    assert cases['native_copy96']['L1_write_sector_bytes']==count*2
    assert cases['native_silu_add96']['L1_read_sector_bytes']==count*4
    assert cases['native_silu_add96']['L1_write_sector_bytes']==count*2
    cv=cases['native_cv2']['metrics']
    imma=next(v['value'] for k,v in cv.items() if 'imma' in k and 'sum' in k)
    assert imma*16*8*32==4*80*80*768*768
    assert len(cases['native_silu_add96']['HFMA2_MMA'])==2
    assert all('RZ' in s['text'] for s in cases['native_silu_add96']['HFMA2_MMA'])
    data=dict(status='three_native_targets_audited_one_candidate_numeric_stage',
        selected_engine_sha256='28c61090fec243982b9f056ad8b6ed00a5da473b9695d83d9472fd6fed5ec787',
        raw239_summary_sha256=sha(summaries[0]),three_summaries_byteexact=True,cases=cases,
        interpretation=dict(copy='L1 payload sectors match required Half read/write; 64-bit path exists, index/control/shared and scalar fallback paths also exist. Static paths are not all active; absence of payload overfetch does not prove optimal latency.',
            SiLUAdd='Native 128-bit loads/stores, FP32 polynomial gate and fused FP32 raw*gate+skip, one Half sum round. Two HFMA2.MMA constant constructors explain HMMA-family counts; no useful matrix MAC claim.',
            cv2='Actual IMMA-equivalent MAC exactly matches logical 1x1 Conv. REG/shared limit CTA residence together, but low active warps does not prove an improvable bottleneck. LDGSTS/LDSM/stage4 are present; per-PC pipeline attribution remains unavailable.'),
        candidate=dict(scope='one uniform C96 residual postop at four sites, all original19Conv and both output consumers retained',
            physical_payload_model_per_site=dict(elements=count,native_DQ_copy_math_Q_bytes=count*16,fused_raw_skip_out_bytes=count*4),
            payload_model_not_DRAM_or_speed_prediction=True,thread_elements=4,block=256,
            fixed_B4_grid=2400,first_warp_raw_offsets_bytes=[8*i for i in range(32)],
            first_warp_skip_out_offsets_bytes=[4*i for i in range(32)],
            full_warp_raw_sectors=8,full_warp_skip_out_sectors=4,
            register_budget='Avoid 8-wide live polynomial values; actual compiler/SASS/spill must be checked. No shared/barrier introduced.',
            unresolved=['Native arithmetic and quantization equivalence','Q(DQ(code)) bridge exactness at original scales','Internal noncontiguous views may force extra materialization','Full19Conv reference identity and net benefit']),
        conditional_Profile_budget=read(study/'ANALYSIS.json')['budget'],
        claims=dict(candidate_adopted=False,new_full_AP=False,new_formal_FPS=False,new_local19_timing=False,
            high_hardware_efficiency_proven=False,DRAM_bandwidth_measured=False,stall_percent_is_reclaimable_time=False))
    write(study/'HARDWARE_ANALYSIS.json',data)
    write(Path('docs/results/modelopt-model4-native-hardware-2026-10-30.json'),data)
    lines=['# model.4 原生硬件证据与唯一候选预算','',
        '三份报告结束，239份原始记录、114项指定指标、39次单批应用重放的板端/主机/独立主机审计摘要逐字节一致。复用425-kernel映射，未重采Profile、容量、构建或val。当前参照仍为s2d_l5（28c610…），没有新候选采用或整模型速度结论。','',
        '| 优先位置 | 实际证据 | 值得尝试的减少工作 | TensorRT未自动消除的原因/限制 |',
        '| --- | --- | --- | --- |',
        '| 四组C96残差后处理 | Half布局copy、skip DQ、原生FP32 SiLU+Add、Half输出Q分别物化；输入输出物理C96无padding | 一个线性CHW32 kernel合并四段中间读写，保留原舍入 | 原生Myelin使用HWC布局，卷积使用CHW32，存在原量化/Half边界及Concat视图；可用内核/融合规则受这些约束，不能仅删QDQ |',
        '| model.4末端cv2 | INT8 1×1融合SiLU/Q，实际IMMA等价15,099,494,400 MAC恰等逻辑Conv | 本轮没有找到可直接消除的补零矩阵工作，不盲换Tactic | 244 REG（分配248）和动态shared64KiB共同限制驻留；异步搬运、LDSM、IMMA与epilogue共存，缺逐PC时间反事实 |',
        '| 单独四处Half copy | 实测全payload无额外sector、64-bit搬运路径存在，仍有索引/控制/shared成本 | 已筛掉copy-only；同份Profile的理想零copy账本仅3.8447% | 不同布局有生产者/消费者收益，移除转换可能使卷积更慢；不能按节点数或静态指令数推净收益 |','',
        'SiLU+Add的两条HFMA2.MMA操作数为零寄存器和立即数，是常量构造；19,200次HMMA族计数不作为有用Tensor Core矩阵计算。SASS确认最终raw×gate+skip是FP32 FMA，随后才舍入Half，旧expf/分步乘加实现不能直接移植。','',
        'copy读写各4,915,200个sector字节；SiLU+Add读9,830,400、写4,915,200。它们与必要payload相符，支持本次执行没有额外L1 payload sector；不证明无指令开销、DRAM饱和或高硬件效率。long-scoreboard/eligible/issued只支持依赖假设，stall不同分母不能当可追回耗时。','',
        '唯一候选固定vector4、block256，无shared/barrier，不扫线程参数。每warp读取32×8B Half、32×4B skip并写32×4B INT8，理想对齐覆盖8/4/4个32B sector。四组路径最低逻辑payload模型从157,286,400B到39,321,600B；这是指令接口payload账本，未包含新增Concat/bridge物化，不是DRAM节省或性能预测。先原生数学/四尺度/桥接数值，成功才构建完整19Conv。','',
        '原19Conv与Resize/Concat侧路范围已在候选前固定。实际原生Conv/Tactic/融合保持、生成/真实数值通过后，完整邻域≥5%且四配对都快，才进入完整Builder5/548val原逐类线/C1主评估与C2容量对照。内部stride/alias未知，不预设新增转换免费。','',
        '## 三份独立插桩资源与时间','',
        '以下时间只属于各自NCU目标；资源覆盖各自整个NCU进程，含加载、预热和13次应用重放，100ms采样、时间戳边界不确定性≤1秒。全部25W/id1。系统温度/功率/负载/RAM与wrapper RSS分开；wrapper RSS不是Runtime或GPU峰值。各指标完整统计、窗口、计数见HARDWARE_ANALYSIS.json。','']
    def trip(v):return '/'.join(f'{v[k]:.3f}' for k in ['minimum','mean','maximum'])
    for name,c in cases.items():
        m=c['metrics'];res=c['resources'];t=res['telemetry'];v=t['metrics'];w=res['wrapper_process']
        lines += [f'### {name}', '',
            f'- NCU目标时间：{m["gpu__time_duration.sum"]["value"]:.0f} ns；13次单批重放。',
            f'- 窗口UNIX ns：{t["measured_loop_start_unix_ns"]}—{t["measured_loop_end_unix_ns"]}；样本{t["selected_samples"]}/{t["all_samples"]}。',
            f'- CPU温度/GPU温度/整板功率（min/mean/max）：{trip(v["cpu_temperature_c"])} °C；{trip(v["gpu_temperature_c"])} °C；{trip(v["board_power_w"])} W。',
            f'- CPU最低核频率/GPU频率/EMC频率（min/mean/max）：{trip(v["cpu_mhz_min"])}；{trip(v["gpu_mhz_min"])}；{trip(v["emc_mhz"])} MHz。CPU最高核频率：{trip(v["cpu_mhz_max"])} MHz。',
            f'- 系统CPU/GPU/EMC负载（min/mean/max）：{trip(v["cpu_util_percent"])}%；{trip(v["gpu_util_percent"])}%；{trip(v["emc_util_percent"])}%。RAM使用：{trip(v["ram_used_mb"])} MB。',
            f'- wrapper RSS/HWM（min/mean/max）：{trip(w["rss_mib"])} / {trip(w["observed_lifetime_hwm_mib"])} MiB。',
            f'- REG/分配REG：{m["launch__registers_per_thread"]["value"]}/{m["launch__registers_per_thread_allocated"]["value"]}；每CTA shared（含driver）：{m["launch__shared_mem_per_block"]["value"]}B；grid/block：{m["launch__grid_size"]["value"]}/{m["launch__block_size"]["value"]}。','']
    lines += ['此处不把NCU时间与旧完整Profile或后续正式计时拼接；不同目标的整进程频率统计不代表目标kernel瞬时频率。Profiler elapsed SM clock另见原metrics，不能用整进程平均频率归一化后宣称同条件速度。','']
    (study/'hardware_result.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
