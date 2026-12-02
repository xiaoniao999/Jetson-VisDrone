# model.5 完整指标采集与资源占用

在 Jetson 上对同一 model.5 原生 INT8 卷积采集 Nsight Compute `--set full`。采集耗时 225.86 秒，35 趟应用重放输出均与历史参考一致。报告覆盖一个 kernel、22 个官方分组、一个附加指标分组和 1618 项指标（含派生量和属性）。[结构化结果](../results/model5-full-2026-11-06.json) · [Roofline](model5-roofline.md) · [定向访存采集](model5-memory.md)

## 内存和磁盘采样

Jetson 物理内存为 7485 MiB，未配置 swap。采集期间每秒记录系统 `MemAvailable`、swap 余量及采集进程组的 RSS 之和。
RSS求和会重复计算共享映射，也不等于全部CUDA设备分配；Jetson CPU/GPU共享物理内存，
系统可用内存变化更能表示整体余量，但还会受系统其他任务影响，不能全部归因于采集。
1秒采样峰值可能漏过短峰，记录限于采集期，不包含随后压缩归档和主机GUI。

## 采集参数

板端Nsight Compute2026.1.1，`--set full`、`--launch-count 1`、`P3Diagnostic/` NVTX过滤、
`check_native`进程过滤、application replay、clock/cache control none、规则启用。
另保留两项L2周期计数，维持上一份非合并访问规则的权重数据。
采集时限为 1200 秒。

官方full包括WarpStateStats、SchedulerStats、Occupancy、InstructionStats、
ComputeWorkloadAnalysis、内存图表、SourceCounters、各层级/精度Roofline等。
板端`section_sets.txt`保存工具实际清单，`board_sections/`保存实际定义。
设备不适用的NVLink等分组不视为本卷积遗漏。

模型和输入与定向访存报告一致，均为 B4 原生 INT8 单层卷积。

full采集比定向采集开销大，诊断中的duration和规则估计不作为新的正式性能成绩。
官方用法：[Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)。

## 实测内存与磁盘

| 项目 | 本次实测 |
|---|---:|
| 采集进程组RSS合计采样峰值 | 906.43 MiB |
| 采集前系统MemAvailable | 4670.15 MiB |
| 采集期系统MemAvailable最低 | 4052.71 MiB |
| 相对采前的最大可用内存下降 | 617.44 MiB |
| 单份ncu-rep | 4.395 MiB |
| 原始capture全部文件逻辑大小 | 168.606 MiB |
| 完整证据gzip压缩包 | 74.458 MiB |
| 主机输出目录，含归档/解包/报告副本/导出 | 约251 MiB |

内存记录共213条，采样间隔目标1秒，遍历进程和I/O会增加间隔。
采集进程组RSS不能视为独占RAM；617.44 MiB也只能称系统余量变化，不能全部算作采集器独占分配。
没有swap；最低仍约3.96 GiB可用，未发生内存不足。
这些结果不外推到整网所有kernel，也不包含主机GUI后续占用或压缩期峰值。

## 报告内容

Summary保存13条规则结果，其中8条为优化类型，包含无估计值的提示；还含信息、警告和空结果。
下表列出本卷积相关分组。

| 页面/分组 | 重点 |
|---|---|
| Details → Warp State Statistics | 各等待原因的归一化周期 |
| Details → Scheduler Statistics | 活跃warp、可发射warp、发射效率 |
| Details → Occupancy / Launch Statistics | 寄存器和共享内存如何限制驻留block |
| Details → Compute Workload Analysis / Instruction Statistics | Tensor/其他执行管线利用率及指令构成 |
| Details → Memory Workload Analysis / Source Counters | 上一份访存建议、理论/实际访问、SASS定位 |
| Details → Tensor Core Roofline | 对该INT8卷积选择Src:int8、Sparsity:off |
| PM Sampling | 采到3组pass、最大约2.03 MB缓冲、最大2 us间隔的记录 |

NVLink分组显示设备无连接；Tile等不适用项目不视为遗漏。DRAM字节指标仍缺失，
L2 Compression规则继续提示可选DRAM计数缺失；不填零、不自动重采。
其他Roofline精度分组存在不代表它们是INT8主计算的正确分析分支。

## Warp 状态与发射效率

本卷积每次发出指令间的平均warp周期约7.045：

| 状态 | 每次发出指令对应的平均周期 |
|---|---:|
| Math Pipe Throttle | 2.6005 |
| Wait | 2.3382 |
| Selected | 1.0000 |
| Not Selected | 0.4239 |
| Barrier | 0.1958 |
| Long Scoreboard | 0.1175 |
| MIO Throttle | 0.1114 |

Math Pipe Throttle占约36.9%，Wait约33.2%。前者指向特定数学执行管线压力，后者是固定延迟依赖；
不是约70%的GPU墙钟时间都空闲。Tensor管线按周期利用率89.1%，仍然很高。
每调度器平均活跃warp约2.01、eligible约0.41，issue-active约28.52%；
issue-active与Tensor管线利用率口径不同，不能相减得到空闲GPU时间。

占用率约16.70%，244寄存器/线程、动态共享内存98,304字节/block；
寄存器与共享内存限制均为1个block/SM。低occupancy不自动代表差实现，
减少资源占用后需要单独测量吞吐。

## 规则估计及边界

全局读访问模式估计30.38%，shared非合并访问估计8.03%；与上一份略有差异来自本次指标值，
不是模型改变或已经实现了优化。Math Pipe、Wait、调度器及occupancy相关规则重复给出约10.89%的估计，
不能当作四份独立收益相加。FP32非融合指令建议整体估计约0.6575%，
规则原文中“FP32可提高30%”只针对该FP32部分，不能当作整卷积提高30%。

profile duration约2.812 ms，采样SM频率约827.55 MHz；时钟未锁定，
不与上一轮约780 MHz的诊断时长作提速比较。

## 采集数据

[完整指标与资源汇总](../results/model5-full-2026-11-06.json)记录采集状态、内存采样峰值和 Warp State 摘要。指令级计数及时间序列保存在原始 Nsight Compute 报告中。
