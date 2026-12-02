# model.5 原生 INT8 卷积的访存分析

在 [Roofline 实验](model5-roofline.md)使用的单层 Engine、`check_native`、输入及插件上采集访存计数。目标为 B4、768 → 768、3×3/stride 2 的 INT8 CHW32 卷积，融合 bias、SiLU 和量化。报告含一个目标 kernel、975 项指标（含派生量和属性）。28 趟应用重放的输出均与历史参考一致。[结构化结果](../results/model5-memory-2026-11-06.json)

## 采集范围

只核对该Engine和执行程序的历史指纹，确认目标未变；采集前确认没有已知并行GPU作业，
避免混入其他任务；每趟重放输出对照历史输出，确认采集未改变结果。
NVTX范围`P3Diagnostic/`、进程`check_native`及`--launch-count 1`限制为一个目标kernel。

使用板端Nsight Compute 2026.1.1，选择：

```text
LaunchStats
SpeedOfLight
MemoryWorkloadAnalysis
MemoryWorkloadAnalysis_Chart
MemoryWorkloadAnalysis_Tables
SourceCounters
```

前两组提供启动配置与整体利用率背景；访存图表提供缓存、请求、sector、共享内存数据；
Source Counters提供按指令实际/理想sector与共享内存wavefront。
额外采集`lts__cycles_active.sum,lts__cycles_elapsed.sum`供非合并访问规则估计权重。
显式`--apply-rules yes`，保留完整规则输出和警告，不用零替代不可用指标。
应用重放、时钟/缓存不控制，最大900秒。重放次数不等于独立性能实验次数。

## 分析指标

在 Nsight Compute 中，Memory Workload Analysis 显示每个 sector 的有效字节，Source Counters 对比实际与理想访问次数。规则的 Estimated Speedup 是针对当前 kernel 的工具估算，需用未挂分析器的配对测量验证。

## 实际提示与指标依据

| 提示 | 工具估计 | 本次依据 |
|---|---:|---|
| L1TEX Global Load Access Pattern | 30.3052% | 全局读平均16 B/sector，规则参考最大32 B/sector；L1TEX吞吐60.6104% |
| Uncoalesced Shared Accesses | 8.0334% | 实际12,567,360、理想11,539,200个shared wavefront，多出1,028,160个 |

全局写平均32 B/sector，未触发Global Store Access Pattern。
`memory_l2_theoretical_sectors_global`与`..._ideal`均为12,556,048，额外sector为0，
因此未触发Uncoalesced Global Accesses。这里是数据可用但未触发，不是缺采后跳过。
平均有效字节/sector和按指令实际/理想sector是不同指标；不能因为第一条提示就断言全局访问必然存在额外sector，
也不能把16/32直接解释成DRAM带宽浪费一半。规则原文的“possibly caused by a stride”只是可能原因。

共享内存额外wavefront占实际总数8.1812%，规则再按L1TEX活跃周期比例加权，给出8.0334%的估计。
本次硬件shared load bank conflict为0、shared store bank conflict为362,521；
硬件bank conflict与SASS理论wavefront统计口径不同，不要求数值相等。
主要冲突出现在写入路径。

此外有一条High Throughput信息：SM吞吐89.0030%，超过80%规则阈值。
该卷积已高度利用计算资源，不能把30.31%解释成整个卷积一定能缩短30.31%。
本次profile duration为2.943904 ms，仅作诊断，不与上轮不同条件下的时长构成提速对照。

## 提示具体指向哪里

报告保留6个SASS位置标记，额外shared wavefront全部对应`LDGSTS...`指令。
前两条累计990,120，占额外wavefront的96.30%：

| 本报告内地址 | SASS | 实际wavefront | 理想wavefront | 多出 |
|---|---|---:|---:|---:|
| `0x101b249c0` | `LDGSTS.E.LTC128B.128 [R224][R228.64], P0` | 1,013,460 | 518,400 | 495,060 |
| `0x101b24a10` | `LDGSTS.E.LTC128B.128 [R224+0x800][R226.64], P1` | 1,013,460 | 518,400 | 495,060 |

地址对应本次库加载位置。原生库提供 SASS 级定位，缺少对应 CUDA C++ 源码行的映射。

## 查看指令级计数

在报告的 Source → SASS 中选择 Memory Access，按 L1 Wavefronts Shared Excessive 排序即可定位上述两条指令。各次重放的指令和源映射记录均保存在该次采集的报告中。

## 复核与测量范围

- Engine和runner分别与历史指纹一致；28份`out.cls.bin`全部等于历史参考
  `8ae8db659721c2ad66bc3b27b940c3ed6e9d1c8b19d3bc67e00b45ee513a76bd`。
- 同一GPU采集约184秒，包含应用重放和指标收集；无第二次GPU采集。
- 规则提示可选`dram__bytes_read.sum.pct_of_peak_sustained_elapsed`缺失。
  标准DRAM字节指标在此前Orin指标查询中不可用，本次也缺失；不反复重采或填零，
  不把该警告当作已证明的L2压缩问题。L1/L2与上述两条建议数据可用。

[访存计数、规则与指令位置](../results/model5-memory-2026-11-06.json) · [完整分析集与资源采样](model5-full.md)
