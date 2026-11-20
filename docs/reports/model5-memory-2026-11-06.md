# model.5原生INT8卷积：访存分析补采

2026-11-06，在 [Roofline 实验](model5-roofline-2026-11-05.md)使用的单层 Engine、`check_native`、输入及插件上采集访存计数。目标为 B4、768 → 768、3×3/stride 2 的 INT8 CHW32 卷积，融合 bias、SiLU 和量化。报告含一个目标 kernel、975 项指标（含派生量和属性）。28 趟应用重放的输出均与历史参考一致。[结构化结果](../results/model5-memory-2026-11-06.json)

## 必要核对与采集内容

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

## 入口与证据

- 采集入口：`outputs/model5_memory_20261106_v1/collect.py`。
- 板端目录：`outputs/model5_memory_20261106_v1/`。
- 采集输出：`capture/command.json`、`capture/plan.json`、`capture/status.json`、
  `capture/stdout.log`、`capture/stderr.log`、`capture/report.ncu-rep`、`capture/passes/`。
- 查看时：Summary下方查看Prioritized Rules，Details查看Memory Workload Analysis和Source Counters，
  Source查看相关SASS指令。原生TensorRT库未必包含可对应到CUDA C++的源码行信息。

有数据且触发规则才会出现相应提示。Estimated Speedup是规则估计，不是已经实现的提速，
多个建议不能相加。单个kernel的诊断不代表整网或视频的可实现收益。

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
不是因为load为0，就能断言所有shared访问都没有问题。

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

这些地址只用于本报告定位，不作为跨运行固定地址。该原生库没有可用CUDA C++行号映射；
能定位到SASS指令，不能据此声称找到了某个可修改的原始CUDA源码行。

## 在Nsight Compute里查看

1. 确认标签是`model5_memory_20261106.ncu-rep`，不要停在之前的Roofline标签。
2. 点Summary，选中唯一kernel，在Prioritized Rules中看上述两条建议及Estimated Speedup。
3. 点Details，查看Memory Workload Analysis Tables中的全局读访问模式建议；
   在Source Counters查看Uncoalesced Shared Accesses和L1 Wavefronts Shared Excessive。
4. 点Source，选择SASS，查看Memory Access组中的L1 Wavefronts Shared Excessive列，
   按值排序或跳转上述地址。报告中也有6个规则标记。

在有原始报告的工作树根目录执行：

```bash
tools/open_compute_report.sh \
  outputs/model5_memory_20261106_v1/model5_memory_20261106.ncu-rep
```

## 限制、核对结果及离线证据

- Engine和runner分别与历史指纹一致；28份`out.cls.bin`全部等于历史参考
  `8ae8db659721c2ad66bc3b27b940c3ed6e9d1c8b19d3bc67e00b45ee513a76bd`。
- 同一GPU采集约184秒，包含应用重放和指标收集；无第二次GPU采集。
- 规则提示可选`dram__bytes_read.sum.pct_of_peak_sustained_elapsed`缺失。
  标准DRAM字节指标在此前Orin指标查询中不可用，本次也缺失；不反复重采或填零，
  不把该警告当作已证明的L2压缩问题。L1/L2与上述两条建议数据可用。

主机证据根目录`outputs/model5_memory_20261106_v1/`：

- `evidence.tar.gz`与`board/capture/`：板端报告、命令和采集状态，重放输出按实验目录的清理清单保留。
- `model5_memory_20261106.ncu-rep`：便于GUI识别的报告副本。
- `memory_review.json`：报告API直接读取的指标、原始规则消息、估计与6处指令位置。
- `details-all.txt`：CLI导出的完整指标和规则建议；`source-memory.txt`：相关SASS列。
- `board_sections/`：板端实际section与规则；`gui.log`：打开请求日志。

完整分组和资源采样见[完整分析集](model5-full-2026-11-06.md)。
