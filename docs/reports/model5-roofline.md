# model.5 原生 INT8 卷积的 Roofline

在 Jetson 上采集 model.5 原生卷积的 Tensor Core Roofline。按 dense INT8 口径，L2 点为 **179.64 OP/byte、22.88 TOP/s**，位于拐点右侧，达到同频参考计算峰值的 **89.45%**。标准 DRAM 指标在此次采集中不可用。[结构化结果](../results/model5-roofline-2026-11-05.json)

## 范围与必要核对

复用直接卷积对照中的原生单层 Engine 与 `check_native`。
对应B4、768→768、3×3/stride2、INT8 CHW32、bias/SiLU/量化融合卷积；
输入`[4,768,80,80]`，输出`[4,768,40,40]`。
[直接卷积对照](../results/modelopt-conv5-direct-2026-10-31.json)

通过历史指纹核对 Engine 和执行程序，按进程名、NVTX 范围和启动次数限定目标。15 趟应用重放均与历史参考输出逐字节一致。

板端工具为Nsight Compute2026.1.1，主机查看器2026.4.0。
硬件计数器需要板端性能分析权限。本次运行启用以下分组。

```text
LaunchStats
SpeedOfLight
SpeedOfLight_HierarchicalTensorRooflineChart
```

`--replay-mode application --launch-count 1 --nvtx-include P3Diagnostic/`。
15趟重放用于补齐指标，不是15个不同kernel，也不是15份独立性能对照。
报告包含1个目标action、780项含派生量/设备属性的指标；此数量不等同于同等数量的独立硬件计数器。
输出参考SHA256为`8ae8db659721c2ad66bc3b27b940c3ed6e9d1c8b19d3bc67e00b45ee513a76bd`。

## L2 Roofline 测量

在 Nsight Compute 的 Details 中选中唯一的卷积 kernel，查看 Tensor Core Roofline 下的 L2 Cache、`Src:int8`、`Sparsity:off` 分支。横坐标为每字节运算量，纵坐标为单位时间的运算量。

| 项目 | 本次值 |
| --- | ---: |
| 硬件INT8 tensor运算计数 | 67,947,724,800 OP |
| 报告中的kernel时间 | 2.970272 ms |
| Roofline使用的SM频率 | 780.490 MHz |
| 实际dense INT8吞吐 | 22.875927 TOP/s |
| 同频率计算参考峰值 | 25.575090 TOP/s |
| 实际/计算参考峰值 | 89.446125% |
| L2所选流量口径的吞吐 | 127.340451 GB/s |
| L2所选流量口径的参考峰值 | 517.484966 GB/s |
| L2计算强度，即点的横坐标 | 179.643834 OP/byte |
| L2参考线拐点横坐标 | 49.421899 OP/byte |

点的横坐标大于拐点，因此在这条L2参考模型中，上限由计算横线决定；
点离横线约10.55%的垂直差值不能直接理解成可通过改代码兑现的提速空间。
Roofline是吞吐参考模型，不会自动给出修改方案，也不证明整个模型/视频系统没有其他瓶颈。

## 计算方法与口径

原始二进制通过NVIDIA `ncu_report` API只读导出，避免CLI CSV中的NVTX JSON逗号造成列错位。
按板端官方 section 的 dense INT8 分支计算：

```text
P = sm__ops_path_tensor_src_int8_sparsity_off.sum.per_cycle_elapsed × SM频率
P_peak = sm__ops_path_tensor_src_int8_sparsity_off.sum.peak_sustained × SM频率
B_L2 = derived__lts__lts2xbar_bytes.sum.per_second
B_L2_peak = derived__lts__lts2xbar_bytes.sum.peak_sustained × L2频率
AI_L2 = P / B_L2
Roof(AI) = min(P_peak, B_L2_peak × AI)
```

运算量按硬件tensor操作口径、乘加分开计数，单位OP/s，不标作FP32 FLOP/s。
L1/TEX标准图也有有效数据，横坐标约13132.82 OP/byte；
其流量使用官方`derived__l1tex__lsu_writeback_bytes_mem_lg`口径，不能与L2/DRAM字节量混用。
本报告优先解释与当前卷积数据通路相关的L2点。

## 限制与采集记录

- GA10B查询可用`mcc__*`内存控制器指标，但本次标准Tensor Roofline没有采用这些指标替代`dram__bytes`。
  因而报告中没有标准DRAM实测点，不能据此判断DRAM已饱和或其带宽余量；没有用0填充缺失量。
- GPU频率与缓存未主动固定，工具警告完整保留。本次峰值按报告中的频率计算，只作诊断；
  不能把2.97 ms或22.88 TOP/s替代正式同条件测速成绩。

[Roofline 计数和各参考线](../results/model5-roofline-2026-11-05.json) · [报告查看方式](video-profiling-viewer.md)
