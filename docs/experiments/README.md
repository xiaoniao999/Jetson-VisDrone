# 实验索引

按问题查找报告和数据。模型实验报告设备驻留输入的推理容量，视频实验报告输入窗口内及时交付的唯一结果数。两者均用 FPS 表示，计时范围不同。

## 模型与精度

| 问题 | 分析 | 数据 |
|---|---|---|
| YOLO26x 的推理结构、张量形状和计算量 | [模型结构](../model-analysis.md) | [逐模块统计](../results/model-structure-2026-10-21.json) |
| Python FP32 到 TensorRT FP16 的各阶段收益 | [性能对照](../performance-optimization.md) | [四阶段基准](../results/optimization-four-stage-2026-10-19.json) |
| INT8 量化误差与各类别精度 | [评测协议](../accuracy-validation.md) · [量化误差分析](../reports/quantization-error-propagation-2026-10-23.md) | [首轮 INT8 对照](../results/modelopt-int8-first-comparison-2026-10-23.json) |
| 哪些布局和融合方案值得保留 | [CUDA 内核实验](../reports/cuda-kernel-performance-analysis.md) · [优化路线图](../reports/optimization-process-map-2026-10-30.md) | [选定模型](../results/modelopt-current-selected-reference.json) · [配对复测](../results/modelopt-next60-retest-2026-10-31.json) · [attention 候选](../results/modelopt-attention-20261106.json) |
| model.5 卷积的计算与访存瓶颈 | [Roofline](../reports/model5-roofline-2026-11-05.md) · [访存](../reports/model5-memory-2026-11-06.md) · [完整分析](../reports/model5-full-2026-11-06.md) | [Nsight Compute 汇总](../results/model5-full-2026-11-06.json) |
| P3 卷积入口的布局重排，单核带宽如何传导到整网 | [直接输入、转置与顺序复制对照](../reports/p3-memory-layout.md) | [早期整网配对](../results/modelopt-p3-performance-2026-10-28.json) |

## 四路视频

V001–V021 的采集条件、调度变化和逐次决定见[视频实验记录](../reports/video-system-experiments.md)。复现输入和运行步骤见[MJPEG 接入说明](../reports/video-uvc-runbook.md)。

| 实验 | 研究问题与报告 |
|---|---|
| V009–V012 | [容量阶梯](../reports/video-uvc-capacity-profiling.md) · [CUDA Graph 与 enqueue 对照](../reports/video-uvc-graph-comparison.md) · [15 Hz 执行轨迹](../reports/video-uvc-execution-trace.md) |
| V013–V017 | [跨批 H2D 重叠](../reports/video-h2d-overlap-comparison.md) · [结果年龄 P99](../reports/video-latency-optimization.md) · [并行度和采样相位](../reports/video-latency-followup.md) · [零拷贝的内存代价](../reports/video-zero-copy.md) · [新鲜度与内存](../reports/video-freshness-memory.md) |
| V018–V019 | [默认 INT8 模型的精度损失](../reports/video-latest-quantized-model.md) · [attention 模型四路实测](../reports/video-attention-model.md) |
| V020–V021 | [NVMM 硬件输入](../reports/video-hardware-input.md) · [CPU 与延迟下降的原因](../reports/video-hardware-input-causes.md) · [候选准入策略的负结果](../reports/video-candidate-admission.md) |

## DeepStream 对照

| 实验 | 比较条件 | 证据 |
|---|---|---|
| D005 | 同一 attention 引擎。自研使用 CPU 输入，DeepStream 使用 VIC 预处理 | [两轮 120 秒的配对结果](../results/video-deepstream-attention-2026-11-09.json) |
| D006 | 对齐 NVMM 硬件输入，比较自研 Graph、自研 enqueue 与原生 nvinfer enqueue | [实验报告](../reports/video-deepstream-hardware-comparison.md) · [三组结果](../results/video-deepstream-hardware-2026-11-15.json) |
| D007 | 固定采样、期限与输出标准，加入 DeepStream SDK Graph 扩展。正式比较使用达到温度门槛后的每组两轮 60 秒 | [实验报告](../reports/video-deepstream-native-optimization.md) · [正式结果](../results/video-deepstream-native-optimization-2026-11-15.json) |
| D008 | 复用 D007 正式帧记录与两份 Nsight Systems 轨迹，分解准备、排队、推理和结果交付时间 | [阶段分析](../reports/video-current-stage-nsight.md) · [阶段耗时](../results/video-current-stage-nsight-2026-11-15.json) |

## 详细记录

- [功耗与 RSS 记录](../reports/resource-history-2026-11-05.md)整理了各实验的测量范围和采样方式。
- [结果目录](../results/README.md)列出常用 JSON 与 CSV。[Nsight 报告查看说明](../reports/video-profiling-viewer.md)介绍如何打开本地轨迹。
