# 实验数据

本目录保存基准测试、精度评测和 Nsight 分析的结果摘要。每轮实验的输入、batch、计时边界和采用条件见[实验索引](../experiments/README.md)。

文件名中的批次日期和记录中的采集时间用于定位实验。路径中的 `${HOST_PROJECT_DIR}` 和 `${JETSON_PROJECT_DIR}` 分别表示主机与板端工程目录，`${VISDRONE_ASSETS}` 表示数据和模型所在目录。DeepStream 对照工程分别用 `${HOST_DEEPSTREAM_DIR}`、`${JETSON_DEEPSTREAM_DIR}` 表示。结果里的 SHA-256 对应采集时的原件。公开摘要替换了机器路径，用摘要文件本身计算的哈希可能与记录中的原件哈希不同。

## 基线与精度

| 内容 | 数据 |
|---|---|
| Python FP32、TensorRT FP32、CUDA 预处理、mixed FP16 | [四阶段对照](optimization-four-stage-2026-10-19.json) · [阶段明细 CSV](optimization-stage-details-2026-10-21.csv) |
| VisDrone DET 评测 | [ONNX FP32](official-quality-2026-10-18.json) · [TensorRT FP32](tensorrt-fp32-quality-2026-10-19.json) · [TensorRT FP16](tensorrt-fp16-quality-2026-10-19.json) |
| INT8 对精度的影响 | [首轮量化](modelopt-int8-first-comparison-2026-10-23.json) · [默认 B4 INT8 全量计分](modelopt-default-int8-b4-quality-20261109.json) |

## 模型结构与资源

[逐模块结构](model-structure-2026-10-21.json)及[模块图](model_modules-2026-10-21.svg)给出参数与计算量。model.5 有独立的 [Roofline](model5-roofline-2026-11-05.json)、[访存](model5-memory-2026-11-06.json)与[完整指标](model5-full-2026-11-06.json)。跨阶段的功耗与内存见[资源记录](resource-history-2026-11-05.json)。

## 模型优化与候选

- [选用索引](modelopt-current-selected-reference.json)记录全局基线、候选引擎的 SHA256 和选择状态。[配对复测](modelopt-next60-retest-2026-10-31.json)给出基线的轮间变化和尾延迟。
- [model.14](modelopt-m14-20261106.json)和 [attention 融合](modelopt-attention-20261106.json)记录正式容量与质量。[默认 Autotune](modelopt-autotune-default-20261107.json)保留了未获采用的结果。
- 按算子查文件可搜索 `modelopt-<算子名>-`。例如 model.16 有[局部测试](modelopt-model16-local-performance-2026-10-31.json)和[整网复测](modelopt-model16-full-performance-2026-10-31.json)。

## 视频与系统对照

| 工作负载 | 数据 |
|---|---|
| 虚拟四路 MJPEG 输入 | [12 Hz 稳定性](video-uvc-stability-2026-11-04.json) · [容量阶梯](video-uvc-capacity-2026-11-04.json) · [Graph/enqueue](video-uvc-graph-2026-11-04.json) |
| 帧年龄与资源 | [V014 延迟](video-latency-2026-11-05.json) · [V016 零拷贝](video-zero-copy-2026-11-05.json) · [V017 新鲜度](video-freshness-memory-2026-11-06.json) |
| attention 与硬件输入 | [V019 CPU 输入](video-attention-model-2026-11-09.json) · [V020 NVMM 输入](video-hardware-input-2026-11-13.json) · [V021 候选准入](video-candidate-admission-2026-11-13.json) |
| DeepStream 对照 | [D005 CPU/VIC 输入](video-deepstream-attention-2026-11-09.json) · [D006 对齐硬件输入](video-deepstream-hardware-2026-11-15.json) · [D007 SDK Graph](video-deepstream-native-optimization-2026-11-15.json) · [D008 分阶段计时](video-current-stage-nsight-2026-11-15.json) |
