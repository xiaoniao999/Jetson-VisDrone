# TensorRT FP32 全量质量基线（2026-10-19）

Jetson Orin 上的 CUDA 预处理与 TensorRT 推理已完成两个完整划分；主机共享 ONNX decoder/NMS，并使用固定官方源码 Python 移植计分。

| 划分 | 图片 | ONNX AP50–95 (%) | TensorRT AP50–95 (%) | 差值（百分点） |
|---|---:|---:|---:|---:|
| val | 548 | 28.511637 | 28.511697 | +0.000060 |
| test-dev | 1610 | 26.101467 | 26.101465 | -0.000001 |

两组均通过 AP50–95 绝对差不超过 0.1 个百分点的项目检查线。该检查线不是 VisDrone 官方要求。

Engine SHA256：`3512fe707a55ef11f918a43f50cf6a41753e2c0c8e8f03e1d52ce8b096d53374`。TensorRT 10.16.2；Orin CC 8.7；FP32 I/O；构建使用 `--noTF32`。层检查记录 601 层、1261 次 `Float` tensor format；未单列逐层 compute precision，不据此推断每条融合指令或累加器的精度。

每划分 8 图输入检查的最大绝对误差均为 0。原图、GT、源 ONNX、类别、候选参数与评测协议一致；val/test-dev 的 8400 候选保存上限均未截断，指标预算 500 饱和图片分别为 14/42 张。

**验证范围：这是模型与预处理在 TensorRT 上的质量对照，NMS 和计分在主机执行。不是本轮端到端性能测试；也未完成 MATLAB 原程序运行对拍。** 先前 FP32 ABBA 性能结果对应其原 engine，不能直接当成本轮 engine 的性能成绩。

板端构建日志的墙钟日期为 1970-01-01；本次质量追溯以内容哈希与固定清单为依据。后续有监控的性能实验前需同步板端时间。

[机器可读结果及证据哈希](tensorrt-fp32-quality-2026-10-19.json) · [复现流程](../tensorrt-quality.md)

完整本地结果：`outputs/trt_quality_20261019_v2/`。本阶段的源码快照：`outputs/trt_fp32_baseline_20261019/source_snapshot/`。数据、模型、engine、raw 输出和原始预测保留在本地；Git 保存工具、文档与小型汇总。
