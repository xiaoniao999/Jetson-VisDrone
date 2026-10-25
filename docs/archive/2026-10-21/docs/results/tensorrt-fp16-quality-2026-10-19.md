# TensorRT mixed FP16 全量质量结果

2026-10-19，批次 `trt_fp16_20261019` 完成 val **548** 张、test-dev **1610** 张的 raw 导出、主机计分和 FP32 对比。两个划分均通过项目设定的 **AP50–95 绝对差值 ≤ 0.1 个百分点**检查，质量 gate 的 `full_quality_passed=true`。FP16 性能尚未测量。

| 划分 | 指标 | TensorRT FP32（%） | TensorRT mixed FP16（%） | FP16−FP32（百分点） |
|---|---|---:|---:|---:|
| val | AP50–95 | 28.511697 | 28.507261 | −0.004436 |
| val | AP50 | 48.420947 | 48.426119 | +0.005171 |
| val | AP75 | 28.244806 | 28.227173 | −0.017632 |
| test-dev | AP50–95 | 26.101465 | 26.096381 | −0.005084 |
| test-dev | AP50 | 43.765081 | 43.763391 | −0.001690 |
| test-dev | AP75 | 26.963711 | 26.962782 | −0.000929 |

这表示当前设置下的整体 AP 变化符合工程检查线，不能写成所有类别或所有指标完全无变化。0.1 个百分点是本项目明确选择的阈值，不是 VisDrone 官方验收标准。

## 范围与证据

两个 engine 使用同一个原始 ONNX、同一图片与 GT 哈希、同一 raw head 和候选后处理设置。板端使用 CUDA 预处理与 TensorRT 推理，主机共享 NMS `.001/.7/8400` 并采用固定官方 DET Toolkit 源码的 Python 移植计分（`visdrone-det-toolkit-0054457-python-port`）。MATLAB 运行时对拍仍未完成；Python/PyTorch 原生全量 AP 也仍未验证。

mixed FP16 engine 保持 FP32 linear 输入/输出、关闭 TF32，内部允许 FP16 和 FP32 回退。检查记录为 334 个层条目、676 次 Half 与 51 次 Float 张量格式出现；这些格式记录不能证明每个融合指令或累加器的精度。

- ONNX SHA256：`0fa60b36521d04ca65b6647dcb12c760f0eb0656dd8f891f41ef9cc458122847`。
- FP32 engine SHA256：`3512fe707a55ef11f918a43f50cf6a41753e2c0c8e8f03e1d52ce8b096d53374`。
- FP16 engine SHA256：`561dc85a3f279875dcf8751236ed4c09bebba2f6b5d860daa54961e7fc07870b`。
- 实际设备为 Orin，CUDA 架构 87，运行库与驱动接口版本均为 13020。

已复核两份比较 summary 的 SHA256、对应 run/metrics/manifest 哈希、分数差值及冻结的核心源码。原始证据位于 `outputs/trt_fp16_20261019/{pulled,scores,performance_gate}/`；元数据、engine 构建证据和源码快照独立保存在 `outputs/trt_fp16_quality_baseline_20261019/`。完整七项指标、逐类差值和哈希见[机器可读结果](tensorrt-fp16-quality-2026-10-19.json)。

原比较报告末尾的 `No accuracy acceptance is inferred when no tolerance was requested` 是条件性通用提示。本次显式指定了 `--max-ap-delta-pp 0.1`，两份 summary 均有 `within_requested_ap_tolerance=true`、`acceptance=pass`，并生成了绑定 engine、runner、设备和源码的 `quality_gate.json`。

## 后续性能实验

质量 gate 已用于完成后续同一轮 **A→B→C→D→D→C→B→A** 四阶段实验：固定 16 张图片，每轮预热 50 次、正式 400 次，共 3200 个正式请求。见[速度、温度、实际功耗与频率报告](optimization-four-stage-2026-10-19.md)。性能后处理为 C++ `.25/.7/300`，与本次全量质量计分范围分别记录。
