# 模型结构与部署契约

## 引擎版本

两个引擎均使用静态 B4。在设备驻留输入、单 TensorRT context 和 CUDA Graph 下测模型容量，AP50–95 取 DET-val 全量结果。

| 引擎 | 模型容量（图/s） | AP50–95（%） | 运行库与用途 |
|---|---:|---:|---|
| `m8_m2unary_l5` | 60.019570 | 28.120879 | 13 个库，全局选定基线 |
| attention transpose/QDQ | 61.095431 | 28.120879 | 15 个库，质量与正式性能通过，用于 V019–V021 及 D005–D008 的视频实验 |

基线在 2026-10-31 被选用，两轮合并容量超过 60 图/s，严格配对与尾延迟门槛未全部通过。attention 在模型索引中仍为 `selected=false`。[选用索引](results/modelopt-current-selected-reference.json) · [基线复测](results/modelopt-next60-retest-2026-10-31.json) · [attention 结果](results/modelopt-attention-20261106.json)

部署时按 SHA256 核对引擎，并加载配套插件。基线为 `7b2058c21fa6a10af9615c96c1bad58bfba403149a572deed9965a7c91d64ab3`，attention 为 `007c6b714106adc44a939818c14e4a916136118ea8f882bd67f7d7e9c8c91d41`。[插件与版本清单](../plugins/README.md)

## 来源与转换路径

权重来源记录为 `dronefreak/visdrone-yolo26x`，revision `2daccb9375d2fce7d176f2555b7bef18ad93eac3`；`best.pt` SHA256 为 `0292dfafe94d08ba9db9cecbef482f1c0dc156e1575284cd2ba6f28547723936`。资产与许可说明见[第三方组件](../THIRD_PARTY.md)。

```text
best.pt → fuse 后的 PyTorch One-to-Many 路径 → FP32 ONNX
                                                ├→ TensorRT FP32
                                                ├→ TensorRT mixed FP16
                                                └→ ModelOpt Q/DQ + 敏感位置回退
                                                     → TensorRT + 局部融合插件
```

FP32 与 FP16 Engine 分别从同一 FP32 ONNX 构建。后续量化采用 ModelOpt 0.47.0；首版固定 256 张校准图与 Entropy 尺度，敏感度研究按固定尺度比较回退位置。详细误差来源见[量化误差传播](reports/quantization-error-propagation-2026-10-23.md)。

## 网络结构与计算口径

| 部分 | 模块 | 输出与作用 |
|---|---|---|
| Backbone | 0–10 | Conv、C3k2、SPPF、C2PSA 提取多尺度特征 |
| Neck | 11–22 | Upsample/Concat 与下采样融合；模块 16/19/22 输出三尺度特征 |
| Detect | 23 | 80×80、40×40、20×20 共 8400 个候选，One-to-Many 输出 |

固定对象的 Detect 为 `nc=11`、`reg_max=1`、`DFL=Identity`、`end2end=False`。导出与推理均按此检测头的实际输出验收。

| 结构统计（640 输入、单图） | 原始 checkpoint 对象 | fuse 后推理路径 |
|---|---:|---:|
| 参数数 | 58,833,978 | 55,646,253 |
| BatchNorm2d 数量 | 178 | 0 |
| Conv/MatMul GFLOPs | 208.018944 | 193.9728384 |

`fuse()` 折叠 Conv-BN，移除推理时不用的 One-to-One 分支。表中以 2 FLOPs/MAC 计算 Conv/MatMul 的运算量，FP32 与 FP16 均从同一张融合后的图构建。[逐模块数据](results/model-structure-2026-10-21.json)

混合量化基线有效 Conv/MatMul MAC 占比为 INT8 90.583635%、FP16 9.131294%、未知或混合 0.285071%。后续通过验证的融合沿用这一精度分配。

## 输入输出与后处理契约

| 项目 | 契约 |
|---|---|
| 输入 | `images`，FP32 NCHW，B×3×640×640 |
| 预处理 | BGR8 → 居中 letterbox（114 填充）→ RGB CHW → `/255`；缩放和取整需与参考一致 |
| 输出 | `output0`，FP32，B×15×8400；4 个 xywh 通道与 11 个类别分数 |
| 后处理 | 每候选最高分数类别、class-aware NMS、坐标还原 |
| 部署/速度参数 | conf 0.25、IoU 0.7、max_det 300 |
| 质量评测参数 | conf 0.001、IoU 0.7、最多保留 8400 候选，再按固定官方协议计分 |

早期基线为 B1。解码器读取 raw One-to-Many 输出，导出后应核对 shape、dtype 和类别顺序。

模型类别 0–10 对应 VisDrone 标注类别 1–11：pedestrian、people、bicycle、car、van、truck、tricycle、awning-tricycle、bus、motor、others。标注类别 0 为忽略区域。运行时保留 11 类，官方 DET 只评价前十类；`others` 仍按协议占用检测行预算。

## 局部融合

model.14 融合针对上采样邻近的数据搬运；attention 候选继续合并三处转置与原 INT8 Q/DQ，保留原 Half 舍入语义。attention 同轮正式容量 60.480493→61.095431 FPS（+1.016753%），四组配对都更快，原质量门槛通过。

整模型重建另有 12 处卷积 Cask 策略变化，548 张候选 RAW 与参照均非逐位相同；不能把全部速度与数值变化唯一归因于三个融合点。相同 Engine 的 Graph 与常规执行检查逐位一致。发现、局部证明、负结果和硬件依据见[CUDA 调查报告](reports/cuda-kernel-performance-analysis.md)。

## 数据划分

DET-train 用于抽取校准图片，DET-val 的 548 张图用于部署精度与敏感度分析。早期 FP32/FP16 引擎另在 DET-test-dev 的 1,610 张图上评测。视频实验使用 VID 序列产生连续负载。

原生 `best.pt` 全量质量、PT→ONNX 完整数值比较、MATLAB 运行时计分一致性仍未齐备。社区权重的训练/调参数据边界以发布者披露为限。完整验证范围见[精度验证](accuracy-validation.md)。
