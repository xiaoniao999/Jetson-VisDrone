# YOLO26x 实际模型结构分析（2026-10-21）

读取可信 best.pt，运行 PyTorch CPU 形状追踪与官方 FLOP Counter；独立检查 ONNX 并核对已有 TensorRT Inspector。未构建 Engine。

- 权重参数：58,833,978；融合推理参数：55,646,253。
- BatchNorm2d：原始 178 个、融合后 0 个。
- 原始/融合路径 Conv+MatMul：208.018944 / 193.972838 GFLOPs（2 FLOPs/MAC）。
- FLOP 口径不含激活、BN、Softmax、池化、Resize、Concat、decode 和复制，零计数不表示零开销；不以 CPU 前向耗时推断 GPU 速度。
- 旧结构交叉核对：all 24 routes, types, parameter counts and tensor shapes matched。JSON 不存在时仍可直接分析权重。
- 输入 [1,3,640,640]；11 类；三个尺度 80²+40²+20²=8400；输出 [1,15,8400]。

## 推理路径与融合

配置 yaml.end2end=True，但实际 checkpoint Detect.end2end=False，以实际对象和导出图为准。reg_max=1、DFL=Identity。
原始 Detect.forward 在 one2one 层存在时会执行两套 head，但只用 one2many 解码；fuse() 移除未使用的 one2one 分支并折叠 Conv-BN。
Ultralytics PyTorchBackend 默认也执行 fuse，因此不能据此声称旧 Python 测速浪费了一套检测头。
实际 ONNX：630 个节点、55,646,253 个初始化参数，与融合模型相同；BatchNormalization=0，one2one 节点名=0，NonMaxSuppression=0。Conv-BN 已在导出前融合，不能全部归功于 TensorRT。
Engine 使用原始 One-to-Many 输出并在 C++ 执行 class-aware NMS；FP32 I/O，内部 mixed FP16/FP32。
Inspector：334 层，Reformat=68；Conv+SiLU、残差等可见合并名称。算子变少与 Reformat 数量均不等于实测性能收益或瓶颈。
## 计算流程

Backbone 0–10：逐级 Conv 下采样，C3k2 提取特征，SPPF 串联三次池化，C2PSA 在低分辨率特征中加入注意力。
Neck 11–22：两次 Upsample+Concat 做自顶向下融合，再两次 stride-2 Conv+Concat 做自底向上融合；模块 16/19/22 向 Detect 提供三个尺度。
C3k2 以分支、内部块和 Concat 融合特征；本模型模块 22 的内部还包含 PSA 注意力。
Attention 位于 10 和 22：Q/K/V 投影 → 矩阵乘 → Softmax → 矩阵乘 → 投影，并结合位置编码和残差。

三个注意力块的输入均为 [1,384,20,20]，空间 token 数 400。其六次 MatMul 合计 0.552960 GFLOPs；QKV/投影卷积另外计入 Conv，不能只用这六次矩阵乘代表整个注意力模块成本。

## 主要分组

| 分组 | 原始参数 | 推理参数 | Conv+MatMul GFLOPs |
|---|---:|---:|---:|
| backbone | 28,847,328 | 28,823,808 | 111.084134 |
| neck | 23,705,088 | 23,687,616 | 68.842598 |
| detect | 6,281,562 | 3,134,829 | 14.046106 |

## 逐层参数、计算量和形状

| 层 | 类型 | 来自 | 推理参数 | Conv+MatMul GFLOPs | 输出形状 |
|---:|---|---|---:|---:|---|
| 0 | Conv | -1 | 2,688 | 0.530842 | [1, 96, 320, 320] |
| 1 | Conv | -1 | 166,080 | 8.493466 | [1, 192, 160, 160] |
| 2 | C3k2 | -1 | 388,416 | 19.818086 | [1, 384, 160, 160] |
| 3 | Conv | -1 | 1,327,488 | 16.986931 | [1, 384, 80, 80] |
| 4 | C3k2 | -1 | 1,550,976 | 19.818086 | [1, 768, 80, 80] |
| 5 | Conv | -1 | 5,309,184 | 16.986931 | [1, 768, 40, 40] |
| 6 | C3k2 | -1 | 5,018,112 | 16.043213 | [1, 768, 40, 40] |
| 7 | Conv | -1 | 5,309,184 | 4.246733 | [1, 768, 20, 20] |
| 8 | C3k2 | -1 | 5,018,112 | 4.010803 | [1, 768, 20, 20] |
| 9 | SPPF | -1 | 1,475,712 | 1.179648 | [1, 768, 20, 20] |
| 10 | C2PSA | -1 | 3,257,856 | 2.969395 | [1, 768, 20, 20] |
| 11 | Upsample | -1 | 0 | 0.000000 | [1, 768, 40, 40] |
| 12 | Concat | [-1, 6] | 0 | 0.000000 | [1, 1536, 40, 40] |
| 13 | C3k2 | -1 | 5,607,936 | 17.930650 | [1, 768, 40, 40] |
| 14 | Upsample | -1 | 0 | 0.000000 | [1, 768, 80, 80] |
| 15 | Concat | [-1, 4] | 0 | 0.000000 | [1, 1536, 80, 80] |
| 16 | C3k2 | -1 | 1,698,048 | 21.705523 | [1, 384, 80, 80] |
| 17 | Conv | -1 | 1,327,488 | 4.246733 | [1, 384, 40, 40] |
| 18 | Concat | [-1, 13] | 0 | 0.000000 | [1, 1152, 40, 40] |
| 19 | C3k2 | -1 | 5,313,024 | 16.986931 | [1, 768, 40, 40] |
| 20 | Conv | -1 | 5,309,184 | 4.246733 | [1, 768, 20, 20] |
| 21 | Concat | [-1, 10] | 0 | 0.000000 | [1, 1536, 20, 20] |
| 22 | C3k2 | -1 | 4,431,936 | 3.726029 | [1, 768, 20, 20] |
| 23 | Detect | [16, 19, 22] | 3,134,829 | 14.046106 | [1,15,8400] + head feature dictionaries |

## 静态候选：尚未证明为逐层运行瓶颈

- 高计算量：16 C3k2 (21,705,523,200)；2 C3k2 (19,818,086,400)；4 C3k2 (19,818,086,400)；13 C3k2 (17,930,649,600)；3 Conv (16,986,931,200)。
- 高参数量：13 C3k2 (5,607,936)；19 C3k2 (5,313,024)；5 Conv (5,309,184)；7 Conv (5,309,184)；20 Conv (5,309,184)。
- 大逻辑输出：0 Conv (39,321,600)；2 C3k2 (39,321,600)；15 Concat (39,321,600)；1 Conv (19,660,800)；4 C3k2 (19,660,800)。
- 激活字节来自 FP32 形状追踪，不能直接当作 FP16 Engine 的峰值共享内存；Concat/Resize 和 Reformat 需要板端 profile 才能判断代价。
- 已保存所有嵌套模块参数与 FLOP 归属；父模块包含子模块，禁止把层级表各行再次全部相加。

## 验证与复现

PyTorch 与 ONNX 独立 Conv/MatMul FLOPs 完全一致；ONNX checker 通过。融合前后单个零输入 decoded 输出通过 allclose(atol=1e-3, rtol=1e-4)，最大绝对差 0.01831055，并非逐位相等，此项不替代精度评估。
完整嵌套模块、逐节点和逐层文件在本地 `outputs/model_fp16_analysis_20261021/structure/`；包含资产和分析源码 SHA256。

```bash
.venv/bin/python tools/analyze_fp16_project.py structure --output outputs/model_fp16_analysis_new/structure
```

[PyTorch 官方 FLOP Counter](https://docs.pytorch.org/docs/stable/generated/torch.utils.flop_counter.FlopCounterMode.html)；[NVIDIA TensorRT 性能与融合说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html)。

[机器可读摘要](model-structure-2026-10-21.json) · [方法与后续步骤](../fp16-model-analysis.md)

![structure analysis](model_modules-2026-10-21.svg)
