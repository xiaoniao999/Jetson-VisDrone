# 模型分析：从 best.pt 到 TensorRT FP16

本文件按同一份权重的部署过程展开：**best.pt → 融合后的 PyTorch 推理路径 → FP32 ONNX → TensorRT FP32 → TensorRT 混合 FP16**。每一步回答：为什么做、模型里有什么、改变了什么、怎样验证、当前结论和下一步。

FP32 和 FP16 Engine 都从同一个 FP32 ONNX 分别构建；先讲 FP32，再用它作为精度降低的对照。模型结构证据采集于 2026-10-21，Engine 与完整质量实验来自 2026-10-19；2026-10-22 完成现有 FP16 Engine 的独立测速与逐层 Profile，没有重新导出或构建模型。

## 阅读顺序与共同边界

| 顺序 | 本阶段要回答的问题 | 主要证据与当前状态 |
|---|---|---|
| 1. best.pt | 网络怎样计算？原始对象与实际推理路径有什么区别？ | 真实权重、源码、CPU 前向、逐模块参数/FLOPs；完整 PT 精度参照待补 |
| 2. FP32 ONNX | 导出了哪些算子和检测分支？是否保留 PT 的计算语义？ | ONNX checker、shape、算子/初始化张量和 FLOPs；PT→ONNX 的完整数值/质量验证待补 |
| 3. TensorRT FP32 | TensorRT 怎样实现这张图？后端转换是否改变检测质量？ | 既有构建记录、Inspector、ONNX↔TRT FP32 全量质量对照 |
| 4. TensorRT 混合 FP16 | 哪些张量使用 Half？降低精度是否有效且可接受？ | Inspector、FP32↔FP16 全量质量、同批次性能及 10-22 独立计时/逐层实测 |
| 5. 汇总与下一步 | 哪些结论已经成立？下一个实验如何验证问题？ | 转换对照表、证据目录与优化优先级 |

比较固定 batch=1、640×640、11 类、raw One-to-Many 和外部 class-aware NMS。数值验证尽量复用完全相同的预处理输入张量；部署接口见[附录中的契约](#附录-c部署契约)。同一图片不等于相同输入，像素和插值差异须先排除。

完整精度评测使用 conf=.001、IoU=.7、候选上限 8400；部署回归和速度测试使用 .25/.7/300，两者分别记录。详细 AP/逐类差值集中在[精度文档](accuracy-validation.md)，全部延迟、内存、利用率、温度、实际功耗和频率集中在[性能文档](performance-optimization.md)。本文件解释结构变化和验证关系。

## 1. best.pt

### 1.1 为什么分析

先确定真正使用的权重、检测分支、特征图与计算量，避免把文件名、模型卡或 YAML 配置当成实际执行行为。已有 `model_structure.json` 只用于交叉检查，分析仍从可信 checkpoint 和真实源码出发。

### 1.2 文件与工具

权重为仓库同级 `visdrone-assets/models/yolo26x-visdrone/best.pt`，SHA256 为 `0292dfafe94d08ba9db9cecbef482f1c0dc156e1575284cd2ba6f28547723936`。来源与类别映射见附录；当前权重身份以这个哈希为准。

[analyze_fp16_project.py](../tools/analyze_fp16_project.py) 校验身份后，用 Ultralytics 8.4.163 加载并执行 `.float().eval()`；通过 PyTorch CPU hooks 记录形状，用官方 FlopCounterMode 计数，再检查 `.fuse()` 后的推理对象。分析环境是 Python 3.12.14、PyTorch 2.14.0+cpu、4 线程。CPU 前向用于结构计数，其耗时不能作为 Jetson 性能。

`.pt` 是 checkpoint 格式，文件扩展名本身不规定运行精度；这里明确用 FP32 做结构与融合检查。已有 Python/PyTorch FP32 速度基线属于另一次板端实验。

### 1.3 模型中有什么

Backbone 0–10 逐级下采样：Conv 调整空间/通道，C3k2 通过分支和内部块融合特征，SPPF 串联三次池化，C2PSA 加入注意力。Neck 11–22 做两次 Upsample+Concat 的自顶向下融合，再做两次 stride-2 Conv+Concat 的自底向上融合，输出模块 16/19/22 的三尺度特征。

模块 10 的 C2PSA 以及模块 22 的 C3k2 内部都有 PSA 注意力。三个 Attention 输入均为 [1,384,20,20]，有 400 个空间 token；Q/K/V 投影、两次矩阵乘和 Softmax、位置编码、投影与残差共同完成计算。六次 MatMul 合计 0.552960 GFLOPs，QKV/投影卷积另计，不能把这六次矩阵乘代表整个注意力成本。

```mermaid
flowchart LR
    I["1×3×640×640"] --> B["Backbone 0–10"]
    B --> N["Neck 11–22"]
    N --> P3["16: 384×80×80"]
    N --> P4["19: 768×40×40"]
    N --> P5["22: 768×20×20; includes PSA"]
    P3 --> D["Detect 23: One-to-Many"]
    P4 --> D
    P5 --> D
    D --> O["1×15×8400"]
    O --> M["External class-aware NMS"]
```

下面是**融合推理路径**的参数与 Conv/MatMul 计算量；融合前后的差异在下一小节解释。逐模块表的“输入来自”描述前驱路由，完整输入/输出形状保存在机器可读结果中。

| 分组 | 推理参数 | Conv/MatMul GFLOPs |
|---|---:|---:|
| backbone | 28,823,808 | 111.084134 |
| neck | 23,687,616 | 68.842598 |
| detect | 3,134,829 | 14.046106 |

| 模块 | 类型 | 输入来自 | 推理参数 | Conv/MatMul GFLOPs | 输出 shape |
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
| 23 | Detect | [16, 19, 22] | 3,134,829 | 14.046106 | [1,15,8400] + 内部特征字典 |

Detect 的实际对象为 `nc=11`、`reg_max=1`、`DFL=Identity`、`end2end=False`。三尺度空间位置数为 80²+40²+20²=8400，4 个 xywh 通道加 11 个类别分数，形成 decoded 输出 `[1,15,8400]`；后处理在模型外执行。

FLOP 口径为 2 FLOPs/MAC、不含 bias，只统计 Conv 与 bmm/MatMul。激活、BN、Softmax、池化、Resize、Concat、解码和复制未计入，表中零计数不代表没有运行或访存成本。

### 1.4 为推理做了什么处理

| 项目 | 原始 checkpoint 对象 | fuse 后的推理路径 |
|---|---:|---:|
| 参数 | 58,833,978 | 55,646,253 |
| BatchNorm2d 模块 | 178 | 0 |
| Conv/MatMul GFLOPs | 208.018944 | 193.9728384 |
| One-to-One 分支 | 保留且原始 forward 会执行 | 已删除 |
| 实际检测输出 | One-to-Many 解码 | One-to-Many 解码 |

实际源码中，原始 forward 在 one2one 层存在时会执行两套 head，但此 checkpoint 仅选择 one2many 解码；`fuse()` 删除不用的 One-to-One 分支并折叠 Conv-BN。BN 折叠把推理时固定的均值、方差与缩放合并进卷积权重和偏置，省去独立 BN 计算。

YAML 中 `end2end=True`，实际加载对象却是 `Detect.end2end=False`，因此以真实对象和输出为准。Ultralytics PyTorchBackend 默认同样执行 fuse，不能由原始对象的双分支推断旧 Python 测速执行了多余检测头。

**这里的参数减少与计算路径变化已经发生在 PT 推理准备/导出阶段，不能计为 FP16 的优化收益。**

### 1.5 和谁比较，已经验证了什么

融合前后使用同一个零输入张量比较 decoded 输出，`allclose(atol=1e-3, rtol=1e-4)` 通过，最大绝对差 0.01831055、平均绝对差约 0.00005773。allclose 同时使用绝对和相对容差，这不是逐位一致，也不替代真实图片或全量精度验收。

旧结构文件的 24 个顶层模块路由、类型、参数量和形状全部交叉核对一致。PT 融合路径与 ONNX 的独立 Conv/MatMul 计数也相同；此项证明静态计数一致，不代表已证明所有数值输出一致。

### 1.6 发现的问题与下一步

高 Conv/MatMul 计算量候选包括模块 16 C3k2（21.706 GFLOPs）、2/4 C3k2（各 19.818）和 13 C3k2（17.931）；参数最多的是模块 13（5,607,936）。模块 0、2、15 的逻辑 FP32 输出各为 39,321,600 字节。它们是后续 profile 候选，尚不能认定为真实运行瓶颈或峰值内存。

下一项正确性工作：固定融合后的 raw One-to-Many PT 路径，读取与 ONNX 完全相同的真实输入张量，比较原始坐标/类别分数和共享 NMS 后的检测；再用相同图片清单、GT、预处理及评测协议建立完整 PT 质量参照。记录误差分布、逐类 AP、Precision/Recall 和小目标/密集场景；开始前明确验收容差，不用零输入通过代替完整验证。

![逐模块计算量与参数](results/model_modules-2026-10-21.svg)

## 2. FP32 ONNX

### 2.1 为什么导出与分析

把已选定的 PyTorch 推理路径表达为可检查的算子图，作为 ONNX Runtime 参考和两个 TensorRT Engine 的共同输入。先确认导出语义，后面才能区分后端变化与精度变化。

### 2.2 文件与导出配置

- 文件：`models/visdrone-yolo26x.onnx`。
- SHA256：`0fa60b36521d04ca65b6647dcb12c760f0eb0656dd8f891f41ef9cc458122847`。
- [导出契约](../models/visdrone-yolo26x.json)：Ultralytics 8.4.163、opset 17、静态 batch1/640、`dynamic=False`、`simplify=False`、`quantize=32`、`nms=None`。
- 已有导出入口：`tools/export_visdrone.py`；当前复用产物，无需重导出。

### 2.3 图中有什么

| 项目 | 实际结果 |
|---|---|
| 输入 | `images`，FP32 `[1,3,640,640]` |
| 输出 | `output0`，FP32 `[1,15,8400]` |
| 节点 | 630 |
| 初始化张量元素 | 55,646,253，与融合 PT 参数量一致 |
| 初始化张量字节数 | 222,585,012；不是运行内存峰值 |
| Conv/MatMul | 193.9728384 GFLOPs，与融合 PT 相同口径计数一致 |
| 不存在的节点 | BatchNormalization、One-to-One 命名节点、NonMaxSuppression |

| ONNX 算子 | 数量 | 在当前网络中的作用 |
|---|---:|---|
| Conv | 166 | 主干、特征融合、检测头和注意力投影 |
| Sigmoid / Mul | 148 / 153 | SiLU 展开及其他逐元素计算；Mul 不全属于 SiLU |
| Add | 42 | 残差与其他加法 |
| Concat / Split | 32 / 12 | 分支拆分、特征与输出组合 |
| MatMul / Softmax | 6 / 3 | 注意力计算 |
| MaxPool / Resize | 3 / 2 | SPPF 池化与上采样 |
| Reshape / Transpose | 15 / 6 | 张量组织 |
| Constant / Shape / Gather | 34 / 1 / 1 | 常量及形状处理 |
| Div / Slice / Sub | 2 / 2 / 2 | 解码与张量处理 |

C3k2、C2PSA、Detect 是 PyTorch 组合模块，导出后由这些基础算子表达，不能只按 ONNX 节点名称寻找同名完整模块。完整逐节点形状与计算量保存在结构结果目录。

### 2.4 相比 PT 改变了什么

Conv-BN 折叠及无用 One-to-One 分支移除已在上一阶段完成；ONNX 中没有 BN 节点与 one2one 命名节点与之吻合。当前配置没有启用额外 ONNX simplify，不把“已导出”自动表述为新获得的加速。

导出固定 raw One-to-Many。当前 Ultralytics 8.4.163 的 `nms=None` 选择该输出，`nms=False` 会选择可用的 NMS-free head；升级依赖必须重新核对参数语义。图里没有 NMS，仍需要共享的外部后处理。这里保留了与融合 PT 相同的网络计算路径，主要变化是表示和执行后端。

### 2.5 和谁比较，已经验证了什么

ONNX checker 通过，形状推断确认固定 I/O；独立算子公式得到的 Conv/MatMul FLOPs 与 PT 完全一致。ONNX 完整 val/test-dev 质量结果已经建立，并作为 TRT FP32 的参照，见[全量结果](accuracy-validation.md#onnx-fp32-与-fp16-全量结果)。

当前记录尚未补齐融合 PT↔ONNX 在真实图片和完整数据集上的直接数值/精度对照。因此不能把后续 ONNX↔TensorRT 对照通过，反推为 PT→ONNX 已完成全部验收。

### 2.6 发现的问题与下一步

导出图的结构契约已经明确；剩余问题是补齐上一小节的 PT 参考。比较时先确认相同输入、相同检测分支和 raw 输出有限值，再分别检查坐标、类别分数、NMS 临界值变化及最终指标。

下一模型阶段复用同一 ONNX 检查既有 TRT FP32：确认来源哈希、I/O 与质量对照，分析 TensorRT 对这张图采用了哪些实现，不重新进行已完成的导出。

## 3. TensorRT FP32 Engine

### 3.1 为什么先检查 FP32

先用 FP32 构建配置观察 TensorRT 的图优化、算子实现和输出质量，再在相同 ONNX 基础上比较 FP16，便于追溯误差和性能变化。应用语言、预处理及后处理的变化应单独列出。

### 3.2 Engine 身份与已有构建配置

- 板端文件：`/home/zhang/Jetson-VisDrone/outputs/trt_quality_20261019_v2/engine/model.engine`。
- SHA256：`3512fe707a55ef11f918a43f50cf6a41753e2c0c8e8f03e1d52ce8b096d53374`。
- ONNX 来源：与第 2 节相同，哈希一致。
- 构建 profile：`fp32_io_no_tf32`；历史命令使用 `--noTF32 --profilingVerbosity=detailed`，没有 `--fp16`，使用 `--skipInference` 保存 Engine 和层图。
- 历史设备：Orin、计算能力 8.7；CUDA runtime/driver 接口版本均记录为 13020。

本地 `outputs/pipeline_20261019_abcd/engines/fp32/` 保存 `engine.json`、`command.json`、`build.log` 和 `layers.json`；[公开质量记录](results/tensorrt-fp32-quality-2026-10-19.json)也保存身份、配置、Inspector 摘要及结果。Engine 二进制在板端，本机没有 TensorRT；读取历史记录不等于重新验证当前板端兼容性。

### 3.3 Engine 中有什么

固定输入 `images [1,3,640,640]` 与 raw 输出 `output0 [1,15,8400]`，I/O 均为 FP32，外部 NMS 保持不变。Inspector 有 **601 个层条目**、张量格式 Float **1261 次出现**。

层类型包括 CaskConvolution 87、CaskGemmConvolution 65、PointWiseV2 153、NoOp 183、Reformat 83，以及 pooling、gemm、Resize、kgen 等。层记录还包含输入输出形状、格式和部分 tactic 信息；这表示 TensorRT 的执行表示，与 PT 顶层模块和 ONNX 节点不是同一种计数单位。

### 3.4 相比 ONNX 做了什么优化

实际层名能看到注意力投影卷积与残差 Add 的合并，例如 `/model.10/m/m.0/attn/proj/conv/Conv + /model.10/m/m.0/Add`。Inspector 同时记录卷积 tactic、逐元素层及格式转换；这些说明 TensorRT 选择了具体执行实现。

630 个 ONNX 节点变为 601 个 Engine 条目，不能按差值计算 FLOPs 节省或加速比例。BN 已在 PT/ONNX 前处理阶段折叠，不能再次计为 TensorRT 新完成的收益。Float 格式统计和禁用 TF32 是可验证配置；Inspector 未逐层报告所有计算精度，不能由此断言每个融合指令和累加器的精度。

### 3.5 和谁比较，已经验证了什么

与 ONNX 对照的完整 val 548 张、test-dev 1610 张已通过同协议评测。AP50–95 差值为 **+0.000060 / −0.000001 个百分点**，满足本项目明确选择的绝对 AP 差≤0.1 个百分点检查线；这条检查线是工程约定，不是 VisDrone 官方标准。

FP32 每个划分的 8 图 smoke 中，实际输入最大绝对误差为 0。完整指标、输入/源码身份和逐类差值见[精度文档](accuracy-validation.md#onnx-fp32-与-fp16-全量结果)与[FP32 JSON](results/tensorrt-fp32-quality-2026-10-19.json)。通过完整指标检查不等于每个框和分数逐位相同。

已有 Python→C++/TensorRT 的性能实验同时改变后端、调用语言、后处理与内存实现，因此不能把其全部收益归因于 TensorRT 图优化；条件和结果集中在[性能演进](performance-optimization.md#python-起点与-c-部署)。

### 3.6 发现的问题与下一步

当前记录证明后端转换的完整质量差异很小，但没有这些 FP32 层的真实耗时，Reformat/NoOp 数量也不能代替运行成本。不能依据“601 层”就决定改哪一层。

下一阶段与 mixed FP16 比较时保持同一 ONNX、C++/CUDA 预处理、输入和后处理。历史同批次实验中的 C→D 正是这组精度配置对照；需要继续补充独立 Engine 计时及逐层证据，而不是从不同工作负载的历史批次拼接速度提升。

## 4. TensorRT 混合 FP16 Engine

### 4.1 为什么分析现有 FP16

现有Engine已完成构建和全量质量检查，关键基线与一次逐层Profile也已完成。后续ModelOpt首版完成主机CUDA校准、Q/DQ导出与Jetson原生构建，首版val精度失败；条件敏感度研究随后得到两版原生val通过的候选，且同轮纯推理和独立Profile通过审计，完整应用计时仍未通过。后文分别记录这些阶段，不以纯推理收益替代精度或应用验收。具体优化按证据选择，每次改变一个主要因素。

### 4.2 Engine 身份与已有构建配置

- 板端文件：`/home/zhang/Jetson-VisDrone/outputs/trt_fp16_20261019/engine/model.engine`。
- SHA256：`561dc85a3f279875dcf8751236ed4c09bebba2f6b5d860daa54961e7fc07870b`。
- ONNX、历史设备和 trtexec 二进制身份与 FP32 构建记录匹配。
- 构建 profile：`fp16_mixed_fp32_io_no_tf32`；在原配置基础上允许 `--fp16`，固定 `--inputIOFormats=fp32:chw --outputIOFormats=fp32:chw` 并禁用 TF32。

本地证据为 `outputs/pipeline_20261019_abcd/engines/fp16/`，公开身份与质量摘要见[FP16 JSON](results/tensorrt-fp16-quality-2026-10-19.json)。这是允许 FP16 并保留 FP32 路径的混合 Engine；本机只检查已有 Inspector，没有加载或重建 Engine。

### 4.3 Engine 中有什么

输入与完整输出仍为 FP32 `[1,3,640,640]` 和 `[1,15,8400]`，内部有 Half 与 Float 张量。Inspector 的 **334 个条目**中，Half 格式出现 **676 次**，Float **51 次**；这是输入/输出描述中的出现次数，不能当成独立张量数、层精度比例或内存总量。

| Inspector 类型 | TRT FP32 条目 | mixed FP16 条目 |
|---|---:|---:|
| CaskConvolution | 87 | 88 |
| CaskGemmConvolution | 65 | 38 |
| CaskJitConv | 0 | 26 |
| PointWiseV2 | 153 | 41 |
| Reformat | 83 | 68 |
| NoOp | 183 | 47 |
| CaskPooling | 3 | 3 |
| kgen | 15 | 12 |
| gemm | 6 | 6 |
| Resize | 2 | 2 |
| Constant | 3 | 3 |
| Shuffle | 1 | 0 |
| 合计 | 601 | 334 |

保存的 Inspector 对名为 `output0` 的层输出还记录了 `[1,11,8400]` 和 `[1,4,8400]` 两个片段，这是优化后 Concat 输出别名的表示。它们不是两个新的完整输出绑定。后续工具从实际运行日志再次检查 `output0 1x15x8400`，区分层图描述与运行时接口。

### 4.4 相比 FP32 改变了什么

第一层实际记录显示：FP32 输入先经 Reformat 变为 Half，再进入 Half 卷积；更深层可看到 Conv+SiLU、卷积+残差和部分并行分支的合并。注意力可见 gemm 与降低后的 Softmax kernel，Concat 等也可能通过别名或融合避免独立移动。

降低精度会改变可用 tactic、融合和格式布局，因此本阶段的 601→334 不是单纯“每层换成一半位宽”。网络表达的 Conv/MatMul 计算任务沿用同一 ONNX，不能把 FP16 写成 FLOPs 自动减半；Engine 文件大小、共享内存峰值和耗时也必须实测。

Half/Float 描述不能证明每个累加器或融合指令都是半精度。68 个 Reformat 的真实时间已在 10-22 独立 Profile 中汇总；卷积实现合计耗时更高。具体时间和资源见性能文档，实际拷贝与 kernel 时间线仍未取得，不能仅由格式转换数量推断瓶颈。

### 4.5 和谁比较，已经验证了什么

与 TRT FP32 完整质量对照已经通过：val/test-dev 的 AP50–95 变化分别为 **−0.004436 / −0.005084 个百分点**，在同一项目检查线内。逐类 AP/AR、AP50 与 AP75 仍有变化，不能概括为所有指标完全不变；原生 PT 的全量精度参照尚未完成。

同批次 C++/TensorRT FP32/CUDA 与 mixed FP16/CUDA 性能对照也已完成。正式延迟、长尾、资源监控、温度/功耗/频率和测试限制统一见[四阶段性能对照](performance-optimization.md#加入-mixed-fp16-的同批次四阶段2026-10-19)。旧 FP16 质量 JSON 中的 `performance_pending` 是当时状态，后续测速以独立性能结果为准，保留原 JSON。

应用里的 CUDA-event 推理区间与 10-22 独立 trtexec/逐层 Profile 均已测。新批次复用同一 accepted Engine，固定真实输入与 FP32 I/O；三轮正式计时、独立逐层实测、资源和进程 RSS 已通过审计，并保留 Engine/context 的分配日志。独立微基准与应用请求边界不同，不能拼接计算一次新的优化收益；长时稳定性仍待验证。

### 4.6 发现的问题与下一步

10-22 的[独立实测](performance-optimization.md#fp16-独立测速与逐层结果2026-10-22)补齐了此前缺失的证据：

1. 三轮正式计时与一次独立逐层 Profile 通过，现有 Engine/输入/质量 gate 身份一致；监控、进程 RSS 和测量边界完整。
2. 卷积家族是主要时间来源；模块归属中 model.2 C3k2 居首，其次是 model.16 C3k2，再到 model.23 Detect。单个融合层以 model.5、model.3 的 Conv+SiLU 最突出，说明模块整体排名与单层排名需要分开。
3. 334 个 Profile 条目均能匹配 Inspector，但 12 个 kgen 条目缺少可直接还原的 PT 模块归属，保留为 unattributed；不将其随意归给某个注意力模块。
4. 当前范围已足以提出首版 INT8 PTQ 对照。先核对实际量化支持并冻结校准与对照条件，不以完整 Nsight、全部 Reformat 消除或所有 FP16 优化为前置要求；量化敏感性另按输出误差与质量分析。

原始目录为 `outputs/fp16_profile_20261022_142237_depsfix/measurement/`，已生成 `PROFILE_COMPLETE.txt`；副本独立审计重算结果与原文件一致。首次导入失败的旧批次单独保留。新性能证据不替代原生 PT 全量质量参照。

2026-10-23 用户明确下一路线采用 NVIDIA ModelOpt，并以 Jetson 结果为主。首选主机 RTX 2070 SUPER 的隔离工具环境对同一 accepted FP32 ONNX 做 ModelOpt CUDA 校准和显式 Q/DQ 导出，再由 Jetson 原生 TensorRT 构建与验证；维持 raw O2M 与初版 FP32 I/O，是为了隔离量化这一主要因素。离线校准不要求在目标 GPU 上执行，但张量、图变换和数值误差须核对。首版关闭 Autotune，后续如需基于速度选布局，使用目标 Orin 的计时另留候选。不能用旧 ORT 的 MinMax/仅 Conv 图代表 ModelOpt，也不把耗时层当作量化敏感层。版本、范围、Entropy、256 图及 FP16/FP32 路径的理由见[参数记录](performance-optimization.md#modelopt-路线与参数选择2026-10-23)，ModelOpt 256 图 CUDA 校准与 Jetson 原生 Engine 已完成：Q/DQ 图为 1358 节点，含 363 个 Q 和 363 个 DQ；166 组 Conv 权重检查为按输出通道的有符号 INT8。Orin Inspector 有 169 个含 INT8 计算格式的条目（165 CaskConvolution、1 CaskJitConv、3 gemm），不是所有融合指令或累加器均已证明为 INT8。四图输入均与冻结参照 max_abs=0，输出形状和有限性通过；完整 val AP 已从 FP16 的28.507261%降到21.320954%，首版精度失败；同板纯推理审计通过，应用计时审计失败待查。结果见[本轮JSON](results/modelopt-int8-first-comparison-2026-10-23.json)，不以可加载或纯推理变快代替部署验收。

用户随后确认敏感度与误差传播研究，已完成[专题分析](reports/quantization-error-propagation-2026-10-23.md)：固定ModelOpt首版尺度的主机干预显示框回归激活比末端权重更敏感；Jetson只回退三个末端输入边界，仍有166个INT8计算格式条目，AP从21.320954%升至25.323985%，但仍不合格。匹配高精度控制也比原mixed FP16低0.140981pp，说明图/高精度路径变化必须独立记账。主机中间输出、原生融合Engine和post-head输出反事实是三个不同证据范围，不将Q/DQ边界或误差排序直接等同于目标GPU的瓶颈/敏感算子。

后续条件敏感度已完成：复用首轮17个对照，新增19个主机筛查和两版Orin完整val。第19组方案AP28.073212%，精简并恢复既有FP16卷积权重精度的方案AP28.082309%，两版全部质量线通过。原Conv/MatMul总96.9864192 GMAC；精确Inspector映射分别有85.475166%/90.583635% MAC具备INT8输入/权重格式，14.239764%/9.131294%具备FP16格式，六个MatMul的0.285071%保持未知/混合。分别为130/142个明确INT8 Conv，不能用剩余293/280对Q/DQ或133/145个INT8计算格式条目替代MAC比例。

精简版回退59对激活和24对权重，权重回退只针对原已转FP16的卷积，不进一步减少静态INT8 MAC资格；其余尺度/权重初始化字节不变，没有重新量化。去掉激活Q/DQ会使部分Conv以FP16处理反量化INT8权重，所以“权重仍有INT8 Q/DQ”不代表卷积仍以INT8执行。两版同轮实测表明更多INT8的一版存在更多Reformat，并未自动更快，具体数字及完整监控见[性能主文档](performance-optimization.md)。[新JSON](results/modelopt-conditional-precision-2026-10-23.json)保存高精度计算位置、MAC、逐类质量和模型身份；[精度—计算代价图](results/modelopt-precision-budget-2026-10-23.svg)区分主机资格与原生格式。搜索不证明全局最小集合、全部指令/累加器INT8或最终部署最优。

## 5. 转换结论、优化顺序与复现

### 各次转换的验证关系

| 对照 | 主要变化 | 已有证据 | 尚需补齐 |
|---|---|---|---|
| 原始 PT → fuse PT | Conv-BN 折叠、删除不用的 O2O 分支 | 参数/分支/FLOPs 和零输入 allclose | 真实图片及完整质量参照 |
| fuse PT → FP32 ONNX | 组合模块变为基础算子图，固定部署接口 | checker、形状、参数/Conv-MatMul 计数一致 | 相同输入的直接数值比较与 PT 全量质量 |
| FP32 ONNX → TRT FP32 | TensorRT 融合、tactic、布局与执行后端 | Inspector、完整 val/test-dev 质量 | 需要时补独立 FP32 层耗时；不能由层数推定速度 |
| 同源 TRT FP32 ↔ mixed FP16 | 内部精度许可、tactic/融合/布局变化 | Inspector、完整质量、同批次 C→D 性能；FP16 独立基线/逐层与进程内存 | 按需要补 kernel 时间线、独占内存解释和长时验证，均非首版 INT8 前置 |

这里既记录已经做过的推理准备和构建优化，也保留尚未证明的假设。不能把同一项 BN 融合在 PT、ONNX、TensorRT 三处重复计算收益，也不能把静态候选写成已解决的瓶颈。

### 接下来具体优化什么

| 顺序 | 问题与分析证据 | 下一步措施 | 怎样验证 |
|---|---|---|---|
| 已完成 | FP16 独立计时与逐层实测已取得 | 复用现有 Engine，三轮纯推理与一次 Profile 分开采集 | 副本审计通过，原始证据保持不变，建立层和模块耗时参照 |
| 首版对照已记录 | ModelOpt 原生运行通过，val精度失败；纯推理收益通过，应用计时审计失败 | 保留候选与FP16，下一大步先诊断量化误差及应用计时异常 | 固定条件比较 FP16/INT8 精度、纯推理、端到端、内存和功耗；不预设更快 |
| 继续补齐 | PT→ONNX 的全量验证链路未闭合 | 固定融合 PT、真实输入、raw head 和共享 NMS，建立完整参照；不阻塞首版 INT8 可行性对照 | 原始输出误差、AP/逐类指标与小目标/密集场景；完成前不宣称相对 best.pt 最终验收 |
| 性能按实测选择 | 解码有开销和长尾，卷积与 Reformat 已有实测，尚无 kernel 时间线 | 根据 Profile 和 INT8 对照检查解码、布局、复制、分配或同步，每次改变一个主要因素 | 同像素/同检测结果与同条件性能复测；无收益如实记录 |
| 精度单独分析 | 量化敏感层未必是耗时层 | 若 INT8 掉点，先排除输入/head/后处理差异，再检查校准、量化尺度和逐层误差，必要时保留 FP16 路径 | 按预先约定的整体、逐类和场景指标验收，不能仅由 FP16 耗时解释精度损失 |

真实内存占用、缓冲复用与数据流实现见[性能文档的内存章节](performance-optimization.md#内存与数据流实现及验证边界)。逻辑特征图字节数不是同时存活峰值、TensorRT workspace 或实测共享内存；参数量也不能直接换算进程占用。

### 证据与复现入口

[机器可读结构结果](results/model-structure-2026-10-21.json)保存权重/ONNX/源码哈希、逐模块参数和分组 FLOPs。本地 `outputs/model_fp16_analysis_20261021/structure/` 保存完整嵌套模块、逐 ONNX 节点、逐 Engine 层 JSON/CSV；父模块包含子模块，不能将层级表全部行再相加。

[FP32 质量记录](results/tensorrt-fp32-quality-2026-10-19.json)与[FP16 质量记录](results/tensorrt-fp16-quality-2026-10-19.json)记录 Engine 身份、输入来源和完整对照；[四阶段性能结果](results/optimization-four-stage-2026-10-19.json)独立记录同批次测速。整理文档时保留这些原始证据，不改历史状态字段。

复现结构分析使用[已有本地分析命令](performance-optimization.md#复现分析与性能实验)，当前只读 Inspector，不需要重新构建。源码与方法依据包括本地固定版本 Ultralytics、[PyTorch FLOP Counter](https://docs.pytorch.org/docs/stable/generated/torch.utils.flop_counter.FlopCounterMode.html)和 [TensorRT 图融合说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html)。这些方法说明不替代当前模型的实际 profile。

## 附录 A：外部资产与来源

默认资产根目录是仓库同级 `visdrone-assets/`，可通过 `VISDRONE_ASSETS` 指定。原始数据、标注、权重与第三方代码保存在资产目录，导出模型和实验结果写入项目的 `models/` 与 `outputs/`。

- 模型仓库：`dronefreak/visdrone-yolo26x`。
- revision：`2daccb9375d2fce7d176f2555b7bef18ad93eac3`。
- 文件：`models/yolo26x-visdrone/best.pt`。
- SHA256：`0292dfafe94d08ba9db9cecbef482f1c0dc156e1575284cd2ba6f28547723936`。

上游文件清单见资产包的 `metadata/model-info.json`；数据来源、镜像与下载状态见 `metadata/dataset-sources.json` 和 `metadata/download-status.json`。原始入口是 [VisDrone 官方仓库](https://github.com/VisDrone/VisDrone-Dataset)，模型来源是 [模型仓库](https://huggingface.co/dronefreak/visdrone-yolo26x)。

`tools/inspect_visdrone_assets.py` 扫描文件数量、核对权重哈希并报告未完成的 `.part`。完整性检查与部署验收分别记录；DET 基线和 VID-val 实验可使用已下载的对应划分。

## 附录 B：类别映射

模型索引从 **0** 开始；VisDrone 原始标注类别从 **1** 开始。

| 模型索引 | 原标注类别 | 类名 |
| --- | --- | --- |
| 0 | 1 | pedestrian |
| 1 | 2 | people |
| 2 | 3 | bicycle |
| 3 | 4 | car |
| 4 | 5 | van |
| 5 | 6 | truck |
| 6 | 7 | tricycle |
| 7 | 8 | awning-tricycle |
| 8 | 9 | bus |
| 9 | 10 | motor |
| 10 | 11 | others（非官方十类目标） |

选定权重的 `model.names` 和 Detect head 均为 11 类，包含 `others`；模型卡列出 10 个目标类。运行时保留完整 11 类输出，官方十类任务的评测按协议处理 `others`。原标注类别 0 表示忽略区域，不参与模型类别索引。

DET 标注还包含 score/有效性、遮挡与截断字段。VID 使用不同的记录格式，需单独解析。评测按所选协议处理忽略区域与有效标注。

## 附录 C：部署契约

- 输入：`images`、FP32、NCHW `1×3×640×640`。
- 预处理：BGR8 → 居中 letterbox（114 填充，ties-to-even resize）→ RGB CHW → `/255`。
- 输出：`output0`、FP32、`1×15×8400`；前 4 通道是输入坐标系 xywh，后 11 通道是类别分数。
- 后处理：每候选选择最高分数类别，执行 class-aware NMS 与坐标还原。部署回归和性能测试固定 conf `0.25`、IoU `0.7`、max_det `300`；完整精度评测另行配置候选筛选参数。
- Runtime 接受固定 FP32 I/O。内部层精度与 I/O 类型分别管理；I/O 类型变化时同步调整缓冲契约。

检测入口接受上述 raw 输出布局，遇到 `1×300×6` 等 NMS-free 布局时返回契约错误。导出器固定 `ultralytics==8.4.163`：该版本以 `nms=None` 选择 raw one-to-many，`nms=False` 选择可用的 NMS-free head。导出后核对 shape、dtype 和 names metadata；升级依赖时重新验证导出参数的语义。

raw one-to-many 与 one-to-one/NMS-free 分支具有不同的推理语义，质量结果按检测 head 和评测配置分别记录。NMS-free 分支的支持需要对应 decoder；模型卡分数作为上游资料引用。

固定 checkpoint 的加载结果为 `nc=11`、`end2end=False`，参数量为 58,833,978。导出图结构、元数据与质量测试共同用于验证部署配置。

## 附录 D：数据角色与质量评测

- DET-train：后续代表性校准抽样，固定清单、哈希与随机种子。
- DET-val：部署冒烟、调试与敏感度诊断。
- DET-test-dev：有公开 GT，可作为固定最终对照。社区权重的训练/调参数据使用范围以发布者披露信息为限，评测报告记录这一来源限制。
- DET/VID-test-challenge：缺少完整公开 GT，用于推理输出和系统负载测试。
- VID：连续帧序列，用于视频负载；质量评测单独进行。

四图 bundle 包含一张 DET-val 场景、横/竖奇数尺寸派生图和空白图，用于预处理与部署回归。完整质量评测使用单独的数据清单，并与校准、诊断数据隔离。

完整精度工具保留原始标注，并标明采用官方 DET、Ultralytics/COCO-style 或明确命名的诊断协议及其差异。量化质量评测使用适当的低置信度候选设置，检查 max_det 截断，并分别报告各协议的指标。

当前 `tools/evaluate_visdrone.py` 与 `tools/score_visdrone_official.py` 使用 `visdrone-det-toolkit-0054457-python-port`，移植固定官方源码，保留重复 evalClass 权重、全部 GT 召回分母以及检测文件原行序预算。原 `visdrone-det-python-macro-v1` 仅保留为历史诊断记录，不再作为主精度基线。移植已通过独立逐行 Python 参考与边界测试，尚未完成 MATLAB 运行时数值对照。配置、版本与验证范围见 [精度与正确性验证](accuracy-validation.md)。


## 当前原生重建与结构核验（2026-10-24）

用户确认应用性能验收后，为处理当前加载警告，在新目录用原FP32 ONNX/FP16配方和冻结A/B Q/DQ/原强类型配方建立三份当前原生副本。A/B没有重新校准或改变保留精度位置，实际Inspector复核INT8/FP16 MAC仍为85.475166%/14.239764%及90.583635%/9.131294%，六个MatMul的0.285071%保留未知/混合。新旧Engine融合/策略和数值存在变化，所以当前三版重新做八图输入与548图val，全部质量线通过；AP详见[精度文档](accuracy-validation.md)，身份见[本轮JSON](results/modelopt-application-acceptance-2026-10-24.json)。

已有Profile已按输入/输出格式、维度和相邻层映射Reformat：名称中的cast_to_fp16不能替代Inspector实际数据类型，INT8→INT8也可能是布局搬运。旧Profile仍绑定旧Engine；当前新A/B已各做一份独立Profile，Reformat为151/167条；不能把旧层时间拼到新应用时延。新布局/尺度优化尚未开始，当前同轮短测与数据审计通过，完整资源条件及动态频率边界见性能文档。

## 冻结候选的test-dev确认（2026-10-24）

同一当前FP16/A/B Engine、ONNX、尺度和原生MAC预算继续保持。新增1610张test-dev确认对照全部通过原精度线；这是既有候选的验证，没有新结构、校准或融合优化。完整数字与逐类差值见[精度文档](accuracy-validation.md#冻结候选的-test-dev-对照2026-10-24)，本次有界持续运行已独立通过，完整资源和范围见性能文档；历史85条原因仍未知，没有生产修复或最终部署通过。

## 多批量副本与结构边界（2026-10-25）

用户已授权四路720p目标的第一阶段。固定batch2/4从原FP32 ONNX和已冻结A/B Q/DQ分别派生，15处保持批维度的Reshape形状常量首项1→2/4，IO为[N,3,640,640]→[N,15,8400]。中间shape注释重新推导，全部初始化参数、Q/DQ和其余计算节点逐字节核对。四项图转换保护测试通过，但不代表原生精度/性能通过。

旧batch1 Engine和研究不改写，新增六份Engine使用原生构建及逐批成员质量验收。实际Inspector格式与MAC权重已经逐份复核，结果见下文；不能由精度位置不变直接推断原生格式。当前状态见[四路阶段计划](results/four-stream-capacity-plan-2026-10-25.json)。


六份固定batch新Engine已原生构建并取回日志及Inspector；A/B在batch2/4的INT8/FP16 MAC比例分别保持85.475166%/14.239764%与90.583635%/9.131294%，另0.285071%未知/混合。FP16 batch2/4的166个Conv（99.714929% MAC）为FP16输入/权重格式，六个MatMul仍不据此推断累加器精度。全部九份Engine实际aux streams均为0；context1/2因此采用1/2条测器主stream，不把默认MaxAuxStreams=-1直接当作实际流数。设备内存需求按Engine API另记，不作为进程独占GPU峰值。完整val仅FP16 batch2越过原0.1pp等价线，A/B新批量全部通过，详见精度文档；容量已采集，921条计时异常待复核；完整资源与诊断结果见性能文档。


九份独立Profile与两份成功Nsight时间线已取得。B batch4的Reformat为173个，Profile约占27.12%，卷积类型融合层约占60.60%；这是实测融合层时间，不是由层数或MAC推断。B明确INT8 MAC仍为90.583635%，带INT8输入/权重计算的融合层时间约占49.93%，带FP16计算的约10.68%；其余包含格式转换、非计算层、未归属与混合条目，不能把时间百分比当作INT8指令比例。具体时间与全部温度/功耗/频率在性能文档及[结果JSON](results/four-stream-model-capacity-2026-10-25.json)。当前无精度位置、量化尺度或网络结构优化，也未证明某个自定义算子必要。
