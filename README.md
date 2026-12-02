# Jetson-VisDrone

我把上游 YOLO26x VisDrone 检测模型部署到一块 Jetson Orin Nano Super，目标是四路 720p 航拍视频，每路每秒交付 15 个检测结果。**项目以 Python / PyTorch FP32 为基线，单图端到端吞吐为 3.93 图/s。** 我将检测路径移植到 C++ / TensorRT，核对精度后再做量化、算子融合和四路调度。最终，优化后的引擎达到 **61.10 图/s**，自研四路视频系统热态下合计按时交付 **58.37 帧/s**。[模型来源](THIRD_PARTY.md) · [FP32 起点与分阶段计时](docs/results/optimization-four-stage-2026-10-19.json)

| 工程阶段 | 在 Orin 上实际测的工作 | 实测结果 |
|---|---|---|
| **项目基线 · FP32** | Python / PyTorch，GPU 推理。每次读入一张 JPEG，到 CPU 取得检测结果 | **3.93 图/s，254.04 ms/图** |
| **单图优化结果** | 相同 16 张图、相同起止点，换成 C++ / TensorRT 混合 FP16 和 CUDA 预处理 | **18.69 图/s，53.48 ms/图**，相对 FP32 起点 **4.75 倍** |
| **用于视频的最终引擎** | attention 转置与量化融合版，混合 INT8/FP16。四张 640×640 输入已在 GPU 上，一次推理一批 | **61.10 图/s**。548 张 DET-val 上单独测得 **AP50–95 28.12%** |
| **最终四路系统** | 同一引擎接入四路 720p 虚拟 MJPEG 源。各路按 15 Hz 采样，计入采集、解码、组批、推理与结果交付 | 热态下四路**合计按时交付 58.37 帧/s**，结果年龄 **P99 为 191.15 ms**。目标为合计 60 帧/s |

61.10 图/s 回答“输入准备好后，模型每秒能算多少张”。58.37 帧/s 回答“视频持续到达时，每秒有多少帧能按时拿到检测结果”。P99 从源帧计划释放计到结果可读，表示 99% 的已交付结果在该时长内到达。现有实验没有测 FP32 在四图一批、输入驻留 GPU、CUDA Graph 下的吞吐，因此 4.75 倍只用于同口径的单图对照。四图组批有自己的同场基线。ModelOpt 默认调优版到项目选用版为 **36.36 → 59.26 图/s（+62.95%）**。最后一次 attention 融合与它的上一版配对复测为 **60.48 → 61.10 图/s（+1.02%）**。[默认调优与项目版实测](docs/results/modelopt-autotune-default-20261107.json) · [引擎容量与精度](docs/results/modelopt-attention-20261106.json) · [四路热态测量](docs/reports/video-deepstream-native-optimization.md)

## 从模型到四路视频，工作是怎样展开的

最终视频路径沿同一份帧号记录每次交接。引擎容量从打包好的 B4 输入开始计量，整链结果年龄则从源帧计划释放时开始计量。

```mermaid
flowchart LR
    A["四路 MJPEG 源<br/>每路 24 帧/s"] --> B["V4L2 采集 · NVMM 解码<br/>发布带帧号的画面"]
    B --> C["每路按 15 Hz 取最新帧<br/>VIC 缩放 · CUDA 打包"]
    C --> D["四图一批 · TensorRT<br/>引擎单测 61.10 图/s"]
    D --> E["解码检测框 · 逐帧写入 JSONL<br/>热态按时交付 58.37 帧/s"]
```

| 阶段 | 当时要解决的问题 | 做过的工作与实验入口 |
|---|---|---|
| 1 · 建立板端参考 | 同一张航拍图，Python 和板端给出的框能否逐项对齐？254 ms 的单图请求，最值得先改哪一段？ | 固定检测头、输入像素、NMS 与计分规则。完成验证集和 test-dev 验收。将 JPEG 请求和驻留 GPU 的引擎分开计时。[FP32 精度](#怎样建立可信的-fp32-基线) · [四组单图对照](#单图加速先改哪里) |
| 2 · 恢复量化精度 | 默认 INT8 速度提高后，哪些量化边界使航拍小目标漏检？ | 固定校准图和尺度，把分类、框回归、权重、输入激活分开恢复。根据逐框误差选择混合精度方案，在独立 test-dev 上复核。[量化排查](#首版-int8-掉了-7-个多百分点误差从哪里来) |
| 3 · 提高四图一批的容量 | 四路共用一个引擎，时间花在卷积、精度转换还是特征图搬运？ | 对照执行上下文、Graph 与构建参数。沿输入打包、特征拼接、残差和 attention 修改 CUDA 实现。用硬件计数、邻接子图、整网耗时及 AP 决定取舍。[图布局](#四图组批后的执行与布局) · [CUDA 算子](#自定义-cuda-算子怎样影响完整引擎) · [默认调优对照](#完整引擎的同场对照) |
| 4 · 接入持续到达的视频 | 四路文件都能跑完，为什么持续送帧会积压，屏幕上的画面又有多旧？ | 从单路解码与填槽走到四路组批、虚拟 UVC、硬解、候选替换与错峰停供。逐帧核对采集、丢弃、交付和恢复，另做 30 分钟稳定性测试。[实时调度](#怎样把模型容量变成四路按时交付的结果) · [断流与长测](#断流后多久能恢复长时间运行会不会积压) |
| 5 · 与 DeepStream 对标 | 同板同模型下，差距来自模型执行、输入准备，还是结果交付？ | 依次对齐引擎、输入张量、硬解前端和 Graph，热态交错测量帧年龄、吞吐、CPU 与 PSS，再回到 Nsight 时间线核对原因。[热态对照](#和-deepstream-公平比较差距到底在哪里) · [代码入口](#核心工程工作与代码入口) |

模型侧的前 34 步保留了每项假设、采用或放弃的原因。视频侧按 V001–V021 与 D001–D008 编号，可以从某次失败直接追到下一轮实验。[模型优化过程图](docs/reports/optimization-process-map-2026-10-30.md) · [视频实验索引](docs/reports/video-system-experiments.md) · [D008 双系统分阶段记录](docs/reports/video-current-stage-nsight.md)

## 怎样建立可信的 FP32 基线

这个航拍模型既要检出很小的目标，也要处理密集场景。要定位小目标误差，得先确认导出前后用的是同一个检测头，输入像素和输出框也按同一规则处理。我先固定上游权重校验值与导出器版本，检查检测头，导出静态 640×640 的 FP32 ONNX。实际使用的 One-to-Many 检测头在 80×80、40×40、20×20 三个尺度上合计输出 8,400 个候选，每个候选有 4 个框坐标和 11 个类别分数。C++ 端实现等比例缩放与补边、BGR 到 RGB、分通道排列、按类 NMS 和原图坐标还原。[导出与输出检查](tools/export_visdrone.py) · [CUDA 预处理](src/cuda_image_preprocess.cu) · [C++ 检测框解码](src/yolo_postprocess.hpp)

我也按实际导出路径盘点了模型。上游 checkpoint 有约 5,883 万个参数。折叠卷积与 BatchNorm、移除推理用不到的 One-to-One 分支后，实际推理路径约 5,565 万个参数。后面统计 INT8 占比时，分母用这条路径的卷积与矩阵乘法计算量。[模型结构与计算口径](docs/model-analysis.md)

**板端输出如何与参考模型对齐。** 我在 Jetson 上导出 TensorRT 的原始输出，和 ONNX 参考共用同一份主机后处理与 VisDrone 计分实现。验证集和 test-dev 各抽 8 张先核对输入张量，最大绝对误差都为 0，再跑两个完整数据划分。模型输出 11 类，官方 DET 计分评前 10 类。精度评测保留低至 0.001 的置信度，部署测速用 0.25。这样能把推理数值变化与后处理、计分差异分开追查。[板端原始输出程序](src/trt_raw.cpp) · [计分实现与测试范围](docs/accuracy-validation.md)

| 单图部署精度，AP50–95（%） | DET-val（548 张） | DET-test-dev（1,610 张） |
|---|---:|---:|
| ONNX FP32 参考 | 28.511637 | 26.101467 |
| Jetson TensorRT FP32 | 28.511697 | 26.101465 |
| Jetson TensorRT 混合 FP16 | 28.507261 | 26.096381 |

AP50–95 是检测框在 IoU 从 0.50 到 0.95 的多个匹配门槛下得到的平均精度。在两个划分上，TensorRT FP32 和 ONNX FP32 的 AP 差都小于 0.0001 个百分点。这组数据建立了板端精度参照。上表第一行取 ONNX 的全量评测。项目开头的 Python/PyTorch 数据取请求测速，原始 PyTorch 权重的全量 AP 尚未单独计分。[ONNX 全量结果](docs/results/official-quality-2026-10-18.json) · [TensorRT FP32 验收](docs/results/tensorrt-fp32-quality-2026-10-19.json) · [混合 FP16 验收](docs/results/tensorrt-fp16-quality-2026-10-19.json)

## 单图加速先改哪里

为了决定先改哪里，我保留 FP32，分别替换推理运行时和预处理，再单独打开混合 FP16。四组配置都在同一块 Orin 上使用相同的 16 张验证图，每次请求一张。文件缓存预热后，从 JPEG 解码开始计时，到 CPU 拿到检测结果为止。按正序和逆序各测一次，每种配置共记录 800 个请求。[单图基准](docs/results/optimization-four-stage-2026-10-19.json)

| 单图检测路径 | 吞吐（图/s） | 请求均值（ms） | 板端输入功率均值（W） | CPU / GPU 均温（°C） |
|---|---:|---:|---:|---:|
| Python / PyTorch FP32 | 3.93 | 254.04 | 17.11 | 56.01 / 59.41 |
| C++ / TensorRT FP32，CPU 预处理 | 5.25 | 190.40 | 16.30 | 56.62 / 60.22 |
| C++ / TensorRT FP32，CUDA 预处理 | 5.41 | 184.70 | 16.61 | 56.58 / 60.27 |
| C++ / TensorRT 混合 FP16，CUDA 预处理 | 18.69 | 53.48 | 15.38 | 55.99 / 59.07 |

四组都用 25 W 功耗模式。正式请求期间每 100 ms 采样，四组 GPU 平均频率依次为 909、909、910、908 MHz。合并四组记录，活跃 CPU 核的时钟范围为 364–1,344 MHz，内存控制器（EMC）为 2,133–3,199 MHz。[逐轮功率、温度与时钟](docs/results/optimization-four-stage-2026-10-19.json)

预处理迁到 CUDA 后，每个请求平均省了 5.69 ms，但模型推理仍占 165.20 ms。保持 CUDA 预处理，改用混合 FP16 后，推理降到 34.89 ms，整次请求降到 53.48 ms。只比较 C++ 和 CUDA 预处理都相同的后两行，吞吐是 FP32 的 **3.45 倍**。这让我把后续精力转到模型计算，并把精度设为每次加速都要复核的指标。[分阶段计时](docs/results/optimization-stage-details-2026-10-21.csv)

**单独测引擎，确认下一步值得做量化。** 我把已准备好的固定输入交给 `trtexec`，分开跑正式轮次和逐层分析。混合 FP16 的 1,200 次单图 GPU 计算均值为 **31.85 ms**。在独立的逐层报告里，334 个执行层中，光是 88 个 CaskConvolution 就占层耗时总和的 **61.55%**。68 个格式转换层合计占 **8.78%**。我据此先降低卷积的计算精度，再查卷积之间反复发生的布局转换。[FP16 引擎分层记录](docs/results/fp16-engine-profile-2026-10-22.json)

## 首版 INT8 掉了 7 个多百分点，误差从哪里来

首轮板端实验里，混合 FP16 的 AP 是 28.51%，默认 INT8 只剩 **21.32%**。我冻结 256 张训练集校准图和原有量化尺度，每次只把指定的一组量化边界恢复为高精度。先在主机用全部 548 张验证图筛 17 组配置，再复用这批结果追加 19 组，最后把候选放回 Jetson 验证。test-dev 留作独立评测。[固定尺度的首轮实验](docs/results/modelopt-sensitivity-2026-10-23.json) · [追加筛选与板端复核](docs/results/modelopt-conditional-precision-2026-10-23.json)

| 要排查的问题 | 怎么区分原因 | 测到的结果和下一步 |
|---|---|---|
| 是类别分数变了，还是框的位置偏了？ | 在主机分别恢复分类分支和框回归分支，对比同图、同一候选的原始输出 | 恢复回归挽回 **4.92 个百分点**，恢复分类挽回 **1.03 个百分点**。回归组 11 类分数逐元素相同，优先查定位误差。 |
| 是卷积权重还是输入激活更敏感？ | 只恢复三个尺度回归末端的权重，再单独恢复对应的输入激活 | 同一主机参考下，两种做法分别挽回 **0.03 和 4.06 个百分点**。因此在板端先验证三个输入，保留其余位置的 INT8。 |

同一个行人进入网络后只有约 5.7 像素宽。恢复回归末端输入精度后，类别分数仍为 0.529，预测框宽从 3.0 变为 5.125 像素，与标注框的 IoU 从 0.499 升到 0.873。只要定位误差让这个框跨过 IoU 门槛，计分结果就会改变。[逐候选框与中间张量分析](docs/reports/quantization-error-propagation-2026-10-23.md)

![同一行人候选框在量化和局部恢复精度后的定位对照](docs/results/quantization-box-propagation-2026-10-23.svg)

在 Jetson 上，只恢复三个尺度的回归末端输入，全验证集 AP 就回到 **25.32%**。组合敏感位置后达到 **28.08%**，按卷积和矩阵乘法的 MAC 加权，INT8 占比仍为 **90.58%**。候选还要相对同 batch 的 FP16 参照检查 AP、AP50 和逐类 AP，允许的下降分别为 0.5、1 和 2 个百分点。随后重建单图引擎，与同轮新建的 FP16 引擎对照，混合 INT8 将固定输入推理从 **30.91 降到 23.22 ms**，含 JPEG 解码的单图请求从 **48.95 降到 38.00 ms**。[误差定位](docs/reports/quantization-error-propagation-2026-10-23.md) · [重建后的应用实测](docs/results/modelopt-application-acceptance-2026-10-24.json)

**冻结候选后，再看独立数据和持续运行。** 在先前留出的 1,610 张 test-dev 上，两个混合精度候选 A、B 的 AP 比同轮新建的 FP16 分别低 **0.340 和 0.386 个百分点**。B 使用较少的高精度计算，我把它放在两段 FP16 之间连续测量，次序为 FP16 15 分钟、B 30 分钟、FP16 15 分钟。三段合计记录 **92,592 次正式请求**，严格计时区间检查全部通过。这次长测覆盖单图模型请求，后面单独测了视频采集和交付。[独立集与稳定性记录](docs/results/modelopt-heldout-stability-2026-10-24.json)

## 四图组批后的执行与布局

四路视频允许把四张图交给同一个执行上下文。我同时关注主机逐个提交 kernel 的开销、TensorRT 为各层选用的卷积策略，以及上下游张量排布不同时发生的整幅特征图搬运。我先在同一引擎上比较执行方式，再固定构建选项，最后才改具体的生产者和消费者。下表的百分比都取各行自己的同轮对照。

| 改了什么 | 板端证据 | 实验决定 |
|---|---|---|
| 执行上下文与构建策略 | 同一混合 INT8 引擎从普通提交换成 CUDA Graph，单上下文吞吐 **+2.17%**，双上下文 **−0.89%**。另将 TensorRT 可选计算策略的共享内存上限收紧到 64 KiB，单、双上下文吞吐分别下降 **16.57%、16.44%**。 | 后期以单上下文作为视频引擎的主评估配置，双上下文单列容量。保留默认共享内存上限。[Graph 与 tiling](docs/results/modelopt-layout-performance-2026-10-25.json) · [共享内存限制](docs/results/modelopt-shmem-performance-2026-10-26.json) |
| 输入量化、打包与 Concat | 合并输入量化及 CHW32 打包，双上下文整网 **+1.05%**，单上下文四组方向不一。接着分别融合两处 Concat 边界，对各自前一版，双上下文分别 **+1.21%** 和 **+1.39%**。 | 保留当轮验证的双上下文收益。后续尝试把输入打包改为每线程 16 字节写入，写入 sector 减半，warp 指令却接近翻倍，首层邻域四组全慢，沿用原版。[输入打包](docs/results/modelopt-input-pack-performance-2026-10-27.json) · [第一处拼接](docs/results/modelopt-concat-performance-2026-10-28.json) · [第二处拼接](docs/results/modelopt-concat-m1-performance-2026-10-28.json) · [线程映射复测](docs/results/modelopt-input-mapping-performance-2026-10-28.json) |
| 检测头 P3 与 FP16 布局转换 | 对 80×80 特征图专门实现通道重排，10 月 28 日完整邻域均值改善 **6.53%**，放回整网后单上下文吞吐改善 **0.41%**。另一组把四处同类 48 通道 FP16 搬运一起替换，整网单上下文 **+1.63%**。 | 用邻域实验筛掉搬运代价过高的改法，再查整网和全量 AP。重建也可能改变相邻层的计算策略，各阶段的百分比不能相加。[P3 邻域](docs/results/modelopt-p3-local-performance-2026-10-28.json) · [P3 整网](docs/results/modelopt-p3-performance-2026-10-28.json) · [四处 FP16 搬运](docs/results/modelopt-fp16-family-performance-2026-10-29.json) |

**P3 重排离板上可测的复制带宽还有多远？** 11 月 29 日用真实的四图激活（384 通道、80×80）、同一组 GPU 地址，交错测原生 cuTENSOR 重排、自研 CHW32 → HWC16 重排、顺序复制。原生与自研每次分别用 **523.76 和 210.51 µs**，有效带宽从 **37.54 提到 93.39 GB/s**。同组热缓冲顺序复制是 **95.59 GB/s**，自研达到这个参照的 **97.70%**。把两版子图接回相同的 CHW32 输入，下一层卷积沿用同一计算策略，重排加卷积的均值从 **1.12117 降到 0.81057 ms（−27.70%）**。这些数值分别描述一个重排和一个子图。上表的 0.41% 才是此前在完整引擎上测到的吞吐变化。[P3 搬运与邻域复测](docs/reports/p3-memory-layout.md)

## 自定义 CUDA 算子怎样影响完整引擎

加入这些自定义融合前，10 月 25 日的混合 INT8 引擎 B 就用相同的 B4、单上下文和 CUDA Graph 测过 **47.71 图/s**，DET-val AP 为 **28.12%**。当时 GPU 实测为 906–915 MHz，11 月 6 日 attention 正式测速为 1,003–1,016 MHz。两个日期之间的容量变化同时包含引擎和运行频率的变化。[早期引擎与时钟记录](docs/results/modelopt-layout-performance-2026-10-25.json) · [attention 正式测量索引](docs/results/modelopt-attention-20261106.json)

**逐层改写与验收。** 首层 stride-2 卷积先按空间相位重排输入和权重。我逐值核对原生 INT32 累加和量化输出，再用 Nsight Compute 看实际执行的 Tensor Core 整数矩阵指令（IMMA）。首层 IMMA 指令数少了 **60%**，完整引擎的同轮吞吐提高 **1.03%**，验证集 AP 低约 0.047 个百分点。局部指令数和整网收益的差距，决定了后续每改一组残差模块都要重建引擎，再复测吞吐、尾延迟和精度。[首层 CUDA 实现](plugins/stem_s2d/stem_s2d.cu) · [硬件计数](docs/results/modelopt-conv0-s2d-hardware-2026-10-30.json) · [完整引擎复测](docs/results/modelopt-conv0-s2d-performance-2026-10-30.json)

我把不同宽度的残差后处理按所在模块逐组融合。下面只列 B4、单上下文、普通 enqueue 下的整网吞吐，每行都是各自的四组配对。

| 融合位置 | 整网吞吐（图/s） | 同轮增幅 |
|---|---:|---:|
| model.4，4 处 96 通道残差后处理 | 52.19 → 53.35 | [+2.21%](docs/results/modelopt-model4-full-performance-2026-10-30.json) |
| model.16，4 处 96 通道残差后处理 | 53.40 → 54.55 | [+2.15%](docs/results/modelopt-model16-full-performance-2026-10-31.json) |
| model.2，4 处 48 通道残差后处理 | 54.72 → 56.89 | [+3.98%](docs/results/modelopt-model2-full-performance-2026-10-31.json) |
| model.6 / model.13，8 处 192 通道残差后处理 | 56.83 → 58.02 | [+2.10%](docs/results/modelopt-model613-full-performance-2026-10-31.json) |
| model.19，残差后处理 | 57.93 → 58.44 | [+0.89%](docs/results/modelopt-model19-graph-full-2026-10-31.json) |

在 model.19 上另做了“融合开/关 × Graph 开/关”的四种组合。保持融合不动，普通提交换成 Graph，整网又从 **58.44 提到 59.59 图/s**。后续项目选用版加入 model.8 残差与 model.2 的紧凑实现，同一版本独立复测为 **60.02 图/s**。这版达到平均容量目标，但配对和尾延迟要求未全部通过。继续合并 model.14 的 resize 与 concat，同轮 Graph 测得 **59.96 → 60.36 图/s**，尾延迟通过了复核。[model.19 四组控制](docs/results/modelopt-model19-graph-full-2026-10-31.json) · [项目选用版记录](docs/results/modelopt-next60-user-selected-reference-2026-10-31.json) · [model.14 整网复测](docs/results/modelopt-m14-20261106.json)

**model.5 的滑窗打包没有采用。** 把 3×3 卷积改写成打包加 1×1 INT8 后，卷积本体省了 0.239 ms，打包却增加 0.946 ms。关掉分析器再测，整段从 **2.987 增至 3.684 ms**。后来用 Nsight Compute 复查，原生卷积已达到同频 dense INT8 参考计算峰值的 89.45%，最终保留原生实现。[打包对照](docs/results/modelopt-conv35-pack-2026-10-31.json) · [Roofline 测量](docs/reports/model5-roofline-2026-11-05.md)

另一条路线尝试直接复用滑窗，省去中间张量。model.3 的 L1 读取量按 sector 计减少了 **5.94%**，动态 warp 指令却变为原来的 **3.04 倍**，Tensor Core 活跃率从 **84.75% 降到 30.08%**。model.5 直接计算版则有约 863 万次共享内存读冲突，改行映射后由 4.105 降到 4.032 ms，仍慢于原生 2.987 ms。为查清原生实现的余量，我限定一个 kernel 采集 Nsight Compute，同一输入做了 35 趟重放，每趟都验输出，共记录 1,618 项指标。还试过为 model.5 启用 2:4 稀疏计算，TensorRT 没选中稀疏卷积策略，这条路径实测 3.012 ms。我停在板端验证，没有投入稀疏重训练。[model.3 硬件计数](docs/results/modelopt-conv3-reuse-performance-2026-10-29.json) · [model.5 访存](docs/reports/model5-memory-2026-11-06.md) · [单核完整采集](docs/reports/model5-full-2026-11-06.md) · [稀疏卷积实测](docs/results/modelopt-conv5-sparse-2026-10-31.json)

**attention 的融合用在了视频引擎里。** 我把三处转置与后面的量化、反量化合并，首版在舍入边界出错。按原生 FP16 的顺序复现舍入后，63,488 个有限 FP16 值全部通过核对。完整引擎的同轮吞吐从 **60.48 提到 61.10 图/s**，四组配对均更快。重建引擎还改变了 12 处卷积策略，1.02% 是两版完整引擎的差值。[CUDA 实现](plugins/attention_transpose/attention_transpose.cu) · [整网对照](docs/results/modelopt-attention-20261106.json)

attention 与前一版 model.14 的 CUDA Graph 对照共测 3,200 批。主机提交一批到确认推理完成的时延 P99 从 **68.97 降到 67.70 ms**，推理进程平均 RSS 从 **796.37 降到 756.68 MiB**。后续视频使用 attention 引擎及配套的 15 个插件库。attention 版在 548 张图上的 AP50–95 为 **28.12%**，同 batch 的原生混合 FP16 引擎为 **28.53%**，差约 **0.41 个百分点**。[同 batch 精度参照](docs/results/four-stream-model-capacity-2026-10-25.json) · [同轮计时与 RSS](docs/reports/cuda-kernel-performance-analysis.md) · [插件源码与版本](plugins/README.md)

### 完整引擎的同场对照

我也检查过，让 ModelOpt 用默认策略自动搜索，能否得到相近的结果。工具发现 **215 个区域、55 种不同模式**。接入 Orin 实测后完成 **1,210 次候选方案测量**，连同参照共 **1,215 次板测**。它生成的量化/反量化（Q/DQ）候选在 548 张图上仅有 **6.21% AP、32.24 图/s**，默认流程最终回退到高精度。下表第一行把回退后的默认结果与项目选用版放在同一块板上交错测量。第二行单独比较最后一次 attention 改动。

| 同场比较 | 基线 → 项目版本 | 引擎吞吐（图/s） | 吞吐提升 | DET-val AP50–95 |
|---|---|---:|---:|---:|
| 整套混合精度与 CUDA 融合 | ModelOpt 默认自动调优（回退到高精度）→ 项目选用版 `m8_m2unary_l5` | **36.36 → 59.26** | **+62.95%** | 28.37% → 28.12% |
| 最后一次 attention 融合 | 上一版 `model.14` → attention 引擎 | **60.48 → 61.10** | **+1.02%** | 28.13% → 28.12% |

两行各是一场独立实验。每场都用驻留 GPU 的 640×640 输入、每批 4 图、单个执行上下文和 CUDA Graph，各版本交错测 4 轮，每轮 400 批。第一场默认调优最终选出的引擎，按卷积与矩阵乘法的 MAC 计，99.71% 使用 FP16。项目选用版 90.58% 使用 INT8，以约 0.24 个百分点的 AP 换得 **1.63 倍**吞吐。第二场的四组配对均由 attention 版更快。[默认调优与项目版对照](docs/results/modelopt-autotune-default-20261107.json) · [attention 与上一版对照](docs/results/modelopt-attention-20261106.json)

## 怎样把模型容量变成四路按时交付的结果

最早做四路文件回放时，每批串行准备和推理，计入末尾排空是 **42.42 帧/s**。复用输入缓冲后是 **44.30 帧/s**，让下一批准备与当前推理重叠后到了 **51.13 帧/s**。但输入结束时还有 132 帧积压。后续改用四路 24 Hz 虚拟源，每路按 15 Hz 取最新帧，分别记录窗口内按时交付的帧数，以及从源帧计划释放到结果写入 JSONL 的时间。[回放流水线对照](docs/results/video-input-overlap-2026-11-01.json)

**先用文件回放排除解码、路号和结果归属的错误。** 我从四段 VisDrone 图像序列生成带时间戳的 H.264 素材。单路试跑时，固定四槽只填一张实图，其余填灰，先确认首帧 43 个检测框与参考实现一致。扩到四路时固定路号与槽位，单独记窗口结束时的积压。进一步让预处理直接写入 pinned 输入、在模型跑下一批时处理上一批结果，含排空的吞吐升到 **55.81 帧/s**，输入窗口结束时仍积压 **64 帧**。持续到达的相机无法靠片尾排空追上进度，因此实时入口改成了按时钟取最新帧。[回放素材](docs/results/video-inputs-decode-2026-11-01.json) · [单路结果核验](docs/results/video-single-stream-2026-11-01.json) · [直接写入与结果并行](docs/results/video-pinned-results-overlap-2026-11-01.json)

### 给每帧一个身份，找出时间花在哪里

我用四个虚拟 V4L2 设备循环发送 VisDrone 画面，在测试用的 JPEG 里写入路号、帧号与计划发送时刻，顺着同一帧追到采集、解码、采样、组批和最终的 JSONL 结果。每路只有一个可替换的待处理候选，采样时取最新可用帧。准备前超过 150 ms、入模前超过 200 ms 的帧会过期，超过 300 ms 交付计为晚结果。这样能分别数清主动跳帧、负载过高而被替换的候选，以及窗口结束后才排空的结果。[仿真视频源](src/mjpeg_v4l2_sender.cpp) · [采集与路号绑定](src/realtime_uvc_source.hpp) · [候选队列](include/jetson_visdrone/realtime_candidates.hpp)

**先测系统在哪一档开始丢候选。** 固定四路各 24 帧/s 输入，每路采样频率从 12、14 升到 15 Hz，及时吞吐依次为 **47.93、55.93、56.07 帧/s**。最后一档的 7,196 个候选中有 460 个被覆盖，年龄 P99 升到 263.54 ms。改用 Graph 后，14 Hz 两组均为 55.93 帧/s。15 Hz 的同轮对照才从 55.70 升到 56.69 帧/s。Nsight Systems 的 8.035 秒窗口里，113 个完整批次各有 353 个 kernel，GPU 时间线有 **95.60%** 被 kernel 覆盖。后续又试双槽提前上传，94.6% 的 H2D 时间成功重叠，但及时吞吐只从 57.33 升到 57.77 帧/s，检测 RSS 多了约 184 MiB。因而下一步集中解决帧在队列中变旧的问题。[采样阶梯](docs/results/video-uvc-capacity-2026-11-04.json) · [Graph 对照](docs/reports/video-uvc-graph-comparison.md) · [系统轨迹](docs/reports/video-uvc-execution-trace.md) · [提前上传](docs/reports/video-h2d-overlap-comparison.md)

**取帧与并行预处理。** 用 Nsight Systems 按批次对齐 CPU 与 GPU 后，我发现 CPU 很早就锁定了四张图，准备完还要等 GPU 约 48 ms。这段时间里更新的帧已经到了。我把取帧推迟到上一批推理接近结束时，用 256 项精确查表完成归一化，让四个持久线程各准备一路图。同一构建各跑 120 秒，准备后等待从 **48.16 降到 6.22 ms**，整批 CPU 准备从 **17.74 降到 8.88 ms**。吞吐为 57.17 → 57.47 帧/s，帧年龄 P99 从 **260.42 降到 209.18 ms（−19.67%）**。[实时调度源码](src/detect_video_realtime.cpp) · [逐帧对照](docs/reports/video-latency-optimization.md)

**复制与内存复用。** 试过将主机输入直接映射给 GPU，每批省去 18.75 MiB 显式上传。这版双执行上下文的实现使检测进程 VmRSS 中位数增加 **165.83 MiB**，吞吐为 57.63 → 57.57 帧/s，保留为实验开关。后来改成让 JPEG 解码器直接写入目标 BGR 缓冲，并移除一份闲置的 pinned 输入。在这组缓冲与调度改动的对照中，检测与发送进程合计 PSS 从 **945.42 降到 932.00 MiB**（原配置 120 秒，新配置 300 秒）。[映射输入实验](docs/reports/video-zero-copy.md) · [内存复用与采样](docs/reports/video-freshness-memory.md)

四线程也做过反向验证。两线程时单路准备更快，但是四路整批的准备耗时从 **8.71 增到 11.76 ms**，P99 从 208.18 增到 212.60 ms，因此保留四线程。把 attention 引擎和匹配的 15 个运行库接入这条 CPU 输入路径后，连续 300 秒内，四路共 28,800 个源帧全部解码，窗口按时交付 17,356 个结果（**57.85 帧/s**）。这是硬解对照前，最终引擎已经能跑通视频的记录。[两线程复测](docs/reports/video-latency-followup.md) · [attention 视频验收](docs/reports/video-attention-model.md)

### 硬解如何影响帧的新鲜度和内存

保持 attention 引擎、四路素材和采样策略相同，将 CPU 解码与预处理换成 NVMM 硬解、VIC 缩放和 CUDA 输入准备。按 CPU → 硬件 → 硬件 → CPU 各跑 120 秒。两个缓冲槽轮换，上一批推理时准备下一批输入。

| 同轮测量 | CPU 输入 | 硬件输入 |
|---|---:|---:|
| 源帧计划释放到解码完成，均值（ms） | 20.81 | 4.90 |
| 四路按时交付（帧/s） | 57.83 | 59.25 |
| 结果年龄 P99（ms） | 205.19 | 190.79 |
| 检测进程 CPU（等效核） | 2.33 | 0.38 |
| 检测进程 RSS 均值（MiB） | 633.01 | 916.58 |
| 检测进程 PSS 均值（MiB） | 603.02 | 899.69 |

RSS 取检测进程实际驻留在内存的页，PSS 把共享页按比例分摊，两者均跳过每轮前 10 秒。硬解将检测 CPU 占用降低 **83.63%**，同时增加约 **297 MiB** 的检测 PSS。对两种输入路径按路号和同一个采样时刻逐一配对，发现 **14,392 次里有 5,637 次**硬解路径拿到了更新的一帧。逐个检查这 5,637 个帧号时，CPU 路径都还没有在对应采样时刻发布该帧。这个时间差解释了为什么同样按 15 Hz 采样，硬件路径能更早反映当前画面。这组测量的 P99 缩短了 **14.40 ms**。[硬件输入实现](runtime/nvmm_mjpeg.cpp) · [资源与计时](docs/results/video-hardware-input-2026-11-13.json) · [逐帧配对](docs/reports/video-hardware-input-causes.md)

硬件路径的输入准备均值其实从 8.85 增至 12.38 ms。我在两份 Nsight Systems 轨迹中对齐批次，硬件路径可配对的 44 批里，下一批的 CUDA 打包都与当前批推理发生了重叠。下图各取一段相邻批次，蓝色是模型执行，底部紫线是硬件输入的打包 kernel。另用同一份硬件输入张量核对两种传递方式，252 万个原始输出值逐位一致。NVMM 与 OpenCV 的像素仍有差异，硬件预处理后的 AP 待重测。[轨迹分析](docs/reports/video-hardware-input-causes.md) · [输入张量与原始输出核对](docs/reports/video-hardware-input.md)

![两份 Nsight Systems 轨迹中的相邻批次，显示硬件路径准备下一批输入时上一批模型仍在执行](docs/results/video-nvmm-causes-2026-11-13-timeline.png)

最后还试过预测下一次采样能否赶上本批，能赶上就多等一帧。162 次额外等待确实都拿到了更新的候选，但两组配对的 P99 一升一降，合并后从 189.50 变为 189.70 ms。我保留原来的取帧策略。[候选准入实验](docs/reports/video-candidate-admission.md)

## 和 DeepStream 公平比较，差距到底在哪里

早期版本先做了四轮不同范围的排查。DeepStream 原生配置调优后，在 15 Hz 下检测 CPU 从 0.724 降到 0.589 核，吞吐几乎持平。两边的 Nsight 轨迹都有每批 353 个模型 kernel，但 DeepStream 从推理入口到首个 kernel 平均为 48.70 ms，自研为 1.88 ms。沿时间线看，这段长等待大多与前批推理重叠。于是我固定输入张量，测自研 Graph、自研 enqueue、DeepStream 原生三种方式，分别为 **67.40、68.18、68.42 ms/批**，末批原始输出逐位相同。这样才看出，要解释交付差距，还得量两边的解码、组批和输入交接。[原生调优](docs/results/video-deepstream-tuning-2026-11-05.json) · [队列与 kernel 轨迹](docs/results/video-deepstream-latest-nsight-2026-11-05.json) · [同张量控制实验](docs/results/video-deepstream-aligned-2026-11-05.json)

用 attention 引擎初次做跨框架对照时，发现自研用 CPU 解码、DeepStream 用 VIC 预处理，框架差异和输入差异混在一起。于是下一轮先对齐硬件输入，用同一批四帧按实际槽位重排，逐值核对 4,915,200 个输入、504,000 个原始输出，以及后处理得到的 234 个检测框。随后分别测自研的普通提交与 Graph，再给 DeepStream 的原生 nvinfer 接入 SDK Graph 扩展。DeepStream 运行器在独立工程，本仓库保留自研管线及双方的数值核对和测量记录。[同帧验证与对照设计](docs/reports/video-deepstream-hardware-comparison.md)

短轨迹里每批仍执行 337 个模型 kernel，CPU 提交从 337 次变为一次 Graph 启动。正式测速使用相同的 attention 引擎、输入、采样率和交付期限。预热约 13 分钟，每隔 30 秒检查 GPU 温度，相邻两组各 60 个采样的中位数差连续两次不超过 0.25 °C 后，按自研、原生、SDK Graph 的顺序各测 60 秒，再逆序各测一次。

| 热态四路对照 | 按时交付（帧/s） | 结果年龄 P99（ms） | 检测 CPU（等效核） | 检测 RSS（MiB） | 检测 PSS（MiB） |
|---|---:|---:|---:|---:|---:|
| DeepStream 原生 enqueue | 57.67 | 196.11 | 0.592 | 891.97 | 873.33 |
| DeepStream SDK Graph | 58.80 | 195.96 | 0.442 | 967.52 | 948.42 |
| 自研 NVMM / CUDA Graph | 58.37 | 191.15 | 0.388 | 877.67 | 861.07 |

表中的 RSS、PSS 来自检测进程页表（`smaps`），先取每轮中位数，再平均两轮。六轮的 GPU 时钟采样均为 **1,020 MHz**，各轮 GPU 温度中位数在 **78.61–81.52 °C** 之间，CPU 随负载调频，各轮板端输入功率的均值为 **22.07–22.25 W**。DeepStream Graph 每秒多交付约 0.43 帧，自研路径的 P99 低约 4.81 ms。逐帧拆开后，两者从推理入口到主机拿到原始输出只差 **0.27 ms**，但 DeepStream 在取帧到输入准备完成这一段平均多用 **4.72 ms**。[热态协议](docs/reports/video-deepstream-native-optimization.md) · [各轮资源原始统计](docs/results/video-deepstream-native-optimization-2026-11-15.json) · [Nsight 分阶段分析](docs/reports/video-current-stage-nsight.md)

DeepStream 也试过直接读取硬件缓冲，省去一份 RGBA 复制。输出核对通过，逐批释放映射时的 `cuGraphicsUnregisterResource` 却要等约 **49 ms**。另一版在冷机上立即准备下一批看起来更快，按上述热态协议重测，年龄 P99 回到约 **240 ms**。因此表里列的是保留复制、按采样时机准备的 SDK Graph 方案。[两项未采用的改动](docs/reports/video-deepstream-native-optimization.md)

## 断流后多久能恢复，长时间运行会不会积压

我分别在检测侧和视频源侧注入故障。一次在检测提交前插入 240 ms 停顿，采集端仍发布了全部 576 帧。284 个检测候选中，272 个及时交付、4 个被新候选替换、8 个在入模前过期。另一轮保持四个设备句柄打开，让四路错开停供各 5 秒。每路按 12 Hz 采样，恢复后 408 个源帧全部发布，200 个候选全部及时交付，各路从计划恢复到首个新鲜结果用时 **170.07–176.51 ms**。实体摄像头拔插与设备重开仍需实机测试。[停顿下的帧去向](docs/results/video-uvc-mjpeg-2026-11-04.json) · [四路错峰停供](docs/results/video-uvc-recovery-2026-11-04.json)

另做过一轮 **30 分钟**稳定性测试，使用早期模型，每路采样 **12 Hz**。四路共发送并采集 172,800 帧，窗口内及时交付 47.996 帧/s。比较第 2–5 分钟与最后 3 分钟，检测进程 RSS 中位数为 920.16 → 918.00 MiB，发送进程为 268.73 → 280.76 MiB。最终 15 Hz 配置的小时级稳定性仍待验证。[30 分钟运行记录](docs/results/video-uvc-stability-2026-11-04.json) · [各阶段功耗与 RSS](docs/reports/resource-history-2026-11-05.md)

## 核心工程工作与代码入口

| 工程能力 | 这个项目里具体做了什么 | 代码与证据 |
|---|---|---|
| C++ / TensorRT 部署 | 导出固定检测头，校验引擎的输入输出名称、形状、类型与内存位置。复用执行上下文、CUDA stream 和缓冲区，打通预处理、推理、按类 NMS 和坐标还原。 | [TensorRT 执行器](runtime/tensorrt_executor.cpp) · [单图流程](src/detect_images.cpp) · [运行时契约测试](tests/runtime_contract_test.cpp) |
| 精度验收与误差定位 | 将板端原始输出与评测分开，逐图重放相同的后处理。先用两份完整数据集核对 FP32，再固定量化尺度，分别干预分支、权重和激活，找到小目标定位掉点的位置。 | [板端原始输出](src/trt_raw.cpp) · [VisDrone 计分实现](tools/visdrone_official_metrics.py) · [量化实验](docs/reports/quantization-error-propagation-2026-10-23.md) |
| CUDA 内核开发与性能分析 | 对布局重排、残差和 attention 融合依次做数值、单核、子图和整网检查。用 Nsight Compute 判断指令或访存是否减少，用无分析器的正式轮次决定是否采用。 | [CUDA 插件源码与构建](plugins/README.md) · [34 步模型优化记录](docs/reports/optimization-process-map-2026-10-30.md) |
| 实时视频与并发调度 | 实现独立采集、固定频率采样、候选替换、过期丢弃、双缓冲准备和逐帧交付。用错峰停供和恢复、长时间循环及每帧的终态记录检查边界。 | [视频入口](src/detect_video_realtime.cpp) · [准备时机控制](include/jetson_visdrone/preparation_pacer.hpp) · [V001–V021 实验](docs/reports/video-system-experiments.md) |
| 板端测量与结果复核 | 两次早期测量分别有 85、921 个主机区间与 CUDA Event 不一致。同期缺少 RAW 读数，历史原因仍未逐条确定。后续用 `CLOCK_MONOTONIC_RAW` 复测，布局实验的 6,400 批计时区间与 Event 状态检查全部通过，同时保留温度、频率、功率和进程内存。 | [时钟与区间复核](docs/results/modelopt-layout-performance-2026-10-25.json) · [板端资源记录](docs/reports/resource-history-2026-11-05.md) · [引擎与插件清单](plugins/manifest.json) |

## 构建与运行

在装有 CUDA、TensorRT、OpenCV 和 GStreamer 开发包的 Jetson 上构建检测程序。

```bash
cmake -S . -B build-jetson -DCMAKE_BUILD_TYPE=Release \
  -DJETSON_VISDRONE_REQUIRE_DETECT=ON -DJETSON_VISDRONE_VIDEO=ON
cmake --build build-jetson -j2
```

以上配置构建 CPU 视频输入路径。复现最后的硬解路径还需 Jetson 的 NvBufSurface、VIC 和 CUDA 开发库，配置时加上 `-DJETSON_VISDRONE_NVMM=ON -DCMAKE_CUDA_ARCHITECTURES=87`，运行时选择 `--video-path nvmm`。还需准备匹配目标板的引擎、插件和输入数据。[开发与运行](docs/development.md) · [四路输入与运行参数](docs/reports/video-uvc-runbook.md#v020可选-nvmmvic-硬件输入) · [实验索引](docs/experiments/README.md)

模型来源及第三方许可见[第三方组件](THIRD_PARTY.md)。项目自有代码尚未指定开源许可证。
