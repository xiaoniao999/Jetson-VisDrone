# Jetson-VisDrone

在一块 Jetson Orin Nano Super 上，让 YOLO26x 处理四路航拍视频。目标是每路每秒检测 15 帧，而且交付时画面还足够新。我从上游 VisDrone 权重出发，做了 C++ / TensorRT 推理、INT8 精度验证、自定义 CUDA 算子，以及从视频采集到检测结果交付的计时与调度。

单张图片从 JPEG 解码到返回检测结果，吞吐从最初的 **3.93 图/s 提到 18.69 图/s（4.75 倍）**。后续做四路视频时，检测端每批处理四帧。attention 引擎在输入已驻留 GPU 时达到 **61.10 图/s**，接入四路 720p 虚拟 MJPEG 源后，热态测试中每秒按时交付 **58.37 帧**。四路持续交付 60 帧/s 仍是目标。[单图基准](docs/results/optimization-four-stage-2026-10-19.json) · [引擎测速](docs/results/modelopt-attention-20261106.json) · [四路实测](docs/reports/video-deepstream-native-optimization.md)

## 从单图推理到可用的 INT8 模型

第一组实验在同一块 Orin 上用相同的 16 张验证图逐张请求（batch 1），Python 基线也使用 GPU 推理。文件缓存预热后，从 JPEG 解码开始计时，到 CPU 拿到检测结果为止。四种配置按正序和逆序各测一次，每种配置共记录 800 个请求。

| 单图检测路径 | 吞吐（图/s） | 平均请求耗时（ms） |
|---|---:|---:|
| 起点：Python / PyTorch FP32 | 3.93 | 254.04 |
| C++ / TensorRT FP32，CPU 预处理 | 5.25 | 190.40 |
| C++ / TensorRT FP32，CUDA 预处理 | 5.41 | 184.70 |
| C++ / TensorRT mixed FP16，CUDA 预处理 | 18.69 | 53.48 |

预处理迁到 CUDA 后，每个请求平均省了 5.69 ms，但模型推理仍占 165.20 ms。保持 CUDA 预处理，改用 mixed FP16 后，推理降到 34.89 ms，整次请求降到 53.48 ms。这个差距让我把后续实验重点放在模型计算上，同时跟踪精度损失。[分阶段计时](docs/results/optimization-stage-details-2026-10-21.csv)

第一次用 ModelOpt 做 INT8，Jetson 上的 AP50–95 从 **28.51% 掉到 21.32%**。我固定校准尺度，分开恢复框回归和分类分支的精度，再比较同一张图上同一个候选框。下图的行人进入网络后只有约 5.7 像素宽。恢复回归末端输入精度后，类别分数保持 0.529，预测框宽从 3.0 变成 5.125 像素，与标注框的 IoU 从 0.499 升到 0.873。

![同一行人候选框在量化和局部恢复精度后的定位对照](docs/results/quantization-box-propagation-2026-10-23.svg)

回到全部 548 张验证图，在 Jetson 上只恢复三个尺度的回归末端输入，AP 就回到 **25.32%**。进一步组合敏感位置后，混合精度方案达到 **28.08%**，按卷积和矩阵乘法的 MAC 加权，仍有 **90.58%** 使用 INT8 输入与权重格式。[误差定位](docs/reports/quantization-error-propagation-2026-10-23.md) · [混合精度对照](docs/results/modelopt-conditional-precision-2026-10-23.json)

## 自定义 CUDA 算子，哪些值得留下

| 尝试 | 实际测到了什么 | 决定 |
|---|---|---|
| 给 model.5 打包滑窗，把卷积转成 1×1 INT8 | 独立 Profile 中卷积本体省了 0.239 ms，新增打包却用了 0.946 ms。关闭分析器后，整段实测 **2.987 → 3.684 ms** | 数值核对通过，实际运行更慢，保留 TensorRT 原生卷积。[局部对照](docs/results/modelopt-conv35-pack-2026-10-31.json) |
| 把三处 attention 转置与量化、反量化合进一个 kernel | 首版用 Float 近似，在舍入边界出错。改为复现原生 Half 舍入后，63,488 个有限 Half 值通过核对。完整引擎同轮 **60.48 → 61.10 图/s**，四组配对均更快 | 采用该候选做后续视频实验。重建时另外 12 处卷积策略也有变化，1.02% 是完整引擎的收益。[CUDA 实现](plugins/attention_transpose/attention_transpose.cu) · [整网对照](docs/reports/cuda-kernel-performance-analysis.md) |

整网测速使用 batch 4、单个 TensorRT 执行上下文和 CUDA Graph。项目选用版本 `m8_m2unary_l5` 的独立复测为 **60.02 图/s**，它和 attention 候选在 DET-val 上的 AP 均为 **28.12%**。[版本与选用记录](docs/model-analysis.md)

## 四路视频的瓶颈出在哪里

四路源各以 24 Hz 发送，检测端每路按 15 Hz 取最新帧。这里关心的是源帧**计划释放到结果交付**经过多久。保持模型和采样策略相同，把 CPU 解码与预处理换成硬件解码、VIC 缩放和 CUDA 输入准备，按 CPU → 硬件 → 硬件 → CPU 顺序各跑 120 秒。

| 四路合计 | 及时交付（帧/s） | 结果年龄 P99（ms） | 检测进程 CPU（等效核） | 检测进程 PSS（MiB） |
|---|---:|---:|---:|---:|
| CPU 输入 | 57.83 | 205.19 | 2.33 | 603 |
| NVMM 硬件输入 | 59.25 | 190.79 | 0.38 | 900 |

按相同采样时刻配对，硬解路径约有 **39%** 的时刻取到了更新的源帧。这解释了为何采样仍是 15 Hz，结果却能更早反映当前画面。这组对照中，及时吞吐提高 **2.45%**，P99 缩短 **14.40 ms**，检测进程 CPU 占用下降 **83.63%**，代价是 PSS 增加约 **297 MiB**。这轮未重测硬件预处理后的 AP。[输入路径实现](runtime/nvmm_mjpeg.cpp) · [同轮测量](docs/reports/video-hardware-input.md) · [逐帧与 Nsight 分析](docs/reports/video-hardware-input-causes.md)

随后试过在组批前多等一小段时间，争取用上下一张新帧。162 次额外等待都拿到了更新的候选，但两组配对的 P99 一升一降，合并后从 189.50 变为 189.70 ms，因此保留原取帧策略。[调度实验](docs/reports/video-candidate-admission.md)

最后用相同 attention 引擎、输入、采样率和交付期限，与启用 SDK Graph 扩展的 DeepStream 路径对照。热态各两轮 60 秒，DeepStream **58.80 帧/s、P99 195.96 ms**，自研路径 **58.37 帧/s、P99 191.15 ms**。这次 DeepStream 多交付约 0.43 帧/s，自研路径的尾延迟低约 4.81 ms。[对照条件与结果](docs/reports/video-deepstream-native-optimization.md) · [逐阶段耗时](docs/reports/video-current-stage-nsight.md)

## 构建与运行

在装有 CUDA、TensorRT、OpenCV 和 GStreamer 开发包的 Jetson 上执行：

```bash
cmake -S . -B build-jetson -DCMAKE_BUILD_TYPE=Release \
  -DJETSON_VISDRONE_REQUIRE_DETECT=ON -DJETSON_VISDRONE_VIDEO=ON
cmake --build build-jetson -j2
```

运行时需准备模型 Engine、配套插件和输入数据。单图、四路视频与 Linux 主机测试命令见[开发与运行](docs/development.md)。按问题查实验条件、原始数值和未采用的方案，见[实验索引](docs/experiments/README.md)。

模型来源及第三方许可见[第三方组件](THIRD_PARTY.md)。项目自有代码尚未指定开源许可证。
