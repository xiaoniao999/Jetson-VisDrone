# 性能结果与优化结论

## 测量条件

- **模型容量（图/s）**。输入已在设备内存中，用完成图数除以主机单调时钟记录的耗时。B4/C1 表示每批四图、一个 TensorRT 执行上下文。
- **实时视频吞吐（帧/s）**。只计输入观察窗口内按时交付的唯一帧结果。窗口结束后的排空、按计划跳帧、候选替换、超时和晚到结果分别计数。
- **结果年龄（ms）**。从虚拟视频源计划释放一帧计时，到检测结果可用为止。实际相机的曝光、USB 和无线传输时间需另测。
- **资源**。CPU 以等效占用核数表示。RSS、PSS 以及检测和发送进程分别统计。正式速度取未挂分析器的轮次，Nsight 轨迹用于观察调度和 GPU 执行。

模型计时使用 `CLOCK_MONOTONIC_RAW`，同时核对 CUDA Event 区间。两个早期实验分别记录了 85 和 921 个异常区间，缺少同期 RAW 时钟读数，具体成因仍无法逐条确认。[异常记录](results/four-stream-model-capacity-2026-10-25.json) · [计时复核](results/modelopt-layout-performance-2026-10-25.json)

## 模型优化演进

四组使用相同的 16 张验证图，batch 为 1，文件缓存预热后从解码计时到 CPU 端得到检测结果。每组测两轮，每轮 400 个请求。

| 阶段 | 请求吞吐 /s | 平均请求 ms |
|---|---:|---:|
| Python/PyTorch FP32 | 3.934811 | 254.043081 |
| C++/TensorRT FP32，CPU 预处理 | 5.248806 | 190.395842 |
| C++/TensorRT FP32，CUDA 预处理 | 5.413619 | 184.702350 |
| C++/TensorRT mixed FP16，CUDA 预处理 | 18.691564 | 53.484600 |

在这一单图负载下，mixed FP16 路径的请求吞吐是 Python 基线的 4.75 倍。[四阶段基准](results/optimization-four-stage-2026-10-19.json)

量化与融合阶段改测 B4/C1 离线容量。下表每行比较各自同轮的参照与候选。前三组使用 enqueue，后两组使用 CUDA Graph。

| 实验 | 同轮容量变化 FPS | 结论/证据 |
|---|---|---|
| model.16 | 53.402979→54.550458 | [完整模型结果](results/modelopt-model16-full-performance-2026-10-31.json) |
| model.2 | 54.716403→56.891761 | [完整模型结果](results/modelopt-model2-full-performance-2026-10-31.json) |
| model.6/model.13 | 56.828925→58.022064 | [完整模型结果](results/modelopt-model613-full-performance-2026-10-31.json) |
| model.14 | 59.960204→60.359810 | +0.666451%，[原质量与尾延迟门槛通过](results/modelopt-m14-20261106.json) |
| attention | 60.480493→61.095431 | +1.016753%，[四配对全快](results/modelopt-attention-20261106.json) |

全局选定的 `m8_m2unary_l5` 两轮合并容量为 60.019570 FPS，严格的配对和尾延迟要求未全部通过。attention 候选达到 61.095431 FPS，正式性能与质量通过。重建引擎同时改变了 12 处卷积 tactic，融合与策略变化对整网收益的贡献无法分开。[模型索引](results/modelopt-current-selected-reference.json)

空间复用、地址预计算和稀疏候选等尝试的局部测量与整网复测见 [CUDA 内核实验](reports/cuda-kernel-performance-analysis.md)。[ModelOpt Autotune 对照](results/modelopt-autotune-default-20261107.json)记录了未达到替换条件的配置。

## 视频流水线优化

| 实验 | 改动与结果 | 结论 |
|---|---|---|
| V005 | direct pinned 输入 + 结果重叠；有限 876 帧含排空吞吐 55.814 FPS | 末积压 64 帧，不能称持续 60 FPS |
| V009 | 虚拟输入每路 24 Hz、检测 12 Hz，连续 30 分钟 | 旧基线四路合计 47.996 FPS，[逐分钟记录](results/video-uvc-stability-2026-11-04.json) |
| V013 | 下一批 H2D 重叠；57.333→57.767 FPS，检测 RSS 中位数 926.00→1110.15 MiB | 单次短测小收益，显著内存代价 |
| V014 | 延后候选取出 + lookup + 4 workers | 同构建 P99 260.418→209.183 ms，降低 19.67%；吞吐 57.167→57.467 FPS |
| V016 | 模型输入 zero-copy | 吞吐 57.633/57.567 FPS 基本持平，检测 VmRSS 增加约 165.832 MiB；保留实验开关 |
| V017 | sample-aware + compact | 新方案 300 秒 56.587 FPS、P99 207.354 ms、两进程 PSS 932.003 MiB |
| V019 | V017 路径改用 attention Engine | 300 秒 57.853 FPS、P99 205.039 ms、两进程 PSS 852.967 MiB |
| V020 | CPU→NVMM硬解/VIC/CUDA准备，同模型ABBA | 57.833→59.250 FPS，P99 205.187→190.786 ms；检测PSS增加296.678 MiB |
| V021 | NVMM候选准入改用预测余量，新旧同二进制ABBA | 59.333→59.217 FPS，P99 189.498→189.704 ms；配对方向不一致，保留原推荐 |

V017 和 V019 在不同日期测试。V019 的 300 秒内，四路输入共解码 28,800 帧，17,996 个候选中有 632 个被更新帧替换（3.512%），过期和晚结果均为 0。首末分钟吞吐分别为 58.533 和 57.400 FPS。

对应专题：[V005](results/video-pinned-results-overlap-2026-11-01.json)、[H2D](reports/video-h2d-overlap-comparison.md)、[延迟优化](reports/video-latency-optimization.md)、[零拷贝](reports/video-zero-copy.md)、[新鲜度/内存](reports/video-freshness-memory.md)、[attention 视频](reports/video-attention-model.md)、[硬件输入](reports/video-hardware-input.md)、[候选准入负结果](reports/video-candidate-admission.md)。

## DeepStream 对照

三组对照均使用同一 attention 引擎和 15 个运行库。D005 的自研路径使用 CPU 输入，而 DeepStream 使用 VIC。D006 对齐双方硬件输入和预处理。D007 在相同输入、采样频率、期限及输出要求下，给 DeepStream 的 nvinfer 接入 SDK Graph 扩展。

| 实验 | 自研（及时结果 FPS） | DeepStream（及时结果 FPS） | 测量条件 |
|---|---|---|---|
| [D005](results/video-deepstream-attention-2026-11-09.json) | CPU 输入 57.750 | VIC 输入 57.933 | 各两轮 120 秒，吞吐差小于轮间漂移 |
| [D006](reports/video-deepstream-hardware-comparison.md) | NVMM/Graph 59.404，enqueue 57.900 | 原生 enqueue 58.233 | 各两轮 120 秒，对齐硬件输入 |
| [D007](reports/video-deepstream-native-optimization.md) | NVMM/Graph 58.367 | 原生 enqueue 57.667，SDK Graph 58.800 | 达到温度门槛后，各两轮 60 秒 |

D007 中，自研与 DeepStream SDK Graph 的结果年龄 P99 分别为 191.149 和 195.960 ms（合并两轮帧）。DeepStream 接入 Graph 后，比本轮原生 enqueue 多交付 1.133 帧/s，检测进程 PSS 增加 75.099 MiB。三个配置的测试期间 GPU 温度仍有约 2.9°C 的漂移，CPU 按负载调频。[D007 正式结果](results/video-deepstream-native-optimization-2026-11-15.json)

D008 复查了两条 Graph 路径。自研与 DeepStream 从推理入口到主机 RAW 就绪分别用时 68.110 和 67.838 ms。DeepStream 的输入准备交接平均多用 4.724 ms，交付结果的平均年龄多 5.452 ms。各阶段均值来自正式逐帧记录，kernel 和提交次数来自独立的短轨迹。[阶段分析](reports/video-current-stage-nsight.md) · [D008 计时数据](results/video-current-stage-nsight-2026-11-15.json)

视频实验使用同机虚拟四路输入。真实摄像头链路、attention 模型 1 小时与 24 小时连续运行、15 Hz 采样下的业务漏检率仍待验证。
