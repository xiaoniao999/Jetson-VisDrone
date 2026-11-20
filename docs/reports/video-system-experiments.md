# 四路视频实验记录

测试平台为 Jetson Orin Nano Super。V001–V017 使用 `m8_m2unary_l5`、13 个插件库和固定 B4。单路和双路实验只统计有效槽位。V018 换用默认 INT8 A，V019 起使用 attention 融合引擎和 15 个库。各引擎的纯推理容量与四路视频吞吐分别计量。[模型索引](../results/modelopt-current-selected-reference.json)

## 文件回放与流水线（11 月 1 日）

从 VisDrone VID 验证集选择四个序列，用 JPG 重建源时间轴并编码为 720p H.264。回放按固定时钟释放帧，消费落后时积压，输入结束后继续处理至队列排空。下表区分输入窗口内的交付速率和计入排空的全程速率。

| 实验 | 条件 | 观察与结论 |
| --- | --- | --- |
| [V001 素材与硬解](../results/video-inputs-decode-2026-11-01.json) | 按 24 FPS 假设选帧，编码为每路 15 FPS，GStreamer 硬解至 BGR | 四路分别解出 612、290、227、219 帧，PTS 与素材清单一致。原 JPG 缺少可验证的拍摄 PTS。 |
| [V002 单路检测](../results/video-single-stream-2026-11-01.json) | 连续 290 帧，B4 只启用一槽，其他槽填灰 | 输入窗内 12.983 FPS，窗末积压 39 帧，额外排空 2.916 秒。首帧的预处理和 43 个检测框与参考实现一致。 |
| [V003 多路组批](../results/video-multi-stream-2026-11-01.json) | 双路、四路各取每路前 219 帧，固定路号与槽位 | 双路和四路窗口内分别交付 23.973、42.192 FPS，窗末分别积压 88、260 帧。四路单批准备与推理仍串行。 |
| [V004 复用与重叠](../results/video-input-overlap-2026-11-01.json) | 同轮比较串行、复用输入、下一批准备与当前推理重叠 | 含排空吞吐依次为 42.423、44.304、51.126 FPS。重叠组 218 次后续准备均与前批推理交叠，窗末积压降至 132 帧。 |
| [V005 直接写入 pinned 输入](../results/video-pinned-results-overlap-2026-11-01.json) | 在四路有限输入下依次取消 CPU 批复制、并行处理前批结果 | 三组含排空吞吐为 51.252、53.090、55.814 FPS。最终组合窗内 55.616 FPS，仍有 64 帧在窗外排空；该组合用于后续不丢帧基准。 |

## 固定采样与输入恢复（11 月 2–4 日）

实时入口持续接收每路 24 FPS 的输入，在独立采样时钟上选取最新可用帧。每路保留一个待处理候选，新候选可以覆盖旧候选。准备前 150 ms、入模前 200 ms 执行过期检查，超过 300 ms 交付记晚结果。结果年龄从源帧计划释放算到完整 JSONL 行可读；窗口吞吐只计输入窗内及时交付。计划跳帧、候选覆盖、过期和晚结果分别计数。

| 实验 | 条件与结果 |
| --- | --- |
| [V006 H.264 短测](../results/video-realtime-short-2026-11-02.json) | 四路各 336 帧，每路采样 12 Hz。正常 14 秒内解出 1,344 帧，有 664 个候选，663 个及时结果，1 个准备前过期。另一次在 GPU 提交前停顿 240 ms，180 个候选中 16 个被覆盖或过期，四路仍按计划送帧。 |
| [V007 MJPEG 接入](../results/video-uvc-mjpeg-2026-11-04.json) | 通过 V4L2 loopback 回放四路 720p MJPEG，每路 24 FPS。576 个正式源帧全部采集解码，284 个候选全部及时完成。这里模拟 UVC 输入，未覆盖实体 USB 传输。 |
| [V008 停供与恢复](../results/video-uvc-recovery-2026-11-04.json) | 四路错开停供 5 秒，保留设备句柄。恢复后首个新鲜结果耗时 170.07–176.51 ms。实体拔插后的设备重开需要独立验证。 |
| [V009 30 分钟稳定性](../results/video-uvc-stability-2026-11-04.json) | 四路 24 FPS 输入、每路 12 Hz 采样，解码 172,800 帧，窗内及时交付 86,392 份，47.996 FPS。候选覆盖、过期、晚结果均为零。该时长验证对应此采样负载。 |
| [V010 采样频率阶梯](../results/video-uvc-capacity-2026-11-04.json) | 每路采样 12、14、15 Hz，分别交付 47.933、55.933、56.067 FPS。最后一档有 460/7,196 个候选被覆盖，P99 升至 263.54 ms。 |

## 推理提交、内存与帧年龄（11 月 4–7 日）

这组实验使用同一引擎，逐项调整推理提交、内存布局和取帧时机。短时 Nsight 采集用于观察 kernel 与拷贝的重叠；表中 FPS 和交付年龄来自各自的正式运行。

| 实验 | 对照结果与选择 |
| --- | --- |
| [V011 CUDA Graph](../results/video-uvc-graph-2026-11-04.json) | 每路 14 Hz 时 enqueue 与 Graph 均为 55.933 FPS。15 Hz 时分别为 55.700、56.692 FPS，后者仍损失 385 个候选。 |
| [V012 执行轨迹](../results/video-uvc-trace-2026-11-04.json) | 8.035 秒采集窗口内，113 个完整批次各含 353 个 kernel，kernel 活动覆盖 95.604%。JPEG 解码约占 1.84 个 CPU 核，同时 GPU 执行接近饱和。[时间线解读](video-uvc-execution-trace.md) |
| [V013 提前传输下一批输入](../results/video-h2d-overlap-2026-11-04.json) | 约 94.6% 的 H2D 时间与前一批 kernel 重叠。串行和重叠分别为 57.333、57.767 FPS，双槽增加约 184 MiB 检测进程 RSS。后续延迟基线保留单槽串行传输。[对照详情](video-h2d-overlap-comparison.md) |
| [V014 推迟取帧](../results/video-latency-2026-11-05.json) | 按推理节奏取候选，结合查表预处理和四线程准备。与同一构建的串行基线相比，平均年龄减少 50.884 ms，P99 减少 51.236 ms，吞吐差 0.300 FPS。收益集中在准备与排队。[延迟分解](video-latency-optimization.md) |
| [V015 两线程对照](../results/video-latency-followup-2026-11-05.json) | 两线程缩短单槽处理，却把整批准备由 8.711 拉长至 11.757 ms。四线程和两线程的 P99 分别为 208.182、212.598 ms，保留四线程。 |
| [V016 映射内存](../results/video-zero-copy-2026-11-05.json) | 零拷贝消除了显式输入 H2D；与单 context 串行路径相比，57.567 对 57.633 FPS，检测进程 VmRSS 升至约 1,089 MiB。保留为可选路径。[映射输入对照](video-zero-copy.md) |
| [V017 采样感知取批与内存复用](../results/video-freshness-memory-2026-11-06.json) | 采样临近时等待实际通知，复用 JPEG 和输入缓冲。原路径 120 秒、新路径 300 秒分别为 56.567、56.587 FPS，P99 从 210.560 降至 207.354 ms，发送与检测进程合计 PSS 从 945.418 降至 932.003 MiB。采用 sample-aware/compact。[计时与内存记录](video-freshness-memory.md) |

## 模型切换与硬件输入（11 月 9–13 日）

| 实验 | 条件与结果 |
| --- | --- |
| [V018 默认 INT8 A](../results/video-latest-quantized-model-2026-11-09.json) | 沿用 V017 视频路径，默认 INT8 A（`0beea288…`）运行 300 秒。55.333 FPS，P99 206.705 ms，7.735% 的候选被覆盖。[模型对照](video-latest-quantized-model.md) |
| [V019 attention 融合](../results/video-attention-model-2026-11-09.json) | 使用 attention 引擎（`007c6b71…`）及 15 个插件库。300 秒内 28,800 个源帧全部解码，窗口内交付 17,356 个及时结果，57.853 FPS，P99 205.039 ms。与 V017 的历史轮次存在温度和日期差异。[逐阶段结果](video-attention-model.md) |
| [V020 NVMM 硬件输入](../results/video-hardware-input-2026-11-13.json) | 同引擎 CPU/NVMM 以 ABBA 顺序各跑两轮 120 秒。窗口吞吐 57.833/59.250 FPS，合并 P99 为 205.187/190.786 ms，检测 CPU 为 2.332/0.382 核。检测 PSS 增加约 297 MiB。VIC 与 OpenCV 的输出像素有差异，该轮未测新路径 AP。[硬件输入与像素对照](video-hardware-input.md) |
| [V020 配对轨迹](../results/video-hardware-input-causes-2026-11-13.json) | 逐路配对相同采样时隙，约 39.17% 的时隙在硬解路径上选中了更新的源帧。对应的 5,637 次采样中，CPU 路径尚未发布该帧。44/44 个完整批次中，下一批输入打包与当前推理在 GPU 上重叠。[年龄与 CPU 归因](video-hardware-input-causes.md) |
| [V021 候选准入预测](../results/video-candidate-admission-2026-11-13.json) | 保持固定 15 Hz 采样，尝试预测下一次采样能否赶上推理截止。原/新策略分别为 59.333/59.217 FPS，P99 为 189.498/189.704 ms，两组配对的 P99 变化方向相反。保留 sample-aware，sample-ready 仅供实验。[负结果与判断依据](video-candidate-admission.md) |

## DeepStream 对照

| 实验 | 条件与结论 |
| --- | --- |
| [D001 全流程](../results/video-deepstream-comparison-2026-11-05.json) | 每路采样 15 Hz，自研/DeepStream 分别为 56.600/57.733 FPS，P99 为 260.032/249.498 ms。两边采用同一模型，前端解码、预处理与调度各异。 |
| [D002 调优](../results/video-deepstream-tuning-2026-11-05.json) | DeepStream 原版/调优版 15 Hz 正式对照中，平均吞吐为 57.925/57.967 FPS，检测 CPU 从 0.724 降至 0.589 核。VmRSS 和页表 RSS 给出不同变化，驻留占用按 smaps 单列。 |
| [D003 调度轨迹](../results/video-deepstream-latest-nsight-2026-11-05.json) | 对齐前，DeepStream 推理入口到首个 kernel 平均 48.701 ms，大多与前批推理重叠；自研为 1.879 ms。两边完整批次各执行 353 个 kernel。 |
| [D004 同输入控制](../results/video-deepstream-aligned-2026-11-05.json) | 统一送入相同 Tensor，Graph、自研 enqueue、原生接口平均为 67.399、68.182、68.422 ms/批，末次 RAW 逐位相等。全流程比较中，各自的解码与像素准备也影响结果。 |
| [D005 同 attention 模型](../results/video-deepstream-attention-2026-11-09.json) | 自研与原生各两轮 120 秒，57.750/57.933 FPS，P99 均值 205.466/197.297 ms，CPU 2.324/0.567 核。两组吞吐差小于轮间漂移。 |
| [D006 硬件输入对照](video-deepstream-hardware-comparison.md) | 自研 NVMM/Graph、自研 NVMM/enqueue、DeepStream 原生 enqueue 分别为 59.404、57.900、58.233 FPS，各两轮 120 秒。两个 enqueue 组的吞吐差小于自研组轮间差。[结构化结果](../results/video-deepstream-hardware-2026-11-15.json) |
| [D007 SDK Graph 扩展](video-deepstream-native-optimization.md) | 热态各两轮 60 秒。原生 enqueue、SDK Graph、自研 NVMM Graph 的及时吞吐分别为 57.667、58.800、58.367 FPS，合并 P99 分别为 196.107、195.960、191.149 ms。[结构化结果](../results/video-deepstream-native-optimization-2026-11-15.json) |
