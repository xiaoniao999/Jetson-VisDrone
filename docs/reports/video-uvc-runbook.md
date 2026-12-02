# 四路 MJPEG / V4L2 接入与复现

Jetson 上用四个 v4l2loopback 设备模拟四路 720p MJPEG，分别验证接入、恢复、持续运行、延迟和硬件输入。构建与完整启动示例见[开发与运行](../development.md)，已采集的时间线可用 [Nsight Systems](video-profiling-viewer.md) 查看。

## 当前数据路径

早期 CPU 路径（V007）如下。后续实验将检测采样从每路 12 Hz 提高到 15 Hz，V020 增加 NVMM 硬件输入。

```text
原 JPG → 离线 720p JPEG（24 FPS，逐帧）
      → 四线程独立发送 + 源标记 → /dev/video10–13
      → V4L2 MMAP / DQBUF → 复制 JPEG → 立即 QBUF
      → 软件 JPEG 解码 → 独立拥有 BGR8 内存
      → 12 Hz 最新帧采样 → 150/200ms 过期 → 固定 B4/C1 → 结果
```

四路发送、四路采集/解码、采样线程及模型消费彼此分离。发送进程预载压缩 JPEG，运行时不解码/重编码；计划时刻不因推理慢而后移，发送若迟到超过下一周期或非阻塞写失败，会记录源端丢失，不补发追赶。是否受到内核写操作拖延仍以发送日志实测为准。

每路最新帧和待处理候选各一个；两个 pinned 准备缓冲及两个输出快照复用原实时策略。驱动分配四个 MMAP 缓冲，软件解码不持有这些缓冲。

## 代码职责与阅读顺序

| 文件 | 职责 |
|---|---|
| `tools/prepare_mjpeg_inputs.py` | 原 JPG 离线缩放/编码，保存逐帧来源及 SHA；不运行模型 |
| `include/jetson_visdrone/mjpeg_capture.hpp` | 压缩包、协商格式、可选仿真源标记与采集接口 |
| `runtime/mjpeg_capture.cpp` | V4L2协商/MMAP/取帧/归还，以及独立的软件 JPEG→BGR8 函数 |
| `src/mjpeg_v4l2_sender.cpp` | 四路有限24 Hz仿真发送，启动帧、固定时间网格、可配置停供/恢复与计数 |
| `src/realtime_uvc_source.hpp` | 单路采集worker，包验证/解码/发布，供帧状态与恢复序号记录 |
| `include/jetson_visdrone/capture_health.hpp` | 无可用新帧250ms判定、单次状态转移、恢复计数 |
| `include/jetson_visdrone/realtime_candidates.hpp` | 最新帧、单候选替换、组批和取消 |
| `src/detect_video_realtime.cpp` | 增加 `--uvc-stream` 输入分支，复用12 Hz、过期与固定模型执行 |
| `tools/run_video_uvc_stability.py` | 核对引擎和插件，协调发送器与检测进程，按秒记录 RSS、CPU 时间和板卡状态 |
| `tools/review_video_uvc_stability.py` | 按完整分钟核对发送、采集和结果计数，汇总年龄分位数与内存趋势 |

采集、候选替换和交付帧的原始对照见 [MJPEG 实验数据](../results/video-uvc-mjpeg-2026-11-04.json)。停供期间的丢失及恢复后的首帧、首结果时间见[恢复实验](../results/video-uvc-recovery-2026-11-04.json)。

## 时间与身份契约

- `capture_id` 是本轮应用取到压缩包的递增序号；`driver_sequence`、驱动时间戳和flags独立记录。源素材帧号不能直接等同于驱动sequence。
- 仿真发送器在 JPEG SOI 后加入 APP15 标记：路号、源帧号和计划RAW时刻；不重编码像素。仅显式 `--simulation-tags 1` 才解析并信任，限定同一Jetson上的发送/采集进程。接受的标记还须与本轮路号和源时间网格一致。
- 同一源标记重复/倒退时不再次发布；驱动错误、坏JPEG、无效标记及窗口外包各自记录。虚拟设备关闭`sustain_framerate`与`timeout`生成画面。
- `exclusive_caps=1` 的虚拟设备需要首次OUTPUT写入才公布CAPTURE。本轮先写一个 `frame_id=UINT64_MAX, source_time=0` 的启动帧，各路均被识别为 `startup_primer`，不计入144个源帧、12 Hz候选或新鲜结果。
- 本轮源到结果延迟从重建的计划RAW时刻计算，包含发送迟到；另报应用DQBUF接收时刻到结果。二者都不是真实传感器曝光到结果。
- 真机省略仿真标记，默认以应用DQBUF接收时刻作为150/200/300ms年龄起点；驱动时钟未经可靠映射不直接参与RAW相减。接收年龄不覆盖应用取帧以前的USB/驱动排队时间。
- 请求帧率与实际协商的分数帧间隔分别记录；真机默认请求30 FPS，采样仍按12 Hz单调时钟进行，不写死“每两帧取一帧”。真机30 FPS能力仍需设备实测。

驱动时间戳/flags语义依据[Linux V4L2缓冲区文档](https://docs.kernel.org/userspace-api/media/v4l/buffer.html)。虚拟设备采用[官方v4l2loopback v0.15.4](https://github.com/v4l2loopback/v4l2loopback/tree/v0.15.4)，固定提交`0f9ee86760b7f2bea174b7e3e7a1d38845da0ab4`；首次写入条件已对照该版本`vidioc_querycap`和`v4l2_loopback_write`实现。

## 实验环境与命令

V007 使用 Jetson 内核 `6.8.12-1021-tegra`、OpenCV 4.8.0 和 v4l2loopback 0.15.4。模块使用该内核的头文件编译并临时加载。四个设备为 `/dev/video10` 至 `/dev/video13`，设置 `exclusive_caps=1`、`max_buffers=4`。实际协商格式均为 MJPG、1280×720、1/24 秒、四个缓冲。每包压缩长度取 `bytesused`，`sizeimage=3686400` 为缓冲上限。

复现 V009 的 30 分钟长稳实验时，先编译 `mjpeg_v4l2_sender` 与 `detect_video_realtime`，在 Jetson 上准备上述四个 loopback 设备。按交付清单中的板端路径放好 TensorRT 引擎和插件库。以下命令从原始序列各取 288 帧，使用四路 24 Hz 输入和每路 12 Hz 检测。[开发与运行](../development.md)

```bash
python3 tools/prepare_mjpeg_inputs.py \
  --sequences /path/to/VisDrone2019-VID-val/sequences \
  --frames 288 --output /path/to/mjpeg-inputs

python3 tools/run_video_uvc_stability.py \
  --build build-jetson --delivery /path/to/RUNTIME_DELIVERY.json \
  --inputs /path/to/mjpeg-inputs --verify-artifacts \
  --run-dir outputs/uvc-first --seconds 1800 --detection-hz 12

python3 tools/review_video_uvc_stability.py outputs/uvc-first \
  --output outputs/uvc-first/review.json
```

首次运行用 `--verify-artifacts` 逐个核对板端引擎与预加载插件的 SHA-256。`outputs/uvc-first/launch.json` 保存路径、插件顺序和摘要。同一批文件再次运行时，使用新输出目录，将该参数换成 `--identity-reference outputs/uvc-first/launch.json`。更换引擎、替换库文件或迁移到另一块板时重新执行 `--verify-artifacts`。

四路实体摄像头接入使用四组 `--uvc-stream ID /dev/videoN`，省略 `--simulation-tags`。仿真发送器只写 loopback 设备。实体设备的帧率、传输排队和断线恢复需要单独测量。

## V007 正常输入与停顿

正常6秒：576个源帧全部发布，284候选全部及时交付，292帧计划未采样；t0处四个采样槽无帧，单独计数。每路窗口内70份及时结果，即11.667 FPS，合计46.667 FPS；另各1份在输入窗口结束后及时排空。完成年龄P95/P99为134.20/136.00ms。首次结果从t0起173.31–174.89ms，模型加载、5批预热和预开设备都在t0前。不能与旧H.264的不同素材/启动方式直接做优化收益对比。

240ms停顿6秒：576帧仍全部发布，284候选中272及时、4替换、8入模前过期；两空批未推理。最长新鲜结果间隔341.12ms，是故障注入的真实空窗。正常/停顿源发送最大迟到分别0.443/1.901ms，均无源端丢失与补发，采样无missed tick。

[结构化结果](../results/video-uvc-mjpeg-2026-11-04.json) · [视频实验记录](video-system-experiments.md)

## V008 四路错峰停供与恢复

唯一板端测试时长12秒，四路分别在2/2.5/3/3.5秒停止写入，各停5秒，7/7.5/8/8.5秒恢复。源保持24 Hz原始网格，停供帧不重放。原JPG扩展至各前288帧重新离线制备，因此恢复后仍对应视频原来的时刻；没有循环旧6秒素材、重置帧号或补发停供内容。

V008 使用每路 288 帧的素材。实验发送器从第 48 个源帧开始停供 120 帧，相邻两路错开 12 帧。当前长稳命令按固定频率连续供帧。

采集状态是“可用新帧”的状态，不等同设备连接状态。超过最后一次可用帧发布250ms后记starved，下一份验证/解码成功的新帧发布后才记streaming并递增`recovery_epoch`。每50ms轮询，因此不承诺恰在250ms上报；坏包、primer、重复包不会刷新状态。在可验证同机源时间的仿真中，已经超过150ms的旧包不会宣告恢复。状态变化写`capture_stateN.csv`并立即flush，采集CSV增加恢复序号；帧与源身份一直连续，不因状态切换复位。

| 路 | 恢复时刻 | 恢复→首个新鲜结果 | 恢复后完成年龄P95 / P99 | 恢复后实际发送 / 发布 | 恢复后候选 / 及时完成 |
|---|---:|---:|---:|---:|---:|
| 0 | 7.0s | 170.07ms | 132.88 / 135.05ms | 120 / 120 | 59 / 59 |
| 1 | 7.5s | 175.38ms | 133.79 / 137.17ms | 108 / 108 | 53 / 53 |
| 2 | 8.0s | 176.51ms | 136.50 / 138.23ms | 96 / 96 | 47 / 47 |
| 3 | 8.5s | 172.95ms | 136.50 / 138.81ms | 84 / 84 | 41 / 41 |

恢复首结果等待从发送端计划恢复时刻起算；报告中另有实际恢复事件/首次写入到结果，避免时间边界混淆。恢复后P95/P99是对应新源帧的计划时刻到完成结果，包含采样等待，并计入所有完成结果。输入结束后的及时排空保留，但不塞入窗口FPS分子。

全轮`1152=480计划停供+672实际发送`，672帧全部采集/解码，`672=340计划未采样+332及时结果`。恢复后408帧全部发布，200候选全部及时；额外发送失败、写出未发布、候选丢弃和晚结果均0。逐路恢复后的窗口内有效率11.60/11.56/11.50/11.43 FPS，仅有3.5–5秒观察期，不能代替完整60秒窗口验收。

整个测试期间设备句柄保持打开。停供后的恢复数据仅适用于发送暂停场景。[V008 结果](../results/video-uvc-recovery-2026-11-04.json)

## V009 持续循环与有界记录

使用 `tools/run_video_uvc_stability.py`、每路 288 帧素材和 `--seconds 1800`。素材索引取模，源帧 ID 和计划时刻持续递增。每路最多保留 64 条未终结记录，每份日志最多 3 段，每段 2 MiB。分钟指标按回调时刻归入窗口，年龄从源帧计划时刻算至结果交付。全程统计包括已经轮转删除的逐帧日志。

| 指标 | 30分钟实际结果 |
|---|---:|
| 每路播放/源身份 | 12秒片段150遍；ID 0..43199，149次边界无复位/缺口 |
| 正式发送 / 采集发布 | 172800 / 172800 |
| 计划未采样 / 候选及时完成 | 86404 / 86396 |
| 候选替换、两级过期、晚结果、源丢失 | 均0 |
| 完整输入窗口有效吞吐 | 47.995556 FPS；4份末尾及时结果另作排空 |
| 每路完整分钟有效吞吐 | 首分钟11.9667 FPS，其余29分钟12 FPS |
| 每路全程P95上界 | 134 / 135 / 137 / 140ms |
| 每路全程P99上界 | 136 / 138 / 140 / 142ms |
| 最差单分钟P99上界 / 全程最大完成年龄 | 153ms / 182.59ms |
| 未终结帧元数据 | 全路峰值12条，结束0；每路硬上限64 |
| 轮转记录 | 30份日志；实存52.98 MiB；容量上限180 MiB＋固定汇总 |

分位数来自1ms直方图，是不超过1ms量化误差的上界；源年龄包含采样等待，未删除晚结果。初始4个采样槽无帧，4份末尾排空不塞入输入窗口分子。本轮验证的是48 FPS检测负载的稳定性，不是再测模型最大吞吐。

RSS按预先约定剔除前2分钟计算趋势，比较第2–5分钟与最后3分钟：

| 进程 | RSS范围 | 前/后段中位数 | 最后10分钟 |
|---|---:|---:|---:|
| 检测 | 907.59–925.91 MiB | 920.16→918.00 MiB（−2.16） | 仍在上述带内波动 |
| 发送 | 266.87–280.76 MiB | 268.73→280.76 MiB（＋12.03） | 所有采样280.76 MiB，斜率0 |

发送端前段存在匿名RSS阶梯增长，约13分钟后形成平台；没有分配器跟踪证据，不能直接断言是缓存或泄漏。检测端没有前后段中位数上升。

[30 分钟详细结果](../results/video-uvc-stability-2026-11-04.json)

## V010：容量阶梯与阶段计时

[V010](../results/video-uvc-capacity-2026-11-04.json) 使用四路 24 Hz 循环素材，分别以 12、14、15 Hz 采样，每档 120 秒。每档使用独立采样时间网格、5 批预热、150/200/300 ms 期限及 10 ms 组批等待。阶段汇总记录在 `stage_timing.json`，直方图步长 0.25 ms，超出 500 ms 范围的分位数记为 null。

| 阶段键 | 口径/单位 |
| --- | --- |
| capture_wait | 成功接收帧的一次read调用至DQBUF返回；含等待，不是CPU忙时，超时read不累计 |
| packet_copy_requeue | DQBUF后复制JPEG并QBUF；每个正常解码源帧 |
| source_to_capture | 同机标签计划时刻至DQBUF；包括源发送/调度延迟 |
| jpeg_decode / bgr_owned_copy | imdecode / BGR拥有权复制；包括未被采样的正常源帧 |
| decode_to_sample / sample_to_batch | 成功交付候选的采样策略等待 / 入批等待；不能当计算成本 |
| preprocess_slot / prepare_batch | 有效槽预处理 / 一整批准备工作；后者包括灰槽填充和记账，二者嵌套 |
| wait_prepared / prepared_to_submit | GPU工作线程等待准备结果 / 已准备结果到提交的等待与过期检查 |
| inference_call | 同步TensorRT执行调用墙钟时间；每个有效批 |
| h2d_event / gpu_inference_event / d2h_event | 既有CUDA事件跨度；推理跨度可能含主机提交间隙，不等同纯kernel忙时 |
| output_snapshot | 输出快照复制；每批 |
| inference_gap / submit_interval | 相邻调用间隙 / 相邻提交间隔；第一批不计 |
| result_queue_wait | 快照完成到主线程获得结果；每个有效批 |
| nms_slot / detection_log_slot | 单槽后处理 / JSON序列化与flush；避免原共享批起点误算后处理 |
| result_batch | 主线程整批处理至CSV flush并释放准备lease；含上述单槽阶段 |

不同线程的阶段重叠，嵌套阶段不能相加当成端到端延迟。计时是墙钟，不是线程CPU时间。
`inference_call_occupancy`是调用累计耗时/输入窗口，不是GPU利用率；它包含排空尾部。
`service_rate_estimate_fps`是平均有效槽数/平均调用时间的近似服务率，不能替代实测吞吐。

[各档结果与瓶颈分析](video-uvc-capacity-profiling.md)

## V011：同一Engine的CUDA Graph对照

`--execution graph` 只捕获 TensorRT 的 `enqueueV3`，设备地址和 context 固定。H2D、D2H 和事件计时留在 Graph 外。5 批普通预热、Graph 捕获及首次回放均在源时间窗口之前。

V011 依次测试 14 Hz enqueue、14 Hz Graph、15 Hz Graph、15 Hz enqueue，每组 120 秒。对照前交替回放两组输入（其中一组含灰槽），将全部 RAW 输出与同一 context 的 enqueue 结果比较，容差为 `1e-5 + 1e-5 * |reference|`。每种条件只有一轮。[Graph 对照结果](video-uvc-graph-comparison.md)

## V012：15 Hz短执行轨迹

在稳定性启动器上指定 `--seconds 30 --detection-hz 15 --execution graph --stage-timing --trace-delay-seconds 10 --trace-seconds 8`。板端工具为 Nsight Systems 2025.6.3。113 个完整推理范围各包含一次 Graph API、353 个相关 kernel 和两次复制。启停捕获边界出现约 350 ms 和 2830 ms 的相邻推理空隙，吞吐取独立的无跟踪运行。

逐批时间、拷贝与推理区间见 [V012 轨迹记录](../results/video-uvc-trace-2026-11-04.json)。

[对应时间线与计时口径](video-uvc-execution-trace.md)

## V013：下一批H2D预取

新增`--h2d-mode serial|slots-serial|overlap`，默认`serial`保持原路径。
三种模式使用同一Engine、原JPEG全量解码后采样、15 Hz时间网格与期限。

| 模式 | context/设备输入 | H2D提交位置 | 同时运行的推理 |
| --- | --- | --- | --- |
| serial | 原1套 | GPU工作线程，推理前 | 1 |
| slots-serial | 固定2套 | GPU工作线程，推理前 | 1 |
| overlap | 固定2套 | 准备线程，输入就绪后 | 1 |

Graph捕获后不能修改context的固定设备地址；双槽分别持有context/Graph，共享一个
Engine与串行输出缓冲。`slots-serial`用于隔离第二套context的资源/布局影响，
不能把“双context”误写成两路推理并发或原有1-context配置未变。
参考[NVIDIA固定Graph/context约束](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html)。

准备线程在独立non-blocking copy stream上传对应设备槽，GPU工作线程通过event等待
该槽本次generation的复制完成，再在同一个compute stream推理；原lease直到结果处理
结束才释放，禁止输入复用覆盖正在计算的批次。出现入模前过期时先等DMA结束，再修改
pinned灰槽并重新上传；没有取消过期检查。取消时排空未消费的复制再释放pinned内存。

初始化沿用第一context 5批预热；双槽模式额外对第二context预热5批后捕获Graph。
随后两套host输入各运行一次所选模式，全部在源t0前。H2D事件耗时仍保留，但在overlap
模式下它可位于`inference_submit_ns`之前，不能再把H2D+推理+D2H相加当成串行墙钟。
批CSV追加上传提交起止、是否过期修复；summary记录真实context数与推理并发上限。

实测 6,048,000 个 RAW 值逐位一致，41 次 N+1 批 H2D 与 N 批 kernel 在设备上重叠。首轮 overlap 在进程退出阶段遇到 `/proc/<pid>/fd` 采样权限错误，缺失退出码，正式比较采用补测的 `overlap_retry`。serial / overlap_retry / slots_serial 各 120 秒，分别为 57.333 / 57.767 / 56.867 FPS，P99 为 257.624 / 254.910 / 259.995 ms。[轨迹与对照结果](video-h2d-overlap-comparison.md)

## V014：Nsight Systems驱动的低延迟配置

15 Hz 采样、单 context、Graph、串行 H2D。用 `--prepare-policy paced --prepare-margin-ms 6 --normalize-mode lookup --prepare-workers 4` 将准备工作推迟到预测 GPU 结束前，四个 CPU 线程分别处理四个输入槽。lookup 复用预先计算的 256 个 FP32 除法结果。实测同一构建的 P99 从 260.418 降至 209.183 ms，及时吞吐从 57.167 升至 57.467 FPS。[延迟实验](video-latency-optimization.md)

## V015：两线程复现项与采样相位复审

`--prepare-workers` 支持 1、2 或 4。两组各 120 秒的同构建对照中，两个线程比四个线程的整批准备更慢，P99 更高，后续实验沿用四线程。[线程与采样相位对照](video-latency-followup.md)

## V016：模型输入零拷贝实验开关

`--h2d-mode zero-copy` 使用两份映射 pinned 输入，CPU 写入、GPU 直接读取，GPU 端省去模型输入 H2D。15 Hz Graph 实验中，与 serial 相比 P99 从 208.804 降至 208.454 ms，吞吐从 57.633 降至 57.567 FPS，检测进程 VmRSS 增加约 166 MiB。后续使用 serial。[零拷贝对照](video-zero-copy.md)

## V017：新鲜度与内存采用配置

在 V014 的 CPU 输入配置上改为 `--prepare-policy sample-aware --memory-policy compact`，发送器使用 exact 预加载。原方案 120 秒、组合方案 300 秒，分别为 56.567 / 56.587 FPS、P99 210.560 / 207.354 ms，两进程 PSS 合计 945.418 / 932.003 MiB。

```bash
python3 tools/run_video_uvc_stability.py \
  --build build-jetson --delivery /path/to/RUNTIME_DELIVERY.json \
  --inputs /path/to/mjpeg-inputs \
  --identity-reference outputs/uvc-first/launch.json \
  --run-dir NEW_RUN --seconds 300 --detection-hz 15 \
  --execution graph --h2d-mode serial --stage-timing \
  --prepare-policy sample-aware --prepare-margin-ms 6 \
  --normalize-mode lookup --prepare-workers 4 --memory-policy compact \
  --memory-rollup
```

[配置、观察器开销和对照组](video-freshness-memory.md)

## V018 默认 INT8 A

V018 实际使用默认 INT8 A（Engine SHA256 前缀 `0beea288`），300 秒测得 55.333 FPS、P99 206.705 ms。由于 Engine 与原定 attention 候选不同，该数据只归入默认 A，attention 的结果见 V019。[V018 记录](video-latest-quantized-model.md)

## V019 attention 融合模型

V019 使用 attention Engine（SHA256 前缀 `007c6b71`）及 15 个插件库。交付清单为 `outputs/video_attention_20261109_v1/RUNTIME_DELIVERY.json`。沿用 V017 视频参数，300 秒测得 57.853 FPS、P99 205.039 ms，候选覆盖损失 3.512%，过期和晚结果均为 0。[V019 记录](video-attention-model.md)

## V020：可选 NVMM/VIC 硬件输入

本轮实现与证据见[硬件输入报告](video-hardware-input.md)。CPU 为缺省，旧不丢帧基准和软件路径保留；硬件测试范围为四路 720p、24 Hz 压缩源、15 Hz 采样、attention 15 库、C1/Graph。

在装有 NVIDIA 解码插件、NvBufSurface/NvBufSurfTransform 开发文件及 nvcc 的 Jetson 上构建：

```bash
cmake -S . -B build-nvmm -DCMAKE_BUILD_TYPE=Release \
  -DJETSON_VISDRONE_VIDEO=ON -DJETSON_VISDRONE_NVMM=ON \
  -DJETSON_VISDRONE_REQUIRE_TRT=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DNVMM_SDK_ROOT=/path/to/deepstream-sdk
cmake --build build-nvmm --target detect_video_realtime \
  mjpeg_v4l2_sender nvmm_pipeline_contract_test -j4
```

SDK root 应包含 `includes/nvbufsurface.h` 与 `lib/`；也支持板端 `/usr/src/jetson_multimedia_api/include`、`/usr/lib/aarch64-linux-gnu/nvidia` 中的系统开发文件。V020 使用 D005 实验的 DeepStream SDK 环境运行。

在现有 V019 attention 启动参数基础上改用新 build，加 `--video-path nvmm`，并保留 `--memory-policy compact --h2d-mode serial --execution graph`。这里 `serial` 表示固定单 context 入口，新路径实际为 **D2D**，不是 H2D；`batches.csv:device_input_ms` 和 `stage_timing.json:device_input_event` 单独记账，旧 `h2d_ms=0`。准备阶段 `cpu_prepare_end_ns` 兼容旧日志列名，在 NVMM 路径表示设备准备完成。

设备解码和 VIC 插值可能改变输入像素。相关检查及原始输入条件见[V020 配对分析](video-hardware-input-causes.md)。

## V021 候选准入

`--prepare-policy sample-ready` 根据过去的准备与推理时间误差决定是否多等一个采样 tick，维持 15 Hz 网格。决策和实际观察结果分别写入 `batches.csv` 的 `admission_*` 字段。NVMM、Graph、compact、6 ms 余量及同一 attention Engine 下，四轮 120 秒 ABBA 对照中，两对差异方向不一致，合并 P99 未下降。后续沿用 `sample-aware`。[候选准入结果](video-candidate-admission.md)
