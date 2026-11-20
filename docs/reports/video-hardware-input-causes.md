# V020补充：用 Nsight Systems 解释改善来源（2026-11-13）

结论：**硬解把CPU工作移走，并让固定采样更经常选到下一张源帧；设备准备与上一批模型重叠，输入复制也略有缩短。** 这些证据解释了主要的新鲜度和CPU收益。模型kernel执行时间还观测到约1 ms缩短，但其物理原因尚未通过受控实验隔离，不能直接宣称是DRAM竞争降低。

本轮只补充诊断和离线分析，没有修改模型、生产C++、采样参数或原四轮成绩。[原V020性能报告](video-hardware-input.md)仍是吞吐/P99/内存结论的依据。

## 用了哪些证据，为什么补采

- **正式性能与逐帧账本**：原CPU A→NVMM A→NVMM B→CPU B，各120秒，用于完整延迟、候选替换和进程资源统计。
- **相邻Systems诊断**：新增 `cpu_trace_causes`、`nvmm_trace_causes`，同一二进制、同一attention Engine/15库、相同24/15 Hz配置，各20秒、约3秒node trace。补齐CPU轨迹是为了比较真实kernel/copy/提交，随后相邻采NVMM以缩短两种路径的时间间隔。
- **源码与调用线程CPU时间**：现有NVTX范围同时记录 `CLOCK_THREAD_CPUTIME_ID`，用于区分CPU在计算还是等待。CPU准备的4个工作线程必须计入，不能只看协调线程。

新轨迹检测与发送均exit0，二进制SHA均为 `246367b7d82b04c9787a1dd0ea3a6c1227576c820dcdaa8897a64b568cc895ee`，与原ABBA一致。CPU/NVMM各有43/44个完整Graph，每批337个node，按执行顺序的kernel名称一致。GPU频率样本均1.02GHz；窗口温度CPU约62.25–62.78℃、NVMM约65.41–65.66℃，温度并未匹配。

诊断仍有NVTX/CUDA/CUPTI可能缺失警告。CPU导出活动全部归属，NVMM保留10个未归属pack（8个在窗口内、2个在边界）；不强行归入模型。完整Graph的337节点核对只证明这些批次的覆盖。NVMM还有一次进程退出附近的 `/proc` 遥测文件消失，单独记录为遥测缺失。

采集开始附近出现约332/351 ms的批间扰动，停止附近约1.987/2.002 s；后者紧接记录的TraceWindow结束。**因此不拿这20秒诊断的FPS/P99替换正常120秒数据。** NVIDIA也说明node级Graph采集会增加运行开销；本轮用它确认执行关系，用未采集轨迹的ABBA衡量收益。[Nsight Systems说明](https://docs.nvidia.com/nsight-systems/UserGuide/#cuda-graph-trace)

## 1. 平均年龄减少13.987 ms，主要来自前段

![延迟变化分解](../results/video-nvmm-causes-2026-11-13-latency-waterfall.png)

正式ABBA的连续时间戳分段如下。负数表示NVMM减少年龄；这是可加和的观测分解，不是对每个因素分别做消融实验。

| 分段 | NVMM − CPU |
|---|---:|
| 源计划→解码完成 | **−15.903 ms** |
| 解码完成→采样 | −0.442 ms |
| 采样→取批 | +0.381 ms |
| 输入准备 | **+3.527 ms** |
| 准备完成→提交 | +0.022 ms |
| 推理调用 | −1.634 ms |
| 推理完成→交付 | +0.062 ms |
| 合计 | **−13.987 ms** |

已交付帧在采样时的平均年龄从 **41.439降到25.094 ms**；采样后的处理和等待则从 **116.307增到118.665 ms**。两部分合成157.746→143.759 ms。新鲜度收益的主线是送入管线的画面更新。

## 2. 固定15 Hz采样为什么还能获得收益

源每41.667 ms来一帧，采样每66.667 ms一次。采样时刻固定，选择的是此刻已经发布到候选区的最新帧；更早完成解码/发布，就可能赶上原来赶不上的采样时刻。

相同sampling tick、相同stream跨两路径配对，分别有 **2815/7196、2822/7196** 个候选在NVMM中更新了一张源帧，合计 **5637/14392 = 39.17%**。更新量恰为41.667 ms，其余同源，没有反向变旧。逐个回查这5637个source_id：CPU侧在采样时全部尚未published，NVMM侧全部已published。3例CPU虽已结束解码，但发布晚了几个到几十微秒；真正决定选帧的是发布可见时间。

24:15的相位关系每5个采样tick重复一次。下面是忽略抖动、解码分别约20/4.5 ms时的示意；真实39.17%统计来自账本：

| tick % 5 | CPU选中帧在采样时的理想年龄 | NVMM理想年龄 | 主要差别 |
|---|---:|---:|---|
| 0 | 41.667 ms | 41.667 ms | 新源帧与采样同时到达，尚未可见 |
| 1 | 25.000 ms | 25.000 ms | 都赶上 |
| 2 | 50.000 ms | 8.333 ms | 硬解赶上下一张 |
| 3 | 33.333 ms | 33.333 ms | 都赶上 |
| 4 | 58.333 ms | 16.667 ms | 硬解赶上下一张 |

对于双方均交付的相同tick/stream，结果相对各自起点的时刻平均晚1.841/2.736 ms，但源计划时刻更新16.280/16.067 ms，最终年龄减少14.439/13.331 ms。逐帧核对了：

`帧年龄变化 = 结果交付时刻变化 − 所用源帧时刻变化`

因此“帧年龄下降14 ms”不能泛化为“每个结果都提前14 ms输出”。不同路径的画面内容、候选和队列状态会不同，这也限制了后面对GPU执行物理原因的归因。

## 3. CPU减少的主要来源是JPEG与像素准备工作迁移

以下是配对Systems窗口内同一类scope的调用线程CPU与wall。CPU时间是实际被调度运行的时间，wall包含等待。

| 工作 | CPU路径 | NVMM路径 |
|---|---:|---:|
| 每帧JPEG调用线程CPU | **19.521 ms** | **0.157 ms** |
| 每帧JPEG调用wall | 19.963 ms | 4.604 ms |
| 每批准备CPU，协调线程+独立工作线程 | **19.023 ms** | **3.644 ms** |
| 每批准备wall | 8.513 ms | 12.526 ms |

软件路径在 `runtime/mjpeg_capture.cpp:decodeMjpeg` 内做OpenCV JPEG解码及BGR输入分配；硬件路径在 `runtime/nvmm_mjpeg.cpp:NvmmMjpegDecoder::decode` 提交压缩包、等待appsink并持有原生surface。新调用的CPU/wall约3.4%，与源码中的有界样本等待一致，没有证据表明它在持续忙等。

四路合计96个源帧/秒，19.521 ms/帧对应约1.87核的调用线程工作量；这解释了为什么仅JPEG就能贡献很大的CPU节省。CPU像素准备也由4个工作线程转成VIC/CUDA处理及少量提交，进一步减少CPU工作。

这不是整个进程CPU的精确加总：GStreamer/驱动辅助线程没有逐项scope，部分嵌套scope不能重复相加，诊断也有额外开销。整进程CPU下降 **2.332→0.382核（83.63%）**仍引用正式ABBA。这里明确证明的是主要工作迁移方向和数量级。

## 4. 准备变长，为何吞吐仍提高

![实际GPU与准备时间线](../results/video-nvmm-causes-2026-11-13-timeline.png)

图按位置选中间相邻两批，不按速度挑样本；两幅分别从各自首个InferenceCall起点计时，不能当同帧配对。蓝色使用实际模型kernel区间，绿色是包含等待的host PrepareBatch，紫色是实际CUDA pack；很小的kernel间隙可能低于图像像素。

NVMM新轨迹的 **44/44** 个可配对批都存在“下一批pack与当前批模型”的真实kernel时间交集，累计11.029 ms，约占这些pack时间的 **64.36%**。旧轨迹67.50%属于另一次采集，不混用数值。正式ABBA的3555个NVMM相邻批，下一批准备都在前批推理结束前就绪，平均提前约5.89 ms。

因此12 ms准备属于可与约67 ms模型服务重叠的工作，没有让GPU每批额外等待12 ms。它仍会增加被选中帧的年龄，所以“吞吐关键路径被覆盖”和“单帧准备变快”是两个不同结论。

CUDA pack的4个kernel真实执行合计仅 **0.387 ms/批**。4次launch API结束→各kernel开始的间隔累计约 **1.391 ms/批**，说明事件跨度里包含显著的提交/排队/调度间隔。原ABBA pack event约2.314 ms不能全算成pack计算时间；本轮导出的593个CUDA_EVENT设备时间戳均为0，无法进一步逐段精确拆开。CUDA官方也提醒，非默认stream上的事件计时可受到中间其它stream工作的影响。[CUDA 13.2事件计时说明](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-runtime-api/group__CUDART__EVENT.html)

同理，VIC的10.599 ms是同步 `NvBufSurfTransform` 调用的host wall，包含提交和等待。当前没有VIC硬件执行轨迹，不能直接称“VIC算了10.6 ms”，也不能把VIC host与pack event直接相加。

## 5. 推理关键路径具体省在哪里

新配对诊断中，每批完整InferenceCall为69.494→68.057 ms，缩短1.437 ms。按互不重叠的时间部分归账：

| 组成 | CPU | NVMM | 缩短量 |
|---|---:|---:|---:|
| 模型kernel执行区间并集 | 66.797 ms | 65.778 ms | **1.019 ms** |
| 输入实际GPU复制 | H2D 0.708 ms | D2D 0.416 ms | **0.292 ms** |
| 输出D2H | 0.074 ms | 0.074 ms | 约0 |
| scope其余时间 | 1.915 ms | 1.789 ms | 0.126 ms |

模型输入复制仍是每批18.75 MiB。硬件路径H2D为0，替换成D2D；节省约0.29 ms可以直接从复制活动看到。这里的实际copy时间与应用event跨度口径不同，不能把两套数直接互换。

两条路径均为每批1次Graph launch、337个模型node，模型拓扑一致。模型内部kernel间隙观测为0.016→0.157 ms；批间host间隔0.386→0.341 ms，只少0.045 ms。此次收益的主要解释不在提交次数或消除Graph间隙上。

**约1.019 ms的模型执行缩短仍只有观测证据。** 差异分布在多个卷积kernel变体，最大单类约0.167 ms；未发现一个被本轮改写的模型算子。GPU频率相同，但温度、选择的源帧、硬解/插值后的像素及并发内存访问不同。Systems可以指出时间落在哪里，当前记录不足以断言“带宽竞争减少造成全部GPU收益”；还需要控制输入和并发工作的隔离实验。kernel名称分类的时间求和也可能重叠，所以表中使用区间并集。

## 6. 丢帧与P99改善，以及仍然存在的等待

正式运行的平均交付批周期：CPU 68.539/69.667 ms，NVMM 67.277/67.609 ms，后者更接近15 Hz采样周期66.667 ms。可替换候选因此少被后来的候选覆盖：两轮CPU覆盖49/77批，NVMM覆盖16/25批，少85批×4=340帧；340/240秒=**1.4167 FPS**，与57.8333→59.2500 FPS相符。每轮都只有4帧窗口后排空，提升不是边界计算变化。

P99从205.187降至190.786 ms。为理解尾部，分别取各路径最慢1%的**同一组已交付帧**，再拆这些帧的平均阶段；不相加各阶段独立P99。CPU139帧的均值208.986 ms，NVMM143帧的均值192.675 ms，后者为：

| NVMM最慢1% cohort的组成 | 均值 |
|---|---:|
| 采样时已有源帧年龄 | 41.426 ms |
| 采样后等待取批 | 61.602 ms |
| 准备 | 12.371 ms |
| 准备后等提交 | 6.169 ms |
| 推理 | 67.804 ms |
| 结果交付 | 3.304 ms |

其中140/143帧位于 `tick % 5 == 0`，对应新源帧与采样同时到达的相位。固定采样相位、等待取批与模型服务是剩余尾部的主要组成；当前没有依据把约190 ms的P99归给0.387 ms的pack kernel。后续若继续研究尾部，应先针对这些时间边界设计验证，而不是盲目微调CUDA block大小。

## 7. 内存代价能解释到什么程度

PSS增加约296.7 MiB是正式观察事实。实现新增硬解池、NVMM/GstSample、VIC RGBA surface、CUDA/EGL映射和两个设备Tensor，移除了旧的BGR图像与两个pinned准备输入。两个设备Tensor合计37.5 MiB，无法独自解释296.7 MiB净增量。

稳态3秒轨迹不覆盖这些初始化分配，也没有VIC/NVMM物理内存的完整归属记录。因此当前不能精确分解“池多少、驱动多少、库多少”，更不能把整机MemAvailable差额当作进程分配。下一次若目标是减内存，应先采初始化分配与映射，再选择具体对象；本轮不凭猜测改小surface池。

## 证据与复现

- [本轮原因分析JSON](../results/video-hardware-input-causes-2026-11-13.json)：正式账本分解与配对Systems分析分别保留。
- `outputs/video_nvmm_20261113_v1/causes-traces.tar.gz`：两条新轨迹的 `.nsys-rep`、SQLite、实际命令、日志与CPU计时。
- `outputs/video_nvmm_20261113_v1/causal-frame-analysis.json` 与 `analyze_causal_frames.py`：相同tick/stream和source_id跨越发布门限的证据、尾部同cohort分段。
- `tools/review_video_nvmm_causes.py`：Graph correlation、输入复制、调用线程CPU、排队和kernel名分类。
- `tools/plot_video_nvmm_causes.py`：两张PNG/SVG的生成程序，图中保留来源、批号和采集限制。

所有GPU任务已结束。复核只需读取归档，无需重复跑模型：

```bash
python3 tools/review_video_nvmm_causes.py \
  --cpu-run outputs/video_nvmm_20261113_v1/board/cpu_trace_causes \
  --nvmm-run outputs/video_nvmm_20261113_v1/board/nvmm_trace_causes \
  --output outputs/video_nvmm_20261113_v1/causes-analysis.json
python3 outputs/video_nvmm_20261113_v1/analyze_causal_frames.py
MPLCONFIGDIR=/tmp/jetson-visdrone-mpl .venv/bin/python tools/plot_video_nvmm_causes.py
```

在Nsight Systems GUI中打开两份 `execution.nsys-rep`，从 `Video/TraceWindow` 定位到 `Video/InferenceCall` 的batch payload；展开CUDA kernel与memcpy，分别找对应337节点、H2D/D2D和准备stream。图示CPU169–170、NVMM172–173是可直接复查的中间批次。绿色NVTX跨度表示调用wall，不等于CPU忙时间；线程CPU计数另见 `result/trace_cpu.json`。
