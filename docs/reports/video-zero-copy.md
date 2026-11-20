# V016：模型输入映射零拷贝实验

2026-11-05。比较显式 H2D 与映射输入缓冲。各组使用同一模型、JPEG 解码和 15 Hz 采样，准备线程数为 4，准入余量为 6 ms。[测量数据](../results/video-zero-copy-2026-11-05.json)

**结论：输入H2D确实消除，当前整体端到端收益很小，不替换现用单context配置。** 单context复制/双context映射零拷贝分别57.633/57.567 FPS、P99 208.804/208.454ms；这次双Graph映射实现检测VmRSS多165.832MiB。映射选项与正负证据保留，不宣称零拷贝普遍无效。

## 问题与选择

现有B4 FP32输入每批4×3×640×640×4=19,660,800字节，V015显式H2D约0.758ms。CPU已经直接写pinned输入，不能再把“少一次CPU复制”当作本轮新增收益。

本次使用`cudaHostAllocMapped`与`cudaHostGetDevicePointer`，CPU预处理直接写映射输入，TensorRT读取其device alias，省去显式H2D。只覆盖模型输入边界；MJPEG包复制、解码/BGR、结果D2H仍在，不称为全链零拷贝。

[NVIDIA Tegra内存说明](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html)说明CPU/iGPU共享物理DRAM，但pinned映射在GPU侧不缓存，省掉显式复制不保证更快。CPU缓存与GPU缓存是不同问题；不能把Orin的I/O一致性当作Thor的完整双向缓存一致性。收益必须实测。

沿用双槽接口，各槽固定映射地址、一个context/Graph，GPU推理仍串行。遵守[TensorRT Graph上下文建议](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html)，不在捕获后改输入地址。对照包含原serial单context、slots-serial双context复制及zero-copy双context映射，避免将额外context成本归于映射本身。原默认保持。

## 实现与必要检查

`PinnedInputBuffer(count, mapped)`显式选择映射分配，旧调用默认保持。`enableMappedInputSlots`在Graph捕获前绑定两份已初始化输入；`uploadInput`在此模式只核对固定地址并发布批次generation，不调用Memcpy；`runUploadedInput`执行固定Graph和结果D2H，完成同步后才允许CPU复用输入。H2D计时明确为0，不把事件空跨度记为复制。GPU输入诊断读取当前执行槽的真实映射地址。

`--h2d-mode zero-copy`接入实时入口及运行工具；入模前过期仍原位填灰，当前槽由推理线程持有，另槽可并行准备。异常路径同步GPU，取消路径先join工作再释放缓冲。普通复制入口拒绝误用已绑定的映射context，防止复制到旧地址却执行Graph中的新地址。

必要检查：新地址绑定、可见性和槽归属改变，因此使用三组不同真实图片、交替12批、其中一组灰槽，GPU实际输入逐位核对，RAW与原serial参考比较；错误generation及错误映射地址应拒绝。诊断D2H只在契约检查中，不混入性能统计。原模型/AP、预处理算法、旧成功检查不重测。

## 测量计划

先编译并完成上述新路径检查，再进行15Hz各120秒无Profiler对照。保持固定6ms余量与四线程，记录均值/P99、吞吐、所有丢帧、GPU事件、输入准备、主机间隙、VmRSS及温度；如果映射明显回退，保留负结果、不盲调采样或时钟补成绩。短Systems窗口用于确认稳定阶段不存在H2D，Profiler结果不作性能成绩。

## 新路径正确性结果

Jetson原生编译通过。三组真实图像、12批交替执行中，GPU绑定输入共58,982,400个FP32值逐位一致，RAW共6,048,000个值逐位一致、最大绝对差0；灰槽修复、错误generation拒绝、错误映射地址拒绝均通过。未消费槽的清理也执行完成；沿用检查中的`unused_upload_drained`字段在映射模式只表示清理调用完成，本模式本来就没有输入DMA。

诊断读回使用D2H但只在契约检查里出现；正式运行不读回输入。原始结果在`mapped_contract.json/.log`，不是重新评估AP。该正确性结果也不能代替接下来的性能对照。

当前实现为了复用Runtime保留原BufferPool的第一份device输入（映射模式不使用），第二槽直接借用映射地址，不再额外cudaMalloc输入。两份context的工作内存仍有成本，因此它不是最小内存实现，也不是通过移除所有device分配来取得成绩。

## 三组无Profiler对照

同一二进制，实际顺序serial_a→mapped_a→slots_a，各120秒，检测和发送均退出0。第一组是当前选用方案；第三组是相同双context结构的普通复制控制项。不能只挑第三组作为现用基准。

| 指标 | serial_a：原单context | mapped_a：双context零拷贝 | slots_a：双context复制 |
| --- | ---: | ---: | ---: |
| 窗口内及时FPS | 57.633 | 57.567 | 56.800 |
| 平均源帧年龄 ms | 160.699 | 161.014 | 161.803 |
| P99源帧年龄 ms | 208.804 | 208.454 | 209.937 |
| 过载候选替换 | 276 | 284 | 376 |
| 整批准备均值 ms | 8.721 | 8.961 | 8.807 |
| H2D event均值 ms | 0.760 | **0** | 0.754 |
| GPU inference event均值 ms | 67.990 | 68.835 | 69.019 |
| 推理调用均值 ms | 69.022 | 69.109 | 70.038 |
| 主机推理间隙均值 ms | 0.333 | 0.328 | 0.325 |
| 检测VmRSS中位数 MiB | 923.449 | 1089.281 | 1104.516 |
| 发送VmRSS中位数 MiB | 267.176 | 276.172 | 309.078 |
| GPU温度最小/中位/最大 °C | 55.937/67.437/70.781 | 68.500/71.828/73.093 | 69.125/73.453/74.125 |

VmRSS排除启动前10秒，只是进程快计数，不能当作完整物理内存份额或释放DRAM的证明；发送端也保留，没有将其增长隐藏。三项短测不证明长期内存稳定。

三项各11520源帧全部解码、7196候选、4324计划未采样、4个启动空采样槽；及时交付含排空为6920/6912/6820，分别加276/284/376替换闭合。源缺口、准备/入模过期、晚结果、missed tick均0。含排空帧数不直接除以120冒充窗口吞吐。

与同结构复制控制项相比，映射观测FPS多0.767、P99低1.482ms、推理调用少0.929ms；其中显式H2D约0.754ms确实被删除，但GPU事件还短0.184ms，且运行温度不同，不能把全部差异都归功于零拷贝。

与现用单context相比，映射FPS少0.067（约-0.116%）、平均年龄多0.315ms、P99少0.350ms，视为总体基本持平，不能宣布稳定加速。映射GPU事件长0.845ms也不能直接归因于GPU缓存行为：其温度与context结构均与第一组不同。理论缓存风险和实际测得因果必须分开。

## Systems证明：省掉了什么

正式无Profiler对照结束后，只对映射路径做一次20秒诊断、延迟5秒捕获3秒；实际`Video/TraceWindow`为3.031961824秒。使用[分析脚本](../../tools/review_zero_copy_trace.py)按NVTX batch ID、CUDA API correlation ID关联，不靠程序自行填0作为唯一证据。

- 42个完整推理Scope各有一次Graph启动、353个GPU kernel、一次2,016,000字节结果D2H。
- 42个输入槽发布Scope没有任何Memcpy API。
- 与整个窗口相交的H2D事件为0，包括检查跨边界的复制；窗口内只有42个D2H。
- 每批省去19,660,800字节**显式输入复制**。GPU读取输入仍然访问DRAM，不能解释为这19.7MB数据从此没有任何访存成本。

轨迹只证明该捕获窗口内的执行路径，不代替无Profiler性能数据，也不声称工具绝对无漏事件。原始`execution.nsys-rep`、SQLite、运行日志全部保留。分析JSON（本地归档：`outputs/video_zero_copy_20261105_v1/trace_review.json`）。

## 采用决定与复现

保留`--h2d-mode zero-copy`作为实验开关，现用研究配置仍为`serial + graph + paced + lookup + 4 workers + 6ms`，旧全局默认仍12Hz/enqueue/eager/divide/1 worker。双Graph映射相对现用方案增加的165.832MiB VmRSS主要涉及所选双context实现，不是零拷贝固有的必然成本；本轮没有做context工作内存共享或删除未用BufferPool分配。

原本H2D只有约0.76ms，远小于约69ms推理及前轮定位的采样/取批等待；消除它没有自动解决约208ms的P99。无需为这点差异再盲扫余量或重跑成功检查。下一项大延迟空间仍是固定采样网格内有条件调整取批时机；它尚未实现，见[V015复审](video-latency-followup.md)。

原始归档为`outputs/video_zero_copy_20261105_v1/evidence.tar.gz`；展开`board/`含三项120秒正式运行、一次短轨迹、构建日志、契约检查、当时源码和完整实验脚本。每项`launch.json`记录完整命令、输入/检测二进制身份引用及退出码。模型沿用既有身份引用，没有重新哈希或跑AP。汇总见[结构化结果](../results/video-zero-copy-2026-11-05.json)。

仅离线复核轨迹，不启动GPU：

```bash
python3 tools/review_zero_copy_trace.py \
  --run outputs/video_zero_copy_20261105_v1/board/mapped_trace \
  --output outputs/video_zero_copy_20261105_v1/trace_review.json
```

如需复现运行，使用V014运行命令，将`--h2d-mode serial`改为`zero-copy`，使用本轮`source/`与`build/`及新输出目录；不要重复执行已完成的`run_experiment.py`覆盖现有结果。全部本轮GPU作业已结束。
