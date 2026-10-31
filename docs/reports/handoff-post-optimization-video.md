# 新对话交接：模型优化后的四路视频检测系统

更新日期：2026-10-31。项目路径：`/home/zls/workspace/Jetson-VisDrone`。

这份交接用于模型阶段完成或明确交付后，实现四路视频系统、工程对照和最终验收。它保留用户已确认的路线与标准，不代表这些工作已经实现或通过。模型阶段详见[模型优化交接](/home/zls/workspace/Jetson-VisDrone/docs/reports/handoff-model-optimization.md)。

**开始时先读取届时最新模型交付，不能把本文快照当最终模型。** 整理时选定研究参照为m16_linear_l5、B4 C1纯推理约54.55 FPS，四路视频尚未验收。本次没有启动视频开发、DeepStream、长稳或新GPU实验。

## 1. 最终目标与不变条件

采用**自研C++ TensorRT Runtime主线，NVIDIA DeepStream为工业框架对照及工程参考**。

- 平台：Jetson Orin Nano Super 8GB，针对Jetson真实硬件和软件栈设计。
- 模型：沿用已完成ModelOpt量化、敏感度和模型阶段验收的YOLO26x、640×640；不默认换模型、降输入或重新训练。
- 负载：四路本地H.264文件，各1280×720、每路15 FPS，使用项目已有VisDrone VID素材，不先改RTSP/摄像头。
- 端到端起点：模拟实时帧的**计划到达/释放时刻**；终点为该帧检测结果可交付。包含调度等待、解码、预处理、组批、推理、后处理及交付。
- 原24 FPS/96 FPS/115 FPS目标属于历史，当前为60 FPS基础负载和72 FPS优秀容量。

| 指标 | 基础验收 | 优秀水平 |
|---|---|---|
| 四路总AI检测吞吐量 | ≥60 FPS，完成全部计划输入帧 | 单独验证≥72 FPS完整流水线容量 |
| 每路检测频率 | 每路15 FPS、所有帧检测 | 稳定15 FPS、无漏帧 |
| 平均端到端延迟 | ≤150 ms | ≤100 ms |
| P95端到端延迟 | ≤200 ms | ≤150 ms |
| P99端到端延迟 | ≤300 ms | ≤200 ms |
| 连续运行 | ≥1小时 | ≥24小时 |
| 丢帧率 | 0% | 0% |

标准见[四路目标JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/four-stream-targets-2026-10-26.json)。精度继续遵守实际gate中指定参照与协议：AP损失≤0.5pp、AP50≤1pp、各类AP≤2pp，不自行放宽。

## 2. 接手资料与模型交付检查

先读[HANDOFF](/home/zls/workspace/Jetson-VisDrone/HANDOFF.md)、[README](/home/zls/workspace/Jetson-VisDrone/README.md)、[开发部署](/home/zls/workspace/Jetson-VisDrone/docs/development.md)、[模型分析](/home/zls/workspace/Jetson-VisDrone/docs/model-analysis.md)、[精度验证](/home/zls/workspace/Jetson-VisDrone/docs/accuracy-validation.md)、[整模型性能](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md)及[CUDA报告](/home/zls/workspace/Jetson-VisDrone/docs/reports/cuda-kernel-performance-analysis.md)。核对代码、活动任务和最新选定模型，不重启封存实验。

最终模型包至少包括：

1. Engine/ONNX/权重和全部Plugin的路径、SHA、模型版本、构建配方、TensorRT/CUDA/设备兼容范围。
2. 注册与加载顺序、Runtime版本、I/O shape/dtype/format、支持的静态batch和context。
3. 原预处理、类别映射、decoder/NMS/坐标还原契约与golden输入输出。
4. 完整val/逐类线、对指定FP16参照的差值、test-dev作用域及未关闭限制。
5. 同条件C1/C2容量、RAW Mean/P95/P99、RSS/HWM/设备内存要求、温功频率、日志及正式测器。

本文快照入口：[SELECTED_RESEARCH_REFERENCE](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m16_20261030_v1/SELECTED_RESEARCH_REFERENCE.json)。Engine SHA为`55ae214051793545c8a00877f93b3064b0ca1b289db7dfa37a8ccc5edcb2dd1e`。当前依赖七份AArch64 Plugin，不可只带Engine，确切路径/SHA/顺序见[runtime_extensions](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m16_20261030_v1/full_model/runtime_extensions.json)。它是研究参照，部署未替换；接手时以模型阶段最新交付更新身份。

当前契约：FP32 NCHW `images [4,3,640,640]` → FP32 `output0 [4,15,8400]`；4个xywh与11类分数含others。按原十类评测规则处理，不能丢掉第11类后沿用质量结论。预处理为BGR8→居中letterbox/114 padding/原resize舍入→RGB CHW→`/255`。应用默认conf0.25、class-aware NMS IoU0.7、max_det300；AP评测另用固定候选筛选参数。

## 3. 从模型阶段切换的判断

模型阶段交付真实性能和瓶颈，不先宣称“达到极限”。若仍不足60 FPS，可经用户确认开展视频正确性、单/双路及测量基础建设，但标明四路容量缺口；不得靠丢帧、抽帧或放慢输入掩盖。

模型纯推理60 FPS不是完整流水线60 FPS的充分条件。优秀72 FPS也应另测包含解码、预处理、传输、推理、后处理和结果交付的容量，不能用trtexec或驻留Tensor数字替代。

C1为默认主方案，C2为容量代价对照：当前两者吞吐接近，C1单批尾延迟和RSS更低，也便于研究单context Graph；不代表视频Graph已有效。改变context/batch/Engine后重新验证，不自动沿用模型阶段结论。

## 4. 实施顺序和产物

| 阶段 | 工作 | 正确结果与交付 |
|---|---|---|
| 0. 交付与能力核验 | 最新模型包、Jetson解码API/插件、内存格式和工具 | 实际解码/推理smoke与格式/拷贝账本；工具列表不等于硬解/零拷贝资格 |
| 1. 冻结视频 | 选4个可追踪VID序列，制备720p H.264、15 FPS文件 | 源/文件/帧数/PTS/编码/分辨率/SHA及resize/选帧映射，可确定性重放 |
| 2. 单路基础版 | C++解码、预处理、推理、decoder与输出，先建立计数/时间戳 | 每帧可追踪、数值和坐标正确、所有阶段和队列可测 |
| 3. 双路到四路 | 逐路队列、组批、调度、有限缓冲和异步执行 | 公平处理、无重复/遗漏；逐路延迟/积压/内存和吞吐可复现 |
| 4. 定向系统优化 | 按瓶颈优化解码/预处理/拷贝/组批/复用/重叠 | 单因素同轮对照，精度合格且完整路径有净收益，保留失败 |
| 5. DeepStream对照 | 同视频/模型/前后处理/时间戳/节流，对照性能资源 | 解释自研与框架差异和代价，无法一致的条件明示 |
| 6. 最终验收 | 4×15实时、独立≥72容量、1h/24h | 原始逐帧账本、逐路/总体统计、完整资源与复现报告 |

每个新大步先说明产物、参数理由与正确结果，等用户确认。已授权大步内完成实现、验证、修复，不反复确认同一方案；先可测基础版，再按瓶颈优化。

## 5. 视频、实时模拟与零丢帧

资产默认根目录`/home/zls/workspace/visdrone-assets`，以实际`VISDRONE_ASSETS`及元数据为准，先核对已下载VID，不重复下载，不用DET静态图吞吐代替视频负载。

VID原尺寸不统一，按要求制备720p。如果原素材按24 FPS组织，先按原时间轴离线制备确定性的15 FPS文件并冻结映射，属于输入准备；**运行时对该15 FPS输入不得跳帧。** 记录resize/letterbox几何。VID标注格式另行解析，DET评测通过不能替代VID质量证明。

实时调度以单调时钟和固定计划`t0 + frame_index/15`决定到达时刻，不随处理速度放慢；晚唤醒仍保留计划时间，不能改用实际入队时间隐藏延迟。提前读/预解码须说明缓存、资源及其与起点的关系，完整路径中的解码与缓冲成本不能消失。

逐帧建议记录stream_id、frame_id、原PTS、计划到达、实际读取/解码/预处理、batch入队/提交/完成、后处理和结果交付，同时记录batch_id、有效成员和队列长度。主机起终点使用可比较时钟，CUDA Event只量设备区间，不直接与主机时间相减。

静态B4不自动支持B1/B2。单/双路调试可用明确valid-mask填充或独立合格批量Engine；填充成员不计真实FPS，不同Engine另验质量。四路组批记录等待、deadline及公平性，不能为了满批无限等。

逐路和总体核对计划、读取/解码、入队、提交、唯一结果交付、失败、丢弃及残留；重复处理不算吞吐。EOF排空可核对正确性，但不能用长排空后的平均数掩盖稳态积压。处理不足15 FPS时报告失败/积压，不悄悄启用leaky queue、latest-frame-only、检测间隔或tracker代替逐帧检测。

## 6. Runtime与优化约束

主线为自研C++ TensorRT Runtime，优先复用executor、buffer pool、CUDA预处理与decoder。先读项目`runtime`、`include/jetson_visdrone`及`src`，不另造重复推理/精度/资源工具。

- 优先核验Jetson原生硬解路径，记录NV12/RGBA/BGR等实际格式、pitch/stride、surface生命周期和同步；每次拷贝有出处，未取证不称全程零拷贝。
- 区分应用分配器、TRT managed I/O、统一物理内存和应用缓冲；共享物理内存不意味着没有转换或流量。
- 内存池、pinned/device复用、stream/event和预处理/推理重叠按瓶颈实施；检查缓冲提前复用、跨路/批错配及隐式同步。
- 融合CUDA预处理或直接消费解码surface，先与原契约做逐值、边界、真实帧和检测回归，不以画面看起来接近替代。
- 优先TRT已有能力，Graph验证真实地址/生命周期及全路径收益。Plugin/Kernel必须基于实际瓶颈，有正确性、硬件证据及完整路径净收益。
- DeepStream兼作调度/缓冲/异步参考。先查当前平台兼容性；Plugin/raw head使用对应注册/parser，不换模型或NMS-free head让对照失真。
- 板端构建、val、NCU、模型测速和视频负载不并发污染正式测试。模式/频率/风扇临时改动明确记录并恢复，同轮条件一致。

定向模型与系统优化后仍不足时，提交瓶颈、缺口和代价再讨论范围变更。当前没有自动换小模型、训练或降低640的授权。

## 7. 测量与判定

实时验收固定4×15，统计有效唯一检测结果、逐路全帧计数、Mean/P95/P99和队列趋势。容量另设足够供给，例如单独提高受控释放率或不限速回放，保持四路/分辨率/模型/完整路径不变。实时60 FPS负载不能证明容量上限，饱和容量时延也不混入实时结果。

基础与优秀分别判定。总体平均不掩盖某一路少处理；每路报告FPS、Mean/P95/P99、丢帧/重复/失败和最大积压。资源记录进程RSS/HWM、系统RAM、CPU/GPU/EMC频率/负载、温度、整板功耗、模式/风扇/采样及选窗，系统值/进程值/分配要求分开，不凭分配日志宣称GPU独立峰值。

正式、独立Profile、Nsight插桩、正确性及容量分开，不拼不同条件归因；每轮绑定模型/Plugin/Runtime/视频SHA和参数。沿用可靠RAW/时钟经验，真实入口检查依赖、执行位、监控就绪/存活和取回完整性。日志落盘自动取回，由代理阅读，不反复让用户重跑已成功阶段。

1h/24h需要真实对应时长，逐路计数闭合，无崩溃/死锁/持续积压/无法解释的内存增长，定期采输出、延迟和资源。素材不足可明确记录循环与单调编号保持负载；短轮或历史约半小时图片运行不替代视频长稳。

历史85/921、兼容警告精确原因、MATLAB parity及Sanitizer能力缺项按原报告开放，视频短测成功不等于根因修复。AP合格、性能合格和长期稳定是不同结论。

## 8. 文档、交付与新对话入口

继续维护原五份主文档及整模型/CUDA两类报告。视频专项可放`docs/reports`，不替换既有报告，不制造第六主文档；原实验、封存和失败保留。每阶段记录基线、措施、结果、采用决定与下一步。

最终交付源码/构建/运行入口、冻结模型和依赖、四视频清单、逐帧账本、实时60与独立72容量结果、1h/24h记录、DeepStream同条件对照、资源和精度回归及未达项。明确已通过/未测/失败，不用系统跑通代替全部验收。

给新视频对话的首条消息：

> 请先读取 `/home/zls/workspace/Jetson-VisDrone/docs/reports/handoff-post-optimization-video.md`，再核对最新HANDOFF、五份主文档和模型阶段最终交付。继续优化后的自研C++ TensorRT四路视频系统及DeepStream对照，目标四路本地H.264、1280×720、每路15 FPS、640输入，C1优先。先确认模型版本、依赖和代码，说明下一大步、产物、参数理由与正确结果，等我确认再实施。不重做已结束的量化/模型实验，不靠跳帧或放慢输入掩盖不足。
