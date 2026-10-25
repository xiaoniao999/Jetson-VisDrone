# 性能优化全过程：从 Python 到当前 FP16 基线

这里按工程演进记录时间、内存、利用率、温度与实际功耗。每一步回答：发现什么问题、如何分析、采取什么措施、效果如何、下一步是什么。仅有实现但没有单因素实验的内容标为“收益未量化”。

截至 2026-10-23，已完成 Python/C++/CUDA/FP16 同批次比较、本地模型分析，以及现有 FP16 Engine 的三轮独立 trtexec、一次逐层 Profile、资源与进程内存采集；副本独立审计通过。用户已指定首版 INT8 使用 NVIDIA ModelOpt，优先 Jetson 部署效果；旧 ONNX Runtime 主机准备存在，ModelOpt 已完成主机 CUDA 校准和 Jetson 原生构建/四图推理，完整质量与正式 INT8 性能尚未验收。kernel 时间线和长时稳定性仍待按需要验证。精度细节见[精度文档](accuracy-validation.md)，模型结构见[模型文档](model-analysis.md)。

按顺序阅读：[实验索引](#阅读顺序与实验索引) → [统一口径](#统一测速口径与监控要求) → [Python/C++ 起点](#python-起点与-c-部署) → [CUDA 首轮](#cuda-预处理与首轮-fp32-验证2026-10-18) → [环境与输入修复](#环境与输入问题修复2026-10-19) → [三阶段](#python--c--cuda-三阶段2026-10-19) → [四阶段/FP16](#加入-mixed-fp16-的同批次四阶段2026-10-19) → [内部细项](#四阶段内部开销已测与待测) → [内存与数据流](#内存与数据流实现及验证边界) → [历史 FP16 重算](#当前-fp16-耗时与资源补全2026-10-21) → [复现命令](#复现分析与性能实验) → [独立 FP16 实测](#fp16-独立测速与逐层结果2026-10-22) → [下一步](#下一步与优化优先级) → [记录模板](#后续每次实验的固定记录模板)。

## 阅读顺序与实验索引

| 进程 | 日期/证据批次 | 解决或检查的问题 | 状态 |
|---|---|---|---|
| 建立可比较起点与内存所有权 | 已有 Python 源码、C++ Runtime | 避免模型反复加载、明确计时与生命周期 | 已实现；内存策略独立收益未量化 |
| CUDA 预处理与首轮 FP32 对照 | 2026-10-18；`cuda_benchmark_20261018_155306.dXVQog` | 对齐像素和检测结果，检验预处理迁移收益 | 四图 ABBA 已完成 |
| Python GPU 环境与 resize 问题 | 2026-10-19；安装、诊断与 OpenCV 候选记录 | 缺少 torch、验收 95/96 不一致 | 修复后重新验收 |
| Python → C++ → CUDA | 2026-10-19；`pipeline_20261019_abc_v2` | 在统一真实图片上建立三阶段对照 | 2400 正式请求 |
| 加入 mixed FP16 | 2026-10-19；`pipeline_20261019_abcd` | 推理计算占比高，检验精度变化带来的收益 | 3200 正式请求；已有完整质量 gate |
| 重分析当前 FP16 | 2026-10-21 分析 10-19 原始日志 | 补资源指标、分开静态候选与实测瓶颈 | 本地完成；没有新增板端测量 |
| 独立 FP16 基线与逐层实测 | 2026-10-22；`fp16_profile_20261022_142237_depsfix` | 补 Engine 独立计时、真实层耗时、RSS 与分配日志 | 1200 次正式推理与一次独立 Profile；板端/主机及副本审计通过 |

工程叙述从 Python 起点展开；实际实验日期和批次单独保留。例如首轮 CUDA 对照早于统一 Python 三阶段补测。不同负载、Engine 或频率条件的数字不能直接拼接成累计加速比。

## 统一测速口径与监控要求

后续主要对照采用：同一 Orin/GPU0、batch=1、640×640、相同可信权重及 raw One-to-Many，关闭 TF32。Python 固定 rect=False；性能 NMS 固定 conf=.25、IoU=.7、max_det=300、class-aware。

每轮模型初始化一次，预热 50 个请求，正式测量 400 个。统一三/四阶段用固定 16 张真实 val JPEG，覆盖原图尺寸后按固定顺序分散选图，每张每轮重复 25 次；每次重新读图解码，使用预热后的系统文件缓存，不缓存解码像素。线程环境 OMP/OPENBLAS/MKL/OPENCV 均为 4，记录各库版本与实际实现。

公共请求计时从读图开始到 CPU 检测框可用，包含解码、预处理、传输、推理、同步和后处理；初始化、预热及最终写文件排除。`--benchmark` 不逐请求绘图、写检测文件或打印日志。吞吐用正式循环总时间计算，包含循环记账，不是 `1000 / 推理均值`，也不是视频 FPS。

CPU wall time 与 CUDA event 分开：输入上传、预处理 kernel、TRT 推理、输出 D2H 已嵌在主机执行/等待中，不能再加一遍。Python predict 与 C++ 内部计时边界不同，跨实现仅用公共端到端计时计算加速比。

所有测速报告必须展示：均值/P50/P95、实际循环吞吐；逐阶段和逐轮 CPU/GPU 温度及实际板级功耗最小/平均/最大；CPU/GPU/EMC 观测频率、功耗模式、设备/库/模型身份、输入、线程、预热、次数和轮次。CPU/GPU 利用率、系统 RAM、进程 RSS、引擎分配量能采则采，缺失明确标注，不能填 0 或推算成实测。

以下历史正式窗口均为 tegrastats 名义 100 ms 采样，日志时间戳精度 1 秒；选择时间戳秒与正式循环相交的样本，边界不确定性 ≤1 秒。均值按样本数加权。25W 是模式，W 列是板级 VDD_IN 观测功耗，不是 GPU 单独功耗。频率为观察范围，不能声称锁频或从未降频。

## Python 起点与 C++ 部署

**问题：** 原参考脚本采用 1280 输入，保存检测图并再次绘图，不能直接与 640 输入、无保存的 C++ 调用比较；每请求加载模型或临时分配缓冲也会混入非稳态开销。

**分析：** 检查 `visdrone-assets/code/VisDrone-dataset-python-toolkit/scripts/inference.py` 和现有 C++ Runtime，保留原推理核心，只调整测速外层。Python 应用内部仍会调用 C++/GPU，不能描述为所有运算都在 CPU。

**措施：** [benchmark_python.py](../tools/benchmark_python.py) 复用原有 `YOLO.predict`，固定输入、head、NMS 和 GPU 同步/结果转 CPU 边界；[detect_images.cpp](../src/detect_images.cpp) 复用同一 Executor、预分配缓冲和已有后处理。具体内存所有权见下文。

**结果及边界：** 已建立统一 A/B/C/D 调用；真实结果在三阶段和四阶段各自批次中展示。A→B 同时改变语言、PyTorch→TensorRT、后处理与内存管理，是整体部署收益，不能全归因于 C++ 或 pinned memory。

## CUDA 预处理与首轮 FP32 验证（2026-10-18）

**问题：** 将 CPU resize/letterbox/归一化迁移到 CUDA 后，`wide_odd` 曾从期望 95 个检测变为 96 个。必须先恢复像素和检测一致性，再测速度。

**分析与措施：** 对照真实输入而非放宽检测数量检查，CUDA 对齐 OpenCV uint8 INTER_LINEAR 的 11-bit 定点插值、边缘复制、分阶段截断与取整，显式拆开乘加避免 FMA 收缩影响量化。63 个合成用例、四图 ONNX CPU 回归通过，再验证真实板端 CPU/CUDA 四图；参照、阈值与容差保持原样。

**正式结果：** Orin CC8.7、25W、batch=1、640×640、FP32，同一 Engine/程序，四图 ABBA：CPU→CUDA→CUDA→CPU，每轮预热 50 次、正式 4×100=400 请求，合计 1600。该轮显式跳过 Nsight。

| 路径 | 平均 ms | P50 ms | P95 ms | 请求/秒 |
|---|---:|---:|---:|---:|
| cpu | 213.183 | 210.282 | 271.088 | 4.683 |
| cuda | 206.438 | 198.959 | 267.287 | 4.844 |

温度与功耗单位分别为 °C、W，每格依次为**最小 / 平均 / 最大**。均值按监控样本数加权。

| 阶段/轮次 | CPU 温度 | GPU 温度 | 实际板级功耗 | 样本数 |
|---|---:|---:|---:|---:|
| cpu | 50.312 / 55.133 / 57.468 | 51.750 / 58.582 / 61.500 | 12.162 / 14.868 / 16.712 | 1461 |
| cuda | 55.375 / 56.729 / 57.593 | 58.312 / 60.435 / 61.968 | 13.307 / 15.324 / 17.144 | 1400 |
| 01_cpu | 50.312 / 53.539 / 55.875 | 51.750 / 56.845 / 59.781 | 12.162 / 14.762 / 16.425 | 734 |
| 02_cuda | 55.375 / 56.361 / 57.156 | 58.312 / 60.065 / 61.406 | 13.899 / 15.281 / 17.144 | 695 |
| 03_cuda | 56.562 / 57.092 / 57.593 | 59.250 / 60.799 / 61.968 | 13.307 / 15.366 / 17.116 | 705 |
| 04_cpu | 56.125 / 56.742 / 57.468 | 58.593 / 60.336 / 61.500 | 13.307 / 14.974 / 16.712 | 727 |

| 阶段/轮次 | 活跃 CPU MHz | GPU MHz | EMC MHz | 功耗模式 |
|---|---:|---:|---:|---|
| cpu | 729–1728 | 995–1019 | 2133–3199 | 25W（id 1） |
| cuda | 728–1728 | 995–1019 | 2133–3199 | 25W（id 1） |
| 01_cpu | 729–1728 | 995–1019 | 2133–3199 | 25W（id 1） |
| 02_cuda | 729–1728 | 996–1019 | 2133–3199 | 25W（id 1） |
| 03_cuda | 728–1728 | 995–1019 | 2133–3199 | 25W（id 1） |
| 04_cpu | 729–1728 | 996–1019 | 2133–3199 | 25W（id 1） |

端到端均值减少约 3.16%。这是该负载和环境下的观察；GPU 推理仍占主要时间，不能假设把预处理改成 CUDA 就能获得巨大整体加速。首轮负载与后来的 16 张 JPEG 不同，不能直接把其数字与后批相减归因。该轮未汇总利用率、RAM、进程 RSS 或引擎分配量。

原结果见[首轮 FP32 JSON](results/jetson-fp32-2026-10-18.json)。温度/功耗/频率本次从原完整 summary 恢复，其 SHA256 与公开摘要的 source_summary_sha256 匹配，见[恢复数据与来源](results/performance-history-2026-10-21.json)。这是整理历史记录，不是重跑测速。

## 环境与输入问题修复（2026-10-19）

**问题：** 统一三阶段首次检查缺少 torch；建立 GPU 环境后，Python 四图又出现 99/96/13/0，而固定参照为 99/95/12/0。失败批次没有进入正式测速。

**分析：** 建立独立 GPU venv 并真实验收算术、卷积、矩阵乘及 GPU NMS；保存 GPU 两次输出、CPU 对照和真实输入。板端 CPU/GPU 都出现同样数量，GPU 两次 raw 可重复；把板端输入送进主机相同 ONNX 即复现差异，证明输入差异足以触发失败。不能仅凭 sm_87 架构警告归因。

**措施：** 保留诊断、原参照和失败记录，先隔离验证 opencv-python 4.11.0.86 ARM64 wheel，再由用户正式切换。四图 uint8 输入与参照完全匹配后，实际 GPU 检测恢复 99/95/12/0，框通过原容差；GPU 输入浮点差最大约 5.96e-08。

**结果及边界：** 修复用于恢复输入契约，不是已经单独测得收益的性能优化。缺包与四图失败都不能补造正式速度成绩。详细匹配、计分和验收边界集中在[精度文档](accuracy-validation.md#输入一致性问题如何定位)，安装和恢复命令集中在[开发文档](development.md)。

证据：`outputs/python_diagnosis_20261019_v1/`、`outputs/python_resize_root_cause_20261019/host_onnx_board_input_replay.json`、`outputs/opencv_activation_20261019_v1/`；[OpenCV 候选验收 JSON](results/jetson-python-opencv-2026-10-19.json)另保留正式切换前的隔离验收。失败的 `pipeline_20261019_abc` 独立保留。

## Python → C++ → CUDA 三阶段（2026-10-19）

**问题与分析：** CPU/CUDA 首轮没有 Python 起点，四图也不足以代表更多尺寸；需要复用现有源码，在相同条件下补统一对照。

**措施：** 固定 16 张真实图片和共同端到端边界。`pipeline_20261019_abc_v2` 按 A→B→C→C→B→A，各轮预热 50、正式 400，共 2400 请求；FP32、关闭 TF32，Orin 25W。Python 3.12.3/torch 2.14.0+cu130/torchvision 0.29.0+cu130/Ultralytics 8.4.163/cv2 4.11.0；四线程环境和输入契约同前。

| 阶段 | 平均 ms | P50 ms | P95 ms | 请求/秒 | 相对 Python |
|---|---:|---:|---:|---:|---:|
| python | 254.264 | 253.934 | 271.286 | 3.931 | 1.000× |
| cpp | 190.455 | 189.889 | 218.468 | 5.247 | 1.335× |
| cuda | 184.780 | 184.638 | 211.684 | 5.411 | 1.376× |

温度与功耗单位分别为 °C、W，每格依次为**最小 / 平均 / 最大**。均值按监控样本数加权。

| 阶段/轮次 | CPU 温度 | GPU 温度 | 实际板级功耗 | 样本数 |
|---|---:|---:|---:|---:|
| python | 49.562 / 55.472 / 57.656 | 51.406 / 58.844 / 61.187 | 7.947 / 17.078 / 17.703 | 1784 |
| cpp | 55.562 / 56.397 / 57.000 | 58.281 / 59.979 / 60.781 | 13.956 / 16.293 / 16.948 | 1333 |
| cuda | 56.031 / 56.619 / 57.156 | 58.687 / 60.281 / 61.000 | 13.623 / 16.598 / 17.116 | 1299 |
| 01_python | 49.562 / 54.120 / 56.625 | 51.406 / 57.386 / 60.250 | 13.188 / 17.064 / 17.547 | 891 |
| 02_cpp | 55.562 / 56.133 / 56.656 | 58.281 / 59.694 / 60.500 | 13.956 / 16.269 / 16.869 | 665 |
| 03_cuda | 56.031 / 56.542 / 57.031 | 58.906 / 60.188 / 60.875 | 14.917 / 16.587 / 17.105 | 646 |
| 04_cuda | 56.281 / 56.696 / 57.156 | 58.687 / 60.373 / 61.000 | 13.623 / 16.610 / 17.116 | 653 |
| 05_cpp | 56.375 / 56.659 / 57.000 | 58.781 / 60.263 / 60.781 | 14.389 / 16.316 / 16.948 | 668 |
| 06_python | 55.750 / 56.822 / 57.656 | 57.875 / 60.298 / 61.187 | 7.947 / 17.092 / 17.703 | 893 |

| 阶段/轮次 | 活跃 CPU MHz | GPU MHz | EMC MHz | 功耗模式 |
|---|---:|---:|---:|---|
| python | 728–1346 | 305–917 | 2133–3199 | 25W（id 1） |
| cpp | 729–1344 | 901–917 | 2133–3199 | 25W（id 1） |
| cuda | 729–1344 | 810–917 | 2133–3199 | 25W（id 1） |
| 01_python | 729–1344 | 407–917 | 3199–3199 | 25W（id 1） |
| 02_cpp | 729–960 | 901–917 | 2133–3199 | 25W（id 1） |
| 03_cuda | 729–1344 | 901–917 | 3199–3199 | 25W（id 1） |
| 04_cuda | 729–1344 | 810–917 | 2133–3199 | 25W（id 1） |
| 05_cpp | 729–1344 | 901–917 | 2133–3199 | 25W（id 1） |
| 06_python | 728–1346 | 305–917 | 2133–3199 | 25W（id 1） |

**结果：** A→B 平均下降 25.10%，B→C 再降 2.98%；A→C 累计下降 27.33%。C 的推理平均约 165.287 ms、占请求约 89.45%，因此下一项实验选择 FP16，而不是立即重写更复杂的预处理。

这轮未汇总利用率和 RAM，不能用后来的 FP16 数据填补。详见[三阶段 JSON](results/optimization-benchmark-2026-10-19.json)，完整原始证据在 `outputs/pipeline_20261019_abc_v2/`，归档与匹配源码在 `outputs/pipeline_baseline_20261019_abc_v2/`。

## 加入 mixed FP16 的同批次四阶段（2026-10-19）

**问题：** FP32 的推理计算占比较高。需要在保证质量的前提下检验 FP16，不能预先假定速度或精度。

**分析与措施：** 复用同一 ONNX、C++/CUDA 路径与后处理，构建内部 mixed FP16/FP32、FP32 I/O 且关闭 TF32 的 Engine；完成两个划分各 8 图和全量质量检查后，绑定 engine、runner、设备及源码生成 gate。构建中出现的 CMake 架构缓存类型问题修复后继续已有 Engine，未放宽验证。

**正式实验：** `pipeline_20261019_abcd` 重新同轮测量 A→B→C→D→D→C→B→A。固定 16 张 JPEG、每轮预热 50、正式 400，总共 3200 请求，每阶段 800 请求；不是把上一批 ABC 和另一次 D 拼接。Orin CC8.7、TensorRT 10.16.2.10、CUDA runtime 13020、25W，Python/OpenCV 版本及四线程环境同三阶段。

| 阶段 | 平均 ms | P50 ms | P95 ms | 请求/秒 | 相对 Python | 相对前阶段 |
|---|---:|---:|---:|---:|---:|---:|
| A Python / PyTorch FP32 | 254.043 | 253.858 | 271.349 | 3.935 | 1.000× | — |
| B C++ / TensorRT FP32 / CPU preprocess | 190.396 | 189.810 | 217.499 | 5.249 | 1.334× | 1.334× |
| C C++ / TensorRT FP32 / CUDA preprocess | 184.702 | 184.548 | 211.932 | 5.414 | 1.375× | 1.031× |
| D C++ / TensorRT mixed FP16 / CUDA preprocess | 53.485 | 53.889 | 79.860 | 18.692 | 4.750× | 3.453× |

温度与功耗单位分别为 °C、W，每格依次为**最小 / 平均 / 最大**。均值按监控样本数加权。

| 阶段/轮次 | CPU 温度 | GPU 温度 | 实际板级功耗 | 样本数 |
|---|---:|---:|---:|---:|
| python | 49.875 / 56.012 / 58.687 | 52.062 / 59.406 / 62.250 | 9.936 / 17.110 / 17.625 | 1779 |
| cpp | 55.468 / 56.619 / 57.718 | 58.375 / 60.216 / 61.500 | 12.991 / 16.301 / 16.948 | 1339 |
| cuda | 55.906 / 56.584 / 57.468 | 58.968 / 60.272 / 61.312 | 13.544 / 16.615 / 17.183 | 1295 |
| fp16 | 55.562 / 55.987 / 56.437 | 57.437 / 59.066 / 59.937 | 12.379 / 15.378 / 15.914 | 379 |
| 01_python | 49.875 / 54.214 / 56.687 | 52.062 / 57.491 / 60.156 | 16.216 / 17.093 / 17.547 | 886 |
| 02_cpp | 55.468 / 56.084 / 56.625 | 58.375 / 59.658 / 60.437 | 14.429 / 16.289 / 16.948 | 667 |
| 03_cuda | 56.000 / 56.467 / 56.968 | 58.968 / 60.157 / 60.875 | 13.544 / 16.627 / 17.183 | 649 |
| 04_fp16 | 55.812 / 56.095 / 56.437 | 58.031 / 59.183 / 59.937 | 13.781 / 15.390 / 15.914 | 191 |
| 05_fp16 | 55.562 / 55.877 / 56.218 | 57.437 / 58.948 / 59.593 | 12.379 / 15.366 / 15.875 | 188 |
| 06_cuda | 55.906 / 56.701 / 57.468 | 58.968 / 60.387 / 61.312 | 14.878 / 16.602 / 17.155 | 646 |
| 07_cpp | 56.625 / 57.149 / 57.718 | 59.312 / 60.769 / 61.500 | 12.991 / 16.314 / 16.948 | 672 |
| 08_python | 56.468 / 57.795 / 58.687 | 59.281 / 61.306 / 62.250 | 9.936 / 17.127 / 17.625 | 893 |

| 阶段/轮次 | 活跃 CPU MHz | GPU MHz | EMC MHz | 功耗模式 |
|---|---:|---:|---:|---|
| python | 728–1344 | 305–917 | 2133–3199 | 25W（id 1） |
| cpp | 729–1344 | 611–917 | 2133–3199 | 25W（id 1） |
| cuda | 729–1344 | 901–917 | 2133–3199 | 25W（id 1） |
| fp16 | 364–1344 | 509–917 | 3199–3199 | 25W（id 1） |
| 01_python | 728–1344 | 896–917 | 3199–3199 | 25W（id 1） |
| 02_cpp | 729–1344 | 900–917 | 2133–3199 | 25W（id 1） |
| 03_cuda | 729–1344 | 901–917 | 2133–3199 | 25W（id 1） |
| 04_fp16 | 364–1344 | 900–917 | 3199–3199 | 25W（id 1） |
| 05_fp16 | 364–1344 | 509–917 | 3199–3199 | 25W（id 1） |
| 06_cuda | 729–1344 | 901–917 | 3199–3199 | 25W（id 1） |
| 07_cpp | 729–1344 | 611–917 | 2133–3199 | 25W（id 1） |
| 08_python | 729–1344 | 305–917 | 2133–3199 | 25W（id 1） |

**结果：** A→D 平均延迟下降 78.95%、累计 4.750×；C→D 3.453×。FP16 实际板级功耗均值 15.378 W，相比同批 C 的 16.615 W 低约 7.44%。这仅描述两轮观察，不证明长期统计显著或热稳定性。

**归因：** A→B 是整体部署变化；B→C 使用相同 FP32 Engine 改变预处理；C→D 在同 C++/CUDA 路径切换 Engine 精度。FP16 质量验收是 TRT FP32 参考，不是已完成原生 PyTorch 的全量 AP。

详见[四阶段 JSON](results/optimization-four-stage-2026-10-19.json)和[精度对照](accuracy-validation.md#onnx-fp32-与-fp16-全量结果)。完整实验在 `outputs/pipeline_20261019_abcd/`，383 个文件和 65 个匹配源码的归档在 `outputs/pipeline_milestone_20261019_abcd/`。全量图片质量和测速使用不同 NMS 候选参数，各自记录。

## 四阶段内部开销：已测与待测

2026-10-21 从同一批 `pipeline_20261019_abcd` 的原始 CSV 重算，每阶段均合并两轮共 800 请求，核对历史清单 191 个文件，并确认完整请求的平均/P50/P95 与正式总表一致。以下没有新增板端测量，单位为 ms，展示平均值。

| 已记录范围 | A Python/PyTorch | B C++/TRT FP32 CPU 预处理 | C C++/TRT FP32 CUDA 预处理 | D C++/TRT mixed FP16 CUDA 预处理 |
|---|---:|---:|---:|---:|
| 读图/解码 | 12.139 | 17.099 | 16.996 | 16.289 |
| Python predict＋结果转 CPU | 241.904 | — | — | — |
| CPU 完整预处理 | 未拆测 | 5.471 | — | — |
| 几何计算（CUDA 路径） | 未拆测 | 已含于 CPU 预处理 | 0.000226 | 0.000213 |
| 主机输入准备 | 未拆测 | 0.697 | 0.473 | 0.450 |
| H2D（GPU event） | 未拆测 | 0.262 | 0.157 | 0.155 |
| CUDA 预处理 kernel（event） | 未拆测 | — | 1.075 | 1.065 |
| GPU 输入阶段（含上传/kernel） | 未拆测 | H2D 见上行 | 1.248 | 1.235 |
| 模型推理（GPU event） | 未拆测 | 166.039 | 165.201 | 34.886 |
| D2H（GPU event） | 未拆测 | 0.026 | 0.026 | 0.028 |
| 主机传输/执行/等待合计 | 未拆测 | 166.510 | 166.618 | 36.310 |
| CPU 后处理含 NMS | 未拆测；库后处理在 predict 内 | 0.603 | 0.600 | 0.423 |
| 完整请求 | 254.043 | 190.396 | 184.702 | 53.485 |

“未拆测”表示没有单独保存该项，“—”表示该实现没有对应独立范围，均不能填为 0。A 的 predict 合计包含库预处理、模型计算、库后处理/NMS、结果转 CPU 和同步，不能把 241.904 ms 全当成 PyTorch 模型计算，也不能把 A−B 的差直接当作 Python 解释器开销。A 的独立传输/推理/NMS 时间需要板端补测，历史三列 CSV 无法事后恢复。

B 的 preprocess_ms 是完整 CPU 图像预处理；C/D 同名字段只覆盖几何参数计算，主要图像预处理在 GPU kernel。因此不能用 B 的 5.471 ms 与 C 的 0.000226 ms 计算预处理加速比。CUDA kernel 融合了 resize、填充、通道转换、布局与归一化，现有计时仅能报告这个整体。

表中有包含关系：GPU 输入阶段含 H2D/kernel；主机执行合计含输入、推理、输出回传与等待；完整请求又包含读图、输入准备和后处理。CUDA 路径 h2d_ms 与 upload_ms 是同一上传计时，不能重复计算。各行和各行的 P50/P95 都不可直接全部相加。

从细项可见，C→D 的主要变化是模型推理区间从 165.201 ms 降到 34.886 ms，预处理 kernel 仍约 1.07 ms；这比只看总体加速比更能定位收益。B→C 则把完整 CPU 图像预处理移到 CUDA 路径，但端到端改善还同时受原图上传、准备和其他区间波动影响，不能只比较两段不同边界的预处理数字。

| 更细的开销 | 现有证据 | 后续如何取得 |
|---|---|---|
| 文件读取与 JPEG 解码分别耗时 | 仅保存 cv::imread 整体 | 单独诊断读取/解码，记录缓存策略及计时扰动 |
| A 的预处理、PyTorch 推理、NMS、传输 | 仅有 predict＋转 CPU 合计 | 优先复用库已有计时，再单独采集 PyTorch/CPU/GPU 诊断 |
| B 的 resize/颜色转换/归一化各自耗时 | 合在完整 CPU 预处理中 | 单独诊断调用区间，不覆盖原正式测速记录 |
| C/D CUDA 预处理内部步骤 | 一个融合 kernel 的整体时间 | 检查 kernel 访存、占用和执行，不能从总时间硬分配给每项操作 |
| TensorRT Conv/MatMul/Softmax/Reformat 逐层 | 10-19 只保存结构；10-22 已补现有 FP16 Engine 实测 | 见[独立结果](#fp16-独立测速与逐层结果2026-10-22)；FP32 逐层按需要另做 |
| CPU 筛选、排序、NMS、坐标还原分别耗时 | 合在后处理计时 | 独立诊断 CPU 后处理，必要时采样函数调用 |
| kernel launch、GPU 空隙、同步等待、分配/复制 | 没有这批的细粒度 trace | Nsight Systems；硬件支持时再用 Nsight Compute |
| 进程 RSS、引擎分配与峰值内存 | 10-19 仅系统 RAM；10-22 FP16 trtexec 已另采 RSS/HWM 与 context 日志 | 范围见[独立结果](#fp16-独立测速与逐层结果2026-10-22)；不回填应用旧批次，也不等于独占 GPU 峰值 |

各已测项的平均/P50/P95、请求数、源 CSV 哈希和同批温度/功耗/频率保存在[细分 JSON](results/optimization-stage-details-2026-10-21.json)与[细分 CSV](results/optimization-stage-details-2026-10-21.csv)。重算脚本与完整记录在 `outputs/pipeline_stage_detail_20261021/`。初始化耗时在原 session/summary.json 中单独记录，不属于这张稳态请求表。

诊断采集与正式基线分开，连接 Jetson 后再补缺项。不能将未测项估算成实测，也不把 profiler 带来的额外耗时混进原 A/B/C/D 成绩。

## 内存与数据流实现及验证边界

**问题：** 请求内重复初始化、临时内存分配、复制与不清楚的资源所有权会影响性能和稳定性；系统 RAM 总量也不能当作模型显存。

**已有实现：** [tensorrt_executor.cpp](../runtime/tensorrt_executor.cpp) 持有一个 runtime/engine/context、一个 stream 与计时事件；[buffer_pool.cpp](../runtime/buffer_pool.cpp) 一次分配 host/device 输入输出，通过 lease 复用，支持 pageable/pinned。`detect_images` 跨预热与正式请求复用 Executor。CUDA 预处理先在计时外扫描源图最大尺寸，分配固定 BGR host/device staging 容量，再逐请求重新解码、复制和上传，超容量直接失败。

| 数据路径 | 当前操作 |
|---|---|
| CPU 预处理 | CPU BGR 解码 → CPU letterbox/RGB/CHW → 复制到 host 输入 → H2D → TRT → D2H → CPU NMS |
| CUDA 预处理 | CPU BGR 解码 → 复制到 pinned staging → 原图 H2D → CUDA letterbox/RGB/CHW → 同 stream TRT → D2H → CPU NMS |

`runWithCudaInput()` 由受约束 writer 在同一 stream 写 device 输入，免去先在 CPU 生成完整 FP32 CHW 再上传的路径；仍有原图上传、输出回传与同步，不能称为零拷贝或完全异步。

固定 FP32 输入逻辑大小为 4,915,200 字节，输出 504,000 字节；一个 slot 的 host+device 输入输出共 10,838,400 字节。**这是接口缓冲大小计算，不是实测总内存**，不含 Engine、context workspace、BGR staging、图像、框容器、库缓存及 allocator 对齐。混合 FP16 保留 FP32 I/O，因此不能把这些接口缓冲直接减半。

Executor 是阻塞、串行、非线程安全的。成功完成后才允许访问输出，下一次请求使上次输出失效；GPU 异常后不继续复用。销毁前等待工作完成，再按 context、lease/缓冲、事件/stream、Engine/runtime 的依赖释放；RAII 和异常路径由主机模拟检查覆盖。

**已证明与未证明：** 源码与请求记录证明模型加载和主要固定缓冲没有逐请求重建，输入/输出数值有回归；尚无 pinned 对 pageable、复用对逐次分配的独立同条件性能实验，也未证明所有路径无动态分配。不能把总体 A→B 的收益都归因于内存管理。后续通过 Nsight 与进程/引擎内存采样检查实际分配、同步和复制，再决定是否更改。

## 当前 FP16 耗时与资源补全（2026-10-21）

**问题：** 已有正式测速没有汇总利用率和共享 RAM，单看端到端数字也无法选择下一项优化。

**分析与措施：** [analyze_fp16_project.py](../tools/analyze_fp16_project.py) 在本地核对历史清单 191 个文件哈希，独立重算 04/05_fp16 两轮 800 条请求及 379 个正式窗口 tegrastats 样本；同时从真实权重/ONNX/Inspector 获取结构候选。Jetson 当时未连接，因此没有新兼容性检查或板端推理。

| 范围 | 平均 ms | P50 ms | P95 ms |
|---|---:|---:|---:|
| 读图/解码 | 16.288770 | 16.406168 | 42.483684 |
| 主机输入准备 | 0.450010 | 0.510374 | 0.768809 |
| 图像 H2D（event） | 0.155051 | 0.165088 | 0.288160 |
| 预处理 kernel（event） | 1.065190 | 1.062048 | 1.118976 |
| GPU 输入阶段（含上传/kernel） | 1.235291 | 1.235776 | 1.273280 |
| TRT enqueue 事件区间 | 34.886330 | 34.932064 | 35.189121 |
| D2H（event） | 0.028142 | 0.028256 | 0.030176 |
| 主机传输/执行/等待合计 | 36.309936 | 36.319466 | 36.614860 |
| CPU 后处理含 NMS | 0.423081 | 0.429433 | 0.584840 |
| 完整请求 | 53.484600 | 53.889375 | 79.860394 |

| 正式窗口指标 | 最小 | 平均 | 最大 |
|---|---:|---:|---:|
| CPU °C | 55.562 | 55.987 | 56.437 |
| GPU °C | 57.437 | 59.066 | 59.937 |
| 板级输入 W | 12.379 | 15.378 | 15.914 |
| 系统 CPU %（列出核心平均） | 4.500 | 8.676 | 23.667 |
| GPU % | 0.000 | 68.361 | 99.000 |
| EMC % | 22.000 | 24.786 | 25.000 |
| 系统共享 RAM 已用 MB | 1749.000 | 1995.121 | 2028.000 |
| 系统 RAM 总量 MB | 7485.000 | 7485.000 | 7485.000 |


本次重算仍对应 10-19 的 Orin 25W、固定 16 图、batch1/640、每轮预热 50 次和正式 400 次。观测 CPU 364–1344 MHz、GPU 509–917 MHz、EMC 3199 MHz。逐轮温度/功耗/频率就是上面四阶段表的 04_fp16/05_fp16；100 ms 名义采样、1 秒时间戳和边界不确定性保持同一口径。

RAM 是全系统 CPU/GPU 共享内存，CPU 是所有列出核心的平均忙碌率，离线核心按 0；均不是推理进程独占资源。GPU 利用率均值 68.361% 不能直接判定“GPU 算力不足”或“明显空闲”，需要时间线。进程 RSS、Engine 分配量和长时峰值未采集。

**当前结论：** 推理事件区间占端到端约 65.23%，读图解码占约 30.46%。逐图片中有一张平均解码约 42.374 ms、请求约 79.925 ms；推理 P95 为 35.189 ms，而请求 P95 为 79.860 ms。解码与请求 Pearson r≈0.999499，但请求包含解码，相关性本身不构成独立因果证明。

10-21 当时的静态候选包括高计算量 C3k2、大特征图和 68 个 Reformat，不能由数量或 GFLOPs 推断层耗时；其后 10-22 已补独立 trtexec 和逐层实测，见后节。这里的历史 inference_ms 仍只是应用中的 CUDA-event 区间，排除了显式输入预处理和 H2D/D2H，不因新微基准而改变范围。

![当前 FP16 基线分布](results/fp16_baseline-2026-10-21.svg)

完整条件、逐轮和逐图片数据见[FP16 重算 JSON](results/fp16-baseline-2026-10-21.json)，本地 `outputs/model_fp16_analysis_20261021/` 保留结构/基线报告、逐请求/监控/逐图片 CSV、图表、匹配源码和哈希清单。保留这些实验报告作为证据，日常叙述更新本文件。

## 复现分析与性能实验

本地只读分析和历史日志重算，不需要连接 Jetson；选未占用目录，正确时看到结构、800 请求/379 监控样本、图表三条 PASS：

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  analysis_run="outputs/model_fp16_analysis_$(date +%Y%m%d_%H%M%S)"
  .venv/bin/python tools/analyze_fp16_project.py structure --output "$analysis_run/structure"
  .venv/bin/python tools/analyze_fp16_project.py baseline --output "$analysis_run/baseline"
  .venv/bin/python tools/plot_fp16_analysis.py "$analysis_run"
  .venv/bin/python tests/fp16_project_analysis_test.py
)
```

已有完整四阶段记录只需主机审计，不重跑推理：

```bash
.venv/bin/python tools/pipeline_benchmark.py audit outputs/pipeline_20261019_abcd
```

确需重新建立同条件四阶段对照时，先连接板子、恢复依赖/时钟并核对质量 gate；在主机交互终端使用新的批次名：

```bash
JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python   bash tools/run_pipeline_benchmark.sh --check zhang@192.168.50.2
JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python PIPELINE_FP16_BATCH=trt_fp16_20261019   bash tools/run_pipeline_benchmark.sh --run --with-fp16   zhang@192.168.50.2 "pipeline_abcd_$(date +%Y%m%d_%H%M%S)"
```

成功完成八轮后生成 `PERFORMANCE_COMPLETE.txt`、`optimization_summary.json`、`optimization_report.md`，并保留逐轮 CSV、监控、环境和输入/源码哈希。后续专项 FP16 Profile 已于 10-22 完成，当前可提出 INT8 方案，不必为了整理文档重跑八轮。四图 FP32/FP16 ABBA 仅是另一个可选专项，尚未在本批次实际运行，不写成既有成绩。

### FP16 独立采集工具与复现

2026-10-21 已完成 [fp16_engine_profile.py](../tools/fp16_engine_profile.py) 和[主机启动脚本](../tools/run_fp16_engine_profile.sh)。本地检查覆盖真实输入/静态绑定、正式与 Profile 分离、时间/资源窗口、层归属和可迁移审计，属于工具检查，不是 GPU 成绩。本阶段仍复用 `trt_fp16_20261019` 的质量 gate 与现有 Engine。

2026-10-22 用户已确认推进本大步。本地检查只找到工具准备记录；用户随后在交互终端成功登录，得到 `NO_EXISTING_PROFILE_EVIDENCE`。首次批次 `fp16_profile_20261022_141432` 同步完成后，在 Python 导入阶段报 `ModuleNotFoundError: compare_cuda_preprocess`，未进入参数解析、预检、Engine 加载或正式推理。旧目录仅有 callers、bundle、quality gate 和报错日志，已保留。

原因是原测试在完整 `tools/` 目录运行，而实际只同步了六个私有调用文件。现已把 `compare_cuda_preprocess.py` 及其传递依赖 `compare_multi_image.py`、`compare_image_detection.py` 加入同步清单、源码快照和哈希审计。新增回归从实际 Bash 同步清单构造隔离目录，用 `python -E -S` 在无项目导入路径、无 site-packages 条件下运行 plan 和合成证据审计，修复前可复现错误，修复后通过；相关工具检查共 23 项通过。27 个质量链路源码与失败目录字节均保持不变，未改 Engine 或测量设置。见[修复检查 JSON](results/fp16-profile-tools-2026-10-22.json)；该 JSON 是工具检查，不是 GPU 成绩。随后新批次已取得真实结果，见下一节；当前无需再次采集。推进顺序保持关键 FP16 基线与一次 Profile → 首版 INT8 PTQ → 按精度/性能结果选择优化。

在主机 VS Code 的交互终端执行下面整块，按提示输入 SSH 和监控所需 sudo 密码；保持其他推理任务停止。先只读检查已有正式或部分证据；若找到则列出路径并结束本块，先取回审计，避免重复采集。只有未找到证据时才启动新批次：

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  profile_evidence=$(ssh -F /dev/null -o IdentitiesOnly=yes \
    -o ConnectTimeout=10 zhang@192.168.50.2 \
    "find /home/zhang/Jetson-VisDrone/outputs \
      -type d -path '*/fp16_profile_*/measurement' -print -o \
      -type f \\( -name PROFILE_COMPLETE.txt -o -name layers.derived.csv \\) -print")
  if [[ -n "$profile_evidence" ]]; then
    printf 'FOUND_EXISTING_PROFILE_EVIDENCE\n%s\n' "$profile_evidence"
    printf '先取回并审计上述完整或部分结果，本次没有启动新测速。\n'
    exit 0
  fi
  printf 'NO_EXISTING_PROFILE_EVIDENCE：开始现有 FP16 Engine 的新批次采集。\n'
  profile_batch="fp16_profile_$(date +%Y%m%d_%H%M%S)"
  bash tools/run_fp16_engine_profile.sh zhang@192.168.50.2 "$profile_batch"
  cat "outputs/$profile_batch/measurement/PROFILE_COMPLETE.txt"
  cat "outputs/$profile_batch/measurement/report.md"
)
```

找到证据时正确输出为 `FOUND_EXISTING_PROFILE_EVIDENCE` 和路径；这只证明发现文件，尚不代表审计通过。检查时 SSH 失败会立即停止，不会被当成“没有已有结果”而继续采集。

未找到证据时先出现 `NO_EXISTING_PROFILE_EVIDENCE`，随后主机 `[host 1/4]` 同步私有调用快照、`[host 2/4]` 板端预检与三轮纯推理/一轮独立 Profile、`[host 3/4]` 取回、`[host 4/4]` 主机独立审计。最终标记为 `PASS: existing FP16 pure inference, separate per-layer profile and formal-interior monitoring audited.`。正式与逐层日志分别保存在 `measurement/01_baseline` 至 `03_baseline` 和 `04_profile/run.log`，运行中暂时没有逐次输出属于正常情况。

| 内容 | 固定设置/输出 |
|---|---|
| Engine/输入 | 现有 accepted mixed FP16；scene 真实图的固定 FP32 张量，batch1/640；不使用随机输入 |
| 正式测速 | 3 轮，每轮 warmUp=2000ms、iterations≥400、duration=0、infStreams=1，`--noDataTransfers`，不启用 CUDA Graph/spin wait；记录实际次数 |
| 逐层 Profile | 另起 trtexec，`--dumpProfile --exportProfile --separateProfileRun`；不混入三轮正式速度 |
| 资源 | 100ms 采样，正式内部保守窗口的温度/板级功耗/频率/利用率/系统 RAM；另采进程 RSS、CPU 和生命周期 VmHWM |
| 结果文件 | `summary.json`、`report.md`、`layers.derived.csv`、`layer_types.derived.csv`、`modules.derived.csv`、逐轮原始时间 JSON 与派生监控 CSV |
| 身份与恢复 | 私有 callers/source_snapshot、引擎与输入哈希、前后资产清单；失败保留部分证据，不覆盖既有批次 |

trtexec 的 GPU 时间零点不等于进程启动。资源窗口使用进程启动/退出上下界与正式 GPU 时间跨度构造**正式循环内部子集**，再内缩250ms并向内取整到完整秒；不声称覆盖全部正式请求。假设 GPU 事件毫秒代表经过时间，检测墙钟跳变或无足够内部窗口时停止验收。VmHWM 是采样观察到的进程生命周期高水位，包含启动/预热；Engine/context 的内存日志仅为分配变化观测，缺失时标为不可用。

独立 Profile 进程还另表报告温度、功耗、频率、利用率和 RAM/RSS，其范围包括加载、预热及内部两次运行；这组诊断资源不合并进三轮正式基线的资源均值。

这是单张固定预处理张量的 Engine 微基准，既不解码 JPEG，也不执行 NMS。TensorRT10.16 在集成 GPU 跳过传输时会使用 managed I/O，且 trtexec 可预先 enqueue，与现有阻塞 C++/pinned 路径的边界及分配方式不同；不能把两者差值当作一次已经完成的优化。

Inspector 中 Concat 别名片段不能代替完整输出形状，工具再从实际运行日志检查 input=1x3x640x640、output=1x15x8400 与真实输入加载。逐层合并按 `timeMs/全局Profiler次数` 摊销，CSV 另保留 NVIDIA 的逐层自身调用平均；跨模块融合保留联合归属，不任意拆分。未知归属显示 unmapped，不计成零开销。

仅预览用 `bash tools/run_fp16_engine_profile.sh --plan`，不连接板子。`--check` 会新建私有调用目录并检查资产/工具，但不启动推理。默认用 `ssh -F /dev/null` 绕过当前全局 SSH 配置权限问题，保留正常主机密钥校验；可用 `JETSON_SSH_CONFIG` 指定自有配置。当前工具会话没有免密认证，需要用户在上述交互终端登录。

依据为 NVIDIA [10.16 trtexec 选项](https://github.com/NVIDIA/TensorRT/blob/release/10.16/samples/common/sampleOptions.cpp)、[时间/层 Profile 导出](https://github.com/NVIDIA/TensorRT/blob/release/10.16/samples/common/sampleReporting.cpp)、[推理与集成 GPU 内存实现](https://github.com/NVIDIA/TensorRT/blob/release/10.16/samples/common/sampleInference.cpp)。真实采集和审计结果如下。

## FP16 独立测速与逐层结果（2026-10-22）

**目的与身份：** 批次 `fp16_profile_20261022_142237_depsfix` 只加载现有 accepted mixed FP16 Engine，SHA256 仍为 `561dc85a3f279875dcf8751236ed4c09bebba2f6b5d860daa54961e7fc07870b`。固定 scene 真实 FP32 输入、batch1/640、raw O2M、FP32 I/O；Orin CC8.7，TensorRT 10.16.2.10、CUDA runtime/driver API 13020，四线程环境，25W 模式 id1。三轮各预热 2000ms、实际正式 400 次，单 stream、`--noDataTransfers`，无 CUDA Graph/spin wait。没有 JPEG 解码、预处理或 NMS；另起一次独立逐层 Profile。

**审计：** 板端与主机已通过，随后完整复制 7.8MB 的 measurement 目录，在副本上独立重算。68 个原始清单条目校验通过，summary/report/三份层表与原文件逐字节一致；保护原目录全部 81 个文件的哈希。九个调用源文件及 27 个质量链路源码与记录匹配，前后资产清单一致，四轮功耗模式一致。完整数据见[实测 JSON](results/fp16-engine-profile-2026-10-22.json)；原始证据仍在 `outputs/fp16_profile_20261022_142237_depsfix/measurement/`，本轮复审在 `outputs/fp16_profile_review_20261022_142705/`。

### 正式 Engine 微基准

| 轮次 | 实际次数 | GPU 平均 ms | P50 ms | P95 ms | GPU 请求/秒 |
|---|---:|---:|---:|---:|---:|
| 01_baseline | 400 | 31.828048 | 32.046900 | 32.229200 | 31.417198 |
| 02_baseline | 400 | 31.885623 | 32.119400 | 32.161100 | 31.360571 |
| 03_baseline | 400 | 31.833656 | 32.072500 | 32.161100 | 31.411771 |
| 合并 | 1200 | 31.849109 | 32.076200 | 32.167700 | 31.396492 |

三轮均值的最大与最小之差占合并均值 0.180772%；在本次短测范围内重复性较好。P50/P95 由逐次 computeMs 按 nearest-rank 重算，吞吐按正式 GPU 时间跨度计算。监控名义周期 100ms，tegrastats 时间戳分辨率 1 秒，采用前节说明的保守正式内部子集；以下时间均为 Asia/Shanghai，均值按样本数加权。

| 轮次/正式内部窗口 | CPU °C 最小/平均/最大 | GPU °C 最小/平均/最大 | 实际板级 W 最小/平均/最大 | 样本 |
|---|---:|---:|---:|---:|
| 01；14:22:57–14:23:06 | 48.531/49.774/51.031 | 51.718/53.200/54.562 | 21.401/21.543/21.790 | 78 |
| 02；14:23:12–14:23:23 | 51.593/52.768/53.875 | 55.468/56.774/57.875 | 21.366/21.468/21.560 | 96 |
| 03；14:23:28–14:23:39 | 54.031/54.845/55.687 | 58.218/59.137/60.156 | 21.444/21.511/21.560 | 95 |
| 合并内部窗口 | 48.531/52.633/55.687 | 51.718/56.572/60.156 | 21.366/21.505/21.790 | 269 |

| 轮次 | 活跃 CPU MHz | GPU MHz | EMC MHz | 正式 RSS MiB 最小/平均/最大 | 观测生命周期 VmHWM 最大 MiB |
|---|---:|---:|---:|---:|---:|
| 01_baseline | 363–729 | 996–1014 | 3199 | 792.625/792.982/796.555 | 796.555 |
| 02_baseline | 363–729 | 1002–1014 | 3199 | 798.758/802.111/803.699 | 803.699 |
| 03_baseline | 363–1728 | 1002–1014 | 3199 | 803.211/803.294/803.492 | 803.492 |
| 合并 | 363–1728 | 996–1014 | 3199 | 792.625/799.862/803.699 | 803.699 |

系统 CPU 利用率最小/平均/最大为 6.667/9.727/14.000%，GPU 为 98.000/98.978/99.000%；系统共享 RAM 已用 1451/1490.301/1550MB，总量 7485MB。进程 CPU 为 39.550/52.702/69.566%（100%=一核）。RSS 独立采样，VmHWM 包含加载与预热；系统 RAM 不能当作模型独占内存。日志显示加载 Engine 约 110MiB、context device memory size 53.9062MiB，创建 context 时 TRT-managed GPU 分配变化 +54MiB、当时累计 160MiB；这是日志中的范围和分配变化，不是独占 GPU 峰值。

### 独立逐层诊断

Profile 进程范围为 14:23:40.527–14:24:11.024，含加载、预热、未挂 profiler 和挂 profiler 的内部运行。独立诊断监控同为名义 100ms，269 个样本、边界不确定性≤1秒：CPU °C=54.875/57.039/58.625，GPU °C=56.312/61.148/62.593，板级 W=8.652/21.225/21.754；CPU 363–1728MHz、GPU 997–1018MHz、EMC 2133–3199MHz，25W/id1。诊断资源不合入正式基线资源。

Profiler 全局调用数为 462，334 个条目全部匹配 Inspector；平均层时间按 `timeMs/462` 摊销，可相加的层均值和为 32.590213ms。这里使用实际导出的回调集合，不宣称它与正式 400 次采样集合相同；它与未挂 profiler 的正式计时范围不同，不能替代上表的 Engine 延迟。

| Engine 类型/组合 | 条目数 | 层均值和 ms | 占逐层时间和 % |
|---|---:|---:|---:|
| 三类卷积实现合计 | 152 | 27.204347 | 83.474 |
| CaskConvolution | 88 | 20.057714 | 61.545 |
| CaskJitConv | 26 | 3.753853 | 11.518 |
| CaskGemmConvolution | 38 | 3.392780 | 10.410 |
| Reformat | 68 | 2.863035 | 8.785 |
| PointWiseV2 | 41 | 1.628564 | 4.997 |

表中三类卷积合计包含其后面三行，不能再次相加。其余类型和完整排名见 JSON/CSV。已记录的 NoOp/Constant 独立 Profile 时间为零，不表示这些图结构没有语义或融合影响。

| 模块分组（前五及未归属项） | 条目数 | 层均值和 ms | 占逐层时间和 % |
|---|---:|---:|---:|
| model.2 C3k2 | 26 | 5.447551 | 16.715 |
| model.16 C3k2 | 22 | 3.206001 | 9.837 |
| model.23 Detect | 71 | 2.928306 | 8.985 |
| model.4 C3k2 | 22 | 2.908323 | 8.924 |
| model.13 C3k2 | 24 | 2.471512 | 7.584 |
| unattributed（kgen） | 12 | 0.450495 | 1.382 |

单个融合层以 model.5 Conv+SiLU（1.836212ms）和 model.3 Conv+SiLU（1.681461ms）居前；模块整体则以 model.2 居首。Inspector 未匹配条目数为零，但 12 个 kgen 仍缺少明确的 PT 模块归属，两者不可混为“全部模块已映射”。跨模块融合继续保留联合归属，不按名称拆分耗时。

**结论与限制：** 卷积实现是主要开销，Reformat 的代价已量化；不能再把 68 个转换的数量当成它最耗时的证据。当前三轮、一次逐层和关键资源已足以完成本大步并提出首版 INT8；不要求先消除全部格式转换或完成 FP16 深度优化。逐层性能热点也不能直接作为 INT8 精度敏感层。

本项是单张固定张量的 Engine 微基准，trtexec 的 enqueue ahead、managed I/O 和观测频率与 10-19 阻塞 C++/pinned 应用不同，不能拼接计算新的优化加速比，也不能称为视频 FPS。三轮短测不证明长期热稳定、无降频或统计显著；本次未重测精度，原生 PT 全量参照仍待补齐。

仅复审时在主机运行下列整块，复制证据后重算，不连接板子或启动推理；正确时生成副本的 `PROFILE_COMPLETE.txt` 并显示 PASS：

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  review_dir=$(mktemp -d outputs/fp16_profile_reaudit_$(date +%Y%m%d_%H%M%S).XXXXXX)
  cp -a outputs/fp16_profile_20261022_142237_depsfix/measurement "$review_dir/measurement"
  .venv/bin/python tools/fp16_engine_profile.py audit "$review_dir/measurement"
)
```

## 下一步与优化优先级

| 优先级 | 证据/待解问题 | 下一项实验 | 复杂度与精度风险 |
|---|---|---|---|
| 已完成参照 | FP16 独立计时和逐层实测已取得 | 保留已审计的三轮基线、一次 Profile、资源与进程内存 | 原始 Engine 与证据不改写，复审使用副本 |
| 首版对照已记录 | ModelOpt val精度失败；纯推理有收益，应用计时审计失败 | 下一大步分别定位量化误差和计时不一致，等用户确认 | 保留失败证据，单因素候选，不放宽验收线 |
| 按对照选择 | 读图/解码约占 30.46%，部分图片长尾明显 | 固定像素和输出做解码实现/调度单因素实验 | 中等；像素、顺序和缓存策略需回归 |
| 按证据选择 | GPU 输入约 1.24 ms、后处理约 0.42 ms | 先查复制、临时分配及同步，再决定是否改动 | 相对收益空间较小，不优先盲目重写 |

前述 FP16 基线/Profile 大步已完成；ModelOpt首版结果及失败边界见下文。后续需要新批次时仍先查已有证据，核对设备、时钟、Engine 和输入身份；正式测速与独立 Profile 分离，资源和内存边界分别记录。INT8 的正式速度比较需同批次伴随复测 FP16，不能只与本次或 10-19 的历史数字相减。

TensorRT 10.16 的 `--warmUp` 单位为毫秒，`--iterations` 是最少次数；必须记录实际运行次数，不能把 trtexec 写成严格预热 50 次/正式恰好 400 次。独立 Engine 与完整应用属于不同范围，保留各自边界，不直接把差值全归因于调用语言。

Nsight Systems 用于 kernel/同步/空隙/传输证据；Nsight Compute 是否可用、计数器权限和采集扰动实际探测后再决定。当前已有 Engine 逐层实测，尚无本批次 kernel 级时间线或计数器证据。

现有 Engine 加载、三轮正式基线、一次独立逐层 Profile 与关键资源已满足本步范围；短测波动和测量边界已记录。后续若出现无法解释的波动、必需监控缺失或审计失败，应先处理；完整 Nsight 分析、全部 Reformat 消除和 FP16 深度优化并非进入首版 INT8 的条件。

首版 INT8 对照保留原 FP16 Engine 与证据，使用 DET-train 固定代表性校准清单，确认板端实际量化支持；保持输入/head/后处理、batch、线程、功耗模式与测量口径一致，分别比较纯推理和完整端到端。检查真实 INT8 计算覆盖及 FP16/FP32 保留路径。原生 PT 全量精度参照继续补齐，尚未完成时只声明相对已有 FP16/FP32 的验证范围，不阻塞首版可行性对照。

精度问题按[精度文档](accuracy-validation.md#待完成的精度工作)检查校准、尺度与逐层输出误差；性能无收益则检查实际 INT8 覆盖、Q/DQ/格式转换、融合和 pipeline 占比，必要时补时间线。不能用 FP16 层耗时排序解释 INT8 敏感性。精度满足且有收益则复测并保留；只有精度超限先定位误差，只有速度无收益先定位执行开销，两者均不满足则分别验证后决定继续投入的价值。每次改变一个主要因素。

首版 INT8 已确认并执行的方案：先按实际 TensorRT 版本核对 PTQ 工具链，再从 DET-train 固定 256 张代表性校准图与种子 20261022，冻结清单、哈希和预处理；构建首版量化产物与 Engine，先 smoke 再完整 val/test-dev，并在同批次伴随复测 FP16 的纯推理和端到端性能。产物为校准清单、量化配置/模型/Engine 身份、真实 INT8 覆盖、质量对照及各自独立的性能/资源报告。建议首版筛选线为相对 FP16：AP50–95 下降≤0.5 个百分点、AP50 下降≤1.0 个百分点、逐类 AP50–95 下降≤2.0 个百分点；性能目标为纯推理均值延迟降低≥10%，端到端均值/P95 不退步。这些是用户确认本大步后采用的首版工程目标，非官方标准，实际结果另行记录；超线结果照实保存，精度与性能分开诊断，不自动验收为可部署版本。

### ModelOpt 路线与参数选择（2026-10-23）

用户明确要求以 Jetson 上的精度、时延、内存、功耗和算子实现为目标，采用 NVIDIA ModelOpt；每次选择参数都解释取值、依据、代价与验证方法，不因主机 CPU 更方便而替换量化路线或采用主机计时调优。以下是首版实验配置和有条件的后续选择，不是已经证明的全局最优配置。

工作区另有 [10-22 主机准备记录](results/int8-ptq-preparation-2026-10-22.json)，实际为 `onnxruntime.quantization.quantize_static`、MinMax 和仅 Conv 的 Q/DQ 图，没有板端成绩。原记录、校准张量及量化图保留，不能当作 ModelOpt 的输出，也不沿用其中的 scale。可复用固定训练图片清单以控制变量；预处理张量须重新核对板端已验收契约。

2026-10-23 根据用户补充，分工修正为 **主机隔离环境：原始 accepted FP32 ONNX → ModelOpt 校准与 INT8 Q/DQ 导出；Jetson：原生 TensorRT 构建 → 同板 FP16/INT8 验证**。ModelOpt 可以在主机使用，离线统计激活范围不要求量化机器与部署机器相同；以 Jetson 为目标，指用目标板的实际质量、速度和资源结果作决策，不要求所有步骤都在板端。选择 ONNX 是为了沿用已验收的图、head 和 I/O，使量化前后可归因。ModelOpt ONNX 本身面向 TensorRT 的显式 Q/DQ，并提供基于 TensorRT 计时的布局搜索；其内部可以使用 ONNX Runtime EP 校准，这与继续直接调用旧 ORT quantize_static 是不同的工作流。[官方 ONNX 指南](https://nvidia.github.io/Model-Optimizer/guides/_onnx_quantization.html)

| 选择项 | 首版选择 | Jetson 目标与理由 | 代价、验证及何时调整 |
|---|---|---|---|
| 工具与执行环境 | 主机 RTX 2070 SUPER 的 ORT CUDA EP（显式 cuda:0），ModelOpt 0.47.0 隔离环境；Jetson 构建与验收 | 用户明确用本机 GPU 加快校准。保持同一 ONNX、输入契约和 INT8 规则，部署效果由 Orin 决定；主机不生成供 Orin 复用的 Engine | 主机 GPU 已只读识别为 CC7.5/8GB，驱动 595.99.02；先实际运行模型并检查 ORT profile 的 CUDA Conv，不能只列 EP 或静默回落 CPU。桌面 GPU 的 tactic/计时不移植为 Orin 最优 |
| 数值格式 | 对称有符号 INT8；Conv 权重按输出通道、激活按张量 | 对齐 TensorRT INT8 计算路径；每通道权重尺度减少不同通道动态范围互相牵制 | 导出后检查 zero-point、scale 形状/axis 和真实 INT8 层；不以节点或文件名推断覆盖 |
| 校准方法 | 首先 Entropy，而非继续沿用旧 MinMax | 作为激活分布与异常值处理的起点；是当前 ModelOpt ONNX INT8 的默认选项 | 有直方图采集成本，不能保证本模型最佳；若误差或掉点超线，固定数据单独对比 Max，不先同时改数据量与排除层 |
| 校准数据 | DET-train 固定 256 图、种子 20261022，核对稀有类/小目标/密集覆盖 | 已有可追溯清单可用于控制更换工具的因素；不使用评价集决定尺度 | 256 是初始规模而非最优结论。依据范围稳定性、误差与 val 结果，必要时保持原样本为子集扩至 512/1024；不因主机耗时而认定足够 |
| batch 与形状 | 校准/当前部署 batch1，静态 640×640 | 对齐当前单请求低延迟任务和固定 Engine；不是追求离线批吞吐 | 主机校准优先按 batch1 流式或内存映射读入，记录实际内存；Jetson 构建和运行仍受约 8GB 共享 RAM 约束。必要时评估分节点校准；多路或批量部署需要重新选择形状/profile |
| 量化范围 | 首版使用 ModelOpt 的 TensorRT 适配分区，保留候选与排除节点记录 | 融合边界、额外 Q/DQ 与重排比“所有 Conv 机械插点”更能决定实际收益 | 不根据 FP16 层耗时预判敏感层，不预先整段排除 Detect；用输出误差和 val 逐项决定 FP16/FP32 保留路径 |
| 高精度与接口 | 非量化路径首选 FP16，I/O 暂保留 FP32；FP16 Q/DQ scale 对应 opset 首选 19 并由导出/解析验证 | 与现有 runtime 和 FP16 对照保持相同输入/head/后处理，控制第一版归因；避免旧手工转换补丁 | FP32 I/O 只是首版对照条件。之后若转换或输入带宽开销值得优化，单独评估 FP16 I/O 与匹配预处理；不能为代码复用方便永久固定 |
| Q/DQ 布局搜索 | 首版显式关闭 Autotune，保留 ModelOpt 默认分区；需要时另做 Orin Autotune default | 先取得可归因的首版精度/性能结果，不用主机 CPU 或桌面 GPU 的时延替 Orin 选布局 | 默认分区可能不是最快；若性能结果显示值得搜索，再核对工具版本及目标板执行接口，按同数据同参数只改布局。局部收益门槛不能替代全模型质量或端到端验收 |
| 部署目标 | 当前选择 GPU，保留原 FP16 Engine | 已验证的是 Orin GPU 路径；当前任务需要与同板基线比较 | 不假设设备有 DLA 或对应量化软件支持；也不把桌面 GPU 的布局搜索结果当作 Orin 结论 |
| 验证数据与结论 | train 校准、val 诊断/选择、test-dev 最终对照 | 避免通过评价集反复调尺度；在同板比较性能并分开解释精度 | Autotune 不证明精度通过，出现全部回退 FP16 时也不能标为 INT8 成功；质量、覆盖、纯推理与端到端各留证据 |

本次实际生效的其余参数也固定在批次 `quantized/configuration.json`：

| 参数 | 选择与原因 | 代价及验证 |
|---|---|---|
| `simplify=False`、`passes=['concat_elimination']` | 首版不额外做通用简化；保留 ModelOpt 的 Concat 消除处理，减少不必要的量化边界 | 仍有图改写，保留私有输入、opset/reconcile 中间图、原始导出与最终图；不是与 FP16 逐节点相同 |
| `calibrate_per_node=False` | 使用此版本逐样本采集/清理直方图的路径，256 图以内存映射读取 | 分节点方式可能降低其他模型的峰值，但会增加执行次数；本次实际消费 256 个不同样本并保留 session audit |
| FP16 转换极小值默认处理 | 工具警告小于 FP16 最小值的 initializer 将置为 `6e-8`，首版保留正式版本默认行为 | 这是数值变化，完整 warning 保留；后续与量化误差分别定位，不手工改公式或忽略警告 |
| Entropy histogram 初始 `num_bins=128`、`num_quantized_bins=128` | 沿用该正式 wheel 的默认值，范围增大时 bins 可扩展 | 未证明最佳；若误差诊断支持，再单独调整方法或直方图配置，不混改多个因素 |
| `use_zero_point=False`、`dq_only=False` | 对称 signed INT8、保留 Q 和 DQ 表示 | 不表示图中没有 zero-point 张量；实际零点均为有符号 INT8 的 0，检查 scale/axis，保留完整图供 TensorRT 融合 |
| `target_dla=False`、`disable_mha_qdq=False`、`mha_accumulation_dtype='fp16'` | GPU 目标，不另禁用 MHA Q/DQ，非 INT8 累加路径首版保持 FP16 | 不代表所有算子/累加器都是 FP16；输出误差与 Inspector 按实际路径验证 |
| `keep_intermediate_files=True`、`use_external_data_format=False` | 保留中间图便于回溯；本模型可放在单个 ONNX 内，复制与哈希身份明确 | 中间文件占磁盘；不将文件大小或桌面执行时间当板端内存/速度结果 |
| Jetson `--stronglyTyped --noTF32` | 按显式 Q/DQ 图的类型构建，保留与基线的 TF32 禁用条件 | 不叠加隐式 `--int8/--fp16`；实际 Orin parser、Inspector 和推理通过才算兼容 |
| Jetson `workspace:2048M` | 首版给构建 tactic 2GiB 上限，为约 8GB 共享 RAM 留余量 | 可能限制可选 tactic，尚未证明最优；不是引擎实际显存占用。若 profile 支持，另做 workspace 单因素对照；单位按板端 trtexec help 使用 M |

以上格式与硬件选择参考 [ModelOpt 支持矩阵](https://nvidia.github.io/Model-Optimizer/guides/0_support_matrix.html)；当前 Orin 记录为 CC8.7，首版选择 INT8。版本与安装在实际运行该步骤的机器上核实：主机量化锁定 x86_64 ModelOpt 0.47.0、ORT GPU 1.24.4（符合 wheel 的 ~=1.24.2 要求）、ONNX 1.21.0，CUDA 12 系列与 cuDNN 9 工具运行库独立安装，检查真实 CUDA 执行及 FP16 导出路径；不要求主机 CUDA 与 Jetson 完全相同，也不能因此忽略 ONNX/opset/量化表示与板端 TensorRT 的兼容性。只有将来需要板端 ModelOpt/Autotune 时，再核对其依赖。官方 aarch64 SBSA 说明不能直接证明 Jetson 的完整量化栈兼容。使用隔离工具环境、锁定通过检查的版本，不执行无约束的 `pip install -U ...[all]` 覆盖现有环境。[官方安装要求](https://nvidia.github.io/Model-Optimizer/getting_started/_installation_for_Linux.html)

用户随后执行探测并返回有效报告：GPU venv 缺 ModelOpt、ONNX、ORT、TensorRT Python 和 CuPy，Torch 能发现 Orin 但有 CC8.7 架构警告。报告未自动保存，是旧采集器用 PTY 将进度混入 JSON 的错误；该报告只证明 GPU venv 的当前状态，不代表系统 TensorRT 缺失，不应据此重装已实测过的 Torch。已修正为板端日志与 JSON 分文件落盘、无 PTY、失败也尝试取回。主机步骤直接落盘，助手读取完整日志和结构化结果后再判断；无需用户手工粘贴大段输出。用户随后确认继续，并澄清主机有 GPU，应使用它加快量化。初次受限会话中的 nvidia-smi 失败不是无 GPU 证据；在隔离限制之外只读查询已识别 RTX 2070 SUPER（CC7.5、8192MiB，驱动 595.99.02）。新批次 `outputs/modelopt_int8_20261023_v1/` 已重新生成 256 图校准输入并通过四图预处理与评价集隔离检查，隔离依赖安装、实际 CUDA 模型运行、256 图 ModelOpt 校准和 Jetson 原生构建/四图推理均已完成；完整 AP 与正式性能仍分别验收。本次修正、用户粘贴证据与验证记录保存在 `outputs/modelopt_host_split_20261023_v1/`，此前选择保留在 `outputs/modelopt_decisions_20261023_v1/`。后续每个生效参数，包括依赖版本、隐含默认值和与本表的偏离，均记录“选了什么—为什么—代价—验证结果”。

### ModelOpt 首版当前实测与边界

主机隔离环境依赖检查通过，原 `.venv` freeze 前后逐字节相同。真实 ONNX GPU 能力运行和三个校准 session 的 profile 均出现 CUDA 的 166 Conv 与 6 MatMul；校准采集图最多有 390 个输出，不能只凭 EP 列表或 Torch 的 CPU 版本判定执行设备。256 图全部消费后得到 1358 节点的 Q/DQ 图（363 Q、363 DQ、166 组 Conv INT8 按输出通道权重）。ModelOpt 自报量化 232 节点，不能将该数量等同于 TensorRT 计算覆盖。

Jetson 原生 Engine SHA256 为 `7f73e2c4e4ec535efee717da2c90b83dcb1c7a84f90c2c69d58f5fce0522e658`，文件 59277452 字节（56.5314MiB）；Inspector 中 169 个条目具有 INT8 计算格式（165 CaskConvolution、1 CaskJitConv、3 gemm），不是逐指令/累加器的完整精度证明。构建日志含 Myelin 对 FP16 dequant scale 类型推断失败而跳过的候选 tactic，最终选用其他候选并成功构建、加载和推理；完整 Error[9] 保留，不把它误报为整个 Engine 失败，也不由此推断 AP 损失原因。

四图与 val 8 图输入检查通过，但完整 val AP 从 FP16 的 28.507261% 降到 INT8 的 21.320954%，下降 7.186307 个百分点，**精度未通过**，具体逐类与场景诊断见[精度结果](accuracy-validation.md#modelopt-首版-int8-精度对照2026-10-23)。test-dev 最终对照暂不运行。本次使用带 `--diagnostic-quality-failed` 的[性能入口](../tools/run_modelopt_int8_performance.sh)完成同板采集，明确只做性能诊断，速度结论不构成部署验收。

同板计划将纯推理与应用分开：每个范围按 FP16/INT8/INT8/FP16/INT8/FP16/FP16/INT8 顺序各四短轮。纯推理使用固定真实 scene tensor、单 stream、跳过传输、warmup=2000ms、iterations≥400并记录实际数；应用仍为固定 16 JPEG、每次解码、CUDA 预处理、pinned 路径，预热 50、repeat=25即每轮400请求，四线程、.25/.7/300。监控名义100ms，正式资源只取保守内部子窗口；CPU/GPU/EMC频率、温度、板级实际功耗、系统负载/共享RAM、进程RSS/HWM分别保留。全部采集已结束；纯推理审计通过，应用计时审计失败，详见下节。

### ModelOpt 首版同板性能结果（2026-10-23）

完整 16 轮已采集并自动取回，但严格审计在应用计时发现 CPU `transfer_inference_ms` 小于 CUDA `input_stage_ms + inference_ms + d2h_ms`：共 85/3200 条，分布于第04轮FP16的83条与第05轮INT8的2条，最大超差0.130939ms，沿用检查线0.01ms。已核对实现确实在单 stream 同步后结束 CPU 区间，原因仍未确认；没有改公式、放宽容差、删样本或重写原记录。**端到端对照未通过审计，不发布应用加速比或整体性能通过结论。** 初始失败日志及全部原始证据留在 `outputs/modelopt_int8_performance_20261023_v1/pulled/`。

纯推理范围经过独立审计，全部原始清单条目哈希通过，输出在新建 `pure_review/`，仅有 `PURE_REVIEW_COMPLETE.txt`，没有完整 `PAIRED_MEASUREMENT_COMPLETE.txt`。四轮/Engine各1600次GPU Compute样本，均值降低32.910591%，超过首版纯推理降低10%的工程目标；**精度仍失败**，此为诊断收益，不是部署验收。

| 纯推理项目 | FP16 | ModelOpt INT8 |
|---|---:|---:|
| GPU Compute mean ms | 34.877421 | 23.399056 |
| P50 / P95 ms | 34.7012 / 35.3271 | 23.4009 / 23.4316 |
| CPU °C min/mean/max | 47.156/53.580/57.093 | 50.031/53.368/56.875 |
| GPU °C min/mean/max | 49.281/57.092/61.062 | 52.500/56.368/60.406 |
| 实际板级 W min/mean/max | 19.520/19.728/19.877 | 16.229/16.395/16.477 |
| CPU / GPU / EMC MHz | 364–1113 / 900–914 / 3199 | 729–729 / 906–913 / 3199 |
| 系统 CPU / GPU / EMC 利用率均值 % | 9.251 / 98.993 / 37.589 | 10.167 / 98.567 / 25.766 |
| 系统共享 RAM MB min/mean/max | 1805.000/1843.029/1903.000 | 1870.000/1897.605/1927.000 |
| 进程 RSS MiB min/mean/max | 800.230/803.164/804.758 | 754.590/757.084/759.496 |
| 进程生命周期观察 HWM 最大 MiB | 804.770 | 759.586 |
| 正式内部 tegrastats / RSS 样本 | 416 / 477 | 261 / 299 |

两版均为25W模式id1，未改模式或锁频，名义100ms监控、秒级时间戳、按样本数加权；只选择保守正式内部窗口，不涵盖全部迭代。各轮窗口（Asia/Shanghai，均为2026-10-23）为：

| 轮次 | 正式资源内部窗口 |
|---|---|
| 01_fp16 | 13:47:01–13:47:13 |
| 02_int8 | 13:47:18–13:47:26 |
| 03_int8 | 13:47:31–13:47:38 |
| 04_fp16 | 13:47:43–13:47:55 |
| 05_int8 | 13:48:01–13:48:08 |
| 06_fp16 | 13:48:13–13:48:25 |
| 07_fp16 | 13:48:30–13:48:42 |
| 08_int8 | 13:48:47–13:48:55 |

纯推理仅一个固定真实张量，trtexec可以提前enqueue；TensorRT10.16跳过传输时在集成GPU选择managed I/O，与应用pinned分配器不同。GPU Compute不等于阻塞应用请求时间，不能据此推算视频FPS。四个短轮不证明长期稳定、统计显著或无降频。CPU/GPU负载和RAM为系统整体，RSS为进程；HWM覆盖启动/预热。日志可见FP16/INT8 context allocation增量GPU+54/+30MiB，均为分配变化而非独占GPU峰值；原始行保存在[本次结果JSON](results/modelopt-int8-first-comparison-2026-10-23.json)。

两类后续问题分别处理：精度先定位层输出误差/尺度饱和，再固定数据改变一个校准或高精度保留因素；性能先用私有诊断查清CPU/CUDA计时差，再决定是否修复计时或重测应用。当前不因纯推理变快而跳过精度，也不因应用审计失败而抹去已独立通过的纯推理证据。

### 敏感度研究后的性能边界（2026-10-23）

用户已确认并完成[量化误差传播研究](reports/quantization-error-propagation-2026-10-23.md)，新增候选只回退三个回归末端激活边界，Inspector INT8计算格式条目由首版169变为166。原生完整val AP恢复4.003031pp，但仍低于FP16 3.183276pp，未通过精度线。此轮没有发布该候选性能数据，不能从少三个量化边界、Engine大小或主机耗时推测Orin代价，也不能将首版32.91%的纯推理收益移植给新候选。

另做200次独立CUDA时钟诊断，本次未复现历史CPU/CUDA区间包含异常；它不是Engine测速，没有修复或接受原3200应用请求的失败审计。正式端到端对照仍待排查并在可信计时下验证。精度方面下一步应根据激活分辨率和条件敏感度选择单因素方案，性能方面继续查计时与实际执行开销，分别保留证据。

### 条件敏感度、INT8计算代价与原生对照（2026-10-23）

用户补充：不仅比较恢复多少AP，还应比较牺牲多少INT8计算；全部精度线通过后，优先测试代价较小的版本。新批次 `outputs/modelopt_conditional_20261023_v1/` 复用旧17个筛查，新增19个主机CUDA完整val筛查和两个Orin原生完整val对照。冻结首版256图/Entropy尺度、batch1/640、FP32 I/O；先仅改变激活回退位置，最后恢复已转FP16卷积的24对权重精度，静态MAC损失不增加，不重新校准。所有保留初始化参数逐字节不变。

MAC按原ONNX的Conv/MatMul加权，总96.9864192 GMAC，1 MAC=2 FLOPs；不含激活、转换、复制、NMS。静态两输入INT8 Q/DQ资格用于筛选，原生Inspector按精确metadata与输入/权重格式另计；不是层数比例、指令/累加器精度或利用率。[计算预算工具](../tools/modelopt_precision_budget.py)和[本轮JSON](results/modelopt-conditional-precision-2026-10-23.json)保留全部选择、逐类指标和身份。

| 原生val，548图 | AP % | 相对FP16 AP差pp | 明确INT8 MAC % | 明确FP16 MAC % | 未知/混合MAC % |
|---|---:|---:|---:|---:|---:|
| A：第19组，70对激活回退 | 28.073212 | -0.434049 | 85.475166 | 14.239764 | 0.285071 |
| B：精简，59对激活+24对权重回退 | 28.082309 | -0.424952 | 90.583635 | 9.131294 | 0.285071 |

两版AP/AP50/十类AP全部通过原定门槛，8图输入max_abs均0。A/B分别保留293/280对Q/DQ；原Conv分别有130/142个明确INT8输入/权重格式、36/24个FP16格式。Inspector“INT8计算格式条目”另为133/145，不与Conv数混用；六个MatMul的歧义/融合部分保持未知。B是已搜索并原生验证的合格候选中较低MAC代价版本，不是全局最小集合证明。

![精度恢复与INT8计算代价](results/modelopt-precision-budget-2026-10-23.svg)

#### 同轮纯推理与独立Profile

正式批次 `outputs/modelopt_conditional_performance_20261023_v1/`，同一Orin、同一真实FP32输入张量、batch1/640、单stream、`--noDataTransfers`，不开CUDA Graph/spin wait。顺序为FP16/B/A/A/B/FP16/B/FP16/A/A/FP16/B（ABC/CBA/BAC/CAB，三版各四轮且轮次中心相同）。每轮warmUp=2000毫秒、iterations至少400；实际每轮400、每版1600。四项线程环境均4。测量结束后B/A各起一次独立仪器化Profile；源码、Engine、输入与全部原始文件哈希检查通过，主机重审summary与板端逐字节相同。

| 同轮纯GPU计时 | Mean ms | P50 ms | P95 ms | 相对同轮FP16降时 % | 正式内部进程RSS均值 MiB |
|---|---:|---:|---:|---:|---:|
| 原mixed FP16 | 34.854569 | 34.765900 | 35.299800 | — | 678.739 |
| A：第19组 | 26.858607 | 26.856400 | 26.902800 | 22.940929 | 655.410 |
| B：精简+权重恢复 | 27.058419 | 27.059300 | 27.097700 | 22.367654 | 615.784 |

以下温度/板级输入功耗为min/mean/max，功耗模式始终25W id1；名义100ms采样、时间戳1秒，只统计各正式轮次的保守内部子集。不是全部1600次迭代逐次监控。

| 版本 | CPU °C | GPU °C | 实际板级输入 W | 监控样本 |
|---|---|---|---|---:|
| 原mixed FP16 | 47.593/55.207/58.750 | 49.875/58.816/62.781 | 19.552/19.809/19.994 | 417 |
| A：第19组 | 52.250/55.457/57.937 | 55.125/58.783/61.468 | 17.379/17.466/17.547 | 313 |
| B：精简+权重恢复 | 50.812/55.153/58.625 | 53.218/58.370/62.000 | 17.222/17.339/17.468 | 305 |

| 版本 | 活跃CPU MHz范围 | GPU MHz范围 | EMC MHz范围 | 系统共享RAM min/mean/max MB |
|---|---|---|---|---|
| 原mixed FP16 | 363–729 | 901–914 | 3199–3199 | 1876.000/1894.127/1944.000 |
| A：第19组 | 729–729 | 907–912 | 3199–3199 | 1910.000/1934.377/1978.000 |
| B：精简+权重恢复 | 729–1113 | 906–912 | 3199–3199 | 1910.000/1934.548/1974.000 |

| 版本 | 正式监控窗口（2026-10-23，Asia/Shanghai） |
|---|---|
| 原mixed FP16 | 21:25:52–21:26:04；21:27:05–21:27:17；21:27:36–21:27:48；21:28:21–21:28:33 |
| A：第19组 | 21:26:23–21:26:32；21:26:37–21:26:46；21:27:53–21:28:02；21:28:07–21:28:16 |
| B：精简+权重恢复 | 21:26:09–21:26:18；21:26:51–21:27:00；21:27:22–21:27:31；21:28:39–21:28:47 |

RSS是正式内部进程观测，区别于系统共享RAM；生命周期HWM包含加载/预热。独占GPU分配峰值未采集，日志分配变化不等于该峰值。trtexec可预先enqueue，在集成GPU跳过传输时选择managed I/O；此表不包含图片流水线，也不是阻塞应用请求吞吐或视频FPS。四轮短测不建立长期稳定、显著性或无降频结论。

**基线日志限制：原FP16四轮均有设备兼容性警告，两个新候选的正式/Profile日志均无警告或错误。** 回查10-19原FP16构建与本轮运行，GPU UUID均为 `GPU-f07e275b-3d25-5469-9b56-2cf12826916f`，CC8.7、8 SM、7485MiB、每SM共享164KiB、128bit及所打印应用时钟字段完全相同；10-22旧FP16日志也已有同一警告。触发原因尚未定位，不能把它断言为实际跨设备，也不能忽略。NVIDIA说明兼容性还检查L2、每block/SM共享内存、纹理对齐、SM数、集成属性等字段；原构建未完整记录这些值。[NVIDIA兼容性检查](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/version-compatibility.html#compatibility-checks)。数值/资源审计通过不等于该警告已解决；降时只相对保留的现有accepted FP16 Engine，不宣称最佳FP16对照或最终部署性能通过。证据在本轮 `baseline_warning_review.json`，旧日志/旧JSON不改写。

#### 为什么保留更多INT8却没有更快

B比A少用约5.108个百分点FP16 MAC，但正式均值仍慢约0.200ms（约0.744%）；B正式RSS均值低约39.626MiB。B/A的板级功耗均值17.339/17.466W为本次短测系统观测，不宣称这一小差异具有统计显著性。两者均超过纯推理降时≥10%的目标；当前保留双候选，以A作速度参照、B作更少FP16和更低RSS参照，不将更高INT8比例直接视为Jetson最优。

| 分离Profile | 实际回调次数 | Reformat条目 | Reformat摊销ms | Reformat占融合层时间 % | 未匹配Inspector层 |
|---|---:|---:|---:|---:|---:|
| A：第19组 | 473 | 156 | 6.550581 | 23.947297 | 0 |
| B：精简+权重恢复 | 472 | 168 | 6.970239 | 25.219683 | 0 |

B多12个Reformat条目、仪器化摊销时间约多0.420ms，支持继续检查格式转换/融合开销；不能把它直接等同于正式均值的0.200ms差，也不能忽略其他融合层/tactic变化。Profile是单独插桩进程、按全局回调次数摊销的融合层归因，不隔离原始操作。

下表为各Profile整个进程（含加载、预热、未插桩和插桩阶段）的独立资源范围，100ms、边界不确定性≤1秒；仍为25W id1，不混入正式基线。

| Profile | CPU °C min/mean/max | GPU °C min/mean/max | 板级W min/mean/max | CPU/GPU/EMC MHz范围 | 样本 |
|---|---|---|---|---|---:|
| A：第19组 | 57.218/58.511/59.375 | 58.718/61.644/62.375 | 6.600/17.088/17.821 | 729–1344/305–912/2133–3199 | 234 |
| B：精简+权重恢复 | 57.062/58.193/58.843 | 58.625/61.445/61.937 | 6.209/16.934/17.586 | 729–1344/305–913/2133–3199 | 235 |

只有 `PURE_BUDGET_MEASUREMENT_COMPLETE.txt`，没有应用/完整部署通过标记。应用旧85条CPU/CUDA包含异常仍未解决；test-dev、原生PT全量参照和MATLAB parity未补齐，部署FP16未替换。下一大步应在已验证精度下检查Reformat/布局并独立修复应用计时，再作完整应用和稳定性验收；仍先说明新实验并等用户确认。

较高代价的全Neck诊断版在取消请求到达前已完成构建，实际未发送终止信号；保留Engine/日志和格式审计，不做其质量或性能验证。所有失败/近门槛筛查如实保留，未放宽任何精度线。

## 后续每次实验的固定记录模板

1. 日期、批次、问题与可验证假设：当前表现为何值得优化。
2. 分析证据：计时/trace/内存数据与工具版本；区分实测和静态估计。
3. 方案和代码：改一个主要因素，列预期收益、复杂度和精度风险。
4. 固定条件：模型/Engine/输入/后处理/线程/功耗模式、预热、次数、采样和正式窗口。
5. 前后结果：延迟、吞吐、内存、利用率、温度、实际功耗、频率与质量；未采集项写明。
6. 结论：有效、无收益或不确定；解释原因和适用边界，决定保留或回退。
7. 复现：命令、源码/资产哈希、结果 CSV/JSON 和原始证据目录，再说明下一项问题。

无收益也记录，不把实现复杂度当作成果。每完成一阶段先展示证据和结论，再确定下一大步。


## 当前 Jetson 应用性能验收（2026-10-24）

本大步已完成当前原生质量复验、四版同轮采集及独立审计。小型[本轮JSON](results/modelopt-application-acceptance-2026-10-24.json)保存全部精度、资源和身份；原始诊断/构建在`outputs/modelopt_application_20261024_v1/`，正式测量在`outputs/modelopt_application_performance_20261024_v1/`。新数据通过不等于历史异常已修复或最终部署通过。

### 实际操作、参数与验收范围

- 完整复核原235项旧性能清单，并按原0.01ms线准确重现85/3200条失败：04_fp16后段83条，05_int8两条，最大超差0.130939ms。原文件/失败状态保持。六轮私有诊断加一次原八轮顺序复现，共5600次应用记录未复现；另8轮纯推理只作前置负载。私有探针保留CPU MONOTONIC/RAW/realtime、CPU迁移、直接总Event、分段Event及独立GPU globaltimer。没有放宽容差、删样本或将“未复现”当作“原因已解决”。
- 当前旧FP16/A/B均出现设备兼容性警告。旧记录缺少部分序列化字段，故保留旧件，用同一原图/原配方建立三份当前原生副本：新FP16保持弱mixed FP16/noTF32/FP32 I/O，A/B保持强类型/noTF32/workspace2048M和全部Q/DQ字节/尺度/保留精度位置。三版当前加载无该警告，八图输入max_abs全0、548图val均通过；新FP16 AP差0.011893pp通过原0.1pp等价线，A/B相对新旧FP16通过全部既定INT8质量线。旧序列化的精确不匹配字段仍未知。
- 本轮四版顺序为旧FP16/新FP16/A/B/B/A/新FP16/旧FP16/新FP16/旧FP16/B/A/A/B/旧FP16/新FP16，各四轮且平均序位8.5。纯推理和应用各16轮，每版每scope实际1600次、合计12800次；A/B各另起一份Profile。固定真实张量、batch1/640、单stream/noDataTransfers、warmUp2000ms、每轮至少400次，未用CUDA Graph/spin wait。应用固定16张暖文件缓存JPEG、每请求仍解码，预热50、repeat25=400次、.25/.7/300；四项线程环境均4。选择这些参数是复用既定口径并减少顺序偏差，不是最优参数证明。
- 功耗模式始终25W id1、名义100ms采样，原计时校验器未改。494项原始文件哈希、Engine/源码/输入前后身份及完整静态设备属性通过，板端与主机summary逐字节一致，另按原始CSV/trace独立重算。6400条应用记录全部通过原包含检查；32个正式进程+2个Profile均退出0。只有旧FP16的8个正式进程保留兼容性警告，新三版及其Profile无警告/错误。FP16构建的一条弱类型弃用提示单独记录，未改原配方来隐藏它。

### 当前同轮结果与精度代价

| 版本 | val AP % | FP16 MAC % | 纯GPU Mean/P95 ms | 完整请求 Mean/P95 ms | 实际图片请求/秒 | 应用进程RSS均值 MiB |
|---|---:|---:|---|---|---:|---:|
| 旧FP16（当前重测） | 28.507261（历史质量） | —（mixed FP16） | 31.722278/32.400400 | 50.012726/73.191764 | 19.988608 | 826.752 |
| 新mixed FP16 | 28.519154 | —（mixed FP16） | 30.905285/31.499500 | 48.947725/74.701005 | 20.423522 | 819.081 |
| A：第19组 | 28.075894 | 14.239764 | 23.267918/23.668000 | 38.405010/56.601890 | 26.028466 | 795.323 |
| B：精简+权重恢复 | 28.043877 | 9.131294 | 23.217866/23.331100 | 37.999192/56.270472 | 26.304864 | 754.214 |

新FP16是本轮主要参照；旧FP16行的AP是原已验收成绩，本次只重测其性能。A/B明确INT8 MAC仍为85.475166%/90.583635%，FP16 MAC为14.239764%/9.131294%，另0.285071%的MatMul保持未知/混合。MAC来自原Conv/MatMul、1MAC=2FLOPs，不包含转换、激活、复制、NMS，也不是硬件指令/利用率。

| 相对本轮新FP16 | 纯GPU均值降时 % | 完整请求均值降时 % | AP/AP50/逐类线 | 纯GPU≥10%且应用Mean/P95不退化 |
|---|---:|---:|---|---|
| A：第19组 | 24.712172 | 21.538725 | 通过 | 通过 |
| B：精简+权重恢复 | 24.874123 | 22.367809 | 通过 | 通过 |

两版均通过当前短轮工程目标。B比A少约5.108个百分点FP16 MAC，应用RSS低41.109MiB；本轮纯GPU均值仅快约0.050ms、应用均值快约0.406ms。四轮应用均值范围A为37.913–38.845ms，B为37.782–38.134ms，有重叠；小延迟/功耗差异未建立统计显著性。B当前AP略低且相对新FP16的0.5pp门槛仅余约0.0247pp，故**优先把B作为后续验收候选，保留A作精度余量更大的参照**，没有替换accepted FP16或宣称Jetson全局最优。

### 正式温度、功耗、频率与资源

以下均为各正式轮次的保守内部子集，非全部迭代逐次监控；温度/实际整板输入功耗为min/mean/max。模式25W id1，100ms采样、时间戳1秒、按完整秒向内收缩并加250ms边界保护。CPU/GPU利用率与共享RAM是系统范围，RSS为进程值，生命周期HWM含启动/预热；独占GPU分配峰值未采集，日志分配变化不等于该峰值。

| 范围/版本 | CPU °C | GPU °C | 实际板级输入 W | 遥测样本 |
|---|---|---|---|---:|
| 纯GPU/旧FP16（当前重测） | 49.500/60.079/65.968 | 52.687/63.896/69.343 | 21.596/21.880/22.109 | 371 |
| 纯GPU/新mixed FP16 | 53.062/60.481/66.687 | 57.218/64.567/70.125 | 22.221/22.350/22.535 | 343 |
| 纯GPU/A：第19组 | 55.187/60.387/64.687 | 59.093/64.020/67.875 | 19.285/19.543/19.721 | 241 |
| 纯GPU/B：精简+权重恢复 | 56.156/60.638/64.906 | 60.031/64.175/67.968 | 19.090/19.291/19.559 | 250 |
| 图片请求/旧FP16（当前重测） | 61.625/63.341/66.156 | 64.375/66.267/68.875 | 15.796/16.758/17.390 | 637 |
| 图片请求/新mixed FP16 | 60.656/62.683/63.687 | 63.750/65.724/66.875 | 16.124/17.031/17.625 | 620 |
| 图片请求/A：第19组 | 59.875/61.815/62.968 | 62.375/64.591/65.812 | 12.912/14.264/15.364 | 484 |
| 图片请求/B：精简+权重恢复 | 59.406/61.222/63.562 | 62.125/64.045/66.156 | 12.912/14.154/15.482 | 470 |

| 范围/版本 | 活跃CPU/GPU/EMC MHz范围 | 系统RAM min/mean/max MB | 系统CPU/GPU利用率均值 % | 进程RSS min/mean/max MiB |
|---|---|---|---|---|
| 纯GPU/旧FP16（当前重测） | 363–1728/1001–1015/3199–3199 | 2224.000/2279.426/2329.000 | 9.983/98.976 | 799.152/801.138/804.125 |
| 纯GPU/新mixed FP16 | 363–1728/1000–1015/3199–3199 | 2236.000/2284.265/2334.000 | 8.914/99.000 | 792.887/793.760/796.980 |
| 纯GPU/A：第19组 | 363–1728/1000–1012/3199–3199 | 2216.000/2265.876/2297.000 | 10.624/98.311 | 768.375/769.353/773.391 |
| 纯GPU/B：精简+权重恢复 | 363–1728/1003–1012/3199–3199 | 2203.000/2234.104/2257.000 | 11.343/98.252 | 728.395/730.703/733.367 |
| 图片请求/旧FP16（当前重测） | 363–1113/992–1019/3199–3199 | 2334.000/2363.394/2397.000 | 9.215/65.162 | 824.617/826.752/831.184 |
| 图片请求/新mixed FP16 | 363–1190/990–1019/2133–3199 | 2333.000/2358.865/2378.000 | 9.210/65.066 | 816.805/819.081/824.383 |
| 图片请求/A：第19组 | 364–1267/991–1019/2133–3199 | 2322.000/2338.093/2359.000 | 10.553/65.095 | 792.766/795.323/800.277 |
| 图片请求/B：精简+权重恢复 | 363–1728/993–1019/2133–3199 | 2276.000/2294.872/2311.000 | 10.717/65.740 | 751.348/754.214/757.359 |

| 范围/版本 | 正式监控窗口（2026-10-24，Asia/Shanghai） |
|---|---|
| 纯GPU/旧FP16（当前重测） | 18:36:51–18:37:02；18:38:27–18:38:38；18:38:58–18:39:09；18:40:04–18:40:14 |
| 纯GPU/新mixed FP16 | 18:37:07–18:37:17；18:38:12–18:38:22；18:38:43–18:38:53；18:40:20–18:40:30 |
| 纯GPU/A：第19组 | 18:37:22–18:37:29；18:37:59–18:38:06；18:39:27–18:39:34；18:39:39–18:39:46 |
| 纯GPU/B：精简+权重恢复 | 18:37:35–18:37:42；18:37:47–18:37:54；18:39:14–18:39:21；18:39:51–18:39:59 |
| 图片请求/旧FP16（当前重测） | 18:40:36–18:40:54；18:43:00–18:43:19；18:43:48–18:44:06；18:45:25–18:45:44 |
| 图片请求/新mixed FP16 | 18:40:59–18:41:17；18:42:37–18:42:55；18:43:24–18:43:42；18:45:49–18:46:07 |
| 图片请求/A：第19组 | 18:41:22–18:41:36；18:42:18–18:42:32；18:44:29–18:44:43；18:44:48–18:45:02 |
| 图片请求/B：精简+权重恢复 | 18:41:41–18:41:55；18:41:59–18:42:13；18:44:11–18:44:24；18:45:06–18:45:20 |

**跨批次限制：**本轮实际GPU约1000–1019MHz，而10-23约901–914MHz；CPU/EMC在应用中也随负载变化。采集代码没有改写频率策略；测后只读快照显示GPU governor=performance、max1.02GHz，CPU=schedutil/max1.728GHz，EMC=bpmp-bwmgr。开始前未保存governor快照，无法确定策略变更时间或原因。不能把今日绝对时延变短全部归因于重建或量化，不用跨日数字计算新加速比。

### 应用收益包含哪些变化

| 当前Engine | JPEG读图/解码CPU ms | 几何CPU ms | pinned准备CPU ms | 含输入/推理/D2H/同步的CPU区间 ms | 后处理CPU ms | 内部推理CUDA Event ms（包含于前列） |
|---|---:|---:|---:|---:|---:|---:|
| 新mixed FP16 | 16.118515 | 0.000186 | 0.452845 | 31.936612 | 0.425706 | 30.572170 |
| A：第19组 | 12.352494 | 0.000171 | 0.377799 | 25.270993 | 0.391085 | 23.884348 |
| B：精简+权重恢复 | 12.009995 | 0.000157 | 0.368948 | 25.222891 | 0.385217 | 23.839559 |

A/B的读图/解码均值也由新FP16的16.119ms变为12.352/12.010ms；其实际CPU频率分布不同。没有改JPEG代码，但这些变化与负载节奏、实际频率等因素同时存在，尚未单因素隔离，不能把完整请求的21.54%/22.37%收益全部归为INT8内核加速。CPU执行区间包含其CUDA子区间，不能把整表相加。纯trtexec使用固定真实张量、可enqueue ahead、集成GPU跳过传输时为managed I/O；它区别于应用allocator和阻塞请求吞吐。固定16张JPEG请求/秒不是视频FPS。

### 当前Engine的分离Profile与Reformat定位

| Profile | 回调次数 | Reformat条目 | Reformat摊销 ms | 占融合层时间 % | 未映射层 |
|---|---:|---:|---:|---:|---:|
| A | 482 | 151 | 5.690325 | 23.618837 | 0 |
| B | 482 | 167 | 6.058048 | 24.922375 | 0 |

B本轮多16个Reformat、插桩摊销约多0.368ms，但其非插桩纯推理与完整请求均值没有更慢。Profile总融合层时间A/B为24.092/24.308ms，排序与非插桩微小差异不同；不能把Reformat时间差当成正式时延差或primitive操作贡献。原图相同、当前新旧A/B策略/融合已变化，旧Profile只描述旧Engine。

按实际格式与相邻张量映射，当前两版共同较大的开销包括INT8向量格式内部搬运（各23条、约1.05ms）和C4→C32布局转换（各5条、约0.733ms），还存在FP16布局及INT8/FP16往返。名称如cast_to_fp16不能代替Inspector实际类型。逐层、维度、格式和相邻层完整留在`performance_review/independent_review.json`，用于下一步选择具体转换边界，未直接修改量化图。

| 独立Profile整进程 | CPU °C min/mean/max | GPU °C min/mean/max | 板级W min/mean/max | CPU/GPU/EMC MHz范围 | 样本 |
|---|---|---|---|---|---:|
| A | 62.343/64.368/65.687 | 63.750/67.336/68.218 | 7.587/19.110/19.845 | 363–1728/995–1018/2133–3199 | 210 |
| B | 63.875/65.288/66.156 | 65.156/68.119/68.843 | 8.133/18.929/19.526 | 363–1728/1002–1019/2133–3199 | 208 |

Profile资源范围包含加载、预热、未插桩及插桩过程，边界不确定性≤1秒；不能混作正式基线资源。

### 已完成与仍开放的事项

已完成当前原生副本质量线、同轮短测目标、独立Profile和原始数据审计。标记仅为`DATA_AUDIT_COMPLETE.txt`；历史85条原因仍未知，旧失败批次仍失败，旧序列化警告精确字段仍未知。PT全量参照、MATLAB parity、test-dev最终对照、视频与长时稳定性未完成，没有最终部署替换。0.141pp旧ModelOpt匹配高精度控制差值独立保留。

下一大步先说明再等确认：优先为B做独立精度/稳定性验收，并在需要隔离内核贡献时固定CPU/EMC等条件复测；Reformat优化针对当前Profile的具体边界，保持AP恢复与INT8代价共同记账，不盲目增加校准图、改Max或进入QAT。

工具：[计时诊断](../tools/diagnose_application_timing.py)、[采集审计](../tools/modelopt_application_performance.py)、[交互入口](../tools/run_modelopt_application_performance.sh)。3项诊断和5项正式工具离线检查通过。CPU/GPU时钟原理参考[NVIDIA时间戳说明](https://forums.developer.nvidia.com/t/question-about-nsight-tools-timestamping-mechanism-and-clock-sources/323887)和[CUDA13.2 Event](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-runtime-api/group__CUDART__EVENT.html)，不能据此替代历史根因证据；兼容性字段参考[TensorRT说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/version-compatibility.html#compatibility-checks)。

## B持续运行与历史计时根因调查（2026-10-24）

冻结三版的1610张test-dev对照全部通过，详细AP和逐类差值见[精度文档](accuracy-validation.md#冻结候选的-test-dev-对照2026-10-24)。本步继续使用当前新FP16/B Engine和原推理程序，没有新校准、尺度/精度位置变化或部署替换。用户要求将原两小时方案减半，目标由30/60/30改为15/30/15分钟；首尾比较窗口由10改为5分钟以保持不重叠，其余检查线不变。

### 正式持续运行结果

三段原生图片请求全部完成，板端/主机summary逐字节相同，独立重算原始CSV、计时包含关系、保守窗口和哈希后通过。新批次`outputs/modelopt_acceptance_20261024_v1/`保留完整stdout/stderr、退出码、监控和原始表；[精选JSON](results/modelopt-heldout-stability-2026-10-24.json)记录身份和结果。

| 同一批次 | 实际正式分钟 | 请求数 | Mean ms | P50 ms | P95 ms | 完整循环请求/s |
|---|---:|---:|---:|---:|---:|---:|
| 新FP16（前） | 16.446949 | 20,240 | 48.740453 | 49.021664 | 74.529501 | 20.510390 |
| B | 32.878489 | 52,112 | 37.840253 | 37.991865 | 56.608437 | 26.416461 |
| 新FP16（后） | 16.380579 | 20,240 | 48.543433 | 48.950848 | 74.442055 | 20.593492 |

共92,592条正式请求均通过原0.01ms计时检查，76个原始清单条目通过。完整循环吞吐包含结果销毁与记录记账，时延从解码到后处理；固定16张暖文件缓存JPEG、batch1/640、conf=.25/IoU=.7/max_det300，预热50，四线程。图片请求/s不等于视频FPS；这也不是可enqueue ahead的trtexec纯GPU吞吐。

### 首尾5分钟及内存警戒线

| 版本 | 首/尾保证在窗内的请求 | Mean变化 % | P95变化 % | RSS均值增长 MiB | 工程门槛 |
|---|---:|---:|---:|---:|---|
| 新FP16（前） | 6145/6141 | +0.080709 | +0.135101 | +2.479008 | 通过 |
| B | 7881/7900 | -0.244546 | -0.249305 | +5.911721 | 通过 |
| 新FP16（后） | 6194/6143 | +0.834742 | +1.055166 | +1.684942 | 通过 |

预先声明的警戒线为Mean/P95恶化≤5%、RSS均值增长≤16MiB。原CSV没有逐请求绝对时间戳，使用整轮时长减请求时长之和的全部记账间隙作为位置不确定上界，逐窗只纳入保证落入的请求，另留250ms边界。每5分钟的完整资源保留在本地审计summary.json，公开JSON保留这些窗口的时延/RSS及首尾5分钟完整指标；尾部不足5分钟由独立末5分钟比较覆盖。没有使用均匀插值制造请求时间戳。

RSS是整个进程驻留内存，包含CPU与统一内存映射，HWM覆盖启动和预热，均不是GPU独占峰值。原程序预留并逐步写入计时记录表，RSS增长不能直接解释为模型泄漏；有限时长通过也不证明无泄漏或无限稳定。

### 同轮温度、实际功耗与频率

全部为25W模式id1。tegrastats名义100ms，进程采样10Hz；tegrastats打印时间戳分辨率1秒，以下取正式内部完整秒并额外收缩0.35秒，排除启动/预热。实际监控输出频率低于名义10Hz，表中保留实际样本密度；均值按样本数计算，不能将样本数当精确积分时长。

| 版本 | CPU °C min/mean/max | GPU °C min/mean/max | 整板输入W min/mean/max | 活跃CPU/GPU/EMC MHz范围 | 遥测样本 |
|---|---|---|---|---|---:|
| 新FP16（前） | 55.812/58.509/60.062 | 58.593/61.939/63.656 | 15.993/16.917/18.973 | 363–1728/989–1019/3199–3199 | 8433 |
| B | 54.656/56.148/58.218 | 57.062/59.110/61.468 | 12.577/13.921/16.085 | 363–1728/992–1019/2133–3199 | 16898 |
| 新FP16（后） | 56.531/58.747/60.468 | 59.562/62.164/63.687 | 16.045/16.982/19.176 | 363–1728/989–1019/3199–3199 | 8390 |

| 版本 | 系统RAM MB min/mean/max | 系统CPU/GPU利用率均值 % | 进程RSS MiB min/mean/max | 进程样本 |
|---|---|---|---|---:|
| 新FP16（前） | 1621.000/1632.247/1651.000 | 9.257/63.905 | 680.367/689.323/690.074 | 9769 |
| B | 1598.000/1612.620/1682.000 | 10.781/64.369 | 614.199/623.340/627.180 | 19550 |
| 新FP16（后） | 1595.000/1604.533/1627.000 | 9.392/64.087 | 678.539/684.077/684.621 | 9720 |

| 版本 | 正式内部监控窗口（Asia/Shanghai） | 实际遥测样本/s |
|---|---|---:|
| 新FP16（前） | 2026-10-24T19:59:14+08:00 → 2026-10-24T20:15:40+08:00 | 8.553 |
| B | 2026-10-24T20:15:45+08:00 → 2026-10-24T20:48:36+08:00 | 8.573 |
| 新FP16（后） | 2026-10-24T20:48:42+08:00 → 2026-10-24T21:05:03+08:00 | 8.552 |

GPU governor=performance、min306MHz/max1.02GHz；CPU=schedutil、EMC=bpmp-bwmgr，全部前后策略及设备完整属性一致。GPU实际读数与策略上限分别报告；CPU/EMC仍自适应，不能把所有应用收益归为INT8内核，也不由有限温度/频率观测宣称绝无降频或统计显著性。

### 历史85条异常：调查完成到哪里

![历史3200条计时差及04轮放大](results/historical-timing-anomalies-2026-10-24.svg)

**根因仍未确定，没有宣称已修复；旧85/3200失败状态保留。** 原0.01ms线准确重现：04轮83条，首次请求289；05轮2条，最大超差0.130939ms。原源码核对CPU区间包围同stream的输入、推理、D2H和成功同步，input_stage只计一次，未发现可确认的漏同步或重复求和错误。三个已存储float32区间的标量半ULP求和预算上界约0.000001969ms，远小于实际超差，排除标量表示/求和舍入；这不约束CUDA时钟准确度。

| 当前取证 | 正式诊断记录 | 结果及限制 |
|---|---:|---|
| 无模型连续/20ms/100ms间隔探针 | 6000 | 未见CPU/外层GPU包含超差；同一Event重复读数相同 |
| 四版私有应用探针 | 8000 | 未复现；同步后EventQuery成功、重复读数一致；区间内GPU marker会改变提交节奏 |
| 原上限→918MHz→恢复原值 | 4800 | 未复现，85项文件核验；governor/min/max恢复。GPU上限单因素不足以复现当前条件，未复原全部历史环境 |
| 原FP16/首版INT8低扰动探针 | 2016 | 未复现；EventQuery均成功、重复读数相同；83组≥1秒跨时钟对应未越过RAW/CNTVCT不确定边界（0.01ms检查线）。原stream无GPU marker，额外脉冲在区间外 |

低扰动探针在所有正式GPU工作结束后才编译和运行，额外读取只用于诊断，排除于正式速度。CPU RAW、ARM架构计数器与GPU时间对应保留不确定区间，不把CPU/GPU跨时钟的相关性当作历史因果证明。系统时间/CPU/EMC策略未修改；adjtimex为modes=0只读。历史区间没有RAW/CNTVCT、GPU对应或Event完成状态，当前未复现不能追溯确定历史瞬态由哪一侧产生。

### 本步结论与仍开放的范围

冻结test-dev质量及本次有界持续运行通过，保留B作为后续候选、A作为较大AP余量参照；B保持明确INT8/FP16 MAC 90.583635%/9.131294%，另0.285071%未知/混合，不能据此宣布全局最优。标记`BOUNDED_STABILITY_COMPLETE.txt`只确认本次15/30/15分钟范围，不包含根因修复、视频或最终部署验收。

历史85条原因仍开放，没有生产修复；原生PT全量、MATLAB parity、旧ModelOpt匹配高精度控制0.140981pp差值及旧设备警告精确字段仍独立保留。下一大步须先说明并得到确认，再选择视频真实负载验收或能捕获异常现场的定向取证；不自动重启设备、反复重跑相同探针、改容差或部署替换。

## 四路720p目标：第一阶段容量与瓶颈分析（2026-10-25）

用户已确认自研C++ TensorRT Runtime主线、DeepStream工程参考及对照；阶段顺序为容量/瓶颈→1/2/4路基础链路→定向优化→正式框架对照→长期验收。阶段1不足96 FPS时先根据Profile评估Batch、图、算子和调度空间，定向优化仍不足后才评估小模型。当前只执行第一阶段，完整目标和参数在[计划JSON](results/four-stream-capacity-plan-2026-10-25.json)。

固定目标为四路本地H.264/1280×720/24 FPS、模型640×640；端到端从计划释放到结果可用，输入源不随处理速度放慢。96 FPS实时负载与≥115 FPS饱和容量分别测，基础1小时/优秀24小时在短测达标后安排。当前原生静态批量微基准排除解码、预处理、NMS、逐请求传输，不能称为视频FPS或端到端P95/P99。

| 参数 | 当前选择与理由 | 代价/验证 |
|---|---|---|
| 模型 | 现有新FP16、A、B，复用batch1；仅派生batch2/4 | 15处专用Reshape批维度及IO注释改变；权重、尺度、Q/DQ节点逐字节保持。新Engine重新质量验收 |
| batch | 1/2/4固定形状 | 先隔离批量因素、避免profile切换；不是已实现动态组批或不满批视频执行 |
| context | 1/2，一份Engine共享权重、各context独立缓冲 | 检查并发收益、尾延迟及8GB内存约束，4个context仅在证据需要时追加 |
| 测量 | 18配置，正序/逆序各一次，每轮≥400批且≥10秒 | 正式吞吐按完成图像数/完整循环时长（含排空），不求和重叠CUDA区间；两个短轮不建立显著性 |
| 预热 | ≥2000ms且≥50批，开始前排空 | 按实际导出计数复核；预热不计入正式吞吐 |
| allocator与等待 | cudaMalloc设备缓冲、pinned host输出；输入预先驻留，50μs轮询休眠 | 区别于trtexec跳过传输的managed I/O；CPU观察完成延迟包含轮询及竞争，不等于视频延迟 |
| 构建 | FP16沿用原FP16/noTF32/FP32 IO配方；A/B沿用stronglyTyped/noTF32/2GiB workspace | 每个模型内部控制批量因素；跨模型构建类型/配方差异保留，不宣称纯数据类型的单因素收益 |
| Profile | 九个模型/批量各独立一次，必要时补短Nsight时间线 | 插桩结果不代替正式时延；融合层不等于primitive算子 |
| 资源 | 25W id1，100ms名义遥测、进程RSS采样；策略前后快照 | 正式内部保守窗口，分别报告CPU/GPU温度、整板功耗min/mean/max及CPU/GPU/EMC频率。RSS/HWM不当GPU独占峰值 |

主机GPU语义检查发现FP32批量差异较小，A/B在ORT展开Q/DQ的执行中有明显输出变化；B前0–5模块输出逐值一致，第6模块开始出现差异，早于首个被修改的Reshape。诊断图、原始输出和全部日志保留，尚不能据此判断Jetson真实INT8的AP。板端原生八图输入、不同批成员、context1/2及六份新Engine的完整548张val均已完成，结果见精度文档；batch1仅在同SHA和新raw逐值一致后复用完整成绩。精度失败配置只能作为显式诊断记录，不参与生产候选推荐。

本次只读预检确认Orin Nano Super、25W、GStreamer nvv4l2decoder和Nsight Systems可用；DeepStream尚未安装，插件存在不等于四路硬解已验收。历史85条根因仍未解决；本轮保留原0.01ms区间检查，不能用新的零失败覆盖旧批次。原始批次`outputs/modelopt_capacity_20261025_v1/`，日志自动取回并由助手分析。

正式采集器将精度资格写入每轮和汇总，诊断许可不能把失败配置提升为合格配置；正逆序36轮和9份独立Profile的完整矩阵另有审计守卫。另选FP16 batch1/context1与正式同轮吞吐最高的质量合格配置，最多各做一份Nsight短跟踪，用于看CUDA API、kernel和并发时间线。设置为CUDA/NVTX trace、CPU sample与context-switch trace关闭、短循环≥100批/1s、预热≥50批/1s；包含启动和预热，不能当正式吞吐。Nsight版本与CUDA驱动的实际兼容性通过真实记录验证，缺少CUDA记录则如实报告能力缺项。

正式测器显式设置context NVTX=NONE，并断言IProfiler未挂载；Engine仍按detailed构建以保留Inspector，短跟踪才传`--nvtx detailed`。这是统一正式容量口径，旧生产runner与旧基线没有改写，不能将它和旧trtexec延迟拼成单因素收益。[NVIDIA测量说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/measurement-techniques.html#cuda-profiling-tools)指出详细标记可能增加enqueueV3开销；板端10.16.2.10实际头文件确认可运行时降低NVTX级别且不影响Inspector，设置后读取验证。

构建还沿用各自已验收配方中的默认项：avgTiming=8、默认tactic源、本地未持久化timing cache、编译cache启用；MaxAuxStreams/BuilderOptimizationLevel/MaxTactics的trtexec日志为-1（交给本机TensorRT默认策略），不把它们宣称为最优。Sparsity/WeightStreaming/VersionCompatible均关闭，GPU0，原生同平台构建。FP16保留默认workspace，A/B保留2048MiB限制，跨模型对比不是只改变精度一个因素；后续若单独调整上述策略，另建Engine并重新验收，不混入本次batch/context矩阵。


### 本轮容量结果与计时审计边界

36轮完成14,644批/33,844图，九份独立Profile、两份含真实CUDA记录的Nsight均已取回。主机和板端summary逐字节相同，620项原始文件清单通过，但**921条Event时长超过包围它的MONOTONIC主机区间0.01ms，整批为REVIEW_REQUIRED，未通过最终计时验收**。全部行与原门槛保留，以下容量/时延只作本轮诊断。最快质量合格配置B b4/c2自身两轮区间检查零失败，不能用它覆盖另外四轮的失败。精选[完整结果JSON](results/four-stream-model-capacity-2026-10-25.json)保留配置、全部资源、质量资格和异常数量；原始本地批次`outputs/modelopt_capacity_20261025_v1/`不上传GitHub。

![原生固定输入容量诊断图](results/four-stream-model-capacity-2026-10-25.svg)

图中橙圈表示组内含计时失败的轮次，红叉表示精度失败；全批审计未通过。资源条件见紧随的表格。

设备驻留输入、独立cudaMalloc缓冲，排除解码/预处理/传输/NMS。25W id1，100ms监测，资源为正式保守内窗口；RSS为进程，RAM/负载/温度/功耗为系统范围。

| 配置 | 精度 | FPS | GPU批Mean/P95 ms | 主机批Mean/P95/P99 ms | RSS Mean/Max MiB |
|---|---|---:|---|---|---|
| fresh_fp16 b1 c1 | 通过 | 32.847 | 30.364/31.347 | 30.441/31.393/31.747 | 669.9/673.8 |
| A b1 c1 | 通过 | 40.805 | 24.429/24.637 | 24.503/24.710/24.746 | 644.5/645.9 |
| B b1 c1 | 通过 | 40.812 | 24.430/24.658 | 24.499/24.724/24.761 | 602.7/605.7 |
| fresh_fp16 b1 c2 | 通过 | 33.390 | 59.782/61.776 | 59.871/61.856/62.791 | 731.9/736.3 |
| A b1 c2 | 通过 | 45.118 | 44.235/44.786 | 44.289/44.818/45.216 | 705.9/707.3 |
| B b1 c2 | 通过 | 45.242 | 44.114/44.730 | 44.167/44.776/45.047 | 667.2/669.2 |
| fresh_fp16 b2 c1 | 仅诊断 | 35.810 | 55.807/56.259 | 55.846/56.379/56.575 | 728.5/732.7 |
| A b2 c1 | 通过 | 44.247 | 45.108/45.686 | 45.197/45.749/45.861 | 687.4/690.2 |
| B b2 c1 | 通过 | 44.350 | 45.006/45.355 | 45.093/45.451/45.845 | 650.4/654.5 |
| fresh_fp16 b2 c2 | 仅诊断 | 35.884 | 111.323/113.011 | 111.435/113.095/114.485 | 849.7/852.5 |
| A b2 c2 | 通过 | 46.691 | 85.514/86.296 | 85.615/86.402/87.317 | 790.6/793.6 |
| B b2 c2 | 通过 | 46.874 | 85.182/85.892 | 85.284/86.019/87.742 | 752.6/756.1 |
| fresh_fp16 b4 c1 | 通过 | 37.020 | 107.942/108.771 | 108.046/108.929/110.298 | 846.9/852.1 |
| A b4 c1 | 通过 | 46.340 | 86.222/86.732 | 86.315/86.839/87.584 | 765.3/770.4 |
| B b4 c1 | 通过 | 46.566 | 85.803/86.181 | 85.895/86.265/86.923 | 722.7/722.8 |
| fresh_fp16 b4 c2 | 通过 | 36.252 | 220.505/223.391 | 220.638/223.459/224.825 | 1086.9/1091.9 |
| A b4 c2 | 通过 | 47.711 | 167.493/169.144 | 167.607/169.310/170.479 | 949.8/951.5 |
| B b4 c2 | 通过 | 48.169 | 165.909/167.006 | 166.018/167.128/169.418 | 906.5/910.1 |

下表三值为min/mean/max，频率为所选资源样本的范围；不是全部正式迭代的全程峰值。

| 配置 | CPU °C | GPU °C | VDD_IN W | CPU MHz | GPU MHz | EMC MHz | RAM MB | 样本 |
|---|---|---|---|---|---|---|---|---:|
| fresh_fp16 b1 c1 | 48.50/54.74/59.53 | 51.56/58.57/63.81 | 20.86/21.14/21.29 | 363–729 | 899–914 | 3199–3199 | 1637.00/1833.01/2018.00 | 182 |
| A b1 c1 | 51.38/55.43/59.19 | 54.22/58.80/62.69 | 17.60/17.65/17.70 | 364–1113 | 902–912 | 3199–3199 | 1653.00/1847.66/2097.00 | 158 |
| B b1 c1 | 52.84/56.36/59.69 | 56.03/59.83/63.28 | 17.38/17.48/17.60 | 364–729 | 906–911 | 3199–3199 | 1640.00/1865.19/2102.00 | 139 |
| fresh_fp16 b1 c2 | 54.44/57.67/60.44 | 58.78/61.96/64.69 | 22.14/22.23/22.34 | 363–1190 | 905–914 | 3199–3199 | 1628.00/1823.77/2026.00 | 172 |
| A b1 c2 | 55.84/57.94/60.03 | 59.75/61.78/63.91 | 19.53/19.75/20.04 | 363–1344 | 903–914 | 3199–3199 | 1684.00/1865.59/2105.00 | 148 |
| B b1 c2 | 56.59/58.44/60.34 | 60.34/62.25/64.03 | 19.49/19.60/19.77 | 363–1344 | 909–914 | 3199–3199 | 1672.00/1863.47/2061.00 | 139 |
| fresh_fp16 b2 c1 | 57.28/59.10/60.75 | 61.50/63.35/64.78 | 21.09/21.25/21.49 | 363–1344 | 904–914 | 3199–3199 | 1646.00/1831.68/2061.00 | 364 |
| A b2 c1 | 58.19/59.12/60.16 | 62.03/62.90/63.78 | 18.75/18.90/19.06 | 364–1344 | 905–914 | 3199–3199 | 1679.00/1866.85/2080.00 | 288 |
| B b2 c1 | 58.19/59.37/60.72 | 62.00/63.10/64.34 | 18.50/18.62/18.82 | 364–1344 | 902–914 | 3199–3199 | 1679.00/1863.06/2080.00 | 279 |
| fresh_fp16 b2 c2 | 58.62/60.15/61.47 | 63.00/64.36/65.56 | 21.76/21.89/22.03 | 363–1345 | 908–914 | 3199–3199 | 1789.00/1916.87/2055.00 | 345 |
| A b2 c2 | 59.25/60.15/61.12 | 63.12/63.98/64.94 | 20.23/20.36/20.51 | 364–1344 | 907–914 | 3199–3199 | 1807.00/1950.00/2107.00 | 279 |
| B b2 c2 | 59.25/60.32/61.66 | 63.06/64.12/65.19 | 20.08/20.18/20.32 | 363–1344 | 909–914 | 3199–3199 | 1808.00/1949.28/2084.00 | 270 |
| fresh_fp16 b4 c1 | 59.72/60.99/62.00 | 63.97/65.13/66.06 | 21.72/21.85/21.99 | 363–1344 | 904–914 | 3199–3199 | 1789.00/1906.88/2028.00 | 719 |
| A b4 c1 | 59.84/60.59/61.62 | 63.59/64.37/65.19 | 19.61/19.71/19.84 | 364–1344 | 908–915 | 3199–3199 | 1822.00/1946.60/2091.00 | 566 |
| B b4 c1 | 59.38/60.66/62.34 | 63.19/64.37/65.72 | 19.41/19.51/19.65 | 363–1344 | 908–915 | 3199–3199 | 1831.00/1949.23/2086.00 | 575 |
| fresh_fp16 b4 c2 | 59.75/61.33/62.81 | 63.88/65.42/66.72 | 21.87/21.95/22.07 | 363–1344 | 907–914 | 3199–3199 | 2009.00/2032.65/2065.00 | 733 |
| A b4 c2 | 60.53/60.93/61.72 | 64.31/64.77/65.28 | 20.36/20.50/20.70 | 363–1344 | 905–915 | 3199–3199 | 2042.00/2051.53/2066.00 | 548 |
| B b4 c2 | 60.34/60.87/61.50 | 64.16/64.69/65.22 | 20.32/20.43/20.55 | 363–1344 | 909–915 | 3199–3199 | 2023.00/2043.67/2076.00 | 539 |


GPU/主机时延为批的服务区间；context并发时区间重叠，吞吐只按完成图片数/完整墙钟时间计算。上表未删除失败行，也没有把batch时延除以batch当逐帧端到端延迟。保守监控窗口为各轮ceil(start+0.35s)到floor(end−0.35s)，只接纳完整时间戳秒，资源不覆盖每次正式迭代；100ms名义采样，25W id1，策略前后相同。进程RSS/HWM、全局RAM与Engine context分配需求分别记账，不作独占GPU峰值；完整HWM和利用率在JSON。

B b4/c1→c2容量诊断值46.566→48.169图/秒，仅约3.44%收益，主机批P95约86.265→167.128ms，平均RSS约722.7→906.5MiB；两轮短测不建立显著性。C2正式保守窗口系统GPU利用率一直为99%，CPU平均4.54%，EMC平均46.23%；这支持先检查GPU工作及布局，尚未证明是算力还是带宽限制，不能由EMC利用率直接算带宽。暂不默认扩到context4：现有C2增加在途工作和尾延迟，容量增益已较小。若下一轮有明确空隙证据，再做有界对照。

本轮最好纯推理容量约48.17，达到96/115还分别需要约1.993×/2.387×；当前配方没有证明四路目标可实现。尚未包括解码/预处理/NMS/排队，不能由模型微基准承诺视频吞吐；固定时钟输入96且长期只处理约48时，持续积压会使零丢帧与有限尾延迟无法同时成立。不要用输入跟随消费者放慢或跳帧掩盖差距。

### 独立Profile与热点

下表均为单context的独立trtexec插桩融合层时间，managed I/O区别于自研cudaMalloc，Profile总和不是正式C++服务时延。trtexec warmup2000ms、≥100实际迭代，独立Profile run；导出实际层调用计数见JSON。FP16 b2仍仅诊断。

| Profile | 层调用次数 | 总层Mean ms | 卷积类型 % | Reformat Mean ms/% |
|---|---:|---:|---:|---|
| fresh_fp16 b1 | 163 | 31.157 | 82.62 | 2.816/9.04 |
| fresh_fp16 b2 | 136 | 56.299 | 83.17 | 4.749/8.44 |
| fresh_fp16 b4 | 118 | 110.625 | 83.67 | 8.666/7.83 |
| A b1 | 179 | 29.741 | 59.42 | 8.048/27.06 |
| A b2 | 143 | 46.117 | 62.94 | 11.797/25.58 |
| A b4 | 123 | 87.117 | 62.19 | 22.369/25.68 |
| B b1 | 179 | 29.080 | 58.78 | 8.263/28.42 |
| B b2 | 143 | 46.123 | 61.52 | 12.459/27.01 |
| B b4 | 123 | 86.718 | 60.60 | 23.517/27.12 |

B b4卷积类型融合层占60.60%，Reformat占27.12%，其中前四个最慢层是model.5/3/0/1的INT8输入/权重卷积融合层，model.2聚合约17.69%。B明确INT8 MAC占90.58%，但带INT8计算的融合层时间约49.93%、带FP16计算约10.68%；两种口径不能互换。尚有12.38% B b4层时间无法唯一归属PT模块，保留unattributed；融合层耗时包含融合非计算工作，未逐指令隔离。

只在B b4这份Profile的加和模型中，假设Reformat的23.517ms全部消失、其余工作完全不变，总层时间86.718→63.200ms，对应上限改善约1.372×。这是理想化上限，不是可达到的优化收益，也不能与C2正式吞吐拼出新速度。即便Reformat是明确热点，也不足以据此承诺整体约2×；卷积策略、非计算融合与调度仍需实测。两个Nsight导出均有真实卷积、CUTENSOR转换和cuInt8格式转换kernel，可用于后续关联；未增加应用阶段NVTX范围，不能把包含启动/预热的kernel总和当正式占用率或kernel利用率。

Profile资源为独立整个进程，包括加载/预热/插桩阶段，时间戳边界不确定≤1秒；25W id1、100ms名义采样。下表温度/功耗为min/mean/max，频率为范围；不与正式内窗口合并。RSS/HWM与两份Nsight独立资源另保留在完整JSON。

| Profile | CPU °C | GPU °C | VDD_IN W | CPU MHz | GPU MHz | EMC MHz | 样本 |
|---|---|---|---|---|---|---|---:|
| fresh_fp16 b1 | 58.44/59.46/60.25 | 60.03/63.24/64.06 | 8.21/19.88/21.33 | 364–1344 | 900–914 | 2133–3199 | 97 |
| fresh_fp16 b2 | 58.56/59.76/60.50 | 60.47/63.77/64.53 | 8.17/20.55/21.68 | 364–1344 | 897–914 | 2133–3199 | 141 |
| fresh_fp16 b4 | 58.91/60.59/61.62 | 60.91/64.55/65.34 | 8.45/21.31/21.95 | 363–1344 | 899–916 | 2133–3199 | 234 |
| A b1 | 59.09/59.98/60.66 | 61.19/63.09/64.06 | 8.05/15.65/17.87 | 363–1344 | 899–915 | 2133–3199 | 97 |
| A b2 | 58.50/59.58/60.03 | 60.22/63.02/63.62 | 7.15/17.78/18.98 | 364–1344 | 902–916 | 2133–3199 | 125 |
| A b4 | 58.38/59.79/60.41 | 60.25/63.42/64.16 | 7.39/19.06/19.96 | 364–1344 | 906–913 | 2133–3199 | 197 |
| B b1 | 58.25/59.43/60.16 | 60.28/62.43/63.25 | 7.74/15.51/17.56 | 672–1344 | 900–915 | 2133–3199 | 96 |
| B b2 | 57.84/59.00/59.62 | 59.53/62.42/63.16 | 6.64/17.52/18.78 | 364–1344 | 898–915 | 2133–3199 | 125 |
| B b4 | 57.97/59.61/60.44 | 59.72/63.05/63.84 | 7.31/18.95/19.77 | 364–1344 | 900–917 | 2133–3199 | 196 |

### 新921条异常与历史85条分别处理

异常集中第30轮FP16 b2/c1的196条、第31轮B b1/c2的340条、第32轮A b1/c2的230条、第33轮FP16 b1/c2的155条。第30轮约07:38:38 UTC（15:38:38 CST）中途突发，最大Event超差0.225459ms，后约一分钟渐减；GPU频率/EMC记录没有同期大幅切换。系统fwupd-refresh在起点附近运行只说明时间重叠，不能宣布是原因。

MONOTONIC会受NTP渐进调频影响，RAW不受这类调整；因此新私有取证同时记录MONOTONIC/RAW/ARM计数器及只读adjtimex。同一Event重复读数、完成查询也逐条核对。三组各1200批共3600条在原0.01ms线下均无Event超过上述包围区间，重复读数相同、查询成功；21项原始清单核验完成。这批未复现瞬态，既不能定位新921，也不能证明历史85条已修复。[Linux时钟说明](https://www.man7.org/linux/man-pages/man2/clock_gettime.2.html)、[adjtimex字段及STA_NANO单位](https://www.man7.org/linux/man-pages/man2/clock_adjtime.2.html)。

异常发生时原记录没有RAW/ARM/adjtimex逐请求证据；timesyncd未保留对应偏移日志，事后NTP active和当前频偏不是当时因果证据。后探针附近07:55:42 NTP报文被系统标为Ignored=yes，不能把它称作一次有效校时对照。系统时间、NTP和频率策略均未修改；检查线、原失败与正式源码保持不变。新诊断包含附加CPU读取，排除于正式容量，不发布探针速度。CUDA Event约0.5μs分辨率及其他stream可能插入工作的说明，也不授权放宽外层包含检查；其他stream工作应仍落在实际外层完成区间内。[NVIDIA Event说明](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/group__CUDART__EVENT.html)。

### 下一大步建议（待用户确认）

先做有界的计时取证和图/布局/调度优化可行性研究，再扩展四路视频。保持ModelOpt校准尺度与敏感度成果；优先核对高耗时Reformat两端格式及相邻卷积策略，单因素比较。CUDA Graph作为独立调度对照，先验证捕获支持和输出一致，不预设能提供2×。保留B b4/c1作较低服务时延参照、B b4/c2作容量参照以及A质量/计算代价参照，不默认增加context4或替换模型。

产物为新Engine/源码身份、完整val、同轮墙钟容量/批服务分位数/完整资源、Profile变化及INT8 MAC账本；计时记录加配对RAW/ARM与同步状态。正确结果要求原计时线通过、质量线通过、收益来自同条件对照；无收益如实报告，瞬态未再出现时仍保留根因开放。没有承诺96/115，四路视频、DeepStream安装与1h/24h验收仍未授权/执行。若定向优化仍明显不足，再向用户说明小模型对照及重新精度验收的范围。
