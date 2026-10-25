# Python → C++ → CUDA → FP16 的优化对照

目标是记录逐步优化的实际收益。现有推理核心继续复用，增加统一参数、计时、编排与审计。

2026-10-19 四阶段批次 `pipeline_20261019_abcd` 已完成并通过主机重新审计。Python→C++→CUDA→mixed FP16 平均延迟为 **254.043→190.396→184.702→53.485 ms**，累计加速 **4.750×**；温度、实际功耗和频率同步记录。[四阶段正式报告](results/optimization-four-stage-2026-10-19.md)与[FP16 全量质量](results/tensorrt-fp16-quality-2026-10-19.md)均已归档；[三阶段历史批次](results/optimization-benchmark-2026-10-19.md)独立保留。

## 四个阶段与源码

| 阶段 | 复用实现 | 相邻对比的含义 |
|---|---|---|
| A：Python / PyTorch FP32 | 外部 `visdrone-assets/code/VisDrone-dataset-python-toolkit/scripts/inference.py` 中使用的 `Ultralytics YOLO.predict`；新入口仅适配测速调用 | Python 应用起点，固定使用 Jetson GPU 推理 |
| B：C++ / TensorRT FP32 / CPU 预处理 | `detect_images --preprocess cpu --benchmark` | A→B 包含语言、PyTorch→TensorRT、后处理位置与内存管理等整体部署变化 |
| C：C++ / TensorRT FP32 / CUDA 预处理 | 同一个 `detect_images --preprocess cuda --benchmark` | B→C 使用相同 engine 和程序，衡量自写 CUDA 预处理收益 |
| D：C++ / TensorRT mixed FP16 / CUDA 预处理 | 同一个程序切换经过全量质量检查的 FP16 engine | C→D 使用相同程序、预处理和后处理，衡量精度优化收益 |

Python 阶段指应用由 Python 调用，库内也会使用 C++/GPU。当前固定 Ultralytics 版本会将 uint8 输入上传后在 GPU 上执行颜色/布局转换和归一化，NMS 也可使用 GPU；不能把 A 称为“全部算子在 CPU 上运行”。

原 Python 脚本默认 1280 输入、保存推理图并再次绘图。`tools/benchmark_python.py` 继续调用同一 `YOLO.predict`，将这些与测速无关的包装替换为统一参数及计时，不重写模型、预处理或 NMS。原文件保持原样，记录其路径和 SHA256。C++ 检测实现和 CUDA 核保持现有版本。

## 公平比较的范围

- 同一 Jetson、GPU 0、batch=1、固定 `640×640`；Python 显式设置 `rect=False`，防止最小矩形输入改变计算量。固定已验证的权重、raw one-to-many head 和 11 类顺序。
- 性能后处理固定 conf=0.25、IoU=0.7、max_det=300、class-aware NMS。PyTorch FP32 关闭 TF32；两个 TensorRT profile 也关闭 TF32。
- 先用原四图 bundle 检查实际输入和检测结果，沿用原容差，不因测速放宽。FP16 检查实际输入，并另要求 val/test-dev 全量质量通过。
- 正式负载选择 **16 张真实 val 图片**，先覆盖现有原图尺寸，再按固定文件顺序分散取样；保留图片哈希和来源 job 哈希，不根据测速结果选图。
- 每轮模型只初始化一次，预热 50 个请求，再以相同顺序测量 16×25=400 个请求。每次重新读图和解码，采用预热后的系统文件缓存；不缓存解码像素，不保存图片或打印逐图结果。
- 公共计时边界是**读图开始，到 CPU 可用的检测框结果**。Python 计时包含 `YOLO.predict`、GPU 完成同步与结果转 CPU；C++ 包含预处理、传输、推理、同步与 CPU NMS。模型加载和最终写 CSV 在计时外。
- 线程环境固定为 `OMP_NUM_THREADS=4`、`OPENBLAS_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`OPENCV_FOR_THREADS_NUM=4`，Python 另设置 Torch/OpenCV 线程数；记录实际库版本和环境。不同库的线程实现仍可能不同，A→B 是整体部署比较。

两个阶段的细分耗时边界不同：Python 的 predict 阶段包含库预处理、传输、推理、NMS、结果复制；C++ 另外记录 H2D、推理、D2H 等。报告只用公共端到端边界计算跨实现加速比，细分指标用于各自诊断，不把不同边界强行合并。

四阶段顺序为 **A→B→C→D→D→C→B→A**，每阶段两轮、800 个请求，总共 3200 请求。没有已验收的 FP16 时，先执行 **A→B→C→C→B→A**，总共 2400 请求；报告不生成 D 的成绩。正反向顺序减少单向热状态漂移，不能据两轮声称长期稳定或统计显著。

全程记录 tegrastats 频率、温度及板级功耗，并验证功耗模式一致、时钟连续、图片/模型/程序/源码哈希在测量期间不变。工具不改变系统时间、功耗模式或频率，只结束本次创建的监控进程。

## 所有测速报告的固定要求

用户于 2026-10-19 明确要求：凡是测速报告，都必须展示温度、实际功耗和测试条件，不能只给延迟与吞吐，也不能只把这些信息留在原始监控日志中。该要求同时适用于 Python/C++/CUDA/FP16、后续 INT8 和视频测速。

- 速度：平均/P50/P95 请求延迟、实际测量循环吞吐、相邻阶段及整体加速比。
- 温度：CPU、GPU 温度，逐轮和逐阶段给出最小值、平均值、最大值（°C）。
- 实际功耗：板级功耗最小值、平均值、最大值（W），说明传感器口径；25W 功耗模式应单列，不能作为实测功耗。
- 频率与设置：CPU 各核、GPU、EMC 的实测频率范围，功耗模式、是否锁频及其证据；不能仅凭温度不高就声称未降频。
- 条件与监控范围：设备、框架/运行库/模型版本、输入与 batch、线程、预热与正式请求数、轮次顺序，以及监控采样间隔、样本数和正式测量窗口。温度/功耗统计不混入模型加载或预热。
- 资源：已有可靠采集时同时报告 CPU/GPU 利用率与 RAM 占用；未采集的指标明确标为未采集，不能填 0 或推算为实测。若需要这些指标，应在下一轮测速前准备采集。

跨轮合并温度和功耗时按监控样本数加权，同时保留每轮数据。缺失监控时明确报告缺失与范围限制。自动生成的速度摘要若尚未展示这些列，正式结果报告仍须从已审计监控记录中补齐；改动采集/分析程序应安排在正在运行的实验结束后。

统一三/四阶段与 FP32/FP16 专项测速的自动报告现已直接展示逐轮、逐阶段的温度/实际功耗最小值、平均值、最大值，以及 CPU/GPU/EMC 频率范围和功耗模式；结构化 JSON 同时保存 `measured_environment`。公共报告层由 `tools/benchmark_environment.py` 处理，不改变 FP16 质量任务冻结的推理、导出或计分源码。

## 先检查板端环境

本地已准备 `outputs/pipeline_assets/workload/`。在主机 VS Code 终端执行：

```bash
cd /home/zls/workspace/Jetson-VisDrone
JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python \
  bash tools/run_pipeline_benchmark.sh --check
```

脚本使用独立的共享 SSH 连接，同步测速调用层，先检查板端 GPU Python 和时间，再增量同步可信 checkpoint、原 Python 脚本、四图参照和 16 张真实图片。第一次可能需要传输约 118 MB 的 checkpoint，后续复用。

这一命令不加载检测模型、不跑正式请求、不安装依赖。应依次看到 `[1/5]` 到 `[5/5]`，最后为：

```text
[5/5] PASS: dependencies, clock, model, engine, implementation and workload checked; no inference benchmark started.
```

要求板端有匹配 JetPack 的 **GPU PyTorch**、可兼容的 torchvision、`ultralytics==8.4.163` 及 OpenCV。主机 CPU venv 不作为板端运行环境。若已有板端 Python 环境，可通过 `JETSON_PYTHON=/绝对路径/环境/bin/python` 指定；遇到缺失时先保留完整报错，再决定如何适配，不自动换成 CPU 测速。

若提示 `No module named 'torch'`，在主机运行一次只读诊断，检查系统版本、常见现有环境及实际 GPU 算术：

```bash
mkdir -p outputs/pipeline_tools_20261019
ssh -T zhang@192.168.50.2 'python3 -' < tools/inspect_jetson_python.py \
  | tee outputs/pipeline_tools_20261019/jetson_python_diagnosis.log
```

此处 SSH 的 stdin 专门传输诊断脚本，不加 `-n`。诊断不安装依赖、不运行检测模型。`ready_python_paths` 非空时可复用对应环境；`gpu_pytorch_paths` 非空但前者为空时补齐该环境缺少的库；两者为空时，根据 L4T、CUDA、Python 和 GPU 架构选择兼容安装方案，再确认安装步骤。

2026-10-19 实际诊断中两者均为空。已准备[独立 GPU Python 环境安装方案](jetson-gpu-python.md)，采用官方 ARM64 CUDA wheel 候选并要求真实 GPU 算子验收；候选尚未在板端验证。默认 `--plan` 只显示方案，安装须先确认。

板端与主机时间差超过十分钟会停止。此前构建日志出现过 1970 年；需先检查 `date -Is`，同步后再继续。工具不会自行设时间。

## 复现已完成的三阶段测速

环境检查通过、确认长实验后，在**主机交互终端**执行三阶段：

```bash
JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python \
  bash tools/run_pipeline_benchmark.sh --run zhang@192.168.50.2 pipeline_abc_new_run
```

小样本检查通过后出现 `01_python`、`02_cpp`、`03_cuda`、`04_cuda`、`05_cpp`、`06_python`。管理员密码仅用于板端 tegrastats。正式运行的 SSH 会转发交互终端供远端 sudo 读取，检查/同步连接保持 `-n`；避免关闭 stdin 导致远端密码无法输入。

已有输出目录会被拒绝，不删除或覆盖部分结果。若中断，先检查日志、进程和监控状态，再选择新批次，不自动重启推理。

本次 FP16 全量质量与四阶段测速均已完成。以下是历史启动命令，原批次不能覆盖；复测应使用未占用的批次名，并保留匹配的质量 gate：

```bash
JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python \
  bash tools/run_pipeline_benchmark.sh --run --with-fp16 \
  zhang@192.168.50.2 pipeline_20261019_abcd
```

显式指定 FP16 却没有全量通过记录时，命令直接停止，不跳过 D。D 以外三个阶段也重新测量，确保四阶段来自同一轮实验。

脚本取回结果并在主机重新审计，生成：

```text
outputs/pipeline_abc_new_run/optimization_report.md
outputs/pipeline_abc_new_run/optimization_summary.json
outputs/pipeline_abc_new_run/PERFORMANCE_COMPLETE.txt
```

报告按阶段给出平均/P50/P95 请求延迟、实际测量循环的 requests/s、相对 A 的加速比、相邻阶段加速比。变慢也照实保留。吞吐使用请求数除以完整测量循环时间，不用平均请求时间的倒数代替。各轮保留独立 CSV、监控和版本记录。

## 精度与历史记录的边界

### 2026-10-19 首次板端四图失败

已回传的 `pipeline_20261019_abc` 停在 Python 四图验收：`scene` 已保存，`wide_odd` 为 expected 95 / actual 96。没有进入正式轮次，不能生成速度结论。日志同时含 PyTorch 2.14.0+cu130 对 Orin 8.7 的支持警告；目前没有证据把多出的框归因于该警告。

[NVIDIA 工程师针对 JetPack 7.2 的答复](https://forums.developer.nvidia.com/t/orin-agx-jp-7-2-pytorch-and-sm-87-support/378368/6)指出，某些上游包的该警告不妨碍 sm_80 代码在 Orin 上运行；帖子建议的索引是 cu132，不等于当前 cu130 版本和本模型已经验收。因此保留警告和实际运算结果，不隐藏警告，也不凭警告单独判定数值错误。

`tools/diagnose_python_pipeline.py` 复用现有 `Pipeline` 和库 NMS，保存四图两次 GPU 推理、一次 CPU 对照、对 GPU 原始输出执行 CPU NMS的结果，报告未匹配检测框和置信度阈值跨越。它不会安装依赖、修改阈值、更新参照或运行正式测速。诊断完成标记只代表证据收集完成；失败的正式实验仍保持失败。

在主机交互终端运行 `bash tools/run_python_diagnosis.sh`，会同步诊断调用层，在板端收集证据并取回 `outputs/python_diagnosis_20261019_v1/`。脚本拒绝已有本地批次；板端也拒绝覆盖已有结果。即使诊断收集失败，仍尝试取回部分结果。无需 sudo；SSH 密码按需输入。

`benchmark_python.py smoke` 现在在比较前保存实际输入、原始输出和检测框，失败时写入 `passed=false` 的记录，仍按原容差停止。正常测速路径不捕获这些数据。

### 输入差异复现与 OpenCV 候选验证

板端 `python_diagnosis_20261019_v1` 的 GPU 两次、CPU 对照和 GPU raw 的 CPU NMS，数量均为 99 / 96 / 13 / 0；GPU 两次的原始输出完全重复。`wide_odd` 和 `tall_odd` 的板端 CPU 输入分别有 265180、246580 个通道数值相对固定参照相差一个 uint8 灰度级，差异已经发生在推理前。

主机保持同一个 ONNX 模型和原后处理参数，只将输入替换为板端捕获的 CPU tensor，复现 99 / 96 / 13 / 0，且结果通过与板端 CPU 检测框的原容差匹配。这证明输入差异足以触发当前验收失败；不能将这一失败直接归因于 GPU 架构警告。证据位于 `outputs/python_resize_root_cause_20261019/host_onnx_board_input_replay.json`。

用于本次修复的 PyPI OpenCV 4.11.0.86 ARM64 wheel，下载 SHA256 为 `1b92ae2c8852208817e6776ba1ea0d6b1e0a1b5431e971a2a0ddd2a8cc398202`。该候选已通过板端隔离验证、正式安装后的验证及三阶段测速。下面保留当时的分步流程，当前环境无需重跑。

在本地主机交互终端运行：

```bash
cd /home/zls/workspace/Jetson-VisDrone
bash tools/run_opencv_candidate.sh
```

脚本同步已下载且核对 SHA256 的约 42 MB ARM64 wheel，将其解压到板端 `outputs/opencv_candidate_20261019_v1/candidate_package/`。候选仅通过子进程 `PYTHONPATH` 加载，不执行 pip 安装。先要求四图 uint8 输入完全匹配，再使用现有 GPU `YOLO.predict` 验收，仍使用原阈值和匹配容差。像素检查失败即停止，不进入模型验收。

成功时生成 `CANDIDATE_VALIDATED.txt`，并核对已安装 OpenCV/NumPy/Torch/torchvision/Ultralytics 的版本和 OpenCV 路径在试验前后相同。脚本取回证据时省略已解压的候选库，原 wheel 可由 SHA256 复核。该标记只代表隔离候选通过；安装到正式 venv 及重新启动正式测速仍是后续步骤。

隔离候选试验中，四图 uint8 输入差异均为 0；GPU 检测数量为 99 / 95 / 12 / 0，检测框匹配通过原容差，GPU 输入最大浮点差异为 `5.960464477539063e-08`。当时安装环境保持 OpenCV 5.0.0.93；随后已正式切换到 4.11.0.86。原失败批次保留。

### 已完成：正式切换并重新测速

本地主机运行 `bash tools/activate_opencv_candidate.sh --plan` 只展示方案。`--apply` 才会核对已通过的板端候选记录、模型/参照/比较源码、当前环境及 wheel SHA256，然后使用本地 wheel 执行 `pip install --no-index --no-deps`，只替换 venv 的 OpenCV。安装后执行 pip check、四图像素检查、实际 GPU 四图验收，并要求其余四个受跟踪包的版本保持不变。日志及版本快照保存在 `outputs/opencv_activation_20261019_v1/`；任一检查失败不会生成完成标记，脚本尝试取回部分结果。

以下命令已由用户执行成功，作为历史复现步骤保留；activation 和 v2 均拒绝覆盖已有输出，不应重复执行：

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  bash tools/activate_opencv_candidate.sh --apply
  JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python \
    bash tools/run_pipeline_benchmark.sh --run \
    zhang@192.168.50.2 pipeline_20261019_abc_v2
  cat outputs/pipeline_20261019_abc_v2/PERFORMANCE_COMPLETE.txt
  cat outputs/pipeline_20261019_abc_v2/optimization_report.md
)
```

应先出现 `[3/3] PASS: installed OpenCV pixels and GPU four-image smoke`，再执行 Python/C++/CUDA 三阶段全部四图 gate 和六轮正式测速。成功后取回报告；性能结论只来自这个新批次。旧 `pipeline_20261019_abc` 保持为失败实验，不与新结果拼接。

本地已用真实 PyTorch CPU 对照四图 ONNX 参照，输入与检测结果通过现有检查；它不证明 Jetson GPU 性能。板端正式测速前再运行四图 Python/C++/CUDA 检查。

现有全量精度是 CUDA 预处理＋TensorRT raw 输出＋主机共享 NMS 的 val/test-dev 结果。它不是原生 Python/PyTorch 全量精度，也不是 C++ 低阈值全流水线精度。**Python 原生全量 AP 仍待同一官方源码 Python 评测协议验证**，报告明确标为未验证；不根据四图推断全数据质量无损。MATLAB 运行时对拍也仍未完成。

旧 CPU/CUDA 四图 ABBA 与新 16 图实验的工作负载、engine 不完全相同，作为历史记录保留，不拼接数值计算新加速比。上述阶段表达现有实现的可复现优化路径；新补测结果标注实际测量日期，不伪装成过去已有的成绩。

## 本地验证与复现

主机套件检查正反顺序、16 图时序、计时边界、真实循环吞吐、GPU 回退拒绝、engine 对应、全量质量 gate、文件篡改、SSH stdin 和 sudo 终端转发。模拟数据不产生实际速度结论。

```bash
bash tools/test_host.sh
YOLO_AUTOINSTALL=false .venv/bin/python tests/python_pipeline_roundtrip.py \
  --output outputs/python_cpu_pipeline_recheck
```

外部依据：[Ultralytics predict 参数与固定输入尺寸说明](https://docs.ultralytics.com/modes/predict)、[NVIDIA TensorRT 性能实践](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/best-practices.html)。实际接口以项目固定的 8.4.163 源码和测试为准。

四阶段成绩、温度/功耗/频率、FP16 全量质量和 OpenCV 修复均已达到完整 GitHub 里程碑的归档条件。提交范围为源码、测试、说明及 `docs/results/` 中的小型结果记录；完整实验和对应源码快照保存在忽略的本地目录 `outputs/pipeline_milestone_20261019_abcd/`。
