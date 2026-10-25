# Jetson-VisDrone 新对话交接

更新日期：2026-10-25（Asia/Shanghai）。这是给新对话读取的交接快照；实验状态以当前工作区、原始数据与完成标记为准。它不替代项目的五份主文档。

## 1. 新对话先做什么

1. 读取本文件，确认项目仍位于 `/home/zls/workspace/Jetson-VisDrone`，先看 `git status --short`，保护已有修改。
2. 阅读下面的主文档，核对是否已有更新的实验结果；不要照着旧“下一步”重复执行。
3. 向用户说明下一大步的目的、操作、产物和成功标准，得到确认后执行。现有 FP16 关键基线与一次逐层分析已完成；用户已明确 INT8 采用 NVIDIA ModelOpt、以 Jetson 为目标，并要求解释每个参数选择。当前按用户补充采用主机 GPU ModelOpt 校准/导出、Jetson 原生构建/验收的分工，冻结依赖并说明首版参数，不重复询问工具选择。

| 文档 | 用途 |
|---|---|
| [README](/home/zls/workspace/Jetson-VisDrone/README.md) | 项目全貌、当前状态和入口 |
| [开发与部署](/home/zls/workspace/Jetson-VisDrone/docs/development.md) | 环境、连接、命令、故障恢复 |
| [模型分析](/home/zls/workspace/Jetson-VisDrone/docs/model-analysis.md) | PT → FP32 ONNX → TRT FP32 → mixed FP16，每步结构、变化、对照和下一步 |
| [性能优化全过程](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md) | Python → C++ → CUDA → FP16；问题、分析、措施、验证，全部速度/内存/资源结果 |
| [精度与正确性](/home/zls/workspace/Jetson-VisDrone/docs/accuracy-validation.md) | 输入回归、官方源码计分、完整质量和待办 |

## 2. 用户的工作与教学要求

- 使用中文，先明确告诉用户怎么做，再解释原因。每一步可以大一些，提供完整可执行的代码块，并说明运行后看到什么才是正确结果。
- **每一个新的大步执行前，先说明计划，等用户确认。** 同一已确认大步内的检查、修复和验证连续完成，不反复询问。
- 实际检查 → 数据分析 → 找出问题 → 提出措施 → 实施 → 验证。优先复用源码、环境、模型和 Engine；不凭结构猜测运行瓶颈。
- **以 Jetson 上的精度、延迟、内存、功耗和真实算子支持决定方案，采用 NVIDIA ModelOpt。不能因主机 CPU 更容易跑通而另选量化工具、校准/调优路线或用主机计时代表 Jetson。** 主机可以运行 ModelOpt 校准与 Q/DQ 导出，CPU/GPU EP 按实际能力和数值支持选择；以 Jetson 为目标不要求所有步骤都在板端。目标 Engine 的构建、布局候选计时和验收在 Jetson。
- **每个有影响的参数都解释“选了什么、为什么、代价、怎样验证/何时调整”，包括影响结果的默认值。** 区分已验证结论、首版实验假设与尚待探测的版本/EP 能力；不把 Entropy、256 图或 Autotune default 宣称为已证明最优。
- 每完成一个阶段，简洁展示真实结果、结论与限制，再确定下一大步。每次优化改变一个主要因素，无收益也如实记录。
- 用户已补充：**AP恢复与牺牲的INT8计算必须同时比较。** 全部精度线通过后，优先在Jetson测试高精度保留代价较小的候选；用MAC加权筛选、原生Inspector格式和实测延迟分别记账，不能用Q/DQ对数或层数代替计算量，也不能由MAC直接推导速度。
- **凡是报告测速，必须同时交代温度、实际功耗和频率。** 记录 CPU/GPU 温度与板级输入功耗的 min/mean/max、CPU/GPU/EMC 频率范围、功耗模式、采样周期、测量窗口；尽量记录利用率、共享 RAM、进程 RSS。缺项写“未采集”，不能写成零。
- 日常内容维护在上述五份主文档；详细性能和内存演进集中在性能文档，避免继续增加零散说明。小型 JSON/SVG 在 `docs/results/`，完整原始证据在忽略的 `outputs/`。本文件是交接用途的辅助文件。
- 用户需要在阶段完成、适合提交 GitHub 时得到提醒；未经请求不自行 commit/push。数据、权重、Engine、raw 输出和大日志不上传 GitHub。
- 用户主要在 VS Code 终端操作，必要时自行输入 SSH/sudo 密码。不要让用户把密码发到对话。
- **系统完整 stdout/stderr 写入每批次日志文件；板端落盘后自动取回，助手自己读取并分析。** 终端仅给简短状态和路径，不再要求用户手工粘贴大段输出。日志、结构化 JSON、退出码和完成标记分别保留，失败也尝试取回；密码不记录。

## 3. 项目目标与当前边界

用 YOLO26x/VisDrone 完成 Jetson 目标检测，理解并记录模型分析、TensorRT 优化、瓶颈定位、量化与部署的完整工程过程。

**现有 mixed FP16 Engine 的关键基线与一次逐层 Profile 已于 2026-10-22 完成并通过独立审计；用户于 10-23 指定首版 INT8 使用 ModelOpt，并要求按 Jetson 优化及解释参数。** 首版完整val失败后，条件敏感度研究已得到两版Jetson完整val全部质量线通过的候选；10-24当前原生副本再次通过完整val，四版同轮纯推理、完整图片请求和独立Profile已审计，A/B满足当前短测目标。长期部署及历史异常根因仍待验收/定位，最新状态见第10节。主机GPU准备、Jetson原生构建/验收，不要求先在板端安装完整量化工具栈。复用模型与已验收Engine，不在没有证据时修改网络结构；无需先完成全部FP16优化、CUDA Kernel重写或完整Nsight分析。

用户于 2026-10-22 要求将最新建议纳入交接，顺序为：**FP16 关键基线 + 一次逐层分析（已完成） → 首版 INT8 PTQ → 根据精度与速度结果做针对性分析/优化 → 视频与长时部署**。第 9 节是已完成一步的证据，第 10 节说明下一步 INT8 的安排和后续判断。

原生 PT 全量精度参照可以提前或在上述过程中补齐，是最终判断模型精度损失的依据。它尚未完成时，首版 INT8 可先相对已有 FP16/FP32 做可行性对照，但不能把这个结果宣称为已相对原始 best.pt 完成最终质量验收。

## 4. 路径、环境与 SSH

| 项目 | 路径/信息 |
|---|---|
| 主机仓库 | `/home/zls/workspace/Jetson-VisDrone` |
| 外部资产 | `/home/zls/workspace/visdrone-assets` |
| 主机 Python | `/home/zls/workspace/Jetson-VisDrone/.venv/bin/python`，CPU 环境 |
| Jetson SSH | `zhang@192.168.50.2` |
| Jetson 仓库 | `/home/zhang/Jetson-VisDrone` |
| Jetson GPU Python | `/home/zhang/.venvs/jetson-visdrone-gpu/bin/python` |
| Jetson 推理程序 | `/home/zhang/Jetson-VisDrone/build-jetson/detect_images` |

主机历史 `.venv` 分析环境：Python 3.12.14、torch 2.14.0+cpu、Ultralytics 8.4.163、ONNX 1.23.0，无本地 TensorRT。主机实际有 RTX 2070 SUPER（CC7.5/8GB）；新隔离 ModelOpt 环境用 ORT CUDA EP 运行校准，不根据 CPU Torch 或沙箱 nvidia-smi 失败推断主机无 GPU。

板端历史验收环境：Orin CC8.7、Ubuntu 24.04.4/aarch64、JetPack 7.2.1/L4T 39.2.1、CUDA Toolkit 13.2.2、TensorRT 10.16.2.10；GPU venv 为 Python 3.12.3、torch 2.14.0+cu130、torchvision 0.29.0+cu130、Ultralytics 8.4.163、opencv-python 4.11.0.86。这些是历史记录，重新测量前检查当前实际环境。

SSH 曾遇到全局配置权限和连接关闭问题，使用 `ssh -F /dev/null -o IdentitiesOnly=yes zhang@192.168.50.2`。用户最后确认地址不变且可以交互登录；工具会话此前没有可用的免密认证。连接状态可能变化，本次写交接没有重新连接板子。认证失败不能认定 Engine 不兼容。

## 5. 模型身份与不可混淆的契约

| 产物 | 位置 | SHA256 |
|---|---|---|
| best.pt | `/home/zls/workspace/visdrone-assets/models/yolo26x-visdrone/best.pt` | `0292dfafe94d08ba9db9cecbef482f1c0dc156e1575284cd2ba6f28547723936` |
| FP32 ONNX | `/home/zls/workspace/Jetson-VisDrone/models/visdrone-yolo26x.onnx` | `0fa60b36521d04ca65b6647dcb12c760f0eb0656dd8f891f41ef9cc458122847` |
| TRT FP32 | 板端 `/home/zhang/Jetson-VisDrone/outputs/trt_quality_20261019_v2/engine/model.engine` | `3512fe707a55ef11f918a43f50cf6a41753e2c0c8e8f03e1d52ce8b096d53374` |
| mixed FP16 | 板端 `/home/zhang/Jetson-VisDrone/outputs/trt_fp16_20261019/engine/model.engine` | `561dc85a3f279875dcf8751236ed4c09bebba2f6b5d860daa54961e7fc07870b` |

- 固定输入：`images` FP32 `[1,3,640,640]`；输出：`output0` FP32 `[1,15,8400]`，4 个 xywh 通道加 11 个类别分数。
- 当前是 **raw One-to-Many + 外部 class-aware NMS**。模型 11 类含 `others`；官方 DET 主任务统计十类。忽略区和类别映射按精度文档处理。
- 部署/速度后处理：conf=.25、IoU=.7、max_det=300；完整质量：.001/.7/8400。不能混用两套结果范围。
- 预处理：OpenCV BGR → 居中 letterbox/114 填充 → RGB CHW FP32 `/255`；尺寸取整、插值和边界行为必须匹配。
- Ultralytics 固定 8.4.163。当前导出 `nms=None` 选择 raw O2M，`nms=False` 会选择可用的 NMS-free head。不要随意替换参数；`[1,300,6]` 不符合当前 runtime 契约。
- FP32/FP16 Engine 都从同一个 FP32 ONNX 分别构建。mixed FP16 启用 `--fp16`、保留 FP32 I/O、禁用 TF32；不是所有层/累加器均已证明为 FP16。

## 6. 已完成的模型分析

实际分析读取权重、固定版本源码、ONNX 和已有 Inspector；没有依赖必须存在的某个 `model_structure.json`。

- 原始对象：58,833,978 参数、178 个 BN、208.018944 GFLOPs；实际 Detect 为 `end2end=False`、`reg_max=1`、DFL=Identity，保留 O2O。
- fuse 推理路径：55,646,253 参数、0 个 BN、193.9728384 GFLOPs，删除不用的 O2O。**参数减少不是 FP16 造成的。** PyTorchBackend 默认也 fuse，不能说旧 Python 基线浪费执行了双头。
- FLOPs 仅计 Conv/MatMul、2 FLOPs/MAC，不含 bias、激活、Softmax、池化、Resize、Concat、解码和复制。PT 与 ONNX 此口径一致。
- 原始/fuse 的零输入 allclose 已通过；这不是完整图片/质量验证。融合 PT↔ONNX 的完整数值和质量参照尚未补齐。
- ONNX：630 节点，55,646,253 初始化元素，无 BN/O2O 命名节点/NMS。TRT FP32：601 条目；FP16：334 条目，其中 Reformat 68。节点/层数不等于运行耗时或计算量降低。
- Backbone 0–10，Neck 11–22，Detect 23 接收 16/19/22。高计算量 C3k2、大特征图和 Reformat 仅是待 profile 候选，不能宣布已定位瓶颈。
- Inspector 中 `output0` 的 `[1,11,8400]`、`[1,4,8400]` 是 Concat 别名片段；完整绑定仍为 `[1,15,8400]`，要用运行日志/Engine API 再核对。

入口：[analyze_fp16_project.py](/home/zls/workspace/Jetson-VisDrone/tools/analyze_fp16_project.py)；公开证据：[结构 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/model-structure-2026-10-21.json)。完整结果在 `/home/zls/workspace/Jetson-VisDrone/outputs/model_fp16_analysis_20261021/`。

## 7. 已完成的性能实验与限制

正式批次：`outputs/pipeline_20261019_abcd/`，ABCDDCBA 八轮，固定 16 张真实 JPEG，batch1/640，每轮预热 50、正式 400，每阶段 800，总计 3200 请求；25W 模式 id1，四线程，缓存已热但每次仍解码，无绘图/逐请求日志开销。

| 阶段 | Mean ms | P50 ms | P95 ms | 请求/秒 |
|---|---:|---:|---:|---:|
| A Python / PyTorch FP32 | 254.043 | 253.858 | 271.349 | 3.935 |
| B C++ / TRT FP32 / CPU 预处理 | 190.396 | 189.810 | 217.499 | 5.249 |
| C C++ / TRT FP32 / CUDA 预处理 | 184.702 | 184.548 | 211.932 | 5.414 |
| D C++ / TRT mixed FP16 / CUDA 预处理 | 53.485 | 53.889 | 79.860 | 18.692 |

下表温度/实际板级输入功耗依次为 min/mean/max；100ms 名义采样，时间戳分辨率 1 秒、正式窗口边界不确定性≤1秒，均值按样本数加权。

| 阶段 | CPU °C | GPU °C | 实际板级 W | 样本 |
|---|---|---|---|---:|
| A | 49.875/56.012/58.687 | 52.062/59.406/62.250 | 9.936/17.110/17.625 | 1779 |
| B | 55.468/56.619/57.718 | 58.375/60.216/61.500 | 12.991/16.301/16.948 | 1339 |
| C | 55.906/56.584/57.468 | 58.968/60.272/61.312 | 13.544/16.615/17.183 | 1295 |
| D | 55.562/55.987/56.437 | 57.437/59.066/59.937 | 12.379/15.378/15.914 | 379 |

| 阶段 | 活跃 CPU MHz | GPU MHz | EMC MHz | 功耗模式 |
|---|---|---|---|---|
| A | 728–1344 | 305–917 | 2133–3199 | 25W，id1 |
| B | 729–1344 | 611–917 | 2133–3199 | 25W，id1 |
| C | 729–1344 | 901–917 | 2133–3199 | 25W，id1 |
| D | 364–1344 | 509–917 | 3199 | 25W，id1 |

A→D 为 4.750×；C→D 为 3.453×。A→B 同时改变语言、后端、后处理和内存，不能称为 C++ 单独收益；B→C 改预处理，C→D 切换 Engine 精度配置。两轮/阶段不证明长期稳定、统计显著或无降频，图片请求率不等于真实视频 FPS。

对 D 历史两轮的离线重算：推理 CUDA-event 区间平均 34.886330ms，读图/解码 16.288770ms，完整请求 53.484600ms；前两项约占完整请求 65.23%/30.46%，细分计时存在包含关系，不能全表求和。GPU 利用率均值 68.361%，系统 CPU 平均 8.676%，共享 RAM 已用 min/mean/max=1749/1995.121/2028MB，总量 7485MB；这些不是进程独占资源。进程 RSS、Engine 分配量仍未采集。

独立 trtexec 纯推理与逐层实测已于 10-22 完成，见第 9 节及性能主文档。不能把它与本节 10-19 的应用计时拼接计算新加速比；68 个 Reformat 的成本现已有实测，不再仅由数量或 GFLOPs 推断。

证据：[四阶段 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/optimization-four-stage-2026-10-19.json)、[FP16 重算 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/fp16-baseline-2026-10-21.json)；正式原始结果在 `/home/zls/workspace/Jetson-VisDrone/outputs/pipeline_20261019_abcd/`，冻结归档在 `outputs/pipeline_milestone_20261019_abcd/`。不同日期/工作负载/频率批次不能拼接计算加速比。

## 8. 精度已完成什么，尚缺什么

val=548 张、test-dev=1610 张，使用固定官方 DET 源码的 Python 移植协议 `visdrone-det-toolkit-0054457-python-port`，官方源码 commit 为 `005445782213e20cb91bc50a597db3dd949e749a`。

| 划分 | ONNX AP50–95 % | TRT FP32 % | mixed FP16 % | FP16−FP32 百分点 |
|---|---:|---:|---:|---:|
| val | 28.511637 | 28.511697 | 28.507261 | −0.004436 |
| test-dev | 26.101467 | 26.101465 | 26.096381 | −0.005084 |

完整 ONNX↔TRT FP32、TRT FP32↔FP16 均通过绝对 AP 差≤0.1 个百分点的项目检查线；不是官方阈值，也不代表每个框或每类指标不变。

**原生 best.pt 全量 AP、完整 Precision/Recall、小目标/密集目标专项和实际 MATLAB 运行时对照仍待完成。** 不把 ONNX 的成绩直接标为 PT 成绩，不宣称已相对原生 PT 完成 FP16 无损证明。Python 移植通过独立 Python 参考与边界测试不等于已由 MATLAB 验证。

已有 ONNX/TRT FP32/FP16 全量结果可以作为首版 INT8 的可追溯参照；新实验须标明参照身份和验证范围。原生 PT 参照继续补齐，最终精度结论需要覆盖这条验证链路；不以“PT 待补”为由无限期推迟 INT8 可行性实验。

旧 FP16 质量 JSON 的 `performance_pending` 是历史状态；之后已完成正式四阶段测速，以独立性能 JSON 为准，不能为更新状态而改写旧证据。

## 9. 已完成：现有 FP16 独立计时与逐层 Profile

已准备工具：[启动脚本](/home/zls/workspace/Jetson-VisDrone/tools/run_fp16_engine_profile.sh)、[采集与审计](/home/zls/workspace/Jetson-VisDrone/tools/fp16_engine_profile.py)、[15 项专用测试](/home/zls/workspace/Jetson-VisDrone/tests/fp16_engine_profile_test.py)。2026-10-21 的历史检查共 22 项通过，记录在 [工具准备 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/fp16-profile-tools-2026-10-21.json)；10-22 修复隔离快照依赖后共 23 项通过，记录在[修复 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/fp16-profile-tools-2026-10-22.json)，均不是 GPU 验收。

2026-10-22 最初检查仅找到准备目录；随后已完成批次 `fp16_profile_20261022_142237_depsfix`，本地有正式 `PROFILE_COMPLETE.txt`、summary/report 和三份层表。**新对话先读取这些已有结果，不重复安排采集。**

2026-10-22 用户确认本大步后，交互登录成功，检查显示 `NO_EXISTING_PROFILE_EVIDENCE`。首次批次 `fp16_profile_20261022_141432` 因私有快照漏依赖在导入阶段失败；补齐三个传递依赖并通过 23 项工具检查后，新批次 `fp16_profile_20261022_142237_depsfix` 已完成三轮各 400 次正式纯推理和一次独立逐层 Profile，板端及主机审计均通过。随后在完整副本上再次独立审计，68 个清单条目通过，summary/report/三份层表与原文件逐字节一致，原目录全部 81 个文件保持不变。Engine、输入、九个调用源文件、27 个质量链路源码与前后资产身份均核对通过。

正式资源、进程 RSS、context 分配日志和独立诊断资源均已取得；334 个层条目全部匹配 Inspector，但 12 个 kgen 的 PT 模块归属仍保留为 unattributed。三轮短测没有需先排除的大幅未解释波动，满足本大步范围；不据此宣称长期稳定或无降频。完整数字与温度/功耗/频率统一见[性能主文档](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md#fp16-独立测速与逐层结果2026-10-22)和[实测 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/fp16-engine-profile-2026-10-22.json)。当前继续点见第10节最新完成项：两版ModelOpt条件回退候选的当前原生val与纯推理/图片请求短测门槛已通过，长期部署和PT全量参照继续补齐。

文档准备记录在 `outputs/fp16_profile_readiness_20261022_140936/`，依赖修复在 `outputs/fp16_profile_import_fix_20261022_141711/`，本轮分析、副本和原始保护哈希在 `outputs/fp16_profile_review_20261022_142705/`。旧失败目录、历史 JSON 和冻结归档不改写。

若以后确需新建独立 FP16 批次，在主机 VS Code 的交互终端使用[采集复现命令](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md#fp16-独立采集工具与复现)，按提示输入 SSH/sudo 密码；先停止其他推理负载。该命令先查板端证据，找到则打印路径并停止新采集；SSH 失败立即停止。当前结果已完整取回，日常复审使用性能主文档的副本审计命令即可，不需要重新登录。

下面仅保留未来确需新批次时的采集入口，当前已完成批次无需运行：

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  profile_batch="fp16_profile_$(date +%Y%m%d_%H%M%S)"
  bash tools/run_fp16_engine_profile.sh zhang@192.168.50.2 "$profile_batch"
  cat "outputs/$profile_batch/measurement/PROFILE_COMPLETE.txt"
  cat "outputs/$profile_batch/measurement/report.md"
)
```

正确顺序是 `[host 1/4]` 私有调用快照同步 → `[host 2/4]` 预检和采集 → `[host 3/4]` 取回 → `[host 4/4]` 主机审计，最终出现：

```text
PASS: existing FP16 pure inference, separate per-layer profile and formal-interior monitoring audited.
```

关键条件与解释：

- 只加载现有 accepted FP16 Engine，不重新导出/构建，不改功耗模式或锁频。使用固定真实 `scene.input.bin`，不是随机输入。
- 三轮正式纯推理，另起一轮逐层 profile；warmUp=2000**毫秒**，iterations 至少 400、记录实际次数，单 stream、`--noDataTransfers`，无 CUDA Graph/spin wait。不要写成严格预热 50 次/正式恰好 400 次。
- Profile 采用 `--separateProfileRun`，与正式基线分开；诊断进程的整段资源也单独报告。
- 100ms 监控；正式资源使用保守内部时间窗口。进程生命周期 VmHWM 包含加载/预热，系统共享 RAM 不等于模型独占显存，缺失内存数据不能填零。
- trtexec 的 managed I/O/预先 enqueue 与阻塞 C++ pinned 路径边界不同，不能把二者计时差直接称为优化收益。
- 输出在 `outputs/<批次>/measurement/`：`summary.json`、`report.md`、`layers.derived.csv`、`layer_types.derived.csv`、`modules.derived.csv`、原始时间/监控和 `PROFILE_COMPLETE.txt`。
- 完成后按真实耗时排序，区分跨模块融合和未映射项，保留 FP16 原始结果与 Engine 身份。详情以性能文档为准。

这一大步的完成范围：现有 Engine 成功加载、三轮正式基线和独立逐层 Profile 审计通过、关键资源与测量边界明确，能够说明主要层/pipeline 开销及测量波动。若出现无法解释的波动、缺失必需监控或审计失败，先排除这些影响对照有效性的问题。

达到上述范围后，下一大步就可以提出首版 INT8 实验并请用户确认。**不要求先把 FP16 每一层优化完成，也不要求先消除所有 Reformat 或获得完整 kernel 级分析。** Nsight、CUDA Kernel 或深度内存优化，按后续对照结果和实际证据决定。

## 10. FP16 分析后怎样推进 INT8

### 首版 INT8 的目的与固定条件

2026-10-23 最新选择：**使用 NVIDIA ModelOpt，以 Jetson 部署效果为目标。** 首选 `accepted FP32 ONNX → ModelOpt ONNX INT8 Q/DQ → Jetson 原生 TensorRT`，沿用原图是为了固定已验收的 head/接口和归因，而非主机方便。主机 GPU 进行校准和导出，Jetson 构建与验收；首版关闭 Autotune、保留默认布局，需要时才按板端实际时延评估 Autotune default；高精度路径初版 FP16、FP32 I/O，按数据决定后续 FP16 I/O 等单因素实验。校准首先 Entropy、256 图/种子 20261022，理由、代价、扩图与 Max 对照条件见[完整参数记录](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md#modelopt-路线与参数选择2026-10-23)。每次偏离和影响结果的默认值也需解释。

工作区存在旧 [ORT 主机准备记录](/home/zls/workspace/Jetson-VisDrone/docs/results/int8-ptq-preparation-2026-10-22.json)：用 `quantize_static`、MinMax 和仅 Conv 插点得到 Q/DQ 图，没有板端 Engine/质量/速度结果，不能当作 ModelOpt 结果；原目录保留，不重用其中的尺度。其引用的三个 INT8 工具脚本当前不在工作区，新路线已单独准备 ModelOpt 工具。ModelOpt 的内部 ORT EP 使用与旧的直接 ORT 量化器不同，不要仅凭日志出现 ORT 就混淆路线。

用户随后执行并粘贴板端探测报告：GPU venv 缺 ModelOpt、ONNX、ORT、TensorRT Python 和 CuPy，Torch 能发现 Orin 但有 CC8.7 警告；不据此否定历史 GPU 实算或系统 TensorRT。旧采集器因 PTY 合流误判 JSON 并漏存文件，已修复为远端日志/JSON 分文件、非 PTY、失败也取回。用户粘贴证据明确标注来源，位于 `outputs/modelopt_host_split_20261023_v1/user_provided_capabilities.json`，不冒充完整原始日志。当前无需重复跑这次板端探测。

用户已确认继续，并强调使用本机 GPU 加快量化且保证 Jetson 实际可用。主机原 `.venv` 的 Torch/ORT 为 CPU 版，但受限会话查询失败不是无 GPU：隔离限制外已识别 RTX 2070 SUPER，CC7.5/8GB，驱动 595.99.02。新隔离环境 `outputs/modelopt_int8_20261023_v1/env/` 安装 ModelOpt 0.47.0、ORT GPU 1.24.4、ONNX 1.21.0 与 CUDA 12/cuDNN 9 运行库，不替换原环境。新批次已重建 256 图输入，通过四图固定预处理与 2158 张评价集图片的哈希隔离检查，且新旧 256 图张量逐值一致。GPU 依赖已安装且 pip check 通过；实际原模型的 166 个 Conv、6 个 MatMul 由 ORT CUDA 执行，单图 ModelOpt 静态检查通过，完整 256 图校准与 Jetson 原生 Engine/四图已完成，完整 val 精度未通过，性能正在单独诊断（详情见本节最新结果）。主机只导出 Q/DQ ONNX，不将桌面 Engine 或布局计时当 Orin 结果。本地前期选择保留在 `outputs/modelopt_decisions_20261023_v1/`，本次修正在 `outputs/modelopt_host_split_20261023_v1/`。

首版样本与检查线沿用此前建议：DET-train 固定 256 图、种子 20261022，完整质量与同批次 FP16/INT8 性能对照；阈值及产物详见[性能文档的下一步](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md#下一步与优化优先级)。ModelOpt 工具选择已由用户明确，具体参数须解释并在正式执行配置中冻结；目前仍是首版实验设定，不能当作已验证的最佳值或已有成绩。

第一版用于回答“能否以可接受的精度变化获得实际收益”，尚不预设 INT8 一定更快。确认当前 Jetson/TensorRT 的量化支持和实施方式后，准备来自 DET-train 的代表性校准数据，固定图片清单、哈希、随机种子及预处理；校准与诊断/最终评价数据分开。

保留未修改的 FP16 Engine 和原始基线。INT8 对照保持 batch、尺寸、head、输入/后处理、线程、功耗模式、负载、预热和测量口径一致，分别比较纯推理与完整端到端，不能让量化和解码/调度改造同时发生而混淆归因。预先明确可接受的 AP/逐类变化及性能目标；历史 FP16 的 0.1 个百分点检查线不会自动成为 INT8 的验收标准。

验收同时检查 mAP50、mAP50–95、逐类 AP、框/分数变化、小目标/密集场景，以及延迟/P50/P95、吞吐、内存、温度、实际功耗、频率和利用率。确认实际 INT8 计算覆盖和高精度保留路径，不仅依据 Engine 文件名判断。正式性能、逐层 Profile 和质量实验各自保留证据与范围。

### 性能问题与精度问题分别定位

**最耗时的层与量化后最敏感的层不一定相同。** FP16 Profile 用于建立性能参照和选择运行开销问题；INT8 掉点则需要检查量化误差。仅回头分析 FP16 耗时，无法解释 INT8 为什么损失精度。

| INT8 结果 | 优先分析什么 | 下一项措施 |
|---|---|---|
| 精度满足要求且有实际性能收益 | 收益是否可复现，逐类/场景有无隐患 | 保留该版本，补齐原生 PT 参照与完整验收，再做稳定性和部署验证 |
| 掉点超出要求，速度有收益 | 校准代表性、量化尺度、逐层输出误差、敏感层 | 先排除输入/head/后处理差异，再逐项调整校准；必要时让部分计算保留 FP16，若 PTQ 仍难达标再研究 QAT |
| 精度满足要求，速度无收益或更慢 | 实际 INT8 覆盖、Q/DQ/格式转换、融合及 pipeline 占比 | 用 profile/必要的时间线确认开销，针对性调整；没有收益可保留 FP16 |
| 精度和速度都不满足要求 | 分别验证量化误差与执行开销，确认实验条件 | 保存结果，先判断继续投入的价值，避免盲目增加优化复杂度 |

每次只改一个主要因素，按相同条件复测。量化不会直接消除 JPEG 解码、输入读取等开销，应结合端到端结果判断价值。

方法依据：NVIDIA 的 [TensorRT 10.x 量化说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html)指出，Q/DQ 的放置会影响精度与融合，不能有效融合时可能降低性能；[精度排查说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/accuracy-builder.html)建议比较层输出、改进代表性校准数据并研究精度调整。具体 API/工具在实验前按板端实际版本确认。

本节的 ModelOpt 首版已实际执行，结果与继续点见下文；旧 ORT 主机准备仅作历史证据。新对话先遵循本文件的最新顺序；其他主文档中较早的“FP16 优化后再量化”描述，不应解释为必须先完成所有 FP16 优化。

### 10-23 已执行结果与当前继续点

- 用户多次“继续”已确认本首版 INT8 大步；同一步的质量/性能取回、审计和文档记录连续完成，不再重复询问工具选择。新的优化实验仍先说明下一大步、产物和正确结果，等确认。
- 主机批次 `outputs/modelopt_int8_20261023_v1/`：ModelOpt 0.47.0、ORT GPU1.24.4、ONNX1.21.0、OpenCV4.11.0.86，独立 CUDA12/cuDNN9 运行库；原 `.venv` freeze 前后相同。真实 ORT profile 和三个校准 session 均有 CUDA166Conv/6MatMul，TorchCPU 不表示校准跑 CPU。
- 256张 DET-train，seed20261022，Entropy、batch1/640、非量化路径FP16、FP32 I/O、opset19、Autotune关闭，默认 TRT 适配分区。256个不同样本全部消费；新输入与旧张量逐值相同，四图max_abs0，val/test-dev的2158张图片哈希与校准图不重合。参数及默认值的理由见性能主文档。
- 最终Q/DQ SHA256 `58a79be844e439b4a9529b4f20cb28f31126a6851b306d9373c7ed3c72a6dcba`，363Q/363DQ/166Conv按通道INT8权重。只补回原names元数据，graph序列化SHA前后相同。ModelOpt写回主模型的错误与恢复见第11节，不描述为“主ONNX从未变动”。
- Jetson批次 `modelopt_int8_board_20261023_v1`，完整证据取回 `outputs/modelopt_int8_board_20261023_v1/pulled/`；原生 Engine SHA256 `7f73e2c4e4ec535efee717da2c90b83dcb1c7a84f90c2c69d58f5fce0522e658`，59277452字节；stronglyTyped/noTF32、workspace2048M。Inspector169个INT8计算格式条目，不能宣称所有融合指令/累加器INT8。部分Myelin tactic被跳过但最终构建成功，四图实际推理通过。
- 完整val548张已取回并计分：AP FP16=28.507261%，INT8=21.320954%，下降7.186307个百分点，AP50下降7.069701，十个评分类别的AP下降均超过2pp。**首版精度未通过；不跑test-dev最终对照，不自动验收为部署版。** 比较 `comparisons/val/`，诊断 `val_diagnostics/`，聚合状态 `quality_comparison.json` 为review_required/val_full_only。
- 精度已核对输入（四图和val8图均max_abs0）、同图片/标注/head/NMS/源码身份；val原始anchor定位、分数与高置信框数量均有变化，密集111图与小目标占比较高479图子集也掉点。它们只描述误差，不证明某层或校准方法是原因。后续先定位量化误差/尺度饱和，再单独选择Max、补样本或敏感计算保留高精度，别盲排整个Detect。
- 性能批次 `modelopt_int8_performance_20261023_v1` 已全部采集并取回，含明确 `--diagnostic-quality-failed`。每scope为FP16/INT8/INT8/FP16/INT8/FP16/FP16/INT8各四短轮。**纯推理独立审计通过：每版1600次，均值34.877421→23.399056ms，降低32.910591%；全部温度/功耗/频率及窗口见性能主文档与精选JSON。应用审计失败：85/3200条CPU区间小于CUDA子区间和，最大超差0.130939ms，原因待查，不发布端到端加速比。** 235个原始清单条目哈希已核对，原目录无完整`PAIRED_MEASUREMENT_COMPLETE.txt`；新建`pure_review/`仅有`PURE_REVIEW_COMPLETE.txt`，不将其混为完整通过。不要重复采集或放宽检查线。
- 质量适配器 `tools/modelopt_int8_quality.py` 与原生builder冻结在run/Engine记录里；已有export后不要随意改该文件，否则身份检查应拒绝。原27核心源码、81旧FP16测量文件、34归档和acceptedFP16 Engine不改。21项新工具测试已通过（含新增2项独立纯推理审计的证据保护检查），属于离线工具验证，不是AP/测速证据。
- 精选结果已保存为[ModelOpt首版对照JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-int8-first-comparison-2026-10-23.json)，五份主文档已同步。当时下一大步为分别定位量化误差/尺度饱和与CPU/CUDA计时不一致；用户随后明确授权敏感度/传播研究，最新结果见下节。原计划产物为层误差排序和明确的单因素候选、计时诊断证据，之后按同一val检查线复验。不要直接重跑相同256图校准、放宽AP阈值、整段排除Detect或用test-dev调参。
- SSH当前共享socket `/tmp/jetson-visdrone-modelopt.sock`，用户此次以ControlPersist10800重建。认证过期只重连，不重跑已完成量化/build。密码只在终端，完整日志落盘自动取回。

### 最新已完成：敏感度与《量化误差传播分析》

用户随后明确确认直接开工，并要求新增“哪组计算产生误差→框/分数变化→逐类AP→保留高精度能恢复多少”的专题报告；本大步已执行，不再当成待确认计划。报告在[docs/reports/quantization-error-propagation-2026-10-23.md](/home/zls/workspace/Jetson-VisDrone/docs/reports/quantization-error-propagation-2026-10-23.md)，[精选JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-sensitivity-2026-10-23.json)，原始批次 `outputs/modelopt_sensitivity_20261023_v1/`。

- 17个主机完整val对照：固定ModelOpt首版363对Q/DQ和尺度，旁路指定对、不重新校准，63对多消费者边界显式记账。粗分输入/Backbone/Neck/回归/分类，细分权重与激活、P3/P4/P5及组合。主机匹配高精度/首版AP28.379062%/21.182348%；回归分支恢复4.915083pp，分类1.034882pp。主机回归回退分数逐元素不变，分类回退框逐元素不变。
- 三个回归末端输入边界回退主机恢复4.058868pp，三个末端权重仅0.031001pp；32图197个激活边界及局部舍入统计显示末端31%–35%非零值变零，99.95%–100%局部误差能量在可表示范围内，不直接断言Max/扩图即可解决。整个回归+分类一起回退主机AP也仅27.005295%，敏感性依赖上下文，不能相加或宣称全局最小FP16集合。
- 原生匹配高精度Engine `40294e337f1ad576801b045f0adb7b2aa040f2c5be2e7c9e012f41ef90863619`，val AP28.366280%，比原FP16低0.140981pp，未满足历史0.1pp等价线。三边界候选Engine `a40cb6d2962666d5ae660cf614eee9e079bcc2709e13c56a69684f47098991f5`，166个INT8计算格式条目，原生val AP25.323985%，恢复4.003031pp，仍低原FP16 3.183276pp。**精度仍失败；保留原FP16部署，不跑test-dev最终验收，不冒用首版性能成绩。** 两版8图输入max_abs全0。
- 原生重建后分数也变化，不能把主机逐位隔离照搬到原生Engine。post-head反事实完整val：候选框+首版分数AP25.336788%，首版框+候选分数21.223488%，支持主要改善定位；这些输出组合不能部署，贡献非加性，原生融合内部未逐指令归因。
- 新工具为 modelopt_quantization_analysis.py、modelopt_error_propagation.py、modelopt_sensitivity_board.py、modelopt_sensitivity_quality.py，15项专用离线检查通过。builder和初版质量核心保持冻结。第一次新增intervention.json漏复制导致导出末尾校验失败；独立quality适配器修复后用val_smoke_v2/新full目录验收，未重建控制Engine。首次远端顶层失败log被后续wrapper覆盖的范围如实记入incident JSON，后续日志已用唯一时间戳，不伪造原始日志。
- 时钟独立探测200次，本次未复现；原应用85条异常仍未解决，不宣称端到端性能通过。候选正式性能、原生PT全量参照、MATLAB parity仍待。
- 此步结束后，新的精度优化先说明并等确认：在train上比较针对激活分辨率的校准/尺度方案，研究组合回退后的上游条件敏感性，单因素复验；不要盲目扩大图数、换Max、排除整个Detect或进入QAT。复用已有研究，不重跑全部17个筛查。

### 最新完成：条件敏感度、INT8计算代价与两版原生通过候选

用户已确认第二版混合精度方案并要求直接开工，补充不能只追求AP，需比较恢复AP时牺牲的INT8计算。本步已经完成：`outputs/modelopt_conditional_20261023_v1/` 复用旧17个筛查，新增19个主机CUDA完整val；冻结首版256图/Entropy尺度，先只改变激活回退位置，最后只恢复已转FP16卷积的24对权重精度，不增加静态MAC损失，没有重新校准，保留参数字节不变。Orin原生两版8图输入max_abs均0、完整548图val通过全部约定质量线。

| 新候选 | 原生AP % | 相对原FP16差pp | 明确INT8 MAC % | 明确FP16 MAC % | Engine SHA256 |
|---|---:|---:|---:|---:|---|
| A：第19组 | 28.073212 | -0.434049 | 85.475166 | 14.239764 | `c0cb9b34171c97bcd42467798781203fc0bf9db8a7233f0c24e84c2a0ba01642` |
| B：外层精简+权重恢复 | 28.082309 | -0.424952 | 90.583635 | 9.131294 | `59748a51ffcb9a2186ec93bbe8e98b84d885b1556d32f9b9fb549fa4fcd42477` |

六个MatMul的0.285071% MAC仍保守记为未知/混合。A回退70对激活，剩293对；B回退59对激活+24对权重，剩280对。INT8 Conv数130/142、INT8计算格式条目133/145和MAC比例是不同口径。原生权重/输入格式不是所有指令、累加器或利用率的证明。完整[新JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-conditional-precision-2026-10-23.json)、[传播报告](/home/zls/workspace/Jetson-VisDrone/docs/reports/quantization-error-propagation-2026-10-23.md)与[计算代价图](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-precision-budget-2026-10-23.svg)已经同步；不要重复19个GPU筛查或重建已有Engine。

用户交互输入sudo后，批次 `outputs/modelopt_conditional_performance_20261023_v1/` 已完成三版同轮12个正式纯推理轮次（FP16/B/A/A/B/FP16/B/FP16/A/A/FP16/B，每版1600次）及A/B各一份独立Profile。完整温度/功耗/频率、模式、100ms采样和保守内部窗口与时延统一见[性能主文档](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md)。主机重审summary与板端逐字节相同，只有 `PURE_BUDGET_MEASUREMENT_COMPLETE.txt`：**纯推理门槛通过不等于应用/部署通过**。B保留更多INT8、RSS更低，但比A略慢；Profile多出Reformat，不能仅凭INT8 MAC或AP宣布Jetson最优。保留A作速度参照、B作更少FP16/更低RSS参照，不替换accepted FP16。

新增工具：`modelopt_precision_budget.py`、`replay_modelopt_precision.py`、`modelopt_precision_performance.py`、`run_modelopt_precision_performance.sh`。预算7项、性能工具4项离线检查通过；两版ONNX已逐字节重现。较高代价全Neck诊断构建在取消请求前已完成，实际未发终止信号；保留Engine和日志，不继续质量/性能。所有失败和临界未通过结果保留，未改精度门槛。

下一大步应先说明并等确认：在已通过精度的候选上检查Reformat/布局代价，同时独立修复应用85条计时异常，再做可信完整应用和长期稳定性对照。原生PT全量参照、MATLAB parity、test-dev最终对照仍未完成；不要把新的纯推理通过用于修复旧应用失败状态。新的校准/布局/QAT实验属于新大步，不自动执行。

日志复审补充：四个原FP16正式轮次都有设备兼容性警告（10-22旧日志已存在），原构建与本次运行打印的UUID、CC、8 SM、共享内存、总内存、总线和应用时钟字段一致，但触发字段尚未定位；新候选正式/Profile均无警告/错误。新 `baseline_warning_review.json` 和精选JSON记录此限制；时延收益仅相对现有accepted FP16，不代表最佳FP16或最终部署验收。后续需独立检查该警告，不改写旧测量，不擅自替换原Engine。

### 10-24 已完成：当前原生质量与同轮应用短测

用户已确认并在终端完成sudo采集，本大步的当前原生质量、四版同轮纯推理/应用、分离Profile和原始数据审计已完成；不要重复启动。研究批次`outputs/modelopt_application_20261024_v1/`，正式批次`outputs/modelopt_application_performance_20261024_v1/`，板端/主机summary逐字节一致、494项原始文件通过，6400次纯推理+6400次应用、A/B各一份独立Profile；只有`DATA_AUDIT_COMPLETE.txt`，不代表最终部署。

新FP16 SHA `5ebd7bdde7c9f382b5566927a599e48c51edb96594fc04272ae667a1c76143a3`，val AP28.519154%；当前A SHA `1f86f0f5a8ce49b70c8697a5870ff500e708a0e5cf8eb59e50fbb587c583cb6f`，AP28.075894%；当前B SHA `3910731f57c2e7c14650b497a3108c5bb59aca7b349cc175daf62ccd5d24f9f3`，AP28.043877%。三版8图输入max_abs0、548完整val通过，A/B相对新旧FP16均通过全部质量线。Q/DQ/尺度/精度位置不改，INT8/FP16 MAC比例保持85.475166%/14.239764%与90.583635%/9.131294%，另0.285071%未知/混合。旧三Engine当前加载警告仍在，新原生副本无该警告；旧精确不匹配字段未知，旧件保留。

本轮A/B达到纯GPU均值降时≥10%和应用Mean/P95不退化。优先B继续后续验收，因为较少FP16计算、较低RSS且当前性能目标通过；保留A作更大AP余量参照。B相对新FP16的AP门槛余量仅约0.0247pp，小延迟/功耗差异未建立统计显著性。**所有时延与完整温度/功耗/频率统一见性能主文档和[本轮JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-application-acceptance-2026-10-24.json)**。实际GPU本轮约1GHz、此前约0.91GHz，不能跨批次拼速度；CPU/EMC随应用负载变化，JPEG解码也更快，不能把所有应用收益归为INT8内核。测后GPU governor=performance、CPU=schedutil，未采集开始前governor，工具未改写策略。

历史85/3200失败按原0.01ms线准确离线重现；14轮/5600次应用诊断未复现。本轮6400条正式应用也全部通过原检查，但**历史原因仍未定位，旧失败不变**。旧24,693个研究文件、27核心、81旧FP16、235首版性能和161上轮性能文件已复核。8项新离线工具检查通过。当前Reformat151/167条，具体格式/维度/相邻层已映射；旧Profile绑定旧Engine，不拼接新时间。

五份主文档和传播报告已更新；当前实验无新校准/QAT/精度位置优化，无部署替换、commit/push。原ModelOpt匹配高精度控制0.141pp问题仍独立。PT全量、MATLAB parity、test-dev、视频/长时稳定性未完成。下一大步仍先说明再等确认：优先B独立精度/稳定性验收；若要隔离内核贡献，明确CPU/EMC控制后复测；Reformat优化以本次当前Profile为依据。用户只需密码时在终端认证，完整日志由助手读取，不要求粘贴。

### 10-24 最新已确认大步：test-dev、B持续运行及85条根因调查

用户明确确认新方案，并补充要求调查/修复历史85条异常。新批次`outputs/modelopt_acceptance_20261024_v1/`。三版当前Engine的8图输入均max_abs0，1610张test-dev已完成并通过：新FP16 AP26.093546%，A25.753226%，B25.707712%；B较新FP16下降0.385833pp，质量余量0.114167pp。新FP16较旧FP16为-0.002835pp，原0.1pp等价线通过。尺度/精度位置/Engine均未改变，不根据test-dev重新调参，不重复已完成导出。

6000条无模型GPU计时探针已完成并核验，未复现CPU/外层GPU包含超差，同一Event重复读数一致；历史原因仍未定位。新的私有应用探针已比较原FP16、首版INT8、新FP16和B，各2000条正式诊断记录；包围Event的GPU globaltimer/主机区间无超差，EventQuery均成功，同一Event重复读数一致。额外读取API耗时也已保留，仍未复现或定位历史原因。原生产源码与检查线未改。

长测工具`tools/modelopt_long_run.py`已通过7项离线检查及9600条旧/新记录回归：准确重现原85/3200失败，上轮6400条仍零失败。用户终端认证入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_acceptance_20261024_v1/run_acceptance.sh`。用户已完成该终端认证；918MHz对照4800条未复现，原GPU上限1.02GHz及governor/min已恢复，正在15/30/15min正式长测，切勿重复启动。先做原GPU上限→支持的918MHz→恢复原值的有界根因诊断，自动核对恢复，再新FP16≥15min/B连续≥30min/新FP16≥15min（用户已要求时长减半）。原程序预热50、16图、四线程、25W id1、100ms监控，以实际时长验收；次数估算加10%余量，首尾5min Mean/P95恶化≤5%、RSS均值增长≤16MiB为本步工程警戒线。每5min请求窗口保守计入所有未记录循环间隙，不能虚构逐请求时间戳。

当前只有test-dev质量通过，没有长测或根因修复通过结论。完整日志自动取回，助手自己检查；活动任务见新STATE及日志，不要重复运行批次。原先6322项冻结研究和原始失败状态保留。原生PT/MATLAB仍待，性能/精度分别给结论，无自动部署替换或commit/push。

用户最新修订：原两小时长测缩短一半，目标15/30/15min，比较窗口10→5min避免重叠；其余门槛不变。旧READY_FOR_TERMINAL_120min_superseded.json仅为作废历史，使用新的READY_FOR_TERMINAL.json；同一终端命令已更新，不再请求方案确认。

当前只读进度观察器每55秒保存`logs/live_progress_*.json`；后台watch会话43156。长测全部GPU工作退出后，独立等待器会话98906才编译post_project并做历史两Engine各1008条低扰动时钟取证，不与正式测量争用资源。新增历史异常SVG及标量舍入预算分析，已排除标量表示误差量级；仍没有历史根因修复结论。

### 10-24 最新终态：冻结质量与有界稳定性通过，历史根因仍开放

冻结三版1610张test-dev对照全部通过；B已连续32.88分钟、52,112条请求，前后FP16对照与有界稳定性检查通过。历史85条根因仍未知、没有生产修复，不能称最终部署通过。正式请求总数92,592，原0.01ms全部通过，板端/主机summary逐字节相同、76项原始清单核验。当前实际时长、首尾5分钟、RSS和完整温度/功耗/频率见性能主文档；禁止只摘时延而省资源条件。缩短后的15/30/15分钟采集已经结束，不要重复用户终端命令、量化或构建。

低扰动后探针2016条已完成，所有正式GPU工作结束后运行；原stream不增加marker，区间外GPU脉冲/CPU RAW/CNTVCT和只读adjtimex已取回核验。历史失败缺少这些字段，仍没有唯一根因，不虚称修复。原失败状态与原27核心保留，新JSON为`testdev_and_bounded_stability_pass_historical_cause_open`；以FINAL_STUDY_RECORD及final_integrity的实际存在为最终冻结依据。进度watch和后探针会话已终止，不再等待旧session。

当前已授权的质量/有界运行范围完成；历史原因保持未解决。新的现场取证、重启或视频负载均属于下一大步，先给目的/产物/正确结果并等确认。PT全量、MATLAB、旧匹配高精度控制0.140981pp与旧警告精确字段仍待，不自动部署、commit或push。

### 10-25 最新已授权执行：四路720p目标第一阶段

用户确认自研C++ TensorRT Runtime主线、DeepStream工业对照/工程参考；四路本地H.264、1280×720、各24 FPS、模型640，延迟从固定计划释放到结果可用。基础96 FPS、Mean150/P95200/P99300ms、零丢帧/1h；优秀115 FPS独立全流水线容量、Mean100/P95150/P99200ms/24h。用户“开始”已授权第一阶段容量/瓶颈分析；后续视频实现、深度优化、完整DeepStream和长测仍按阶段展示后确认。

批次`outputs/modelopt_capacity_20261025_v1/`。六份新Engine全部构建，权重/尺度/QDQ保持，只调整15处专用Reshape常量及IO批维度。旧batch1三Engine复用。13项离线守卫通过；用旧FP16全部548张raw回归新计分器，指标与548份预测文件逐字节一致。27原核心和前批15,777冻结文件/3控制文件已核对，旧研究不改写。

原生18组八图输入逐值一致，九份模型/batch的context1/2 raw逐值一致，同SHA batch1与旧raw八图逐值一致。六份batch2/4完整548图val计分完成：FP16 b2/b4 AP=28.380308%/28.534703%，A=28.138917%/28.114972%，B=28.067218%/28.116036%。A/B同时对当前batch1与同batch FP16通过AP≤0.5pp/AP50≤1pp/各类≤2pp；FP16 b2相对b1为-0.138846pp，越过0.1pp，两个context只能诊断。其余16配置具备本轮精度资格。新batch没有test-dev、PT或MATLAB最终对照。具体算子/跨batch数值变化原因仍未定位，不把变化全归于INT8。

A/B b2/b4原生INT8/FP16 MAC比例保持85.475166%/14.239764%和90.583635%/9.131294%，0.285071%未知/混合；每图Conv/MatMul约96.9864192GMAC。九份Engine实际aux streams=0，context设备内存需求另记，不当GPU独占峰值。原生budget与构建日志在native_builds/。

共享SSH socket为`/tmp/jetson-visdrone-modelopt.sock`，用户已执行终端入口。现已完成36轮、14,644批/33,844图、9份独立Profile与2份成功导出的Nsight CUDA时间线，原始日志已取回。板端和主机独立审计summary逐字节一致；**发现921条Event区间超过包围它的主机区间0.01ms，集中在第30–33轮，因此状态为REVIEW_REQUIRED，未通过最终计时审计**。原始失败、原门槛和全部行保留；当前无GPU工作，watch28181也已退出，不要重复启动原批次。第30轮中途突发，后续三轮逐渐减少；正在检查MONOTONIC/RAW、GPU计时与系统校时记录，尚未确定原因。历史85条仍未解决，不能用新异常直接推定同一根因。新字段/修复应在私有新版诊断中进行，不能改写冻结源文件或清除旧失败。完整复核见host_review与logs/interval_anomaly_inventory.json。

正式矩阵为FP16/A/B×batch1/2/4×context1/2，共18组合正逆两轮，每轮≥400批且≥10s；预热≥2s且≥50批，50μs轮询、100ms完整遥测。共享同Engine权重，各context独立cudaMalloc缓冲。NVTX=none、IProfiler未挂载、CUDA Graph关闭；吞吐用完成图像数/完整单调墙钟时间，不能叠加并发GPU区间。9份trtexec Profile及最多2份Nsight短跟踪单独采集，后者仅诊断（FP16 b1c1与质量合格且吞吐最高配置），失败留能力缺项。当前无最终容量/FPS/尾延迟结论，设备驻留纯推理不是视频吞吐/E2E；未达96先基于Profile评估图/Batch/算子优化，不立即换模型。历史85条根因仍开放。

本轮分析已同步五份主文档与传播报告，公开结果为`docs/results/four-stream-model-capacity-2026-10-25.json`。最佳精度合格且自身两轮区间检查通过的是B b4/c2（约48.17图/秒），整批921失败不清除；完整温度/功耗/频率与范围见性能文档。独立Profile显示B b4卷积约60.60%、Reformat约27.12%，仅去Reformat的理想加和上限约1.372×，不能承诺整体2×。后续3600条私有RAW/ARM/MONOTONIC/Event/adjtimex探针已完成并核对21项清单，零复现、零重复读数/完成查询错误，但新921和历史85原因均未解决。无活动GPU/watch会话。下一大步建议有界计时取证及图/布局/调度可行性研究，须先用户确认；不自动四路视频/DeepStream/长测或替换模型。

准备故障均保留：首次误用板端Engine元数据路径，改从冻结本地副本取身份；首次独立CMake找不到nvcc，失败build/、原日志和QUALITY_FAILED_attempt1.txt保留，CMake先定位Toolkit再enable CUDA，第二次显式nvcc绝对路径并在build_attempt2成功。质量脚本为board_quality_attempt2.py；最终runner SHA d30a42ef509ef8bac364e18b4ae280a40a2a9a0f152796b2665b252285566add，来源为最终公共C++/CMake，原27源码未改。没有部署替换、commit/push。五份文档和传播报告已记录质量结果，正式测量后还需更新容量、热点、资源、限制及下一大步。

## 11. 已知故障与证据保护

- ModelOpt 0.47.0 预处理会写回输入 ONNX。首次单图调用直接传入主模型路径是错误做法；主机原模型曾被改写，已保存改变文件并从未改动的 Jetson 原件取回，严格按原 SHA256 恢复。证据在 `outputs/modelopt_int8_20261023_v1/input_recovery/`。后续只向量化器传入批次私有可写副本，并在 finally 检查主模型哈希。ModelOpt 还会丢失 names 元数据，现只补回类别映射并验证 graph 序列化字节未变；不修改尺度或计算。
- 曾遇到系统 Python 缺 torch，应选现有 GPU venv，不重复覆盖安装。
- 曾出现检测数量 expected95/actual96。CUDA/OpenCV 插值与取整、OpenCV 版本都影响输入；已修复并通过回归。固定四图数量为 **99/95/12/0**。不要改参照、放宽数量或调整阈值掩盖问题。
- 板端 OpenCV 5.0.0.93 的输入回放有差异，现已切换验收的 4.11.0.86。不要无依据升级依赖。
- 构建架构曾因 CMake 缓存类型失败，已有修复要求 `-DCMAKE_CUDA_ARCHITECTURES:STRING=87`，并先探测设备；继续分析已有 Engine 不必重编译。
- 质量 gate 绑定 Engine、runner 和核心源码。修改 `CMakeLists.txt`、`src/`、`runtime/`、`include/` 或 gate 记录的质量工具后，不能沿用不匹配的旧 gate；先查看实际 `implementation_sha256`。专项 profile 使用私有 callers 快照保护原链路。
- 断连/失败时保留目录和部分证据，检查完成标记与身份后恢复。raw 导出完成不等于计分、质量或性能完成；新实验使用新批次名，不覆盖旧结果。
- 工作区有大量未提交的源码、工具和文档变更，包括文档归档产生的旧路径删除。不要 reset/clean、回滚或把它们当作可丢弃的临时文件。此次交接没有提交或推送 GitHub。

## 12. 最近完成的文档工作与检查入口

五份主文档已经整合，历史原文保存在 `/home/zls/workspace/Jetson-VisDrone/docs/archive/2026-10-21/`，34 个归档文件有固定哈希，不能改写历史快照。

2026-10-22 已按用户确认重排 `docs/model-analysis.md`，四个模型阶段各有六小节，资产/类别/契约/数据放附录；README 入口及开发文档的 FP16 链接已更新。整理检查通过 176 处链接、12 个 Bash 块和 34 个归档哈希，并核对数字与原 JSON；这只是文档检查。本地整理记录在 `outputs/model_doc_reorder_20261022_133834/`。

可以在主机做以下只读/本地工具检查；它们不启动 Jetson 推理。只有修改相关工具或排查回归时才需要重新运行全部测试：

```bash
cd /home/zls/workspace/Jetson-VisDrone
.venv/bin/python tools/check_project_docs.py
.venv/bin/python tests/fp16_engine_profile_test.py
.venv/bin/python tests/fp16_project_analysis_test.py
.venv/bin/python tests/benchmark_environment_test.py
git diff --check
```

新对话的首条消息可直接使用：

> 请先读取 `/home/zls/workspace/Jetson-VisDrone/HANDOFF.md`，再核对当前工作区和五份主文档。沿用里面的协作要求，先告诉我下一大步做什么、产物和正确结果是什么，等我确认再执行。先检查是否已有 FP16 独立测速/逐层结果；关键基线与一次 Profile 完成后，开展首版 INT8 对照，不必先完成全部 FP16 优化。精度问题和性能问题分别分析。
