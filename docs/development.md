# 开发、运行与 Jetson 部署

本文件集中保存可执行操作。模型契约见[模型分析](model-analysis.md)，性能演进见[性能优化全过程](performance-optimization.md)，计分与验收见[精度验证](accuracy-validation.md)。所有命令从项目根目录执行，注明运行位置后再使用。

## 目录与现有环境

| 位置 | 路径/用途 |
|---|---|
| 主机项目 | `/home/zls/workspace/Jetson-VisDrone` |
| 主机 CPU Python | 项目 `.venv/bin/python`，用于模型分析、ONNX、计分和工具检查 |
| 外部资产 | `/home/zls/workspace/visdrone-assets`，也可由支持的工具通过 `--assets` 指定 |
| Jetson SSH | `zhang@192.168.50.2` |
| Jetson 项目 | `/home/zhang/Jetson-VisDrone` |
| Jetson GPU Python | `/home/zhang/.venvs/jetson-visdrone-gpu/bin/python` |

已有环境、ONNX 和 Engine 优先复用。2026-10-21 的本地分析没有连接 Jetson，板端版本表记录的是此前验收环境，不是本次新探测。

历史板端环境为 Ubuntu 24.04.4/aarch64、Python 3.12.3、JetPack 7.2.1/L4T 39.2.1、CUDA Toolkit 13.2.2、TensorRT 10.16.2.10、Orin CC8.7。GPU venv 使用 torch 2.14.0+cu130、torchvision 0.29.0+cu130、Ultralytics 8.4.163、NumPy 2.5.2、opencv-python 4.11.0.86。Python wheel CUDA 与系统 Toolkit 分别记录，不能仅凭版本字符串认定兼容。

## 主机检查与新机器准备

已有项目先盘点和检查，不重复导出模型：

```bash
cd /home/zls/workspace/Jetson-VisDrone
python3 tools/inspect_visdrone_assets.py
bash tools/test_host.sh
```

`test_host.sh` 是 C++/Python 契约、模拟工作流和报告解析检查；其通过不代表本次已跑真实 GPU。当前模型分析还需要现有 CPU Torch、ONNX 和 Matplotlib 环境。

仅在全新主机建立环境：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-host.txt
```

仅在对应输出不存在、确需首次生成时运行 `tools/export_visdrone.py` 和 `tools/prepare_image_validation.py`。导出器验证可信权重 SHA256，固定依赖和 head 语义；已有 ONNX/四图 bundle 不覆盖。

无 CUDA 的独立 CMake 检查：

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release
cmake --build build-host -j2
ctest --test-dir build-host --output-on-failure
```

## Jetson 依赖与连接检查

测速必须显式选中 GPU Python，不能使用缺少 torch 的系统 Python：

```bash
JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python   bash tools/run_pipeline_benchmark.sh --check zhang@192.168.50.2
```

正常时依次出现 `[1/5]` 至 `[5/5]`，最后为 `PASS: dependencies, clock, model, engine, implementation and workload checked; no inference benchmark started.`。此检查会同步测速调用层和所需输入，尚未运行正式测速。

如果是新板且独立环境不存在，先看 `bash tools/setup_jetson_gpu_python.sh --plan`，再在板端按已审阅方案运行 `--install`；不要覆盖现有环境。需要同步的安装工具、官方 wheel 来源、下载恢复与 GPU 算子验收保留在[安装历史](archive/2026-10-21/docs/jetson-gpu-python.md)。当前已经验收的板子无需重新安装。

SSH 关闭、认证失败或地址变动时先恢复连接；不能把连接失败解释为 Engine 不兼容。交互安装或 sudo 使用独立 TTY，避免把密码输入与通过 stdin 传送的脚本混用。

## 同步与构建

主机增量同步，不删除远端文件：

```bash
bash tools/sync_jetson.sh push zhang@192.168.50.2 --dry-run
bash tools/sync_jetson.sh push zhang@192.168.50.2
```

现有质量 gate 绑定 runner 和核心源码，日常复测先保持相同二进制。下面仅用于新 checkout 或确需编译的独立实验，不是当前继续分析 FP16 的前置动作。在 Jetson 执行：

```bash
cd /home/zhang/Jetson-VisDrone
cmake -S . -B build-probe-quality -DCMAKE_BUILD_TYPE=Release
cmake --build build-probe-quality --target cuda_device_info -j2
jetson_arch=$(build-probe-quality/cuda_device_info | python3 -c 'import json,sys; print(json.load(sys.stdin)["cuda_architecture"])')
cmake -S . -B build-jetson -DCMAKE_BUILD_TYPE=Release   -DJETSON_VISDRONE_REQUIRE_DETECT=ON -DJETSON_VISDRONE_CUDA_PREPROCESS=ON   -DCMAKE_CUDA_ARCHITECTURES:STRING="$jetson_arch"
cmake --build build-jetson --target detect_images cuda_device_info -j2
```

显式使用 `:STRING` 保持架构缓存类型；此前无类型 CMake 参数导致过严格检查失败。编译变化后不能沿用不再匹配的历史质量 gate，应建立新实验并重新验收。

当前已有的 FP16 Engine 为 `outputs/trt_fp16_20261019/engine/model.engine`，身份与推理路径见[模型文档的 FP16 阶段](model-analysis.md#4-tensorrt-混合-fp16-engine)。本阶段不执行 `trtexec --onnx ... --saveEngine ...`。

## 日常分析、测速与验收入口

| 操作 | 入口与正确输出 |
|---|---|
| CPU/CUDA 预处理主机回归 | `bash tools/test_cuda_preprocess_host.sh outputs/image_inputs`；四图输入与检测检查通过 |
| 重新分析模型与已有日志 | [性能文档的本地重算命令](performance-optimization.md#复现分析与性能实验)；结构、800 请求/379 监控样本及图表各自 PASS |
| 重新审计已完成四阶段实验 | `.venv/bin/python tools/pipeline_benchmark.py audit outputs/pipeline_20261019_abcd`；报告和完成标记通过，不重跑推理 |
| 新建正式四阶段实验 | [统一测速命令与条件](performance-optimization.md#复现分析与性能实验)；先质量 gate，再八轮正式测量 |
| 现有 FP16 独立测速与逐层 Profile | [已完成结果及副本复审命令](performance-optimization.md#fp16-独立测速与逐层结果2026-10-22)；当前批次已通过，复审不重跑 GPU |
| 另建 FP16 专项批次 | [采集工具与复现](performance-optimization.md#fp16-独立采集工具与复现)；先查已有证据，缺失才采集，保留旧批次 |
| 复用 raw 导出重新计分 | [精度文档的主机计分](accuracy-validation.md#复用现有导出重新计分)；完整 548/1610 张和对比检查通过 |

`detect_images` 支持 `--preprocess cpu|cuda`、`--warmup`、`--repeat`、`--dump-input` 和 `--benchmark`。raw 质量导出与测速模式互斥。完整 job、smoke、全量导出的底层分步命令保留在[原 FP32 质量工作流](archive/2026-10-21/docs/tensorrt-quality.md)与[原 FP16 工作流](archive/2026-10-21/docs/tensorrt-fp16.md)，按所选 Engine 与冻结源码使用，不重复运行已完成目录。

2026-10-22 用户交互登录后，首次批次 `fp16_profile_20261022_141432` 在导入阶段因私有快照缺依赖失败；[修复后](results/fp16-profile-tools-2026-10-22.json)使用新批次 `fp16_profile_20261022_142237_depsfix` 完成采集、板端和主机审计。后续又在副本上独立审计，重算summary/report/三份层表与原文件逐字节一致；原始测量与旧失败目录均保留，可直接复审，无需重跑。采集实际确认Orin CC8.7、CUDA runtime/driver API 13020、TensorRT 10.16.2.10；JetPack/发行版仍按历史表。之后ModelOpt首版和条件敏感度均已执行，最新两版原生val/纯推理通过与应用待办见下文；原生PT参照继续补齐，全部FP16优化与完整Nsight不是进入INT8的前置要求。

## 故障恢复与结果管理

### ModelOpt 环境与当前入口（2026-10-23）

用户已选择 NVIDIA ModelOpt，部署决策以 Jetson 为目标；2026-10-23 进一步明确 ModelOpt 可以在主机使用。当前分工改为主机隔离工具环境校准和导出 Q/DQ ONNX，Jetson 原生 TensorRT 构建与验收，不要求先在板端装齐 ModelOpt/ORT GPU/CuPy。主机原 `.venv` 是 CPU Torch/ORT 环境，但用户明确主机有 GPU；隔离限制外只读查询已确认 RTX 2070 SUPER（CC7.5、8GB，驱动 595.99.02）。因此采用新的主机 ORT CUDA EP 环境，不把受限会话的驱动访问失败当作无 GPU，也不继续默认 CPU 校准。ModelOpt 0.47.0、ORT GPU 1.24.4、ONNX 1.21.0 及 CUDA 12/cuDNN 9 运行库安装在 `outputs/modelopt_int8_20261023_v1/env/`；通过只读 .pth 复用原 CPU Torch 等依赖，版本不同的包在新环境覆盖，不改原 `.venv`。先运行实际模型、检查 ORT profile 中的 CUDA Conv，再准许全量校准；不要求 Torch CUDA 版，因为此次由 ORT CUDA 执行模型。

框架、执行设备、校准方法、batch、图分区、高精度路径、opset 与 Autotune 的首版选择和理由统一见[ModelOpt 参数记录](performance-optimization.md#modelopt-路线与参数选择2026-10-23)。主机 GPU 校准采集激活分布，不用其耗时预测 Jetson 性能；核对主机张量与板端预处理，记录校准 EP、图变换和误差。Engine 构建、任何布局候选计时和正式验收使用 Jetson；首版先关闭 Autotune 得到可归因的基线，不把主机硬件的搜索结果当作 Orin 最优。

用户返回的板端探测已执行：GPU venv 缺少 ModelOpt、ONNX、ORT、TensorRT Python 和 CuPy；Torch 可发现 Orin，但有 CC8.7 架构警告。这是该 venv 的包/导入证据，不证明系统 TensorRT 缺失，也不推翻历史 GPU 实算通过的记录。用户粘贴报告保存在 `outputs/modelopt_host_split_20261023_v1/user_provided_capabilities.json`，来源明确为用户粘贴，不冒充直接取回的原始日志。

原[只读能力探测入口](../outputs/modelopt_decisions_20261023_v1/probe_jetson.py)已修复：先建新批次目录，非 PTY SSH，板端 `board_session.log` 合并完整 stdout/stderr，`capabilities.json` 单独写文件；成功或失败均尝试 rsync 取回，并保存主机 SSH、传输日志与退出状态。终端仅给目录和简短状态，后续由助手读取文件判断；不再把混有进度的终端输出整体当 JSON。当前无需为主机量化重复执行此探测；断连时保留远端路径及本地部分证据，恢复后先取回旧批次。

后续校准、构建和验证统一采用该日志原则：主机步骤直接落盘，板端步骤在远端落盘后取回，分别记录退出状态、结构化结果与完成标记。助手先读 warning/error、traceback 和阶段结果，再报告结论；退出码为零或出现完成字样都不能单独代替验收。认证密码只在终端输入，不记录到日志或对话。

当前可用入口为 [ModelOpt 准备工具](../tools/modelopt_int8_prepare.py)、[板端构建/四图控制器](../tools/run_modelopt_int8_board.py)、[质量适配器](../tools/modelopt_int8_quality.py)和[同板性能入口](../tools/run_modelopt_int8_performance.sh)。它们使用新批次和私有 caller，原 27 个质量/运行源码保持冻结。主机 `outputs/modelopt_int8_20261023_v1/quantized/` 已有 `QDQ_COMPLETE.txt`；Jetson 批次 `modelopt_int8_board_20261023_v1` 的 Engine 和四图证据已取回 `outputs/modelopt_int8_board_20261023_v1/pulled/`。质量按每划分 smoke → 主机输入检查/计分 → gate → full 导出 → 完整计分 → FP16 对照执行；完整 stdout/stderr 分文件留存。`ENGINE_COMPLETE.txt` 只证明构建阶段完成，不能表示完整质量/性能通过。

本批次 val 精度失败，test-dev 最终对照未运行。性能的16轮已取回，但应用CPU/CUDA区间包含检查失败；完整测量目录没有`PAIRED_MEASUREMENT_COMPLETE.txt`。工具新增 `modelopt_int8_performance.py audit-pure --result RESULT --output NEW_REVIEW_DIRECTORY`，在验证全部原始清单后，将仅纯推理审计写入新目录，不改失败原始文件，不发完整通过标记。本次 `pure_review/` 已通过；新增两项测试确认部分范围不能冒充完整通过、修改应用原始证据仍会拒绝。精选结果见[本轮JSON](results/modelopt-int8-first-comparison-2026-10-23.json)。

用户明确新增的[误差传播专题报告](reports/quantization-error-propagation-2026-10-23.md)对应批次 `outputs/modelopt_sensitivity_20261023_v1/`。新增[冻结尺度干预工具](../tools/modelopt_quantization_analysis.py)、[中间输出分析](../tools/modelopt_error_propagation.py)、[原生干预构建](../tools/modelopt_sensitivity_board.py)和[独立质量适配器](../tools/modelopt_sensitivity_quality.py)。后者解决旧导出只复制固定证据文件、遗漏新增intervention.json的问题；不修改冻结builder或27个原有核心源码。已有完整结果不重新执行，重现实验必须使用新目录。中间扩展输出图仅用于诊断，不用于部署或测速。

该批次的时钟探测只读比较CUDA event/globaltimer与CPU steady/raw时钟，未修改系统时钟、模式或频率；200次未复现历史85条异常，不能据此宣布原应用测速通过。完整证据在 `clock_probe/`。步骤日志控制器已加唯一时间戳；首次适配失败日志覆盖的准确范围记录在批次incident JSON，不能用重建文本冒充原始日志。

最新条件敏感度批次 `outputs/modelopt_conditional_20261023_v1/` 新增19个主机完整val筛查，两版Orin原生val均通过所有质量线；[结果JSON](results/modelopt-conditional-precision-2026-10-23.json)记录高精度保留位置与MAC代价。新增[计算预算工具](../tools/modelopt_precision_budget.py)、[精确重放工具](../tools/replay_modelopt_precision.py)。后者已经将两版ONNX逐字节重现，既不校准也不推理；可在新目录重现精简版：

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  replay_root=$(mktemp -d outputs/modelopt_precision_replay_XXXXXX)
  outputs/modelopt_int8_20261023_v1/env/bin/python tools/replay_modelopt_precision.py \
    --study docs/results/modelopt-conditional-precision-2026-10-23.json \
    --parent outputs/modelopt_int8_20261023_v1/quantized/model.onnx \
    --label noncompute_neck_19_outer_weight_closure --output "$replay_root/candidate"
)
```

正确结果是 `PASS: published ONNX reproduced byte-for-byte`，不代表本次重放又完成GPU/质量验收。[三版纯推理工具](../tools/modelopt_precision_performance.py)和[交互入口](../tools/run_modelopt_precision_performance.sh)使用已通过原生val的两候选及原FP16，12个正式轮次与两份分离Profile已在 `outputs/modelopt_conditional_performance_20261023_v1/` 完成并取回；每版1600次，资源条件统一见[性能文档](performance-optimization.md)。主机重审结果与板端逐字节一致，只有 `PURE_BUDGET_MEASUREMENT_COMPLETE.txt`，不能当作应用/部署通过。已有批次不再运行；以后确需重测必须使用新批次，交互终端仅输入sudo密码，stdout/stderr落盘自动取回。

ModelOpt 0.47.0 会写回其输入 ONNX，所以只传入批次私有可写副本。首次单图调用曾改写主模型，已保存改变文件并从板端原件按 accepted SHA256 恢复，记录在 `outputs/modelopt_int8_20261023_v1/input_recovery/`。另保存 ModelOpt 原始导出，只给最终文件补回原 `names` 元数据，并验证 graph 序列化字节不变。不要通过改变计算或尺度修补契约。

[旧 ORT 准备记录](results/int8-ptq-preparation-2026-10-22.json)仅用于历史追溯，不复用其量化尺度或将旧产物改名。已完成批次不重新运行；工具的输出目录必须新建。后续同板性能使用交互终端入口，sudo 密码只在终端输入，用于采集完整频率等监控；SSH 共享连接过期时仅重建连接，再取回旧批次，不把认证失败判断为模型不兼容。

| 现象 | 处理方法 |
|---|---|
| `No module named torch` | 检查是否使用 GPU venv；新环境安装后须真实 GPU 运算/NMS 验收 |
| 私有 Profile 快照报 `No module named compare_cuda_preprocess` | 已补齐该模块及 `compare_multi_image.py`、`compare_image_detection.py`，同步清单与审计清单保持一致；保留旧失败目录，以新批次运行当前启动脚本，无需安装 Python 包或更换 Engine |
| 检测数 95 变 96 | 先保存真实输入、raw 和框，检查 resize/量化/阈值；不改参照或放宽数量检查；见[正确性案例](accuracy-validation.md#输入一致性问题如何定位) |
| 架构检查失败 | 同时核对运行 GPU、编译架构与 CMake 缓存类型；`STRING=87` 与 `UNINITIALIZED=87` 不能混淆 |
| 远端导出时断连 | 保留目录；`run_trt_quality_full.sh --resume` 只跳过已完整完成且身份匹配的划分，不自动接受半成品 |
| 仅 Nsight 导出失败 | 保留原 profile，用 `tools/export_cuda_preprocess_profile.sh PROFILE_DIR` 重新导出，不重跑正式测速 |
| 监控无法对齐 | 先确认主机/板端时间与时区，再新建实验；测速工具不会自行改时间、功耗模式或频率 |

`run_trt_fp16_smoke.sh --reuse-engine` 仅适用于匹配 Engine 已完成且尚无 smoke exports 的恢复状态；当前已全量完成的批次不符合此入口。

只有 `EXPORT_COMPLETE.txt` 代表 raw 导出完成；计分、比较、性能分别有自己的完成标记，详见[精度验证](accuracy-validation.md#导出计分与完成标记)。失败保留输出，另选未占用目录，不删除证据后从头重跑。

主机取回通用板端输出：`bash tools/sync_jetson.sh pull zhang@192.168.50.2`。脚本放入本地 `outputs/jetson/`；专项测速脚本有自己的取回目录，两者不要混淆。提交 GitHub 时仅包含工具、五份主文档、精选 JSON/SVG，模型和原始大数据继续由忽略规则管理。


## 当前应用验收的私有批次（2026-10-24）

用户已确认执行当前大步。诊断与当前原生质量批次为 `outputs/modelopt_application_20261024_v1/`，正式性能目标目录为 `outputs/modelopt_application_performance_20261024_v1/`。旧主运行源码、校准尺度、Q/DQ图、Engine及历史结果保留；诊断只编译私有源码副本，正式采集继续用原`build-jetson/detect_images`。原始235项旧性能证据已复核，85条失败仍未解决；当前三份原生副本无加载警告、完整val通过，用户终端sudo认证后，正式32轮及2份Profile已取回，板端/主机审计通过。

[新交互入口](../tools/run_modelopt_application_performance.sh)读取当前原生质量门槛，采集四版同轮纯推理/图片请求和分离Profile，完整stdout/stderr在板端落盘，成功或失败均自动取回，随后主机独立审计。[计时诊断](../tools/diagnose_application_timing.py)可只读复算旧失败或在新目录构造私有探针；不会改写旧测量和原0.01ms检查线。[采集审计器](../tools/modelopt_application_performance.py)同时绑定完整设备属性前后快照，覆盖此前未记录的兼容字段。当前批次只有`DATA_AUDIT_COMPLETE.txt`，表示新数据通过原严格计时/资源审计，不消除历史根因与部署限制；已有批次不要重复启动。当前入口及质量/诊断状态见[本轮JSON](results/modelopt-application-acceptance-2026-10-24.json)。

本次控制器两项故障已保留并修正：首次取回缺本地父目录，补建后成功；第一次A/B重建控制器漏传project，在实际Engine构建前拦截，保留失败脚本/日志后以v2补齐参数。未删除或重写原实验结果。`trtexec --version`不受本机版本支持的探测日志也独立保留，实际版本以头文件/软件包/运行banner核对。

## 冻结test-dev与B长测批次（2026-10-24）

用户已确认`outputs/modelopt_acceptance_20261024_v1/`：当前三Engine的test-dev八图与1610张全量计分已通过。原始导出在`pulled/quality/`，计分在`quality/scores/`，机器门槛为`quality/testdev_quality_gate.json`。不重跑已完成质量阶段。

认证入口为`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_acceptance_20261024_v1/run_acceptance.sh`，仅在交互终端输入Jetson sudo密码。脚本先做有界GPU上限诊断并恢复原值，再运行原程序的FP16/B/FP16长测，取回完整日志并独立审计。不要在已存在`frequency_diagnostic`或`stability/measurement`时重复启动；先读取阶段标记和失败日志。

[长测工具](../tools/modelopt_long_run.py)保留原0.01ms检查线；`BOUNDED_STABILITY_COMPLETE.txt`仅表示本次有限时长工程检查通过，`REVIEW_REQUIRED.txt`保留不达标观测，都不能消除历史85条根因或代替最终部署验收。当前冻结质量和缩短后的15/30/15分钟有界持续运行均已完成并审计通过，原GPU策略已恢复；原始日志已取回，不要再次执行认证采集命令。历史根因仍开放，没有生产修复或部署替换。详情见[阶段JSON](results/modelopt-heldout-stability-2026-10-24.json)。

## 四路容量第一阶段（2026-10-25，采集完成、计时待复核）

独立批次`outputs/modelopt_capacity_20261025_v1/`保存STATE、原始工作区指纹、前批控制哈希、图派生记录、构建/质量日志。主机共享SSH已由用户重新认证；密码只在终端输入。

[批维度派生](../tools/modelopt_capacity_graph.py)、[独立C++测器](../tools/capacity_runtime/runner.cpp)、[容量采集](../tools/modelopt_capacity_collect.py)、[审计](../tools/modelopt_capacity.py)和[原生质量计分](../tools/modelopt_capacity_quality.py)为新工具，原27个质量/运行核心保持不变。板端先完成六份新Engine，再编译独立测器及原生smoke/full val，避免编译或质量负载干扰构建。正式测量需要完整频率监控时才使用交互sudo入口，不重复模型构建或已完成量化。容量采集现已完成，四路视频尚未实现/验收。

[交互容量入口](../tools/run_modelopt_capacity.sh)只在新批次已完成原生质量审阅、生成READY_FOR_TERMINAL并核对主机/板端私有源哈希后使用。当前构建、质量审阅和23项板端文件核对已经完成，用户启动的正式容量采集已经结束，勿重复执行。它在SSH终端完成sudo认证，原始运行日志落盘，完成或失败均取回新批次及构建日志/Inspector，排除Engine二进制与ONNX大副本。主机审计与板端summary逐字节比较；没有四路视频验收含义。

本批首次独立测器配置因非交互PATH找不到nvcc失败；失败build/及日志保持，第二次在build_attempt2/显式指定`-DCMAKE_CUDA_COMPILER:FILEPATH=/usr/local/cuda-13.2/bin/nvcc`成功。独立CMake先FindCUDAToolkit再enable CUDA，保留`-DCMAKE_CUDA_ARCHITECTURES:STRING=87`。最终质量gate和READY绑定编译后的实际binary、最终公共C++/CMake与12文件callers；正式测速入口只加载既有Engine。


36轮正式数据、9份独立Profile和2份成功Nsight时间线均已取回；板端/主机审计summary逐字节相同，620项原始清单核验完成（精确数量以结果JSON为准）。921条Event/主机包含区间超差导致审计故意返回非零，保留`REVIEW_REQUIRED.txt`，没有`CAPACITY_DATA_AUDITED.txt`。入口EXIT trap已取回数据，不能因非零返回而重复整个矩阵。使用本批`host_review/summary.json`、`analysis_review/`和日志复审；原`analyze_capacity.py`要求全通过，保持原样，新`analyze_capacity_review.py`显式保留失败并生成临时分析。

私有`clock_diagnostic_v1/`在新目录编译，不修改正式runner、27核心或Engine；新runner记录RAW/ARM计数器、MONOTONIC、同Event重复读数与只读adjtimex，无额外GPU marker。三组各1200批共3600条完成，21项诊断清单通过，未复现，不作为正式速度/精度。准备时首次误读顶层runtime_source路径，尚未写源文件即退出；改读pulled/runtime_source后成功，incident保留。完整频率监控仍需交互sudo，短探针未重新请求sudo，不据此发布新的性能成绩。系统时间、NTP与频率策略未改。见[阶段结果](results/four-stream-model-capacity-2026-10-25.json)。
