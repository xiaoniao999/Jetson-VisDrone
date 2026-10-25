# 精度与正确性验证

本文件集中保存输入/检测一致性、官方评测方法、ONNX/FP32/FP16 质量结果及复现。速度、内存和功耗统一见[性能优化全过程](performance-optimization.md)；资产身份、11 类与 head 契约见[模型分析](model-analysis.md)。

## 验证分层与当前结论

| 层级 | 目的 | 目前状态 |
|---|---|---|
| 像素/几何 | 检查 resize、letterbox、RGB/CHW、坐标还原 | 63 个合成用例和四图回归已通过，板端 CPU/CUDA 已验证 |
| 四图检测 | 检查输入、raw、框/分数/类别和 NMS | 固定参照数量 99 / 95 / 12 / 0，修复后通过 |
| 每划分 8 图 | 验证真实尺寸覆盖、raw/input 和导出计分工作流 | FP32/FP16 两划分均通过 |
| 全量 DET | 比较 548 张 val 与 1610 张 test-dev | ONNX、TRT FP32、mixed FP16 完成对照 |
| 原始 PyTorch 全量 | 用 best.pt 直接作为完整精度参照 | 待完成；不能用四图代替 |
| 官方 MATLAB 执行对照 | 独立验证 Python 移植的运行时等价性 | 待完成，matlab_parity_verified=false |

小样本完成不等于全量 AP；进程结束、raw 导出、计分、比较与质量验收也不是同一个状态。

## 输入一致性问题如何定位

### CUDA 插值差异

`wide_odd` 中 CUDA 与 CPU 输入只差一个灰度级，却使检测从 95 变为 96，原验收停止。检查实际输入与坐标计算后，CUDA 对齐 OpenCV INTER_LINEAR 的 11-bit 定点权重、阶段截断、边缘复制和取整，避免 FMA 改变权重量化；63 个合成用例、四图模型回归和实际板端 CPU/CUDA 检查通过。

没有修改模型、参照、阈值或数量要求。原像素数学主机回归只验证 CPU 模拟和 ONNX，真实 CUDA 另外在 Jetson 验收，两者分别记录。

### Python/OpenCV 输入差异

2026-10-19 首次 Python 四图出现 99/96/13/0。两次 GPU raw 重复，CPU 对照和 GPU raw 的 CPU NMS 同样出现差异；捕获输入发现 `wide_odd`、`tall_odd` 分别有 265180、246580 个通道与参照相差一个 uint8 灰度级。

主机保持相同 ONNX、阈值和后处理，仅回放板端输入，即复现数量和框差异，证明输入改变足以触发该失败。原诊断目录 `outputs/python_diagnosis_20261019_v1/`，回放证据为 `outputs/python_resize_root_cause_20261019/host_onnx_board_input_replay.json`；隔离候选结果另见[OpenCV 验收 JSON](results/jetson-python-opencv-2026-10-19.json)。不能仅凭 GPU 架构警告把问题归因于 CUDA。

先隔离验证 opencv-python 4.11.0.86，再正式替换原 5.0.0.93 并重新验收，其他受跟踪包版本不变。四图 uint8 差异均为 0、GPU 检测恢复 99/95/12/0、框通过原容差；不把兼容性修复写成单独的性能提升。

部署比较保留原检查：检测数量/类别一致，输入允许一个灰度级、框 1 原图像素、confidence 0.01、IoU≥0.98。候选 OpenCV 的 uint8 检查采用更严格的逐值相同；这些是不同检查环节的范围，不互相替代。

## 官方 DET 计分方法

当前主协议为 `visdrone-det-toolkit-0054457-python-port`，固定 [VisDrone DET Toolkit commit](https://github.com/VisDrone/VisDrone2018-DET-toolkit/tree/005445782213e20cb91bc50a597db3dd949e749a)，保留官方源文件，按其行为移植 Python。原 `visdrone-det-python-macro-v1` 仅作历史诊断及预测来源，不作为当前主成绩。

| 官方逻辑 | Python 对应与保留行为 |
|---|---|
| dropObjectsInIgr/createIntImg | 联合像素 mask、MATLAB 半数远离零取整、1-based 积分查询；覆盖率≥0.5 剔除 GT/DT |
| saveAnnoRes | 保留原 GT score 反转和行序 |
| compOas/evalRes | 普通 GT 优先、ignore 用 IoD 多次吸收、同分稳定、同 IoU 选择最后 GT |
| VOCap/calcAccuracy | VOC 积分、原行序 1/10/100/500 框预算、原类别权重和召回分母 |

保留重复 evalClass 的图片出现次数权重，不改成十类等权；保留 score=0 个体 GT 的召回分母。others 占检测预算但不计官方十类指标。IoU 阈值保持 MATLAB colon 0.5:0.05:0.95 的双端生成及浮点边界；百分数矩阵按重复类别索引和列主序平均后转为 JSON fraction。

主机通过边界用例、独立逐行 Python 参考、随机多图 AP/AR 和匹配、五张真实图忽略区及完整指标对照；容差 1e-12。参考文件不导入生产评测模块，但它仍是 Python 参考，不是实际 MATLAB 执行真值。不能称为官方平台认证或已完成 MATLAB 数值等价验证。

## ONNX FP32 与 FP16 全量结果

以下均为同一固定协议，val 548 张、test-dev 1610 张，raw One-to-Many、640 输入、全部 11 类、conf=.001、class-aware NMS IoU=.7、候选保存上限 8400；图片、GT、模型源和后处理匹配。板端 CUDA 预处理/TRT raw 输出，主机共享 NMS 和计分。测速使用 C++ `.25/.7/300`，不与此质量范围混淆。

| 划分 | ONNX AP50–95 % | TRT FP32 AP50–95 % | mixed FP16 AP50–95 % | FP16−FP32 百分点 |
|---|---:|---:|---:|---:|
| val | 28.511637 | 28.511697 | 28.507261 | −0.004436 |
| test-dev | 26.101467 | 26.101465 | 26.096381 | −0.005084 |

| 划分/指标 | TRT FP32 % | mixed FP16 % | 差值（百分点） |
|---|---:|---:|---:|
| val AP50 | 48.420947 | 48.426119 | +0.005171 |
| val AP75 | 28.244806 | 28.227173 | −0.017632 |
| test-dev AP50 | 43.765081 | 43.763391 | −0.001690 |
| test-dev AP75 | 26.963711 | 26.962782 | −0.000929 |

ONNX 原基线还记录 AR500：val 38.419%、test-dev 35.683%。完整七项指标、各类别 AP/AR 及差值保留在 JSON 和本地计分输出；当前尚未完成原生 best.pt 的完整 Precision/Recall 与小目标/密集目标专项对照，不用单个 AP 汇总代替这些待办。

FP32 相对 ONNX 的 AP50–95 差为 +0.000060/−0.000001 个百分点；FP16 相对 FP32 为 −0.004436/−0.005084。两种对照均通过项目明确选择的**绝对 AP50–95 差≤0.1 个百分点**工程检查线，非 VisDrone 官方要求。这不表示每类、每个指标或检测框逐位不变。

FP32 每划分 8 图实际输入最大误差为 0；两划分 8400 候选均未截断。官方 500 框预算饱和图片 val/test-dev 为 14/42 张，保留预算规则。少量非正宽高候选按 C++/主机共同规则在 NMS 前剔除并计数；非有限值和非法分数仍失败。

证据：[官方源码 ONNX 结果](results/official-quality-2026-10-18.json)、[TRT FP32 结果](results/tensorrt-fp32-quality-2026-10-19.json)、[FP16 结果与逐类差值](results/tensorrt-fp16-quality-2026-10-19.json)。旧 FP16 JSON 中 performance_pending 是当时状态；其后已完成的测速以[四阶段独立结果](results/optimization-four-stage-2026-10-19.json)为准，保持旧数据原样。

## 导出计分与完成标记

质量工具冻结图片顺序、原图/GT、ONNX/head、源码、设备和 Engine 身份。两划分各 8 图先覆盖全部 3/6 种尺寸，再分散补图；匹配的小样本 gate 通过后才允许全量。

| 标记 | 证明什么 |
|---|---|
| JOB_READY.txt | 主机准备 job 完成，不代表模型运行通过 |
| SMOKE_EXPORT_COMPLETE.txt | 板端小样本 raw 导出完成 |
| SMOKE_COMPLETE.txt / smoke_gate.json | 主机输入数值、计分和小样本检查通过 |
| EXPORT_COMPLETE.txt | 板端完整 raw 导出完成，尚未代表完整 AP 验收 |
| COMPLETE.txt | 对应完整计分完成 |
| COMPARISON_COMPLETE.txt | 比较完成；没有指定容差时不推断已验收 |
| REVIEW_REQUIRED.txt | 指定 AP 检查超限，保存报告并停止继续测速 |
| performance_gate/quality_gate.json | 两划分满足本次容差，并绑定 Engine/runner/设备/源码 |
| PERFORMANCE_COMPLETE.txt | 对应未挂 profiler 的性能测量与审计完成 |

每张 raw 输出 504000 字节，完整两划分约 1.09 GB；smoke 每图还保存约 4.92 MB 输入。原始大输出保留本地，不纳入 Git。

## 复用现有导出重新计分

已有完整 ONNX 预测时，主机重计分不加载模型、不重跑 NMS、不改写或重排原预测：

```bash
(
  set -euo pipefail
  score_dir=$(mktemp -d outputs/official_quality_$(date +%Y%m%d_%H%M%S).XXXXXX)
  for quality_split in val test-dev; do
    .venv/bin/python tools/score_visdrone_official.py       --source-run "outputs/quality_baseline_20261018_K8qrSl/$quality_split"       --output "$score_dir/$quality_split"
  done
)
```

来源必须有完整 run.json、images.jsonl、predictions 和 COMPLETE.txt；原图/GT/预测集合、数量与哈希核对。开始和结束重新检查输入，保证计分期间固定，不能倒推证明旧预测自生成后从未改变。

已有 FP16 全量 raw 在主机 `outputs/trt_fp16_20261019/pulled/`，只需新建计分输出，无需重建 Engine 或重新导出：

```bash
(
  set -euo pipefail
  rescore_dir=$(mktemp -d outputs/fp16_rescore_$(date +%Y%m%d_%H%M%S).XXXXXX)
  for quality_split in val test-dev; do
    .venv/bin/python tools/score_trt_quality.py       --export "outputs/trt_fp16_20261019/pulled/${quality_split}_full"       --output "$rescore_dir/scores/${quality_split}_full"
  done
  .venv/bin/python tools/precision_benchmark.py prepare     --fp32-scores outputs/trt_quality_20261019_v2/scores     --fp16-scores "$rescore_dir/scores"     --max-ap-delta-pp 0.1     --output "$rescore_dir/performance_gate"
)
```

正确时看到 val 548 张、test-dev 1610 张完整计分和两份明确的 acceptance=pass，随后生成 quality_gate.json。通用文字 `No accuracy acceptance is inferred when no tolerance was requested` 不是本次失败的依据；检查实际传入容差与 summary 的 within_requested_ap_tolerance/acceptance。

全新机器没有预测时才运行 `tools/evaluate_visdrone.py --split val|test-dev --output NEW_DIRECTORY` 建立新 ONNX 完整导出，默认使用同一官方源码协议；limit=8 只能作为 smoke。完整 job/build/smoke/full 以及断连续跑的分步操作保留在[原 TensorRT 工作流](archive/2026-10-21/docs/tensorrt-quality.md)与[原 FP16 工作流](archive/2026-10-21/docs/tensorrt-fp16.md)，当前已完成批次不要从头重复运行。

## ModelOpt 首版 INT8 精度对照（2026-10-23）

本机 RTX 2070 SUPER 已完成 ModelOpt 0.47.0 的 256 图 CUDA 校准与显式 INT8 Q/DQ 导出，Jetson Orin 原生 TensorRT Engine 已构建并实际推理。使用同一 FP32 I/O、raw O2M、外部 class-aware NMS 和冻结的 27 个源码文件；质量参数仍为 .001/.7/8400。四个冻结输入及 val 8 图 smoke 的输入 max_abs 均为 0，完整 val 的 548 个图片/标注哈希、类别顺序和计分协议与 FP16 一致。完整日志、raw、预测和比较在 `outputs/modelopt_int8_board_20261023_v1/`，精选身份、参数与结果在[本轮 JSON](results/modelopt-int8-first-comparison-2026-10-23.json)。

| val，548 图 | mixed FP16 % | ModelOpt INT8 % | INT8−FP16 百分点 |
|---|---:|---:|---:|
| AP50–95 | 28.507261 | 21.320954 | −7.186307 |
| AP50 | 48.426119 | 41.356418 | −7.069701 |
| AP75 | 28.227173 | 20.192918 | −8.034255 |
| AR500 | 38.405175 | 33.362517 | −5.042658 |

**首版精度未通过，不能作为可部署替代版。** 相对 FP16 的预定项目检查线为 AP 下降≤0.5、AP50≤1.0、逐类 AP≤2.0 个百分点；这不是官方阈值。十个评分类别均超出逐类 AP 下降线：pedestrian −9.493562、people −6.224861、bicycle −2.934720、car −12.242668、van −5.761449、truck −6.443462、tricycle −4.702022、awning-tricycle −3.320334、bus −8.317907、motor −8.301067 个百分点。性能另测，不能用加速抵消精度不合格。当前不运行 test-dev 最终对照，避免在 val 未解决时用最终评价集反复指导调整。

只读诊断还发现：在 FP16 最大类别分数≥.25 的 140466 个原始 anchor 上，两版类别 argmax 一致率为 97.832928%；同位置 xywh 绝对误差的均值/P95 为 0.878356/2.609375 个 640 输入像素，最大 189.78125。质量预测文件中分数≥.25 的行数从 34172 增至 52790；这是 max_det=8400 的质量输出，不能当作 max_det=300 的部署检测数量。分数与定位均发生变化，尚不能据此断言某层、Entropy 或样本数就是原因。raw 中非正宽高候选从 FP16 的 3 个增至 INT8 的 3735 个，其中高于 .001 质量阈值的分别为 0/2735 个；达到官方 500 行评价预算的图片分别为 15/169 张。两版均未达到保存候选的 8400 上限，计分预算及剔除规则保持相同，不能通过改阈值或预算掩盖差异。

场景诊断按 GT 预先定义图片子集，并复用同一计分函数：至少 100 个有效普通 GT 的密集图片 111 张，AP 为 26.178197%→19.578787%，下降 6.599410 个百分点；至少 20 个普通 GT、且其中至少一半投影面积小于 32² 的图片 479 张，AP 为 28.084284%→20.997393%，下降 7.086891 个百分点。两个子集可重叠，评价包含子集内全部目标，**不是官方 AP_small 或新的验收线**。详情在该批次 `val_diagnostics/diagnostics.json`，原始输出和预测哈希均逐项复核。

下一步精度调查应先定位误差开始放大的层和尺度/饱和情况，固定 256 图只改变一个主要因素。可据证据选择单独对比 Max、扩大具有明确覆盖缺口的 train 子集或保留少量敏感计算的 FP16 路径；不预先整段排除 Detect，也不由 FP16 耗时排名推断敏感性。原生 PT 全量 AP 与 MATLAB parity 仍待补，当前结论仅相对已验收 FP16。

## 量化敏感度与误差传播研究（2026-10-23）

用户确认开展敏感度分析，并明确新增[《量化误差传播分析》](reports/quantization-error-propagation-2026-10-23.md)。已经完成17个主机GPU完整val对照、32图/197个激活边界的局部与累计误差，以及2个Jetson原生Engine的完整val；[研究JSON](results/modelopt-sensitivity-2026-10-23.json)保存身份、逐类恢复量、原生输出反事实和范围。

固定首版256图/Entropy尺度，不重新校准，只旁路指定Q/DQ对，保留尺度和权重字节不变。主机回归分支回退使AP恢复4.915083pp，分类分支恢复1.034882pp；前者分数逐元素不变，后者框坐标逐元素不变。细分后，三个回归末端输入激活边界回退恢复4.058868pp，相应末端权重回退仅恢复0.031001pp。该排名依赖首版上下文，组间效果不能相加。

Jetson匹配高精度控制AP为28.366280%，仍比原mixed FP16低0.140981pp，未满足历史0.1pp等价线。原生三边界回退候选AP为25.323985%，相对首版21.320954%恢复4.003031pp，但仍比原FP16低3.183276pp，**未通过首版INT8质量目标，不运行test-dev最终验收，也不替换部署Engine**。两版8图输入max_abs均为0。

原生重建后分数也有变化，不能套用主机分支逐位隔离结论。完整val的post-head反事实计分：候选框+首版分数AP=25.336788%，首版框+候选分数AP=21.223488%，支持该候选主要改善定位。它们是诊断组合，不能部署。中间统计显示三个回归末端激活31%–35%的非零值被量化为零，局部误差能量99.95%–100%来自范围内舍入，不能把掉点笼统归因于饱和或直接认定Max/扩图最优。图示、逐类表和全部边界详见专题报告；原生融合内部仍未逐指令归因。

## 条件敏感度与计算代价后的原生质量（2026-10-23）

用户补充精度恢复应同时比较牺牲的INT8计算。本轮冻结首版256图/Entropy尺度，复用旧17个筛查，新增19个主机CUDA完整val；先改变激活回退位置，细化第19组后再恢复已转FP16计算的24个卷积权重精度，静态MAC代价不增加。保留的初始化参数字节不变，没有重新校准或用test-dev调参。完整选择/逐类指标和身份在[本轮JSON](results/modelopt-conditional-precision-2026-10-23.json)，过程见[传播报告](reports/quantization-error-propagation-2026-10-23.md)。

| Jetson完整val，548图 | AP % | 相对原FP16 AP差pp | AP50差pp | 最差单类AP差pp | 全部质量线 |
|---|---:|---:|---:|---:|---|
| A：第19组回退 | 28.073212 | -0.434049 | -0.434053 | -0.804362 | 通过 |
| B：外层精简+权重精度恢复 | 28.082309 | -0.424952 | -0.341536 | -0.776260 | 通过 |

两版8图输入max_abs均0，完整图片/GT、FP32 I/O、raw O2M、.001/.7/8400及27个质量源码身份与原FP16一致。AP下降≤0.5、总体AP50≤1、每类AP≤2个百分点三项同时满足；逐类AP50不是本项目约定的额外硬门槛。B较首版INT8恢复6.761355pp，保留280对Q/DQ，不是全部FP16。原生Engine A/B SHA256分别为 `c0cb9b34171c97bcd42467798781203fc0bf9db8a7233f0c24e84c2a0ba01642` / `59748a51ffcb9a2186ec93bbe8e98b84d885b1556d32f9b9fb549fa4fcd42477`。

| 类别 | A相对FP16 AP差pp | B相对FP16 AP差pp |
|---|---:|---:|
| pedestrian | -0.576543 | -0.665526 |
| people | -0.555705 | -0.545925 |
| bicycle | -0.434928 | -0.334071 |
| car | -0.592970 | -0.551715 |
| van | -0.227504 | -0.186640 |
| truck | +0.238276 | +0.041518 |
| tricycle | -0.180199 | -0.038579 |
| awning-tricycle | -0.407915 | -0.157002 |
| bus | -0.140897 | -0.776260 |
| motor | -0.804362 | -0.737429 |

较少FP16计算不自动意味着更快；两版同轮纯推理和分离Profile已经通过审计，详细时延与全部温度/功耗/频率在[性能主文档](performance-optimization.md)。截至10-23，本步是相对accepted mixed FP16的val检查通过，完整应用尚未验收；10-24当前原生副本的图片请求短测结果见下一节。原生PT全量参照、MATLAB parity、test-dev最终对照和长期稳定性仍未完成，部署FP16未替换。0.141pp的匹配高精度控制差值仍独立保留，未通过放宽历史0.1pp线处理。

## 当前环境原生副本的精度复验（2026-10-24）

用户确认应用性能验收后，发现旧 FP16/A/B 在当前官方 trtexec 和 C++ 加载中均出现设备兼容性警告。原模型和结果保留；同一 FP32 ONNX/原 FP16 配方建立新对照，同一 A/B Q/DQ ONNX、尺度、保留精度位置和强类型配方建立当前原生副本。三份新副本加载无该警告，分别八图输入 max_abs=0、完整 val=548。下表对应新 Engine，不能将旧 A/B 成绩移用于本次性能。

| 当前原生 Engine | val AP % | 相对旧 FP16 差 pp | 相对新 FP16 差 pp | 质量检查 |
|---|---:|---:|---:|---|
| 新 mixed FP16 | 28.519154 | +0.011893 | +0.000000 | 通过 |
| A：第19组 | 28.075894 | -0.431367 | -0.443260 | 通过 |
| B：精简+权重恢复 | 28.043877 | -0.463384 | -0.475277 | 通过 |

新 FP16 与旧 FP16 的绝对 AP 差 0.011893pp，小于原 0.1pp 等价线；A/B 相对两份 FP16 均满足 AP 下降≤0.5pp、AP50下降≤1pp、每类AP下降≤2pp。B 相对新 FP16 的 AP 门槛余量约0.0247pp，保留完整精度，不以四舍五入改变验收。FP16 14.24%/9.13% 和 INT8 85.48%/90.58% 的原生格式 MAC 比例保持，另0.285071%仍未知/混合。

新旧原生构建的八图输入完全相同，输出和 Inspector 的融合/策略有变化；这说明相同 Q/DQ 也应对实际 Engine 重新验收，不单凭 ONNX 或尺度身份沿用 AP。它不构成某个 primitive 造成掉点的逐层证明。旧 ModelOpt 匹配高精度控制的0.140981pp差值仍独立保留；本次从原 FP32 ONNX 重建的 FP16 等价通过没有解决该另一条精度链路。完整逐类与身份在[本轮JSON](results/modelopt-application-acceptance-2026-10-24.json)。当前同轮纯推理/应用短测与分离Profile已通过数据审计，两版满足短测性能目标；优先B继续验收但其AP余量较小，保留A参照。没有替换部署Engine，PT/MATLAB/test-dev及长时稳定性限制保持。

## 冻结候选的 test-dev 对照（2026-10-24）

用户确认后，对当前新FP16、A、B各完成8图输入逐值检查与1610张test-dev原生导出/共享计分。保持同一Engine、Q/DQ尺度与保留精度位置、raw O2M及.001/.7/8400，不根据test-dev结果重新选尺度或改模型；这是冻结候选的一次确认对照。上游权重的完整训练数据使用范围未知，不能声称该数据对上游训练绝对独立。

| 当前Engine | test-dev AP % | 相对新FP16 AP差 pp | AP50差 pp | 最差逐类AP差 pp | 质量线 |
|---|---:|---:|---:|---:|---|
| fresh_fp16 | 26.093546 | +0.000000 | +0.000000 | +0.000000 | 通过 |
| A | 25.753226 | -0.340320 | -0.293287 | -0.620329 | 通过 |
| B | 25.707712 | -0.385833 | -0.278195 | -0.761557 | 通过 |

新FP16相对旧FP16 AP差-0.002835pp，通过原0.1pp等价线；A/B沿用AP损失≤0.5pp、AP50≤1pp、每类AP≤2pp。B相对新FP16的test-dev AP余量为0.114167pp。AP恢复与计算代价仍分开记账：A/B原生INT8 MAC为85.475166%/90.583635%，FP16为14.239764%/9.131294%，另0.285071%未知/混合，未因本次测试改变。

| 类别 | 新FP16 AP % | A差 pp | B差 pp |
|---|---:|---:|---:|
| pedestrian | 16.206554 | -0.344770 | -0.366472 |
| people | 7.703236 | -0.168369 | -0.221598 |
| bicycle | 5.964601 | -0.014629 | -0.050290 |
| car | 49.368312 | -0.545562 | -0.561947 |
| van | 22.563594 | -0.091655 | +0.012027 |
| truck | 30.953893 | -0.575810 | -0.761557 |
| tricycle | 13.572627 | -0.620329 | -0.224032 |
| awning-tricycle | 10.987445 | -0.468183 | -0.357375 |
| bus | 41.451944 | -0.155355 | -0.606723 |
| motor | 16.831733 | -0.479857 | -0.454810 |

三版全部图片/GT、源码和实际Engine身份已核对。精度通过允许推进B长测；原生PT全量和MATLAB运行时对照仍未完成，不宣称最终部署验收。小型[本轮JSON](results/modelopt-heldout-stability-2026-10-24.json)与原始`outputs/modelopt_acceptance_20261024_v1/`保留全部身份和日志。

本次冻结质量确认和有界持续运行现已分别通过；完整时延、温度/功耗/频率与RSS见[性能文档](performance-optimization.md#b持续运行与历史计时根因调查2026-10-24)。历史85条原因仍未知，不把新记录零失败作为旧计时修复；PT全量、MATLAB与最终视频部署范围保持待办。

## 待完成的精度工作

先固定实际 best.pt 融合推理路径、数据、预处理和外部 NMS，建立原生 PyTorch 全量参照，再与 FP16 比较 mAP50、mAP50–95、Precision/Recall、逐类 AP、框/分数偏差及小目标/密集目标样例。完成前不声称 FP16 已相对原生 PyTorch 无明显损失。

FP16 关键基线与一次逐层 Profile 已于 2026-10-22 [审计通过](performance-optimization.md#fp16-独立测速与逐层结果2026-10-22)，满足首版 INT8 PTQ 对照的前提；本次 val 的 INT8 实测与失败结论见上一节，不必先完成全部 FP16 优化。DET-train 固定代表性校准清单、哈希和随机种子，校准与诊断/最终评价隔离；按当前 Jetson/TRT 实际版本确认支持方式。原生 PT 参照可提前或在此过程中补齐；未完成时首版 INT8 先相对已有 FP16/FP32 比较，不能宣称已相对原始 best.pt 完成最终质量验收。

INT8 实验前单独约定 AP、逐类变化与场景检查线，历史 FP16 的 0.1 个百分点不自动沿用。使用相同输入/head/后处理比较 mAP50、mAP50–95、逐类 AP、框/分数及小目标/密集场景。掉点时先排除输入链路差异，再分析校准代表性、量化尺度和逐层输出误差，必要时让敏感计算保留 FP16；PTQ 仍难达标再研究 QAT。性能按[性能文档](performance-optimization.md#下一步与优化优先级)独立分析：最耗时层与最敏感层未必相同，不预设 INT8 必然更快。

2026-10-23 已选 ModelOpt 为新路线，先以 Entropy 和固定 256 图作为可验证起点；选择理由、代价与调整条件见[参数记录](performance-optimization.md#modelopt-路线与参数选择2026-10-23)。256 不是已证明的最佳数据量，Entropy 也不是本模型已验证的最优方法；覆盖、范围稳定性、逐层误差和 val 表现决定是否扩充校准或单独对比 Max。主机 GPU 执行校准与 Q/DQ 导出，只复用旧训练图片清单，不重用 ORT 的量化尺度；主机当前 OpenCV 5.0.0.93 与板端 4.11.0.86 不同，隔离工具环境应固定预处理版本并核对实际张量，不能直接认定旧 calibration.npy 合格。新批次已用固定 OpenCV 4.11.0.86 重建 256 图张量，四图输入均匹配冻结参照，并检查全部 val/test-dev 图片哈希不与所选 train 图重合；这仅是校准输入准备，不代表量化精度已通过。CPU 与 GPU EP 的数值不假定逐位一致，最终以 Jetson Engine 的输出和完整质量对照验收。ModelOpt/Autotune 的速度选择不代表质量通过，val 用于诊断和候选选择，test-dev 用作最终对照，不用于反复调尺度。

原始记录分别保留在 `outputs/official_quality_20261018_Gh5xmS/`、`outputs/trt_quality_20261019_v2/` 和 `outputs/trt_fp16_20261019/`，对应独立源码快照和质量证据不改写。

## 四路容量阶段的批量质量约束（2026-10-25）

新增batch2/4只调整专用形状常量和IO批维度，A/B权重、量化尺度及精度位置保持；这不代表新原生Engine可以继承batch1的AP。九份ONNX副本已完成静态审计和主机GPU输入/形状检查，主机A/B数值变化单独留证，原生完整val结果见本节下表。

原生验证按不同图片填充批成员，八图CUDA输入与冻结主机预处理逐值核对；context1/2额外对照缓冲与输出，六份新Engine分别完成548张val及共享NMS/官方源码Python移植计分。沿用FP16绝对AP差≤0.1pp、候选AP损失≤0.5pp/AP50≤1pp/每类AP≤2pp，不以吞吐抵消精度失败。新batch没有使用test-dev调参；原生PT全量及MATLAB parity仍待。见[阶段计划](results/four-stream-capacity-plan-2026-10-25.json)。

新增批量计分器已对旧FP16的548张冻结raw做离线回归：全部指标完全一致，548份预测文件逐字节一致。没有重新推理，也不构成新batch精度通过；证据在本批`quality_scorer_regression/review.json`，用于排除计分流程变化。


### 新batch原生val结果（2026-10-25）

18组八图的CUDA输入均与冻结主机预处理逐值一致；九份模型/batch的context1/2 raw逐值一致，同SHA batch1与旧完整导出的八图raw也逐值一致。batch1沿用已验收548图分数；六份batch2/4 Engine本轮均完成548图原生导出和共享计分。

| 模型 | batch1 AP % | batch2 AP % | batch4 AP % | 新批量结论 |
|---|---:|---:|---:|---|
| FP16 | 28.519154 | 28.380308 | 28.534703 | batch2相对batch1下降0.138846pp，超过0.1pp；batch4通过 |
| A | 28.075894 | 28.138917 | 28.114972 | batch2/4全部质量线通过 |
| B | 28.043877 | 28.067218 | 28.116036 | batch2/4全部质量线通过 |

A/B同时对当前batch1 FP16和各自同batch FP16检查AP损失≤0.5pp、AP50≤1pp、每类AP≤2pp，均通过。B batch4相对同batch FP16的AP损失0.418667pp，余量0.081333pp；这份val上B/A batch4 AP差仅0.001065pp，不表示统计显著优劣。新增batch没有做test-dev或原生PT/MATLAB最终对照。

不同batch的raw存在明显差异，而同Engine不同context无差异。主机FP32图派生检查近似等价，原生batch2 FP16仍越过精度线，说明不能把所有新批量变化都归因于ModelOpt量化，具体算子/数值原因仍未定位。FP16 batch2在后续容量矩阵仅作诊断，不能因速度高而进入推荐。精度门槛绑定实际Engine、最终独立测器、源文件和原始清单，见本批`quality_gate.json`与`quality_summary.json`。

本轮36轮容量数据已采集，但921条计时异常使整批计时审计未通过；这不改变以上绑定Engine的精度结论。后续3600条私有计时诊断未复现瞬态，也不提供新的AP或速度验收。没有为速度放宽质量线，新batch的test-dev仍待。见[性能结果与边界](results/four-stream-model-capacity-2026-10-25.json)。
