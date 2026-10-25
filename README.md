# Jetson-VisDrone · VisDrone YOLO on Jetson

基于 VisDrone2019 与 YOLO26x，在 NVIDIA Jetson 上实现目标检测，记录从 Python 到 C++、CUDA、FP16 的工程过程。分析覆盖检测精度、延迟、内存、利用率、温度与实际功耗。

## 从这五份文档开始

| 文档 | 内容 | 适合什么时候读 |
|---|---|---|
| 本文件 | 项目目标、状态与阅读入口 | 先看全貌 |
| [开发与部署](docs/development.md) | 环境、编译、运行命令、故障恢复 | 准备或运行项目 |
| [模型分析](docs/model-analysis.md) | PT → FP32 ONNX → TRT FP32 → mixed FP16；每步结构、变化、验证与下一步 | 理解转换过程与优化依据 |
| **[性能优化全过程](docs/performance-optimization.md)** | **问题 → 分析 → 措施 → 验证；时间、内存、温度、功耗** | **理解每一步优化以及下一步依据** |
| [精度与正确性验证](docs/accuracy-validation.md) | 输入回归、官方源码评测、ONNX/FP32/FP16 对比 | 判断实现和精度是否可靠 |

日常只维护以上五份主文档。后续实验追加到对应主文档，结果数据写入 `docs/results/` 或本地 `outputs/`，不再为每个步骤新建说明文件；用户明确要求的专题研究放在 `docs/reports/`，主文档保留入口。

修改文档后可运行 `.venv/bin/python tools/check_project_docs.py`，检查主文档数量、本地链接与章节、命令语法和历史快照完整性；不会执行文档里的部署或测速命令。

## 当前进度（2026-10-24）

| 阶段 | 状态 |
|---|---|
| 资产与部署契约 | 固定权重、11 类、640×640、raw One-to-Many、FP32 I/O |
| C++ Runtime 与图片推理 | RAII、缓冲复用、CPU/CUDA 预处理及四图回归已实现并验收 |
| 完整质量基线 | ONNX CPU、TensorRT FP32、mixed FP16 的 val/test-dev 对比完成 |
| 四阶段性能比较 | 同一批次 Python → C++/TensorRT → CUDA 预处理 → mixed FP16 实测完成 |
| 模型分析与基线补全 | 实际权重/ONNX/Inspector 分析完成；历史 FP16 利用率和共享 RAM 已补全 |
| FP16 独立基线与逐层分析 | 三轮共 1200 次纯推理、一次独立 Profile、资源和进程 RSS 已采集并通过副本独立审计 |
| 敏感度基础 | [量化误差传播分析](docs/reports/quantization-error-propagation-2026-10-23.md)完成首轮17个主机val对照与2个原生val对照，定位回归激活误差，并继续条件敏感度研究 |
| 最新INT8对照 | 当前原生A/B完整val通过全部精度线，AP28.075894%/28.043877%，明确INT8格式MAC占比85.48%/90.58%。四版同轮纯推理、图片请求和独立Profile已审计，A/B满足当前短测目标；优先B继续验收，保留A作精度余量参照。见[本轮JSON](docs/results/modelopt-application-acceptance-2026-10-24.json)与[完整性能及资源条件](docs/performance-optimization.md) |
| 待完成 | 原始 best.pt 全量 AP、MATLAB 运行时对照、历史85条根因、视频真实负载及最终部署 |
| 后续阶段 | FP16 关键基线与一次逐层 Profile 审计通过后开展首版 INT8 PTQ 对照，再按精度和性能结果选择优化，随后视频与多路部署 |

首版 ModelOpt INT8、敏感度与条件回退研究已完成。2026-10-24 用户确认推进当前 Jetson 应用验收：排查旧计时异常和兼容性警告，同一量化图在当前环境建立独立原生副本；新 FP16、A、B 已通过完整 val，四版同轮纯推理/图片请求和独立Profile已审计。A/B通过当前短测目标，优先B继续验收，保留A精度余量参照。[本轮证据](docs/results/modelopt-application-acceptance-2026-10-24.json)记录状态，历史 85 条计时异常原因仍未定位。性能数字及完整资源条件集中在[性能文档](docs/performance-optimization.md)，精度集中在[精度文档](docs/accuracy-validation.md)。原生 best.pt 全量参照与MATLAB parity继续补齐；冻结test-dev的新结果见下段。

2026-10-23 的路线选择与参数理由见[ModelOpt 与 Jetson 的选择记录](docs/performance-optimization.md#modelopt-路线与参数选择2026-10-23)。已有 ONNX Runtime MinMax/QDQ 主机准备仅作历史证据，本次已使用 ModelOpt 独立量化；不将旧产物改名当作 ModelOpt 结果。

2026-10-24 最新：冻结三版1610张test-dev对照全部通过；B已连续32.88分钟、52,112条请求，前后FP16对照与有界稳定性检查通过。历史85条根因仍未知、没有生产修复，不能称最终部署通过。见[新阶段JSON](docs/results/modelopt-heldout-stability-2026-10-24.json)和[精度逐类对照](docs/accuracy-validation.md#冻结候选的-test-dev-对照2026-10-24)。

## 资产和目录

固定模型来自 [dronefreak/visdrone-yolo26x](https://huggingface.co/dronefreak/visdrone-yolo26x)，revision `2daccb9375d2fce7d176f2555b7bef18ad93eac3`。数据入口为 [VisDrone 官方仓库](https://github.com/VisDrone/VisDrone-Dataset)，配套参考代码为 [VisDrone Toolkit](https://github.com/dronefreak/VisDrone-dataset-python-toolkit)。权重身份、类别和数据角色见[模型文档](docs/model-analysis.md)。

```text
include/jetson_visdrone/  Runtime 公共接口
runtime/                 TensorRT 与缓冲所有权实现
src/                     图片入口、CPU/CUDA 预处理、后处理
tools/                   验证、测速、同步和分析工具
tests/                   主机契约与模拟工作流检查
docs/                    四份主题主文档
docs/results/            小型 JSON 结果和图表
docs/archive/            整理前的文档原样快照与哈希清单
models/、outputs/        本地模型与实验结果（Git 忽略）
../visdrone-assets/      外部数据、权重和参考代码
```

模型、数据、Engine、raw 输出及大日志保留在本地。阶段通过且文档、工具和小型结果核对完成后，再向 GitHub 提交这些可复现内容；不上传大资产。

## 历史与许可

[整理前的文档快照](docs/archive/2026-10-21/README.md)用于追溯过去的操作与当时状态，日常使用上表的主文档。[快照清单](docs/archive/2026-10-21/manifest.json)保存原文件哈希；旧文档中的“下一步”可能已经完成。历史 JSON 保留当时状态，新旧批次分别引用，不覆盖原始证据。

[第三方许可](THIRD_PARTY.md)独立保留。

## 四路720p实时检测目标（2026-10-25）

用户已确认以自研C++ TensorRT Runtime为主线、DeepStream为工程参考和对照。负载固定四路本地H.264、1280×720、每路24 FPS，模型输入640×640；模拟实时延迟从帧计划释放到检测结果可用。基础线为总96 FPS、每路24 FPS、Mean≤150ms/P95≤200ms/P99≤300ms、零丢帧及1小时；优秀目标为≥115 FPS独立容量、Mean≤100ms/P95≤150ms/P99≤200ms及24小时。容量与实时验收分别报告。

当前已授权执行第一阶段：FP16/A/B的batch1/2/4与context1/2容量及瓶颈分析，暂不启动视频实现和1小时/24小时验收。现有batch1 Engine复用，六份新批量Engine在独立目录原生构建，六份新Engine的输入/完整val复验已完成，A/B新批量与FP16 batch4通过，FP16 batch2仅作诊断；36轮容量、9份Profile和2份Nsight已取回；最快精度合格配置的设备驻留容量约48.17图/秒，低于96。整批出现921条计时区间异常，状态为待复核；后续3600条短探针未复现，尚未解决根因。详见[结果与完整资源](docs/results/four-stream-model-capacity-2026-10-25.json)。详情见[第一阶段参数与状态](docs/results/four-stream-capacity-plan-2026-10-25.json)和性能主文档。
