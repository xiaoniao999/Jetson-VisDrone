# 模型、数据与评测契约

## 1. 外部资产与来源

默认资产根目录是仓库同级 `visdrone-assets/`，可通过 `VISDRONE_ASSETS` 指定。原始数据、标注、权重与第三方代码保存在资产目录，导出模型和实验结果写入项目的 `models/` 与 `outputs/`。

- 模型仓库：`dronefreak/visdrone-yolo26x`。
- revision：`2daccb9375d2fce7d176f2555b7bef18ad93eac3`。
- 文件：`models/yolo26x-visdrone/best.pt`。
- SHA256：`0292dfafe94d08ba9db9cecbef482f1c0dc156e1575284cd2ba6f28547723936`。

上游文件清单见资产包的 `metadata/model-info.json`；数据来源、镜像与下载状态见 `metadata/dataset-sources.json` 和 `metadata/download-status.json`。原始入口是 [VisDrone 官方仓库](https://github.com/VisDrone/VisDrone-Dataset)，模型来源是 [模型仓库](https://huggingface.co/dronefreak/visdrone-yolo26x)。

`tools/inspect_visdrone_assets.py` 扫描文件数量、核对权重哈希并报告未完成的 `.part`。完整性检查与部署验收分别记录；DET 基线和 VID-val 实验可使用已下载的对应划分。

## 2. 类别映射

模型索引从 **0** 开始；VisDrone 原始标注类别从 **1** 开始。

| 模型索引 | 原标注类别 | 类名 |
| --- | --- | --- |
| 0 | 1 | pedestrian |
| 1 | 2 | people |
| 2 | 3 | bicycle |
| 3 | 4 | car |
| 4 | 5 | van |
| 5 | 6 | truck |
| 6 | 7 | tricycle |
| 7 | 8 | awning-tricycle |
| 8 | 9 | bus |
| 9 | 10 | motor |
| 10 | 11 | others（非官方十类目标） |

选定权重的 `model.names` 和 Detect head 均为 11 类，包含 `others`；模型卡列出 10 个目标类。运行时保留完整 11 类输出，官方十类任务的评测按协议处理 `others`。原标注类别 0 表示忽略区域，不参与模型类别索引。

DET 标注还包含 score/有效性、遮挡与截断字段。VID 使用不同的记录格式，需单独解析。评测按所选协议处理忽略区域与有效标注。

## 3. 部署契约

- 输入：`images`、FP32、NCHW `1×3×640×640`。
- 预处理：BGR8 → 居中 letterbox（114 填充，ties-to-even resize）→ RGB CHW → `/255`。
- 输出：`output0`、FP32、`1×15×8400`；前 4 通道是输入坐标系 xywh，后 11 通道是类别分数。
- 后处理：每候选选择最高分数类别，执行 class-aware NMS 与坐标还原。部署回归和性能测试固定 conf `0.25`、IoU `0.7`、max_det `300`；完整精度评测另行配置候选筛选参数。
- Runtime 接受固定 FP32 I/O。内部层精度与 I/O 类型分别管理；I/O 类型变化时同步调整缓冲契约。

检测入口接受上述 raw 输出布局，遇到 `1×300×6` 等 NMS-free 布局时返回契约错误。导出器固定 `ultralytics==8.4.163`：该版本以 `nms=None` 选择 raw one-to-many，`nms=False` 选择可用的 NMS-free head。导出后核对 shape、dtype 和 names metadata；升级依赖时重新验证导出参数的语义。

raw one-to-many 与 one-to-one/NMS-free 分支具有不同的推理语义，质量结果按检测 head 和评测配置分别记录。NMS-free 分支的支持需要对应 decoder；模型卡分数作为上游资料引用。

固定 checkpoint 的加载结果为 `nc=11`、`end2end=False`，参数量为 58,833,978。导出图结构、元数据与质量测试共同用于验证部署配置。

## 4. 数据角色与质量评测

- DET-train：后续代表性校准抽样，固定清单、哈希与随机种子。
- DET-val：部署冒烟、调试与敏感度诊断。
- DET-test-dev：有公开 GT，可作为固定最终对照。社区权重的训练/调参数据使用范围以发布者披露信息为限，评测报告记录这一来源限制。
- DET/VID-test-challenge：缺少完整公开 GT，用于推理输出和系统负载测试。
- VID：连续帧序列，用于视频负载；质量评测单独进行。

四图 bundle 包含一张 DET-val 场景、横/竖奇数尺寸派生图和空白图，用于预处理与部署回归。完整质量评测使用单独的数据清单，并与校准、诊断数据隔离。

完整精度工具保留原始标注，并标明采用官方 DET、Ultralytics/COCO-style 或明确命名的诊断协议及其差异。量化质量评测使用适当的低置信度候选设置，检查 max_det 截断，并分别报告各协议的指标。

当前 `tools/evaluate_visdrone.py` 与 `tools/score_visdrone_official.py` 使用 `visdrone-det-toolkit-0054457-python-port`，移植固定官方源码，保留重复 evalClass 权重、全部 GT 召回分母以及检测文件原行序预算。原 `visdrone-det-python-macro-v1` 仅保留为历史诊断记录，不再作为主精度基线。移植已通过独立逐行 Python 参考与边界测试，尚未完成 MATLAB 运行时数值对照。配置、版本与验证范围见 [完整质量评测](quality-evaluation.md)。
