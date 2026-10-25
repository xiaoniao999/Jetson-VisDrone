# DET 全量质量基线：官方源码 Python 移植

## 当前主结果（2026-10-18）

主评测采用 `visdrone-det-toolkit-0054457-python-port`，固定 [VisDrone DET Toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit/tree/005445782213e20cb91bc50a597db3dd949e749a) 的源码行为，保留官方原文件不作修改。

可随仓库查看的结果与来源哈希见 [精度汇总 JSON](results/official-quality-2026-10-18.json)。完整本地记录位于 `outputs/official_quality_20261018_Gh5xmS/`（不上传原始预测和数据）：

| 划分 | 图片 | AP50–95 (%) | AP50 (%) | AP75 (%) | AR500 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| val | 548 | 28.512 | 48.421 | 28.245 | 38.419 |
| test-dev | 1610 | 26.101 | 43.765 | 26.964 | 35.683 |

**这是固定官方源码的 Python 移植结果。尚未实际运行 MATLAB 原程序数值对照，不标为已验证的 MATLAB 等价结果或官方平台认证成绩。** 上表使用 ONNX CPU 预测；对应的 TensorRT 质量对比见下述独立记录。

2026-10-19 已完成 [TensorRT 全量质量评测](tensorrt-quality.md)：受控 FP32 engine、CUDA 预处理与主机共享 NMS 下，val/test-dev 的 AP50–95 为 28.511697% / 26.101465%。两组与 ONNX CPU 基线均通过项目 0.1 个百分点的差异检查，结果与验证范围见 [FP32 基线报告](results/tensorrt-fp32-quality-2026-10-19.md)。

## 直接复用已有预测

已有本地预测导出时，在项目根目录执行，不加载模型、不重跑推理、不重做 NMS、不重排或改写预测。新克隆的仓库需先按下节完成推理导出：

```bash
score_dir=$(mktemp -d outputs/official_quality_$(date +%Y%m%d_%H%M%S).XXXXXX)
.venv/bin/python tools/score_visdrone_official.py \
  --source-run outputs/quality_baseline_20261018_K8qrSl/val \
  --output "$score_dir/val"
.venv/bin/python tools/score_visdrone_official.py \
  --source-run outputs/quality_baseline_20261018_K8qrSl/test-dev \
  --output "$score_dir/test-dev"
```

来源必须有完整 val/test-dev 的 `run.json`、`images.jsonl`、`predictions/*.txt` 和 `COMPLETE.txt`，且未命中保存上限。图像、GT、预测集合与数量严格匹配。`--assets` 可迁移数据根目录，但原图、GT 哈希及尺寸必须一致。

开始读取时建立每个预测文件的 SHA256，结束复核预测、GT、原图、清单、移植源码及九个官方源文件。旧导出没有逐预测的历史哈希，本次哈希保证计分期间输入固定，不倒推证明其自原推理结束以来从未改动。

## 新的完整推理与计分

`tools/evaluate_visdrone.py` 已默认采用同一官方源码移植：

```bash
quality_dir=$(mktemp -d outputs/quality_baseline_$(date +%Y%m%d_%H%M%S).XXXXXX)
.venv/bin/python tools/evaluate_visdrone.py --split val --output "$quality_dir/val"
.venv/bin/python tools/evaluate_visdrone.py --split test-dev --output "$quality_dir/test-dev"
```

默认要求完整 548/1610 张及一一对应 GT。`--limit 8` 仅生成 `SMOKE_COMPLETE.txt`，不作为完整基线。已有输出目录拒绝覆盖。

模型为 raw one-to-many、FP32 I/O、640 输入、全部十一类。默认 conf=0.001、class-aware NMS IoU=0.7、保存候选上限 8400、CPU 4 线程。NMS 前与 C++ 一致剔除非正宽高候选并计数，非有限值及非法分数仍失败。与四图部署验收 conf=0.25 分别记录。

## 源码对应与保留的官方行为

| 官方源码 | Python 对应 |
| --- | --- |
| dropObjectsInIgr / createIntImg | filter_ignored_regions / drop_objects_in_igr：联合像素 mask、MATLAB 半数远离零取整、1-based 积分查询，覆盖率 >=0.5 剔除 GT/DT |
| saveAnnoRes | save_anno_res；高层 evaluate 接收原始 GT score 并应用同样反转 |
| compOas / evalRes | comp_oas / eval_res：普通 GT 优先、ignore 用 IoD 多次吸收、同分稳定、同 IoU 选择最后 GT |
| VOCap / calcAccuracy | voc_ap / evaluate：VOC 积分、原行序预算、原类别权重和召回分母 |

- 保留重复 `evalClass`：按出现该类 GT 的图片数进入汇总，不自行改成十类等权。
- 保留 score=0 个体 GT 的召回分母，不自行排除。
- 保留每图原行序前 1/10/100/500 框预算，再筛类别、按分数匹配。others 占预算但不计十类指标。
- IoU 阈值按 MATLAB colon 双端生成 0.5:0.05:0.95；覆盖 0.80/0.90 的浮点边界，依据为 [MathWorks 对 colon 的说明](https://www.mathworks.com/matlabcentral/answers/53912-floating-point-accurarcy-and-colon)。
- 内部保留官方百分数矩阵，按重复类别索引及列主序平均，再转 JSON 的 0–1 值。
- 无该类 GT 的逐类值为 0；无任何评测类别时整体未定义，以 JSON null 表示 MATLAB NaN。

输入和完整性检查额外拒绝非法、缺失、截断导出；合法输入的计分行为不改动。

## 验证与输出

22 项移植测试包括手算边界、24 组随机多图全 AP/AR 及 40 组匹配参考对照，数组容差 1e-12。13 项重计分测试覆盖输入、哈希、拒绝覆盖、运行中变动，以及不导入 ONNX/ORT/Torch/Ultralytics 也能计分。完整主机回归通过。

独立参考 `tests/official_matlab_reference.py` 不导入生产评测代码；另以 5 张真实图像检查忽略区处理、完整 AP/AR 矩阵及七项汇总指标，均在 1e-12 容差内。它是 Python 逐行参考，不是 MATLAB 执行捕获的真值。`matlab_parity_verified=false` 如实记录未完成的原运行时验证。

输出包括 `run.json`、`images.jsonl`、`metrics.json`、`report.md`、`COMPLETE.txt`。JSON 保留完整 10×10 AP、10×10×4 AR 的 fraction/percent 数组、重复类别列表、类别出现次数和权重。

## 历史诊断记录

旧 `visdrone-det-python-macro-v1` 保留在 `outputs/quality_baseline_20261018_K8qrSl/`，仅作为原推理导出与历史辅助，不再作为主精度成绩。它的平均方式和 ignored GT 分母与官方源码不同。

本次逐类 AP 与旧值仅有浮点舍入量级差异，整体 AP 变化来自保留官方类别出现次数权重，并非更换或优化模型。社区权重的数据使用范围以发布者披露为限；模型卡分数按 head、输入、划分和协议分开记录。
