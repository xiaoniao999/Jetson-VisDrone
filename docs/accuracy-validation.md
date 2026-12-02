# 精度与正确性验证

## 评测协议

使用 VisDrone DET Toolkit 的 Python 移植版 `visdrone-det-toolkit-0054457-python-port`，对应上游提交 `005445782213e20cb91bc50a597db3dd949e749a`。移植版通过了独立 Python 参考实现对照和边界测试，尚缺 MATLAB 运行时交叉验证。[计分实现](../tools/visdrone_official_metrics.py) · [协议测试](../tests/visdrone_official_metrics_test.py)

- **数据**。DET-val 共 548 张，DET-test-dev 共 1,610 张，各轮记录图片、标注、预测及模型的哈希。
- **预测**。640 输入，One-to-Many 检测头输出 11 类。精度评测使用 conf 0.001、class-aware NMS、IoU 0.7，每张最多保留 8,400 个候选。速度测试另用 conf 0.25、max_det 300。
- **计分**。AP50–95 使用 IoU 0.50 到 0.95，步长 0.05。类别 1–10 参与评分，类别 11 仍占用检测行数预算。忽略区域、分数为零的 GT、`evalClass` 的重复项权重、检测行的原始顺序均按固定版本的实现处理。

## 检测精度

表内数值均为 AP50–95（%）。“—”表示该引擎在对应划分没有列出实测值。

| 模型 | Batch | DET-val | DET-test-dev | 数据 |
|---|---:|---:|---:|---|
| ONNX FP32 | 1 | 28.511637 | 26.101467 | [计分记录](results/official-quality-2026-10-18.json) |
| TensorRT FP32 | 1 | 28.511697 | 26.101465 | [计分记录](results/tensorrt-fp32-quality-2026-10-19.json) |
| TensorRT mixed FP16 | 1 | 28.507261 | 26.096381 | [计分记录](results/tensorrt-fp16-quality-2026-10-19.json) |
| TensorRT mixed FP16 | 4 | 28.534703 | — | [多 batch 对照](results/four-stream-model-capacity-2026-10-25.json) |
| 选定基线 `m8_m2unary_l5` | 4 | 28.120879 | — | [基线计分](results/modelopt-next60-user-selected-reference-2026-10-31.json) |
| model.14 融合 | 4 | 28.129947 | — | [model.14](results/modelopt-m14-20261106.json) |
| attention 融合 | 4 | 28.120879 | — | [attention](results/modelopt-attention-20261106.json) |
| 默认 INT8 A | 4 | 21.317413 | — | [默认 INT8](results/modelopt-default-int8-b4-quality-20261109.json) |

选定基线与 attention 的 AP50 也同为 48.089781%。V018 使用的默认 INT8 A 明显低于基线，V019 换用已通过质量门槛的 attention 引擎。

## 工程质量门槛

部署时以相同 batch 的参照模型比较。pp 为百分点。

| 比较 | 门槛与结论 |
|---|---|
| 早期 ONNX↔TRT FP32↔mixed FP16 | AP50–95 绝对差 ≤0.1 个百分点；对应完整两划分比较通过 |
| 混合 INT8 候选相对原 FP16 | AP 下降 ≤0.5 pp、AP50 下降 ≤1 pp、逐类 AP 下降 ≤2 pp；按相应 B1/B4 参照分别比较 |
| attention 相对 model.14 | AP 差 −0.009068 pp；原整体与逐类门槛通过，INT8 MAC 覆盖保持 |

B4 与 B1 的 FP16 基准也有差异，复核时按 batch 和 Engine SHA256 匹配结果。

## 接入与回归

四图回归在固定输入和引擎、conf 0.25、IoU 0.7、max_det 300 时依次得到 **99、95、12、0** 个检测框。局部融合用原生子图核对输出，Graph/enqueue 在同一引擎上比对原始张量，视频接入还需核对路号、批槽映射、NMS 和每帧终态。

V019 及其后的 attention 视频实验沿用该引擎的 DET-val 计分。D005 的 VIC 与自研 OpenCV 预处理产生不同的输入像素，D006 对齐了输入契约。两轮实验均未重新评测视频 AP。[D005 记录](results/video-deepstream-attention-2026-11-09.json) · [D006 输入核对](reports/video-deepstream-hardware-comparison.md)

## 已有预测的离线重计分

需要本地完整预测目录（`run.json`、`images.jsonl`、`predictions/`、`COMPLETE.txt`）与原图片/GT。在仓库根目录运行，输出指定一个新目录。

```bash
.venv/bin/python tools/score_visdrone_official.py \
  --source-run /path/to/completed-predictions \
  --output outputs/new-official-score \
  --assets /path/to/visdrone-assets \
  --toolkit /path/to/pinned-official-toolkit
```

TensorRT 原始输出可在对应实验的源码快照下重新计分。使用完整导出目录（含作业清单、引擎记录、完成标记和逐图张量）、对应图片与标注，以及固定版本的 DET Toolkit。评分程序会核对作业记录的源文件列表与 SHA-256。

```bash
.venv/bin/python tools/score_trt_quality.py \
  --export /path/to/completed-raw-export \
  --output outputs/new-trt-score
```

重新计分需要逐图预测或原始输出。仓库提供指标摘要，图片和逐图输出保存在实验机器上。`JOB_READY`、`EXPORT_COMPLETE`、`COMPLETE` 分别表示准备、导出、计分完成。验收记录绑定引擎、执行程序、源码、输入和设备。

原生 `best.pt` 的全量检测精度、MATLAB 运行时一致性和视频采样对短暂目标的漏检影响尚待测量。[量化误差分析](reports/quantization-error-propagation-2026-10-23.md)

## 从头准备一组 TensorRT 精度对照

在主机上先用 ONNX 跑两个完整数据划分，再由相同版本的源码冻结作业清单。图片、标注和 Toolkit 的目录结构见[开发与运行](development.md)。

```bash
batch=fp16-quality-run
for split in val test-dev; do
  .venv/bin/python tools/evaluate_visdrone.py --split "$split" --output "outputs/$batch/reference/$split"
  .venv/bin/python tools/trt_quality.py prepare --reference-export "outputs/$batch/reference/$split" \
    --output "outputs/$batch/jobs/$split"
done
```

在 Jetson 工程中放好相同 ONNX、`build-jetson/cuda_device_info`，并将两份原图分别放入 `outputs/$batch/images/val` 和 `outputs/$batch/images/test-dev`。在主机导出 `JETSON_HOST` 并设为板端的 SSH 登录地址。下面两步显式传入同一批次名和图片目录。

```bash
export JETSON_QUALITY_IMAGES_BATCH="$batch"
bash tools/run_trt_fp16_smoke.sh "$JETSON_HOST" "$batch"
bash tools/run_trt_quality_full.sh "$JETSON_HOST" "$batch"
```

第一步构建 mixed FP16 引擎，抽图检查输入并在主机生成两份验收记录。第二步确认记录后，在板端导出完整的 `outputs/$batch/exports/val_full` 和 `test-dev_full`。把完整目录取回主机，用上面的 `score_trt_quality.py` 分别计分。FP32 对照可用 [trt_quality.py](../tools/trt_quality.py) 的 `build --precision fp32` 建立，按相同流程验证，再用 [compare_visdrone_quality.py](../tools/compare_visdrone_quality.py) 比较同一数据划分。
