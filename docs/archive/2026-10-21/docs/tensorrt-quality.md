# Jetson TensorRT 全量质量评测

## 当前状态

2026-10-19：受控 FP32 engine 构建、两个划分各 8 图输入检查，以及完整 val 548 张/test-dev 1610 张质量对比均已通过。两组 8 图输入误差均为 0；全量 AP50–95 与 ONNX CPU 相差 +0.000060 / −0.000001 个百分点，低于项目设定的 0.1 个百分点检查线。完整结果及证据哈希见 [FP32 基线](results/tensorrt-fp32-quality-2026-10-19.md)。

`detect_images --export-raw` 复用现有 Executor 与 CPU/CUDA 预处理，跳过 C++ NMS 和标注图保存，导出原始 FP32 `[1,15,8400]` 与几何信息。主机使用 `evaluate_visdrone.py` 的同一个 decoder/NMS，再按固定官方源码 Python 移植计分。候选设置固定为 conf=0.001、NMS IoU=0.7、全部 11 类、保存上限 8400。

每图 raw 输出为 504000 字节；两个完整划分合计约 1.09 GB。8 图检查还保存实际输入张量，每图约 4.92 MB。运行前为图片、engine、原始输出和日志留出空间。

## 工具与完成标记

| 工具 | 运行位置 | 作用 |
| --- | --- | --- |
| `tools/trt_quality.py prepare` | 主机 | 从已有完整 ONNX 导出冻结图片顺序、原图/GT 哈希、模型与源码契约 |
| `tools/trt_quality.py build` | Jetson | 受控新建 engine，关联源 ONNX、设备、构建命令、日志与层信息 |
| `tools/trt_quality.py run` | Jetson | 8 图或全量 raw 导出；全量要求匹配的小样本通过记录 |
| `tools/score_trt_quality.py` | 主机 | 验证输入张量、共享 NMS、TXT 序列化后官方源码计分 |
| `tools/compare_visdrone_quality.py` | 主机 | 检查相同图像/GT/模型/参数，报告总体及逐类指标差值 |

`SMOKE_EXPORT_COMPLETE.txt` 仅代表 raw 小样本导出完成；主机数值检查与计分通过后才生成 `SMOKE_COMPLETE.txt` 和 `smoke_gate.json`。8 图优先覆盖全部原图尺寸，再补充分散位置的图片，并保持原文件顺序；固定数据中可覆盖 val 的 3 种及 test-dev 的 6 种尺寸。全量导出检查该 gate 的 job、源码、engine、程序哈希及预处理后端；任一变化均须重新小样本验证。输入张量使用已有部署验收的一灰度级容差。

全量导出只生成 `EXPORT_COMPLETE.txt`；完成主机计分后才生成 `COMPLETE.txt`。对比单独生成 `COMPARISON_COMPLETE.txt`，没有指定精度容差时仅表示比较完成，不推断精度已验收。可显式增加 `--max-ap-delta-pp 0.1` 检查绝对 AP 差不超过 0.1 个百分点；超限保存报告、生成 `REVIEW_REQUIRED.txt` 并返回 2。

输出目录拒绝覆盖。板端 build/run 仅依赖 Python 标准库，主机计分使用现有 NumPy、OpenCV、PyTorch、Ultralytics 环境。数据和原始结果均在 Git 忽略的 `outputs/` 中。

## 1. 主机准备 job 和同步文件

下面示例批次名为 `trt_quality_20261019_v2`；在主机和板端使用同一个名称。已有本地 job 时直接使用，不重复执行 prepare。后续源码有变化时，新建批次并重新 prepare、构建和检查。

```bash
cd /home/zls/workspace/Jetson-VisDrone
quality_batch=trt_quality_20261019_v2
for quality_split in val test-dev; do
  .venv/bin/python tools/trt_quality.py prepare \
    --reference-export "outputs/quality_baseline_20261018_K8qrSl/$quality_split" \
    --output "outputs/$quality_batch/jobs/$quality_split"
done

bash tools/sync_jetson.sh push zhang@192.168.50.2
ssh zhang@192.168.50.2 "mkdir -p /home/zhang/Jetson-VisDrone/outputs/$quality_batch/jobs /home/zhang/Jetson-VisDrone/outputs/$quality_batch/images/val /home/zhang/Jetson-VisDrone/outputs/$quality_batch/images/test-dev /home/zhang/Jetson-VisDrone/outputs/$quality_batch/gates"
rsync -av "outputs/$quality_batch/jobs/" \
  "zhang@192.168.50.2:/home/zhang/Jetson-VisDrone/outputs/$quality_batch/jobs/"
for quality_split in val test-dev; do
  rsync -av --files-from="outputs/$quality_batch/jobs/$quality_split/images.txt" \
    "/home/zls/workspace/visdrone-assets/data/DET/VisDrone2019-DET-$quality_split/images/" \
    "zhang@192.168.50.2:/home/zhang/Jetson-VisDrone/outputs/$quality_batch/images/$quality_split/"
done
```

只需同步选定图像，GT 留在主机。全新克隆需先根据 [完整质量评测](quality-evaluation.md) 完成 ONNX 导出，替换示例 reference-export 路径；对比时使用同一导出的官方源码重计分结果。

## 2. 板端编译与受控 engine 构建

```bash
cd /home/zhang/Jetson-VisDrone
quality_batch=trt_quality_20261019_v2
cmake -S . -B build-probe-quality -DCMAKE_BUILD_TYPE=Release
cmake --build build-probe-quality --target cuda_device_info -j2
quality_arch=$(build-probe-quality/cuda_device_info | python3 -c 'import json,sys; print(json.load(sys.stdin)["cuda_architecture"])')
cmake -S . -B build-jetson -DCMAKE_BUILD_TYPE=Release \
  -DJETSON_VISDRONE_REQUIRE_DETECT=ON -DJETSON_VISDRONE_CUDA_PREPROCESS=ON \
  -DCMAKE_CUDA_ARCHITECTURES:STRING="$quality_arch"
cmake --build build-jetson --target detect_images cuda_device_info -j2

python3 tools/trt_quality.py build \
  --job "outputs/$quality_batch/jobs/val/job.json" \
  --onnx models/visdrone-yolo26x.onnx \
  --trtexec /usr/src/tensorrt/bin/trtexec \
  --output "outputs/$quality_batch/engine"
```

将 `--trtexec` 替换为目标机实际安装路径。工具以源 ONNX 哈希校验输入，使用 `--noTF32 --profilingVerbosity=detailed --skipInference --exportLayerInfo=...`，保存命令、日志、trtexec/engine 哈希、设备与层数据。参数依据见 [NVIDIA trtexec 文档](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html) 与 [官方源码](https://github.com/NVIDIA/TensorRT/blob/main/samples/trtexec/trtexec.cpp)。

基线采用新建、可追溯的 FP32 I/O、禁用 TF32 构建，原性能实验仍对应其原 engine。实际运行时 Executor 再检查固定 shape、FP32 I/O 与设备张量格式。层信息报告 tensor datatype/format 及显式 precision 字段；它不能证明每条融合指令或累加器的精度，不据此宣称所有内部运算均为 FP32。

## 3. 板端导出每划分 8 图

```bash
for quality_split in val test-dev; do
  python3 tools/trt_quality.py run \
    --job "outputs/$quality_batch/jobs/$quality_split/job.json" \
    --images "outputs/$quality_batch/images/$quality_split" \
    --engine-record "outputs/$quality_batch/engine/engine.json" \
    --preprocess cuda --limit 8 \
    --output "outputs/$quality_batch/exports/${quality_split}_smoke"
done
```

## 4. 主机检查输入张量并生成 gate

在主机设置相同的 `quality_batch`，取回导出目录：

```bash
quality_batch=trt_quality_20261019_v2
mkdir -p "outputs/$quality_batch/pulled"
rsync -av "zhang@192.168.50.2:/home/zhang/Jetson-VisDrone/outputs/$quality_batch/exports/" \
  "outputs/$quality_batch/pulled/"
for quality_split in val test-dev; do
  .venv/bin/python tools/score_trt_quality.py \
    --export "outputs/$quality_batch/pulled/${quality_split}_smoke" \
    --output "outputs/$quality_batch/scores/${quality_split}_smoke"
done
```

若有原图/GT、raw/input、模型、源码、顺序或几何差异，工具停止且不生成 gate。8 图成绩只用于检查流程，不能写成全量精度。

## 5. 板端全量导出，再由主机计分和比较

在主机运行完整导出脚本，自动检查小样本通过记录、上传两个 gate，再依次启动板端 val/test-dev 全量导出：

```bash
bash tools/run_trt_quality_full.sh zhang@192.168.50.2 trt_quality_20261019_v2
```

脚本显示 `[1/4]` 至 `[4/4]` 的阶段进度，通常只需认证一次，SSH 与 rsync 共用本次脚本独立创建的连接。连接启用 30 秒保活；子命令不会在连接失效后反复询问密码或自动重启推理任务。

默认拒绝已有的全量输出目录。若 val 已完成、连接在 test-dev 前断开，可在主机续跑：

```bash
bash tools/run_trt_quality_full.sh --resume zhang@192.168.50.2 trt_quality_20261019_v2
```

续跑仅跳过有 `EXPORT_COMPLETE.txt` 的划分，之后取回计分时仍会检查完整性；未完成的目录保留并停止，需先确认日志和进程状态。SSH 执行命令使用 `-n`，避免读取调用方粘贴脚本的后续内容；rsync 保留其正常传输协议，不给 rsync 的 SSH 通道加 `-n`。这些编排修复不修改模型、engine、job 或推理源码，不需要重新构建和小样本验收。

主机执行：

```bash
rsync -av "zhang@192.168.50.2:/home/zhang/Jetson-VisDrone/outputs/$quality_batch/exports/" \
  "outputs/$quality_batch/pulled/"
for quality_split in val test-dev; do
  .venv/bin/python tools/score_trt_quality.py \
    --export "outputs/$quality_batch/pulled/${quality_split}_full" \
    --output "outputs/$quality_batch/scores/${quality_split}_full"
  .venv/bin/python tools/compare_visdrone_quality.py \
    --reference "outputs/official_quality_20261018_Gh5xmS/$quality_split" \
    --candidate "outputs/$quality_batch/scores/${quality_split}_full" \
    --output "outputs/$quality_batch/comparison/$quality_split"
done
```

查看 `comparison/val/report.md` 和 `comparison/test-dev/report.md`：AP/AP50/AP75/AR 的总体及逐类差值以百分点表示。若存在明显差异，先检查输入、构建层信息、raw 分布及阈值附近候选，再决定是否进入 FP16。

## 本地验证范围

19 项新增流程测试使用显式模拟的 TensorRT 构建器和推理程序，覆盖 smoke/full 标记、尺寸覆盖与样本顺序、输入数值、原始输出哈希、设备/架构、源码、候选协议、覆盖拒绝和对比容差。C++ 独立测试检查 raw 序列化字节、几何信息及非有限值拒绝，参数测试检查 raw/benchmark/repeat 冲突。

另外使用真实 ONNX CPU、val/test-dev 各 8 张图检查 raw 保存/读取、几何、共享 NMS 和序列化预测，与原导出逐字节一致，完整子集 AP/AR 矩阵相同。它是主机数值回归，不是 TensorRT 执行证据。完整主机回归通过后，仍需实际 Jetson 编译、8 图检查和全量评测。

本地验证状态与证据哈希见 [工具准备记录](results/trt-quality-tools-2026-10-19.json)。真实 ONNX 回归可在主机重放，输出路径须为新目录：

```bash
.venv/bin/python tests/trt_quality_onnx_roundtrip.py \
  --reference-export outputs/quality_baseline_20261018_K8qrSl/val \
  --reference-export outputs/quality_baseline_20261018_K8qrSl/test-dev \
  --output outputs/trt_quality_roundtrip_recheck
```

官方源码 Python 移植的 MATLAB 运行时对拍仍未完成；本流程沿用同一协议与明确的验证边界。
