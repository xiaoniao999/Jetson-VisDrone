# TensorRT FP16 精度与性能对照

当前状态：FP16 全量质量已通过，val/test-dev 的 AP50–95 为 **28.507261% / 26.096381%**，相对 FP32 为 **−0.004436 / −0.005084 个百分点**，均符合本次 0.1 个百分点工程检查线。统一 16 图八轮测速也已完成：FP16 平均 **53.485 ms、18.692 请求/秒**，平均 CPU/GPU 温度 **55.987/59.066°C**、平均板级功耗 **15.378 W**；逐轮范围和频率见[四阶段正式报告](results/optimization-four-stage-2026-10-19.md)。[质量结果](results/tensorrt-fp16-quality-2026-10-19.md)和[三阶段历史基线](results/optimization-benchmark-2026-10-19.md)分别保留。

## 已完成：构建、小样本与全量质量流程

以下保留本次历史复现命令，串联下文前两步，任一步失败即停止。当前批次已完成，不重复执行；新实验应另选未占用批次并准备匹配的任务。板端复用已有全量图片，主机负责共享 NMS、官方 DET 源码 Python 移植计分和质量对比。

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  quality_batch=trt_fp16_20261019

  bash tools/run_trt_fp16_smoke.sh zhang@192.168.50.2 "$quality_batch"

  JETSON_QUALITY_IMAGES_BATCH=trt_quality_20261019_v2 \
    bash tools/run_trt_quality_full.sh zhang@192.168.50.2 "$quality_batch"

  rsync -av --no-owner --no-group \
    "zhang@192.168.50.2:/home/zhang/Jetson-VisDrone/outputs/$quality_batch/exports/" \
    "outputs/$quality_batch/pulled/"

  for quality_split in val test-dev; do
    .venv/bin/python tools/score_trt_quality.py \
      --export "outputs/$quality_batch/pulled/${quality_split}_full" \
      --output "outputs/$quality_batch/scores/${quality_split}_full"
  done

  .venv/bin/python tools/precision_benchmark.py prepare \
    --fp32-scores outputs/trt_quality_20261019_v2/scores \
    --fp16-scores "outputs/$quality_batch/scores" \
    --max-ap-delta-pp 0.1 \
    --output "outputs/$quality_batch/performance_gate"

  test -f "outputs/$quality_batch/performance_gate/quality_gate.json"
  cat "outputs/$quality_batch/performance_gate/val/report.md"
  cat "outputs/$quality_batch/performance_gate/test-dev/report.md"
  printf 'PASS: FP16 smoke, full scoring and both quality comparisons completed.\n'
)
```

成功时先看到两组各 8 图 smoke 完成，再看到 val 548 张、test-dev 1610 张的 full export 和计分完成，最后打印两份比较报告及 `PASS: FP16 smoke, full scoring and both quality comparisons completed.`。`performance_gate/quality_gate.json` 仅在两个划分均通过时生成。AP50–95 绝对差值检查线为 **0.1 个百分点**，是项目工程阈值。FP16 完整质量通过前，不能生成 D 阶段成绩。

构建期间完整日志写在板端 `outputs/trt_fp16_20261019/engine/build.log`；导出期间看 `exports/{val,test-dev}_full/runner.log`。主终端可能暂时没有逐图输出。全量 raw 输出约 1.1 GB，取回时会显示 rsync 进度；无需保持另一个推理任务运行。若失败，保留输出和报错，不重复执行整个块或删除目录；后续按已有完成状态恢复。

本块完成后，下一次性能实验使用[统一四阶段工具](optimization-benchmark.md)，重新测量 A→B→C→D→D→C→B→A 的固定 16 图负载，避免把旧 ABC 成绩与另一次 D 测量拼接。下文第三步另保留四图 FP32/FP16 ABBA 的专项对照流程。

## engine 已构建、首次 smoke 尚未创建时恢复

2026-10-19 用户回传：engine 构建完成后，首次导出提示 `CUDA compile architecture differs from the probed device`。本地真实 CMake 4.2.3 复现发现，原脚本的无类型 `-DCMAKE_CUDA_ARCHITECTURES=87` 会将已有 `STRING=87` 缓存改为 `UNINITIALIZED=87`，而质量检查要求 `STRING=87`。这是可复现的脚本缺陷；板端实际缓存项由修复后的恢复入口打印确认，不能仅凭原报错断言 GPU 架构值真的变了。

已将配置参数改为 `-DCMAKE_CUDA_ARCHITECTURES:STRING=实际探测值`，保留原来的严格检查。恢复模式先重新配置/编译 runner，再校验现有 FP16 engine 的完成标记、构建证据、profile、源码、ONNX、设备/运行库及 engine 文件 SHA256，复用原 engine，不执行 trtexec 重建。该修改只涉及 shell 编排，不改变任务冻结的核心源码。

在主机终端使用：

```bash
cd /home/zls/workspace/Jetson-VisDrone
bash tools/run_trt_fp16_smoke.sh --reuse-engine \
  zhang@192.168.50.2 trt_fp16_20261019
```

此入口仅用于已完成 engine 且尚无 `exports/` 的状态。架构检查发生在导出目录创建前，因此本次失败符合恢复范围；若检测到已有完整或不完整 exports，会保留并拒绝继续，须另行检查。

正常时应看到配置前后的架构缓存行，配置后为 `CMAKE_CUDA_ARCHITECTURES:STRING=87`，随后为 `PASS: reusing validated FP16 engine ...`，再完成 8＋8 图 gate。之后接上文全量导出、计分与质量对比；不要重新执行不带 `--reuse-engine` 的首次构建命令。

## 已完成 full raw 导出后的续接

用户回传的 `PASS: both full raw exports completed; next pull the exports and score them on the host.` 只表示板端 val 548 张、test-dev 1610 张 raw 导出完成。后续还需要主机取回、计分与 FP32 比较；它不等于 FP16 全量 AP 验收通过。若原命令仍在 rsync 或计分，继续等待；若已回到主机提示符且尚未计分，从上文 rsync 步骤续接，不重复构建或导出。只有生成 `performance_gate/quality_gate.json` 且 `full_quality_passed=true` 后才能开始四阶段测速。

## 构建范围与依据

固定原始 ONNX、raw head、CUDA 预处理和 FP32 linear I/O。TensorRT 内部允许 FP16 优化及 FP32 回退，关闭 TF32。不能把它称为“所有层纯 FP16”。

板端版本为 TensorRT 10.16.2。使用 NVIDIA [10.16 trtexec 源码与选项说明](https://github.com/NVIDIA/TensorRT/blob/release/10.16/samples/common/sampleOptions.cpp) 支持的 `--fp16 --noTF32 --inputIOFormats=fp32:chw --outputIOFormats=fp32:chw`。保存详细层信息，并要求观察到 Half/FP16 张量格式；运行时继续检查 FP32 输入输出。张量格式不证明每个融合指令或累加器的精度。

10.16 已将这类弱类型精度选项标记为弃用。本轮沿用已有 FP32 ONNX 做受控对照；未来迁移强类型时应另建实验，不能直接把这些参数套用到其他 TensorRT 大版本。[NVIDIA 性能文档](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html) 也说明 `--fp16` 启用 FP16 tactics。

## 第一步：一次命令完成构建与两组小样本验收

在**主机 VS Code 终端**运行，目录为 `/home/zls/workspace/Jetson-VisDrone`：

```bash
cd /home/zls/workspace/Jetson-VisDrone
bash tools/run_trt_fp16_smoke.sh
```

默认使用 `zhang@192.168.50.2`、新批次 `trt_fp16_20261019`，复用板端 `trt_quality_20261019_v2/images/{val,test-dev}`。脚本先检查已准备的主机 job 和源码，再共享一次 SSH 连接：同步源码和 job、按实际设备架构重编译、构建新 engine、各导出 8 张图、取回后检查真实 GPU 输入并计分。不会重新传输完整数据集或覆盖 FP32 engine。

应依次看到 `[1/5]` 到 `[5/5]`，最后为：

```text
PASS: FP16 smoke gates completed for val and test-dev. Full accuracy and performance remain unmeasured.
```

主机应产生：

```text
outputs/trt_fp16_20261019/scores/val_smoke/SMOKE_COMPLETE.txt
outputs/trt_fp16_20261019/scores/val_smoke/smoke_gate.json
outputs/trt_fp16_20261019/scores/test-dev_smoke/SMOKE_COMPLETE.txt
outputs/trt_fp16_20261019/scores/test-dev_smoke/smoke_gate.json
```

两份 `run.json` 的 `input_comparison` 都应有 8 项，每项 `max_abs_error <= 1/255 + 1e-7`。8 张图覆盖已知全部图像尺寸。FP16 的检测数量、置信度和小样本 AP 可以与 FP32 不同；这些小样本分数不能作为全量精度结论。

构建输出保存在板端 `outputs/trt_fp16_20261019/engine/build.log`。已有 engine/exports 目录时脚本会停止并保留内容。连接中断时先检查日志和运行进程，不要删除目录后直接重跑。

若修改了参与质量评测的核心源码，旧 job 会被拒绝，须选择新批次并重新准备：

```bash
quality_batch=trt_fp16_new_run
for quality_split in val test-dev; do
  .venv/bin/python tools/trt_quality.py prepare \
    --reference-export "outputs/quality_baseline_20261018_K8qrSl/$quality_split" \
    --output "outputs/$quality_batch/jobs/$quality_split"
done
bash tools/run_trt_fp16_smoke.sh zhang@192.168.50.2 "$quality_batch"
```

旧 FP32 完整证据与源码保存在 `outputs/trt_fp32_baseline_20261019/` 和 Git 提交 `3a05536`；新工具不使用旧 job 重新导出 FP32。

## 第二步：小样本通过后再做全量质量

本节在第一步检查通过后执行。主机终端：

```bash
quality_batch=trt_fp16_20261019
JETSON_QUALITY_IMAGES_BATCH=trt_quality_20261019_v2 \
  bash tools/run_trt_quality_full.sh zhang@192.168.50.2 "$quality_batch"
rsync -av --no-owner --no-group \
  "zhang@192.168.50.2:/home/zhang/Jetson-VisDrone/outputs/$quality_batch/exports/" \
  "outputs/$quality_batch/pulled/"
for quality_split in val test-dev; do
  .venv/bin/python tools/score_trt_quality.py \
    --export "outputs/$quality_batch/pulled/${quality_split}_full" \
    --output "outputs/$quality_batch/scores/${quality_split}_full"
done
.venv/bin/python tools/precision_benchmark.py prepare \
  --fp32-scores outputs/trt_quality_20261019_v2/scores \
  --fp16-scores "outputs/$quality_batch/scores" \
  --max-ap-delta-pp 0.1 \
  --output "outputs/$quality_batch/performance_gate"
```

应完成 val **548** 张、test-dev **1610** 张。两份报告位于 `performance_gate/{val,test-dev}/report.md`，明确标注 TensorRT FP32 与 mixed FP16，差值为 FP16−FP32，单位为**百分点**。两份对比都通过后才生成 `performance_gate/quality_gate.json`。

`0.1` 个百分点是本项目显式选择的工程检查线，检查 AP 绝对差值；不是官方 VisDrone 的标准。超限时保留 `REVIEW_REQUIRED.txt` 和报告，停止进入测速并分析差异。评测继续采用官方 DET 源码的 Python 移植；MATLAB 运行时对拍仍未完成。

脚本只对有完整完成标记的划分支持 `--resume`；不完整目录需先检查，命令细节见 [全量质量流程](tensorrt-quality.md)。

## 可选专项：四图 FP32/FP16 ABBA 对照

当前正式性能证据来自已完成的统一 16 图、四阶段八轮实验。以下四图 FP32/FP16 ABBA 是额外的专项复现流程，尚未在本批次执行，也不是完成上述四阶段后必须再跑的步骤。

先核对板端 `date -Is` 与主机时间。此前 FP32 构建日志出现过 1970 年，不能据此对齐监控窗口。需要时在板端执行 `sudo timedatectl set-ntp true`，确认时间已同步后再继续。测速工具不自行修改时间、功耗模式或频率；会拒绝与新建主机 gate 相差超过 24 小时的板端时间。

上传刚生成的 gate，并在主机通过交互 TTY 启动板端测速：

```bash
quality_batch=trt_fp16_20261019
rsync -av "outputs/$quality_batch/performance_gate/quality_gate.json" \
  "zhang@192.168.50.2:/home/zhang/Jetson-VisDrone/outputs/$quality_batch/gates/performance.json"
ssh -t zhang@192.168.50.2 \
  'cd /home/zhang/Jetson-VisDrone && python3 tools/precision_benchmark.py run \
    --fp32-engine outputs/trt_quality_20261019_v2/engine/engine.json \
    --fp16-engine outputs/trt_fp16_20261019/engine/engine.json \
    --quality-gate outputs/trt_fp16_20261019/gates/performance.json \
    --output outputs/trt_fp16_20261019/performance'
```

测速要求使用完整 FP16 质量评测时相同的 runner、设备、运行库、engine 和源码。两个 engine 先分别检查四张固定图片的真实 CUDA 输入，然后按 **FP32→FP16→FP16→FP32** 执行，每轮预热 50 次、正式 400 请求，共 1600 请求。两个 engine 均使用 CUDA 预处理。`sudo` 仅用于 tegrastats 监控，并仅停止本次创建的监控进程。

每次请求包含读图、解码、预处理、推理与 C++ NMS；测速后处理固定为 `.25/.7/300`。全量质量后处理为主机共享 NMS `.001/.7/8400`，两者的用途与设置明确记录。测速结果不能写成视频 FPS，也不能由旧 CPU/CUDA 预处理实验的不同 engine 推算 FP16 加速比。

应看到 `01_fp32`、`02_fp16`、`03_fp16`、`04_fp32`，最终生成：

```text
outputs/trt_fp16_20261019/performance/PERFORMANCE_COMPLETE.txt
outputs/trt_fp16_20261019/performance/performance_summary.json
outputs/trt_fp16_20261019/performance/performance_report.md
```

报告给出平均/P50/P95 请求延迟、实际循环吞吐，各轮还保留阶段耗时、GPU 事件、功耗模式、频率、温度及功耗监控。四轮数据不能证明长期稳定性或统计显著性；不预设一定加速。

正式报告必须按[所有测速报告的固定要求](optimization-benchmark.md#所有测速报告的固定要求)，直接展示每轮及每种精度的 CPU/GPU 温度、实测板级功耗的最小/平均/最大值、CPU/GPU/EMC 频率范围和测试条件。25W 模式与实际 W 数分列；监控统计对齐正式测速窗口。不能仅保留原始 tegrastats 文件而省略报告中的这些指标。

取回并在主机重新审计：

```bash
rsync -av "zhang@192.168.50.2:/home/zhang/Jetson-VisDrone/outputs/trt_fp16_20261019/performance/" \
  outputs/trt_fp16_20261019/performance/
.venv/bin/python tools/precision_benchmark.py audit outputs/trt_fp16_20261019/performance
```

全量精度和测速都通过后，再把小型汇总、复现文档和相关工具提交 GitHub。模型、原始数据、engine、raw 输出及完整日志继续保存在忽略的本地实验目录。
