# Jetson Python → C++ → CUDA → mixed FP16 四阶段实测

2026-10-19，批次 `pipeline_20261019_abcd` 完成八轮真实 Jetson 测速，并在主机重新审计通过。四阶段同轮测量，FP16 engine 已通过两个完整划分的质量检查。完整指标、版本、逐轮监控和证据哈希见[机器可读记录](optimization-four-stage-2026-10-19.json)。

## 测试条件

同一 Orin（CUDA 架构 87），功耗模式 25W（id 1），batch=1，固定 640×640，关闭 TF32。固定 16 张真实 DET-val JPEG，A→B→C→D→D→C→B→A；每轮初始化一次、预热 50 次，再测量 16×25=400 请求，总共 3200 个正式请求，每阶段 800 请求。文件缓存预热，每次重新读图解码。

公共计时从读图开始，到 CPU 检测框可用，包含解码、预处理、数据传输、推理、同步和后处理；模型初始化、预热及最终写文件在正式计时外。测速候选设置为 conf=.25、IoU=.7、max_det=300、class-aware NMS。

Python 3.12.3 / torch 2.14.0+cu130 / torchvision 0.29.0+cu130 / Ultralytics 8.4.163 / cv2 4.11.0（opencv-python 4.11.0.86），GPU 推理。系统 CUDA 运行库版本 13020，TensorRT 10.16.2.10。四个线程环境变量均为 4；版本及线程实现差异属于 A→B 整体部署变化。

## 速度结果

| 阶段 | 平均 ms | P50 ms | P95 ms | 请求/秒 | 相对 Python | 相对前阶段 |
|---|---:|---:|---:|---:|---:|---:|
| A Python / PyTorch FP32 | 254.043 | 253.858 | 271.349 | 3.935 | 1.000× | — |
| B C++ / TensorRT FP32 / CPU preprocess | 190.396 | 189.810 | 217.499 | 5.249 | 1.334× | 1.334× |
| C C++ / TensorRT FP32 / CUDA preprocess | 184.702 | 184.548 | 211.932 | 5.414 | 1.375× | 1.031× |
| D C++ / TensorRT mixed FP16 / CUDA preprocess | 53.485 | 53.889 | 79.860 | 18.692 | 4.750× | 3.453× |

A→B 延迟下降 **25.05%**，包含 Python/PyTorch→C++/TensorRT、后处理和内存管理等整体变化。B→C 使用相同 C++ 程序及 FP32 engine，CUDA 预处理使延迟进一步下降 **2.99%**。C→D 使用同一 CUDA 路径切换为 mixed FP16 engine，延迟进一步下降 **71.04%**，加速 **3.453×**。

A→D 平均延迟从 **254.043 ms** 降到 **53.485 ms**，累计下降 **78.95%**，加速 **4.750×**。本轮 FP16 平均板级功耗为 **15.378 W**，CUDA FP32 为 **16.615 W**，观测均值下降 **7.44%**。这是同一实验的描述，不证明长期热状态或功耗差异具有统计显著性。

## 完整质量验收

| 划分 | 图片数 | FP32 AP50–95（%） | FP16 AP50–95（%） | 差值（百分点） |
|---|---:|---:|---:|---:|
| val | 548 | 28.511697 | 28.507261 | -0.004436 |
| test-dev | 1610 | 26.101465 | 26.096381 | -0.005084 |

两划分均通过 AP50–95 绝对差值 ≤0.1 个百分点的项目工程检查线。质量 gate 绑定本次 FP32/FP16 engine、runner、设备和核心源码。mixed FP16 保持 FP32 I/O，内部允许 FP32 回退。完整质量是 CUDA 预处理＋TRT raw 输出＋主机共享 NMS `.001/.7/8400`；速度使用 C++ `.25/.7/300`，两者范围分别记录。

Python/PyTorch 原生全量 AP 与官方 MATLAB 运行时对拍仍未完成；四图回归不代表 Python 全量精度已验证。见 [FP16 全量质量报告](tensorrt-fp16-quality-2026-10-19.md)。

## Temperature, actual board power and observed frequencies

Audited samples overlapping formal measured loops; timestamp boundary uncertainty <= 1 second. Means weighted by telemetry sample count; ranges span all selected samples.
Sampling interval (ms): [100]; timestamp resolution (s): [1].

### Per stage/precision

| Stage / round | CPU °C min/mean/max | GPU °C min/mean/max | Board W min/mean/max | Samples |
|---|---:|---:|---:|---:|
| A Python / PyTorch FP32 | 49.875 / 56.012 / 58.687 | 52.062 / 59.406 / 62.250 | 9.936 / 17.110 / 17.625 | 1779 |
| B C++ / TensorRT FP32 / CPU preprocess | 55.468 / 56.619 / 57.718 | 58.375 / 60.216 / 61.500 | 12.991 / 16.301 / 16.948 | 1339 |
| C C++ / TensorRT FP32 / CUDA preprocess | 55.906 / 56.584 / 57.468 | 58.968 / 60.272 / 61.312 | 13.544 / 16.615 / 17.183 | 1295 |
| D C++ / TensorRT mixed FP16 / CUDA preprocess | 55.562 / 55.987 / 56.437 | 57.437 / 59.066 / 59.937 | 12.379 / 15.378 / 15.914 | 379 |

| Stage / round | Active CPU MHz envelope | GPU MHz envelope | EMC MHz | Power mode |
|---|---:|---:|---:|---|
| A Python / PyTorch FP32 | 728–1344 | 305–917 | 2133–3199 | 25W (id 1) |
| B C++ / TensorRT FP32 / CPU preprocess | 729–1344 | 611–917 | 2133–3199 | 25W (id 1) |
| C C++ / TensorRT FP32 / CUDA preprocess | 729–1344 | 901–917 | 2133–3199 | 25W (id 1) |
| D C++ / TensorRT mixed FP16 / CUDA preprocess | 364–1344 | 509–917 | 3199–3199 | 25W (id 1) |

### Per measured round

| Stage / round | CPU °C min/mean/max | GPU °C min/mean/max | Board W min/mean/max | Samples |
|---|---:|---:|---:|---:|
| 01_python | 49.875 / 54.214 / 56.687 | 52.062 / 57.491 / 60.156 | 16.216 / 17.093 / 17.547 | 886 |
| 02_cpp | 55.468 / 56.084 / 56.625 | 58.375 / 59.658 / 60.437 | 14.429 / 16.289 / 16.948 | 667 |
| 03_cuda | 56.000 / 56.467 / 56.968 | 58.968 / 60.157 / 60.875 | 13.544 / 16.627 / 17.183 | 649 |
| 04_fp16 | 55.812 / 56.095 / 56.437 | 58.031 / 59.183 / 59.937 | 13.781 / 15.390 / 15.914 | 191 |
| 05_fp16 | 55.562 / 55.877 / 56.218 | 57.437 / 58.948 / 59.593 | 12.379 / 15.366 / 15.875 | 188 |
| 06_cuda | 55.906 / 56.701 / 57.468 | 58.968 / 60.387 / 61.312 | 14.878 / 16.602 / 17.155 | 646 |
| 07_cpp | 56.625 / 57.149 / 57.718 | 59.312 / 60.769 / 61.500 | 12.991 / 16.314 / 16.948 | 672 |
| 08_python | 56.468 / 57.795 / 58.687 | 59.281 / 61.306 / 62.250 | 9.936 / 17.127 / 17.625 | 893 |

| Stage / round | Active CPU MHz envelope | GPU MHz envelope | EMC MHz | Power mode |
|---|---:|---:|---:|---|
| 01_python | 728–1344 | 896–917 | 3199–3199 | 25W (id 1) |
| 02_cpp | 729–1344 | 900–917 | 2133–3199 | 25W (id 1) |
| 03_cuda | 729–1344 | 901–917 | 2133–3199 | 25W (id 1) |
| 04_fp16 | 364–1344 | 900–917 | 3199–3199 | 25W (id 1) |
| 05_fp16 | 364–1344 | 509–917 | 3199–3199 | 25W (id 1) |
| 06_cuda | 729–1344 | 901–917 | 3199–3199 | 25W (id 1) |
| 07_cpp | 729–1344 | 611–917 | 2133–3199 | 25W (id 1) |
| 08_python | 729–1344 | 305–917 | 2133–3199 | 25W (id 1) |

Observed board input power; power mode is a separate setting, not measured watts.
Observed active CPU/GPU clock envelopes and EMC frequency; no frequency-lock or no-throttling claim.
CPU/GPU utilization and RAM usage were not aggregated by this analyzer.

## 阶段耗时与适用边界

FP16 阶段模型推理平均 **34.886 ms（约 65.23%）**，JPEG 解码平均 **16.289 ms（约 30.46%）**。两项都是本轮 C++ 细分计时；Python predict 的边界不同，不把其内部指标直接与 C++ 单项相减归因。

每阶段只有两轮，采用正反向顺序减少单向漂移；频率为观测值，不能声称全程锁频或从未降频。图片请求吞吐不作为实时视频 FPS、全数据集速度或多路容量。

旧三阶段批次 `pipeline_20261019_abc_v2` 独立保留为历史记录，本报告所有四阶段加速比均来自本次八轮；不拼接历史数据。

## 证据与复现

原始结果在 `outputs/pipeline_20261019_abcd/`。本次完整证据、与运行记录匹配的 65 个源码文件、质量记录及本地主机回归日志归档到 `outputs/pipeline_milestone_20261019_abcd/`。源码哈希与运行前后资产清单均一致。

```bash
.venv/bin/python tools/pipeline_benchmark.py audit outputs/pipeline_20261019_abcd
```

新实验使用未占用批次名，保留原始完成结果：

```bash
JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python \
PIPELINE_FP16_BATCH=trt_fp16_20261019 \
  bash tools/run_pipeline_benchmark.sh --run --with-fp16 \
  zhang@192.168.50.2 pipeline_abcd_new_run
```
