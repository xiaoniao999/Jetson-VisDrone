# Jetson-VisDrone · VisDrone YOLO on Jetson

基于 **VisDrone2019 数据与社区微调 YOLO26x** 的 Jetson 目标检测推理系统。以图片检测为基础，逐步实现 FP16/INT8 量化、视频输入与多路调度，评估检测质量、延迟、吞吐量及资源占用。

## 固定资产

- 权重：[dronefreak/visdrone-yolo26x](https://huggingface.co/dronefreak/visdrone-yolo26x)，固定 revision `2daccb9375d2fce7d176f2555b7bef18ad93eac3` 的 `best.pt`。
- 数据与标注：[VisDrone 官方仓库](https://github.com/VisDrone/VisDrone-Dataset)，使用 DET 与 VID，划分分别管理。
- 配套参考代码：[VisDrone Toolkit](https://github.com/dronefreak/VisDrone-dataset-python-toolkit)，用于数据转换与评测流程参考。
- 外部资产默认在同级 `visdrone-assets/`，也可通过 `VISDRONE_ASSETS` 或 `--assets` 指定。数据、权重、ONNX、engine 和生成结果不提交 Git。

## 项目进度

| 模块 | 状态 |
| --- | --- |
| TensorRT Executor / BufferPool | C++17/RAII、pageable/pinned、固定 FP32 I/O、单 context/stream 的串行接口 |
| 图片检测与预处理 | 11 类 CPU 参考、C++ 后处理、CUDA 像素数学及 Jetson CPU/CUDA 四图验收通过 |
| 工具与测试 | 资产盘点、受控 ONNX 导出、参考张量、正确性比较、ABBA 基准、环境监控、Nsight 与主机模拟测试 |
| 模型精度、Jetson 性能 | ONNX CPU、TensorRT FP32 与 mixed FP16 全量质量对比通过；四阶段 3200 请求实测与主机审计通过，FP16 相对 Python 加速 4.750× |
| INT8、单路视频、多路调度 | 待开发 |

当前重点为[模型结构分析、现有 FP16 基线与瓶颈定位](docs/fp16-model-analysis.md)。已完成真实权重/ONNX 的参数与 Conv/MatMul 计算量核对，并从历史监控恢复 FP16 利用率和共享 RAM；新的板端 trtexec 与逐层 profile 等待 Jetson 连接，之后再推进 INT8。

部署采用 **raw one-to-many + 外部 class-aware NMS**，输入 `images [1,3,640,640]`、输出 `output0 [1,15,8400]`、FP32 I/O。检测 head 的选择、类别映射和评测设置见 [模型与数据契约](docs/model-and-data.md)。

选定的 `best.pt` 包含 11 类，最后一类为 `others`；模型卡列出的是官方任务的 10 个目标类。运行时保留完整输出，官方十类评测按协议处理 `others` 和忽略区。

## 主机准备与测试

已有 `.venv` 可复用；新机器安装依赖见 [开发与运行](docs/development.md)。

```bash
python3 tools/inspect_visdrone_assets.py
.venv/bin/python tools/export_visdrone.py
.venv/bin/python tools/prepare_image_validation.py
bash tools/test_host.sh
bash tools/test_vision_host.sh outputs/image_inputs
```

导出和参考生成拒绝覆盖已有文件。资产盘点只读取文件/哈希，不反序列化权重；导出器只加载固定哈希的选定权重，不运行 Toolkit 的下载代码。

CUDA 预处理回归命令为 `bash tools/test_cuda_preprocess_host.sh outputs/image_inputs`。已修复定点插值与边缘取整差异，四图模型回归通过；该命令只在 CPU 模拟像素数学，真实 GPU 执行见 [验证记录](docs/validation.md)。

## Jetson 部署与验收

```bash
bash tools/sync_jetson.sh push zhang@192.168.50.2
```

在目标板使用选定 ONNX 构建 engine，然后运行 CPU 路径验收：

```bash
cd /home/zhang/Jetson-VisDrone
trtexec --onnx=models/visdrone-yolo26x.onnx \
  --saveEngine=models/visdrone-yolo26x-fp32.engine --noTF32 \
  --profilingVerbosity=detailed --skipInference
cmake -S . -B build-jetson -DCMAKE_BUILD_TYPE=Release \
  -DJETSON_VISDRONE_REQUIRE_DETECT=ON -DJETSON_VISDRONE_CUDA_PREPROCESS=OFF
cmake --build build-jetson --target detect detect_images -j2
bash tools/validate_multi_image.sh models/visdrone-yolo26x-fp32.engine
```

engine 使用目标板安装的 TensorRT 构建。上述命令用于建立受控浮点基线，实际层精度、内存占用与运行表现通过构建日志和板端测试确认。

通过板端 CPU/CUDA 正确性检查后，可使用 `tools/run_cuda_benchmark.sh` 执行架构探测、Release 构建、ABBA 性能对照、监控与 Nsight 采集。运行依赖与失败恢复见 [开发与运行](docs/development.md)。同步脚本采用增量复制，运行时显式指定这里的 ONNX/engine 路径。

本机取回：`bash tools/sync_jetson.sh pull zhang@192.168.50.2`。

## 目录与说明

```text
include/jetson_visdrone/  Runtime 公共接口
runtime/         TensorRT 与缓冲所有权实现
src/             图片入口、CPU/CUDA 预处理与 VisDrone 后处理
tools/           资产、导出、验证、基准、同步、报告工具
tests/           主机契约与模拟测试
docs/            技术路线、模型契约、开发指南与验证记录
models/          本地产生的模型（Git 忽略）
outputs/         本地产生的记录（Git 忽略）
```

[文档导航](docs/README.md) · [技术路线](docs/technical-roadmap.md) · [验证记录](docs/validation.md) · [第三方许可](THIRD_PARTY.md)

主精度基线采用固定官方 DET Toolkit 源码的 Python 移植：DET-val/test-dev 的 AP50–95 为 28.512% / 26.101%，AP50 为 48.421% / 43.765%。已保存预测可用 `tools/score_visdrone_official.py` 直接重计分；`tools/evaluate_visdrone.py` 也已默认采用同一移植协议。官方 MATLAB 运行时数值对照尚未完成，参数、源码版本与验证范围见 [完整质量评测](docs/quality-evaluation.md)。

TensorRT FP32 已完成 val 548 张和 test-dev 1610 张的全量质量对比，AP50–95 分别为 28.511697% / 26.101465%，与 ONNX 相差 +0.000060 / −0.000001 个百分点，均通过项目设定的 0.1 个百分点检查线。板端执行 CUDA 预处理与 TensorRT 推理，主机共享 NMS 和计分。见 [FP32 基线结果](docs/results/tensorrt-fp32-quality-2026-10-19.md) 与 [复现流程](docs/tensorrt-quality.md)。

TensorRT mixed FP16 已完成两组各 8 图验收及全量质量对比，val/test-dev AP50–95 为 **28.507261% / 26.096381%**，相对 FP32 为 **−0.004436 / −0.005084 个百分点**，均通过项目 0.1 个百分点检查线。见[FP16 全量质量结果](docs/results/tensorrt-fp16-quality-2026-10-19.md)与[复现流程](docs/tensorrt-fp16.md)。

完整优化过程采用 [Python → C++ → CUDA → FP16 对照](docs/optimization-benchmark.md)。实际 Orin、25W 功耗模式、固定 16 张图片、八轮共 3200 个请求的同轮结果如下；CPU/GPU 温度和实际板级功耗为正式测量窗口内的采样均值。

| 阶段 | 平均延迟 ms | 请求/秒 | CPU 均温 °C | GPU 均温 °C | 平均板级功耗 W |
|---|---:|---:|---:|---:|---:|
| A Python / PyTorch FP32 | 254.043 | 3.935 | 56.012 | 59.406 | 17.110 |
| B C++ / TensorRT FP32 / CPU 预处理 | 190.396 | 5.249 | 56.619 | 60.216 | 16.301 |
| C C++ / TensorRT FP32 / CUDA 预处理 | 184.702 | 5.414 | 56.584 | 60.272 | 16.615 |
| D C++ / TensorRT mixed FP16 / CUDA 预处理 | 53.485 | 18.692 | 55.987 | 59.066 | 15.378 |

A→D 平均延迟下降 **78.95%**，加速 **4.750×**；C→D 加速 **3.453×**。A→B 包含语言、框架、后处理和内存等整体部署变化；B→C 与 C→D 分别衡量预处理路径和 engine 精度变化。完整 P50/P95、温度及功耗范围、CPU/GPU/EMC 频率、逐轮条件和证据哈希见[四阶段正式报告](docs/results/optimization-four-stage-2026-10-19.md)。这是图片请求吞吐，不是视频 FPS；两轮/阶段不证明长期稳定性。Python 全量 AP 仍待验证。

OpenCV 4.11.0.86 的正式切换和四图修复记录见[三阶段历史基线](docs/results/optimization-benchmark-2026-10-19.md)；旧批次独立保留。
