# 开发、板端验收与性能实验

## 主机环境

主机开发需要 Python venv、C++17 编译器、CMake，以及匹配平台的 CPU PyTorch：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-host.txt
```

上述版本组合已用于当前主机，其他 Python 版本和架构需验证依赖兼容性。Jetson C++ 路径使用板端 CUDA、TensorRT 与 OpenCV 开发文件，环境与主机分别配置。

```bash
python3 tools/inspect_visdrone_assets.py
.venv/bin/python tools/export_visdrone.py
.venv/bin/python tools/prepare_image_validation.py
bash tools/test_host.sh
bash tools/test_vision_host.sh outputs/image_inputs
```

`export_visdrone.py` 在反序列化前检查指定权重的 SHA256，并关闭依赖自动安装。哈希验证文件身份与完整性；pickle 权重仍需来自可信来源。生成物写入 `models/`，外部资产包保持只读。

四图 bundle 的生成过程包含 ONNX CPU 推理，并记录对应模型哈希。输出已存在时工具拒绝覆盖；重新实验使用新路径，或先清理确认可删除的生成物。

无 CUDA 的 CMake 检查：

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release
cmake --build build-host -j2
ctest --test-dir build-host --output-on-failure
```

`tools/test_host.sh` 覆盖 Runtime 假 SDK、参数错误、资源回收、像素数学用例、工作流与报告解析。真实 TensorRT/CUDA 执行另行在板端验证。

## Jetson 部署与验收

从主机执行 `tools/sync_jetson.sh push USER@HOST` 同步文件。脚本采用增量复制并保留远端已有文件，运行命令显式指定对应的 ONNX/engine 路径。性能实验期间保持设备负载稳定，关闭无关的计算任务。

在板子运行：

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

`trtexec` 不在 PATH 时使用 TensorRT 安装目录下的可执行文件。保存构建日志，分别检查 FP32 I/O、实际层精度与内存占用。

## CUDA 回归与 ABBA 性能实验

CUDA 预处理回归命令：

```bash
bash tools/test_cuda_preprocess_host.sh outputs/image_inputs
```

`wide_odd` 的检测数量差异已通过对齐 OpenCV 定点插值与边缘取整修复，主机四图模型回归通过，详见 [验证记录](validation.md)。在 Jetson 启用 `JETSON_VISDRONE_CUDA_PREPROCESS=ON` 重新构建，运行 `bash tools/validate_cuda_preprocess.sh models/visdrone-yolo26x-fp32.engine`。板端 CPU/CUDA 正确性检查通过后，再运行 `bash tools/run_cuda_benchmark.sh models/visdrone-yolo26x-fp32.engine`。

批量脚本需要 cmake、python3、nvpmodel、tegrastats、sudo、nsys、sha256sum。流程自动探测 compute capability，使用启用 CUDA 预处理的 Release 构建；CPU/CUDA 各完成 8 个短验收请求后，ABBA 每轮预热 50 次、正式测量 400 次，共 1600 个正式请求。脚本保持现有功耗模式和频率设置，sudo 仅用于监控。传入 `--skip-profile` 可跳过 Nsight 采集。

输出 `outputs/cuda_benchmark_时间.随机后缀/`：

- `analysis/report.md`：均值/P50/P95、按图统计、循环吞吐和环境观测。
- `PERFORMANCE_COMPLETE.txt`：本批未开 profiler 的测量与分析通过。
- `COMPLETE.txt`：包含 profiler 阶段的整批流程通过；显式跳过 profile 时不生成此文件。
- 环境、源码/模型/输入哈希、原始 CSV、监控和 profiler 原件保留用于复核。

单独调试可以在 CUDA-enabled 构建完成后运行 `tools/validate_image_pipeline.sh`、`tools/validate_multi_image.sh` 或 `tools/validate_cuda_preprocess.sh ENGINE`。`detect` 是 CPU 单图入口；`detect_images` 支持 `--preprocess cpu|cuda`、`--warmup`、`--repeat`、`--dump-input` 与 `--benchmark`。

## 比较与限制

完整 DET-val/test-dev 的 ONNX CPU 质量基线使用 `tools/evaluate_visdrone.py`；运行命令、候选参数、官方源码移植协议与完成标记见 [完整质量评测](quality-evaluation.md)。

TensorRT 全量质量工具和分阶段命令见 [板端全量质量评测](tensorrt-quality.md)。`detect_images --export-raw` 仅保存 raw FP32 输出，由主机共享 NMS 计分；它要求 repeat=1，与 benchmark 模式互斥。FP32 的完整 val/test-dev 对比已通过，结果见 [FP32 基线](results/tensorrt-fp32-quality-2026-10-19.md)。

FP16 继续保持 FP32 I/O，使用 `trt_quality.py build --precision fp16` 记录内部半精度构建证据。[FP16 流程](tensorrt-fp16.md) 提供一键小样本验收、完整质量检查和 CUDA 预处理相同的双 engine ABBA 测速；本地测试使用模拟构建器/推理输出，不能替代板端验收。

正确性检查使用输入一个灰度级、框 1 原图像素、confidence 0.01、IoU ≥ 0.98 的容差，同时检查检测数量与类别。小目标对像素误差较敏感，回归失败时需分析输入数值、阈值和后处理差异。

四图 bundle 用于部署回归与初步性能检查。全量精度评测和视频容量测试使用单独的数据与负载，开发安排见 [技术路线](technical-roadmap.md)。

## 失败与恢复

阶段失败时保留已生成记录，完成标记由脚本在检查通过后生成。检查报错与构建参数后，按失败阶段重试。

若性能测量已完成、仅 Nsight 报告导出失败，可以对现有 profile 目录重新执行 `tools/export_cuda_preprocess_profile.sh PROFILE_DIR`，从原始采集文件重新生成报告。参数格式见脚本 usage。

从本机 `tools/sync_jetson.sh pull USER@HOST` 取回 `outputs/jetson/`。不同实验使用独立目录；Git 只保存代码、当前文档和经审核的精选报告，不提交模型与原始大数据。
