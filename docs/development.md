# 开发与运行

以下命令从仓库根目录执行。C++ 代码要求 C++17、CMake 3.18 或以上。

## 在 Linux 主机运行测试

队列、调度、预处理等 C++ 测试可以在没有 GPU 的机器上运行。

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=ON
cmake --build build-host -j2
ctest --test-dir build-host --output-on-failure
```

Python 工具的依赖见 [requirements-host.txt](../requirements-host.txt)。准备好 Python 环境后，可以运行模拟 SDK、评测和工作流测试：

```bash
PYTHON="$PWD/.venv/bin/python" bash tools/test_host.sh
```

使用其他环境时，将 `PYTHON` 改为对应解释器的绝对路径。模型导出另需与所用权重匹配的 PyTorch。数据和权重默认放在仓库同级的 `visdrone-assets/`，使用项目资产配置的工具可通过 `VISDRONE_ASSETS` 指定目录。

## 在 Jetson 上构建

图片推理需要 CUDA Toolkit、TensorRT 和 OpenCV 开发包。视频模块还依赖 pkg-config 和 GStreamer 1.20 及以上（含 app、video 模块）。实验使用 Jetson Orin（计算能力 8.7）、CUDA Toolkit 13.2.2 和 TensorRT 10.16.2.10。

```bash
cmake -S . -B build-jetson -DCMAKE_BUILD_TYPE=Release \
  -DJETSON_VISDRONE_REQUIRE_DETECT=ON -DJETSON_VISDRONE_VIDEO=ON
cmake --build build-jetson --target detect_images detect_video detect_video_multi \
  detect_video_realtime mjpeg_v4l2_sender cuda_device_info -j2
build-jetson/cuda_device_info
```

默认构建使用 CPU 处理视频输入。在 Orin 上启用 NVMM/VIC 硬件输入还需 nvcc 和 NvBufSurface 开发库，配置时加入 `-DJETSON_VISDRONE_NVMM=ON -DCMAKE_CUDA_ARCHITECTURES=87`，运行时指定 `--video-path nvmm`。图片入口 `detect_images --preprocess cuda` 由另一个构建选项 `JETSON_VISDRONE_CUDA_PREPROCESS=ON` 控制。[硬件输入配置](reports/video-uvc-runbook.md#v020可选-nvmmvic-硬件输入)

## 跑通一张图片

从[模型来源](model-analysis.md)获取指定版本的 `best.pt`，放到资产目录的 `models/yolo26x-visdrone/`。在主机导出静态 B1 ONNX，脚本同时生成 `models/visdrone-yolo26x.json`，记录输入输出、类别顺序和模型校验值。

```bash
.venv/bin/python tools/export_visdrone.py
```

如果要复核 C++ 后处理和 CUDA 预处理的像素计算，可先在主机用 ONNX 和 DET-val 样图生成四个回归用例，再逐项比较。样例、输入张量与检测框清单写入新目录，按需重新生成。

```bash
.venv/bin/python tests/prepare_image_validation.py --output outputs/four-image-check
bash tools/test_vision_host.sh outputs/four-image-check
bash tools/test_cuda_preprocess_host.sh outputs/four-image-check
```

将 ONNX 放到 Jetson 工程的 `models/` 下。用目标板上的 TensorRT 生成 B1 Engine，再传入一张测试图片。输出目录须为新路径，结果包含标注图和 `detections.json`。

```bash
trtexec --onnx=models/visdrone-yolo26x.onnx --saveEngine=models/visdrone-b1.engine --noTF32 --skipInference
build-jetson/detect_images models/visdrone-b1.engine outputs/single-image-run /path/to/image.jpg
```

通过 SSH 运行主机侧工具时，按脚本的 `--help` 传入目标板地址或设置 `JETSON_HOST`。远端工程默认在登录目录下的 `Jetson-VisDrone/`，可用 `JETSON_PROJECT_DIR` 指定绝对路径。

## 运行四路视频

准备与目标设备匹配的 Engine、插件库及 `RUNTIME_DELIVERY.json`。首次运行用 `--verify-artifacts` 核对交付文件并生成 `launch.json`。`m8_m2unary_l5` 使用 13 个插件库，attention 候选使用 15 个。加载顺序见各自的交付清单。[模型与插件版本](model-analysis.md)

用 [prepare_mjpeg_inputs.py](../tools/prepare_mjpeg_inputs.py) 从 VisDrone VID 的四个固定序列生成 720p JPEG 与帧清单。`--sequences` 指向各序列的父目录。下面每路取 288 帧，以 24 Hz 循环发送。输入准备目录和运行目录各使用一个新路径。

```bash
python3 tools/prepare_mjpeg_inputs.py --sequences /path/to/VID/sequences \
  --output outputs/mjpeg-inputs --frames 288
```

在 Jetson 上准备 `/dev/video10` 到 `/dev/video13` 四个 v4l2loopback 设备。以下配置走 CPU 输入路径，用 CUDA Graph 执行推理。

```bash
python3 tools/run_video_uvc_stability.py \
  --build build-jetson --delivery /path/to/RUNTIME_DELIVERY.json \
  --inputs outputs/mjpeg-inputs --verify-artifacts \
  --run-dir outputs/video-new-run --seconds 300 --detection-hz 15 \
  --video-path cpu --execution graph --h2d-mode serial --stage-timing \
  --prepare-policy sample-aware --prepare-margin-ms 6 \
  --normalize-mode lookup --prepare-workers 4 --memory-policy compact --memory-rollup
```

此命令启动仿真发送端和检测进程，每路按 15 Hz 采样。实体摄像头可用 `detect_video_realtime --uvc-stream ID /dev/videoN` 接入，需要在目标设备上确认格式、帧率和断流恢复行为。[UVC 接入与复现](reports/video-uvc-runbook.md)

## 分析运行结果

下面的命令复核每路发送、采集、采样和交付计数，并汇总完整分钟内的新鲜吞吐、帧年龄分位数和进程 RSS。使用上面的 300 秒配置，等待运行完成。

```bash
python3 tools/review_video_uvc_stability.py outputs/video-new-run \
  --output /path/to/new-stability-review.json
```

| 其他任务 | 入口 |
|---|---|
| 按 VisDrone DET 协议为逐图预测重计分 | [计分命令与评测协议](accuracy-validation.md) |
| 核对 Python、C++、CUDA 预处理和 mixed FP16 图片管线的历史数据 | [四阶段原始计时与比较条件](performance-optimization.md) |
| 在主机查看 GPU 时间线或 kernel 指标 | [Nsight 报告查看说明](reports/video-profiling-viewer.md) |

## Python 工具入口

| 要完成的工作 | 使用的命令 |
|---|---|
| 从固定权重导出模型，在 ONNX Runtime 上建立逐图预测参考 | [export_visdrone.py](../tools/export_visdrone.py) → [evaluate_visdrone.py](../tools/evaluate_visdrone.py) |
| 在已有预测上复算 VisDrone 官方 DET 指标 | [score_visdrone_official.py](../tools/score_visdrone_official.py) |
| 准备数据与板端 Engine、导出 TensorRT 原始张量、离线计分并对比精度 | [trt_quality.py](../tools/trt_quality.py) → [score_trt_quality.py](../tools/score_trt_quality.py) → [compare_visdrone_quality.py](../tools/compare_visdrone_quality.py) |
| 制备四路视频输入、启动测量、复核稳定性 | [prepare_mjpeg_inputs.py](../tools/prepare_mjpeg_inputs.py) → [run_video_uvc_stability.py](../tools/run_video_uvc_stability.py) → [review_video_uvc_stability.py](../tools/review_video_uvc_stability.py) |

图像契约、忽略区域处理和官方指标计算由三个公共模块提供，上表的命令会直接调用它们。以往单次扫参和绘图用的脚本可在整理前的提交 `7c80ef0` 查阅。[实验记录](experiments/README.md)
