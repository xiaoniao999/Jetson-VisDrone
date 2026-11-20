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

将 ONNX 放到 Jetson 工程的 `models/` 下。用目标板上的 TensorRT 生成 B1 Engine，再传入一张测试图片。输出目录须为新路径，结果包含标注图和 `detections.json`。

```bash
trtexec --onnx=models/visdrone-yolo26x.onnx --saveEngine=models/visdrone-b1.engine --noTF32 --skipInference
build-jetson/detect_images models/visdrone-b1.engine outputs/single-image-run /path/to/image.jpg
```

通过 SSH 运行主机侧工具时，按脚本的 `--help` 传入目标板地址或设置 `JETSON_HOST`。远端工程默认在登录目录下的 `Jetson-VisDrone/`，可用 `JETSON_PROJECT_DIR` 指定绝对路径。

## 运行四路视频

准备与目标设备匹配的 Engine、插件库、`RUNTIME_DELIVERY.json` 和记录该 Engine、库及校验值的 `launch.json`。`m8_m2unary_l5` 使用 13 个插件库，attention 候选使用 15 个。加载顺序见各自的交付清单。[模型与插件版本](model-analysis.md)

下面是 CPU 输入的四路 MJPEG 测试配置。准备四段等长的 24 Hz 输入和 `/dev/video10` 到 `/dev/video13` 四个 v4l2loopback 设备，将示例路径换成实际位置。`--run-dir` 需指向尚未创建的目录。

```bash
python3 tools/run_video_uvc_stability.py \
  --build build-jetson --delivery /path/to/RUNTIME_DELIVERY.json \
  --inputs /path/to/mjpeg-inputs --identity-reference /path/to/diagnostic/launch.json \
  --run-dir outputs/video-new-run --seconds 300 --detection-hz 15 \
  --video-path cpu --execution graph --h2d-mode serial --stage-timing \
  --prepare-policy sample-aware --prepare-margin-ms 6 \
  --normalize-mode lookup --prepare-workers 4 --memory-policy compact --memory-rollup
```

此命令启动仿真发送端和检测进程，每路按 15 Hz 采样。实体摄像头可用 `detect_video_realtime --uvc-stream ID /dev/videoN` 接入，需要在目标设备上确认格式、帧率和断流恢复行为。[UVC 接入与复现](reports/video-uvc-runbook.md)

## 分析运行结果

以下命令从已有运行目录读取日志，生成稳定性和帧年龄统计。`completed-run` 指向上一步的 `--run-dir`。

```bash
python3 tools/review_video_uvc_stability.py /path/to/completed-run \
  --output /path/to/new-stability-review.json
python3 tools/review_video_freshness.py --runs /path/to/completed-run \
  --output /path/to/new-freshness-review.json
```

精度计分协议及结果见[精度验证](accuracy-validation.md)，性能计时范围见[性能优化](performance-optimization.md)。
