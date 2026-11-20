# Jetson-VisDrone

在 NVIDIA Jetson Orin 上运行 YOLO26x，检测 VisDrone 图像和多路视频中的目标。推理部分使用 C++17、TensorRT 和自定义 CUDA 算子。四路视频按固定频率采样，每路取一帧组成一个 batch，记录从帧产生到检测结果交付的延迟。

## 构建

在装有 CUDA、TensorRT、OpenCV 和 GStreamer 开发包的 Jetson 上，从仓库根目录执行：

```bash
cmake -S . -B build-jetson -DCMAKE_BUILD_TYPE=Release \
  -DJETSON_VISDRONE_REQUIRE_DETECT=ON -DJETSON_VISDRONE_VIDEO=ON
cmake --build build-jetson -j2
```

运行推理需另外准备模型 Engine、与其匹配的插件库及输入数据。Linux 主机也可以独立运行队列、调度和预处理测试。依赖、主机测试、单图推理与四路视频示例见[开发与运行](docs/development.md)。

## 实测结果

模型单独测速使用 batch 4、一个 TensorRT 执行上下文和 CUDA Graph。精度在 VisDrone DET-val 的 548 张图上测量。

| 模型 | 模型吞吐 | AP50–95 | 实验记录 |
|---|---:|---:|---|
| `m8_m2unary_l5`（项目选用版本） | 60.0196 FPS | 28.1209% | [选用记录](docs/results/modelopt-current-selected-reference.json) · [复测](docs/results/modelopt-next60-retest-2026-10-31.json) |
| attention 融合候选 | 61.0954 FPS | 28.1209% | [融合实验](docs/results/modelopt-attention-20261106.json) |

四路视频使用 attention 候选和四路 720p 虚拟 MJPEG 输入。每路以 24 Hz 发送、15 Hz 采样。在 D007 的两轮 60 秒测试中，自研 NVMM + Graph 路径每秒按时交付 **58.367 帧**，从帧产生到交付的 P99 延迟为 **191.149 ms**。同条件下，启用 SDK Graph 扩展的 DeepStream 路径为 **58.800 FPS / 195.960 ms**。[DeepStream 对照](docs/reports/video-deepstream-native-optimization.md) · [Nsight 分阶段分析](docs/reports/video-current-stage-nsight.md)

## 文档

- [开发与运行](docs/development.md) · [自定义插件与构建](plugins/README.md)
- [模型结构与版本](docs/model-analysis.md) · [精度评测](docs/accuracy-validation.md) · [性能优化](docs/performance-optimization.md)
- [实验索引](docs/experiments/README.md) · [结果数据](docs/results/README.md)
- [模型来源与第三方许可](THIRD_PARTY.md)

本项目尚未为自有代码指定开源许可证。
