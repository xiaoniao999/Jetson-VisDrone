# 第三方组件与实验资产

- 选定权重来自 [dronefreak/visdrone-yolo26x](https://huggingface.co/dronefreak/visdrone-yolo26x)，固定版本和哈希见 [模型契约](docs/model-analysis.md)。发布者标记 AGPL-3.0。上游模型卡展示训练结果，本项目的板端检测精度见[精度验证](docs/accuracy-validation.md)。
- 导出、主机预处理与参考 NMS 使用 [Ultralytics](https://github.com/ultralytics/ultralytics)，按其许可使用。
- 数据与标注来自 [VisDrone](https://github.com/VisDrone/VisDrone-Dataset)。原始数据、派生图像不提交本仓库；下载镜像、许可/使用与引用要求保留在外部资产包元数据中。
- [VisDrone Toolkit](https://github.com/dronefreak/VisDrone-dataset-python-toolkit) 与官方评测工具作为外部参考，保留原始仓库版本及许可。
- Python 主评测移植 [VisDrone DET Toolkit 固定版本](https://github.com/VisDrone/VisDrone2018-DET-toolkit/tree/005445782213e20cb91bc50a597db3dd949e749a)，保持源码计分行为并记录原文件哈希；原 MATLAB 运行时数值对照尚未完成。旧诊断协议仅作历史辅助，规则与验证范围见 [精度验证](docs/accuracy-validation.md)。
- CUDA、TensorRT、Nsight Systems 以及 PyTorch、OpenCV、ONNX、ONNX Runtime 等依赖保留各自许可；仓库不包含这些 SDK 或包的副本。
- INT8 PTQ 使用 [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer)（ModelOpt 0.47.0，Apache-2.0）生成 TensorRT 显式 Q/DQ ONNX；工具环境、wheel、CUDA/cuDNN 运行库与原始实验日志只保留本地，版本和哈希随批次记录。
- CUDA 预处理的定点插值语义参考 [OpenCV resize.cpp](https://github.com/opencv/opencv/blob/5.x/modules/imgproc/src/resize.cpp) 中 uint8 `INTER_LINEAR` 的系数量化、边缘处理及分阶段取整；以独立 OpenCV 输出验证。

项目自有代码尚未指定开源许可证。各第三方组件适用其原始许可。
