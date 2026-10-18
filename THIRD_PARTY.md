# 第三方组件与实验资产

- 选定权重来自 [dronefreak/visdrone-yolo26x](https://huggingface.co/dronefreak/visdrone-yolo26x)，固定版本和哈希见 [模型契约](docs/model-and-data.md)。发布者标记 AGPL-3.0；模型卡图表和分数属于上游，不是本项目测得。
- 导出、主机预处理与参考 NMS 使用 [Ultralytics](https://github.com/ultralytics/ultralytics)，按其许可使用。
- 数据与标注来自 [VisDrone](https://github.com/VisDrone/VisDrone-Dataset)。原始数据、派生图像不提交本仓库；下载镜像、许可/使用与引用要求保留在外部资产包元数据中。
- [VisDrone Toolkit](https://github.com/dronefreak/VisDrone-dataset-python-toolkit) 与官方评测工具作为外部参考，保留原始仓库版本及许可。
- CUDA、TensorRT、Nsight Systems 以及 PyTorch、OpenCV、ONNX、ONNX Runtime 等依赖保留各自许可；仓库不包含这些 SDK 或包的副本。

当前尚未为项目自有代码选择开源许可证。准备公开或授权复用时，由维护者确认自有代码许可及第三方组件的使用方式；本文件不替代第三方许可文本。
