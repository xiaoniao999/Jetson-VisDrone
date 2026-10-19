# 文档导航

项目文档按设计、开发和验证组织：

1. [技术路线](technical-roadmap.md)：图片基线、质量与量化、单路视频、多路与瓶颈优化。
2. [模型与数据契约](model-and-data.md)：版本、类别、输出 head、划分隔离及评测边界。
3. [开发与运行](development.md)：环境、本机测试、Jetson 构建、性能与故障恢复。
4. [Runtime 设计](runtime-design.md)：接口、资源所有权、生命周期与计时边界。
5. [验证记录](validation.md)：检查结果、已知问题和待完成的验证。
6. [完整质量评测](quality-evaluation.md)：固定官方 DET 源码的 Python 移植、val/test-dev 结果与重计分。
7. [TensorRT 全量质量评测](tensorrt-quality.md)：板端 raw 导出、8 图输入检查、全量计分与 ONNX 基线对比。
