# 文档导航

项目文档按设计、开发和验证组织：

1. [技术路线](technical-roadmap.md)：图片基线、质量与量化、单路视频、多路与瓶颈优化。
2. [模型与数据契约](model-and-data.md)：版本、类别、输出 head、划分隔离及评测边界。
3. [开发与运行](development.md)：环境、本机测试、Jetson 构建、性能与故障恢复。
4. [Runtime 设计](runtime-design.md)：接口、资源所有权、生命周期与计时边界。
5. [验证记录](validation.md)：检查结果、已知问题和待完成的验证。
6. [完整质量评测](quality-evaluation.md)：固定官方 DET 源码的 Python 移植、val/test-dev 结果与重计分。
7. [TensorRT 全量质量评测](tensorrt-quality.md)：板端 raw 导出、8 图输入检查、全量计分与 ONNX 基线对比。
8. [优化过程测速](optimization-benchmark.md)：复用 Python/C++/CUDA 源码，固定真实图片，生成 Python→C++→CUDA→FP16 的逐步对照。
9. [Jetson GPU Python 环境](jetson-gpu-python.md)：缺少 torch 后的独立环境安装方案、官方包来源、实际 GPU 验收与适配边界。
10. [三阶段实测结果](results/optimization-benchmark-2026-10-19.md)：OpenCV 正式修复、Orin 25W 下 Python→C++→CUDA 成绩及证据归档。
11. [FP16 全量质量结果](results/tensorrt-fp16-quality-2026-10-19.md)：val/test-dev 与 FP32 的 AP 差值、工程检查线与后续测速条件。
12. [四阶段正式实测](results/optimization-four-stage-2026-10-19.md)：Python→C++→CUDA→FP16 的速度、温度、实际功耗、频率及质量边界。
13. [FP16 模型分析与后续优化](fp16-model-analysis.md)：实际权重/ONNX/Inspector 结构、计算量，已有资源数据补全与待执行板端 profile。
