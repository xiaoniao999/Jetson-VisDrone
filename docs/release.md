# 导出源码包

在仓库根目录运行，输出路径须为尚未使用的绝对路径。

```bash
python3 tools/check_project_docs.py
python3 tools/export_release.py --output "$(pwd)/../Jetson-VisDrone-source.zip"
```

导出器读取当前工作树，包括尚未提交的源码。包中包含 CMake 工程、运行时、CUDA 插件源码、测试、工具、实验报告和指标摘要。解压后的 `RELEASE_MANIFEST.json` 列出每个文件的相对路径、大小和 SHA256。

权重、Engine、编译好的插件、数据集、视频和采集原件在本地管理。运行推理需要与 Engine 匹配的一组插件，见[开发与运行](development.md)。实验编号、测量条件及公开结果见[实验索引](experiments/README.md)。
