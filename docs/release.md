# 导出源码包

在仓库根目录按 Git 提交导出源码包。示例使用当前提交 `HEAD`，也可指定标签或提交号。

```bash
git archive --format=zip --prefix=Jetson-VisDrone/ -o ../Jetson-VisDrone-source.zip HEAD
```

源码包包含该提交中的 C++/CUDA 实现、插件源码、Python 工具、测试和实验记录。[开发与运行](development.md)说明运行所需的数据、权重、Engine 和插件库如何准备。[实验索引](experiments/README.md)列出测量条件和结果。
