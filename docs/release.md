# 导出源码包

在 VS Code 的「源代码管理」中暂存本次要发布的文件，填写提交说明，点击「提交」。点击「推送」后，GitHub 上的 `main` 会显示这次更新。

如果需要单独分发源码压缩包，在仓库根目录执行以下命令。将输出文件名换成一个新名称，`HEAD` 对应当前最新的本地提交。

```bash
git archive --format=zip --prefix=Jetson-VisDrone/ -o ../Jetson-VisDrone-source.zip HEAD
```

源码包包含该提交中的 C++/CUDA 实现、插件源码、Python 工具、测试和实验记录。[开发与运行](development.md)说明运行所需的数据、权重、Engine 和插件库如何准备。[实验索引](experiments/README.md)列出测量条件和结果。
