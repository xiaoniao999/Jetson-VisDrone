# Jetson GPU Python 环境：安装与适配记录

最新状态（2026-10-19）：正式 venv 已安装 **OpenCV 4.11.0.86**，与 PyTorch 2.14.0+cu130 / torchvision 0.29.0+cu130 配合，在实际 Orin 上通过安装后像素及 GPU 四图验收，数量为 **99 / 95 / 12 / 0**。三阶段测速 `pipeline_20261019_abc_v2` 已完成并通过主机审计，见[实测结果](results/optimization-benchmark-2026-10-19.md)。当前环境可复用，不必重复安装或重新执行一次性的 activation。新建环境清单已固定为 4.11.0.86。

最初的板端诊断为 Ubuntu 24.04.4 / aarch64 / Python 3.12.3、JetPack 7.2.1-b49、L4T 39.2.1、CUDA Toolkit 13.2.2、TensorRT 10.16.2.10，GPU 为 Orin（8.7）。当时找到的 Python 均没有 torch、torchvision、ultralytics 或 pip，测速在依赖检查阶段停止。以下保留新建环境与下载恢复流程；当前已完成适配。

## 来源与适配边界

候选是 [PyTorch 官方 CUDA 13.0 ARM64 索引](https://download.pytorch.org/whl/cu130/torch/)中的 `torch==2.14.0+cu130`，以及 [torchvision 官方索引](https://download.pytorch.org/whl/cu130/torchvision/)中的 `torchvision==0.29.0+cu130`。两者有 CPython 3.12 / aarch64 wheel；固定下载地址和 SHA256 见 `tools/jetson_gpu_python.json`。版本与主机已有 2.14.0 / 0.29.0 对齐。

这是 PyTorch 官方通用 ARM64 CUDA 包；上面的四图验收是本项目在实际设备上的结果，不等于 NVIDIA 为 JetPack 7.2.1 单独认证了这个 wheel。[NVIDIA Jetson PyTorch 发布表](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html)不能作为该候选在本机通过认证的依据。架构警告保留在原始日志中；正式性能已完成本轮测量，Python 全量 AP 仍待验证。

对实际 torch wheel 中 `torch/lib/libtorch_python.so` 的只读检查得到架构字符串 `sm_80 sm_90 sm_100 sm_110 sm_120`，没有显式 `sm_87`。该字符串不能单独证明兼容或不兼容；脚本必须执行真实 GPU 运算、FP32 矩阵乘法、卷积和 torchvision GPU NMS，失败即停止。通过基础算子后，正式测速前仍须通过现有四图模型检查。

wheel 自带依赖的 CUDA 版本为 13.0，系统 Toolkit 是 13.2.2。[NVIDIA CUDA 兼容说明](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)列出 CUDA 13.x 的驱动门槛为 580；实际驱动 595.71.05 满足这一门槛。这不等于证明所有 ARM64 库适配 Tegra，实际板端验收仍是必要条件。两个阶段的实际 CUDA、cuDNN 和框架版本会写入记录。

## 下一大步的具体改动

1. 在项目外新建 `/home/zhang/.venvs/jetson-visdrone-gpu`，拒绝覆盖已有目录。只有系统缺少 ensurepip 时，才用 apt 安装 `python3.12-venv`。
2. 在新环境内安装上述 GPU wheel 和二进制依赖；torch / torchvision 使用官方索引给出的 SHA256 校验。CUDA Python 库随 pip 依赖装入此环境，不更换系统 CUDA、驱动或 TensorRT。
3. 验收 GPU 算术、FP32 矩阵乘法/卷积与 CPU 参照的一致性、GPU NMS；不允许用 CPU 回退通过。
4. 固定 `numpy==2.5.2`、`opencv-python==4.11.0.86`、`ultralytics==8.4.163`，执行 pip check，再跑一遍 GPU 验收和测速依赖检查。不会使用主机 CPU requirements 安装 torch。先前 5.0.0.93 的安装快照保留为历史证据。
5. 在项目 `outputs/jetson_gpu_python_随机批次/` 保存安装日志、pip 下载报告、最终包版本、GPU 检查结果及 `ENVIRONMENT_READY.txt`。任一步失败不会写完成标记；保留环境和日志供排查。

torch wheel 约 454 MB，额外 CUDA 和 Python 依赖还会下载数 GB。安装时间取决于板端网络。板端当前空闲磁盘约 186.68 GiB；安装脚本不启动检测模型或正式测速，也不修改功耗模式。

## 确认前：本地预览

```bash
cd /home/zls/workspace/Jetson-VisDrone
bash tools/setup_jetson_gpu_python.sh --plan
```

该命令只展示方案，主机也可以运行。预期看到 `four_image_validated_configuration_performance_pending`、五个固定版本和安装目标路径；它不创建环境。

## 用户确认后：在主机 VS Code 终端执行

下面是待审阅的完整命令。安装需要交互 SSH，不能通过管道将脚本送入远端 bash，否则会影响 sudo 密码输入。

```bash
cd /home/zls/workspace/Jetson-VisDrone
rsync -av tools/setup_jetson_gpu_python.sh tools/check_jetson_gpu_python.py \
  tools/jetson_gpu_python.json tools/jetson_gpu_install_support.py \
  zhang@192.168.50.2:/home/zhang/Jetson-VisDrone/tools/
ssh -t zhang@192.168.50.2 \
  'cd /home/zhang/Jetson-VisDrone && bash tools/setup_jetson_gpu_python.sh --install'
```

按需输入 SSH 密码和远端 sudo 密码；apt 可能还要求确认安装 venv 支持。下载时会持续显示 pip 进度。成功应出现两组下列 GPU 验收结果（安装检测依赖前、后各一遍）：

```text
PASS: gpu_arithmetic
PASS: fp32_matmul
PASS: fp32_convolution
PASS: torchvision_gpu_nms
...
[5/5] PASS: isolated Python environment and actual GPU primitive checks
JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python
Evidence: /home/zhang/Jetson-VisDrone/outputs/jetson_gpu_python_...
```

只有出现最终 `[5/5] PASS` 才继续主机依赖检查：

```bash
JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python \
  bash tools/run_pipeline_benchmark.sh --check
```

预期走完 `[1/5]` 至 `[5/5]`，末尾为 `PASS: dependencies, clock, model, engine, implementation and workload checked`。这会补传可信 checkpoint 等输入，尚不运行正式测速。后续启动测速时也必须带上相同的 `JETSON_PYTHON`。

若 GPU 算子失败，把 `Evidence:` 路径及完整报错保留下来，先排查候选包与设备适配。此时不能称环境已适配，也不能跳过 Python 阶段补出对照成绩。下一大步仍是四图验收和 A→B→C 的真实测速，D 等 FP16 全量质量通过后再加入。

## 下载很慢时：选源并复用部分安装

官方 PyPI 下载 cuDNN 达到约 52 kB/s 时，不必删除环境重新开始。先在原安装窗口按一次 Ctrl+C，等待回到主机提示符，再运行下列主机命令。`oKKMVRd9` 是这次用户实际输出中的原安装证据目录；其他批次应使用自己的原始路径。

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  rsync -av tools/setup_jetson_gpu_python.sh tools/check_jetson_gpu_python.py \
    tools/jetson_gpu_python.json tools/jetson_gpu_install_support.py \
    tools/benchmark_python.py \
    zhang@192.168.50.2:/home/zhang/Jetson-VisDrone/tools/
  ssh -t zhang@192.168.50.2 \
    'cd /home/zhang/Jetson-VisDrone && JETSON_PYPI_INDEX=auto bash tools/setup_jetson_gpu_python.sh --resume outputs/jetson_gpu_python_oKKMVRd9'
  JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python \
    bash tools/run_pipeline_benchmark.sh --check
)
```

脚本先检查原安装清单未变、现有环境确实为独立 Python 3.12 venv，且旧 pip 安装没有继续运行。只复用环境，不删除已下载文件或 pip 缓存；新日志保存到另一个输出目录，并记录原批次。

`JETSON_PYPI_INDEX=auto` 在**实际执行机器**上并行测试官方 PyPI、[清华镜像](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)、[阿里云镜像](https://mirrors.aliyun.com/pypi/simple/)和[华为云镜像](https://repo.huaweicloud.com/repository/pypi/simple/)。每个源最多读取 2 MiB 包内容，要求相同版本 cuDNN 的索引 SHA256 与已核对的官方元数据一致，然后选择样本速度最快的可用源。实际长时间下载速度可能不同；输出 `MIRROR ... MB/s`、`SELECTED:` 和 JSON 证据。

变更仅作用于这次 pip 命令的依赖索引，不改全局 pip 配置。torch / torchvision 保留固定的官方 CUDA wheel 地址与原 SHA256，不切换成镜像默认 torch 或 CPU 包。完整文件由 pip 校验，GPU 算子验收照常执行。完整缓存可能复用，尚未下载完的 cuDNN 可能重新下载，不承诺按字节续传。
