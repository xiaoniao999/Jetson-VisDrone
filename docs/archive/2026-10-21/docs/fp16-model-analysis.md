# 从现有 FP16 开始的模型分析与优化

当前先完成模型分析、FP16 基线和实际瓶颈定位，再讨论 INT8。继续使用已通过质量检查的 Engine，不重新导出 ONNX 或重建 FP16。

2026-10-21 已实际完成本地结构分析和历史测速数据补全。Jetson 未连接，独立 trtexec、逐层 profile 和当前运行环境兼容性检查尚未执行。

## 已完成的第一阶段

| 为什么检查 | 使用工具 | 实际结果 | 含义 |
|---|---|---|---|
| 确认分析的是项目选定权重 | SHA256、可信 checkpoint、安装版本源码 | 原始参数 58,833,978，24 个顶层模块，11 类 | 不依赖结构 JSON 才能分析；旧 JSON 仅交叉核对 |
| 区分训练 checkpoint 与部署路径 | PyTorch 前向 hooks、Detect 源码、fuse() | 实际 end2end=False；融合后移除 one2one，参数 55,646,253 | 不能把未部署检测分支算进 Engine 参数量 |
| 计算各模块工作量 | PyTorch 官方 FlopCounterMode、ONNX 形状推断和独立公式 | Conv/MatMul 合计 193.9728384 GFLOPs，二者完全一致 | 只统计这些算子、2 FLOPs/MAC；不是实测耗时或全算子 FLOPs |
| 确认注意力、融合与部署图 | ONNX checker、保存的 Engine Inspector | 630 个 ONNX 节点，334 个 TRT 层，68 个 Reformat | 注意力在 10 和 22；数量只能提供 profile 候选 |

Conv-BN 已在 PyTorch 融合后导出，ONNX 中没有 BatchNormalization。Engine 使用 FP32 输入输出、内部 mixed FP16/FP32、raw One-to-Many 加外部 class-aware NMS。原始配置中的 end2end=True 不代表实际导出使用 One-to-One。

```mermaid
flowchart LR
    I["1×3×640×640"] --> B["Backbone 0–10: Conv / C3k2 / SPPF / C2PSA"]
    B --> N["Neck 11–22: Upsample / Concat / C3k2 / stride-2 Conv"]
    N --> P3["16: 384×80×80"]
    N --> P4["19: 768×40×40"]
    N --> P5["22: 768×20×20; includes PSA"]
    P3 --> D["Detect 23: One-to-Many"]
    P4 --> D
    P5 --> D
    D --> O["1×15×8400"]
    O --> M["External class-aware NMS"]
```

[完整结构报告](results/model-structure-2026-10-21.md)给出逐层输入输出、参数、计算量、分组、静态候选与验证口径。

## 第二阶段：已建立的证据与待补部分

重用 2026-10-19 的 `pipeline_20261019_abcd` 原始数据，验证清单中 191 个文件哈希，独立重算 FP16 两轮 800 请求。从原始 tegrastats 额外恢复了利用率和共享 RAM，未运行新板端推理。

固定 batch=1、640×640、16 张真实 JPEG、每轮预热 50 次和正式 400 次，CUDA 预处理与 pinned 内存。平均端到端 53.484600 ms、P50 53.889375 ms、P95 79.860394 ms；循环吞吐 18.691564 请求/秒。推理事件区间平均 34.886330 ms，读图解码 16.288770 ms。

正式窗口 379 个监控样本，100 ms 间隔、时间戳精度 1 秒。CPU 温度最小/平均/最大 **55.562/55.987/56.437°C**，GPU **57.437/59.066/59.937°C**；实际板级功耗 **12.379/15.378/15.914 W**。观测 CPU **364–1344 MHz**、GPU **509–917 MHz**、EMC **3199 MHz**，功耗模式 25W（id 1）；没有锁频或无降频结论。

系统 CPU 利用率平均 8.676%、GPU 68.361%，共享 RAM 已用平均 1995.121 MB、范围 1749–2028 MB、系统总量 7485 MB。CPU 是列出核心平均忙碌率，RAM 为系统共享内存；进程 RSS 和 Engine 分配内存仍缺失。[基线补全报告](results/fp16-baseline-2026-10-21.md)保留所有最小/平均/最大值、各阶段计时、限制和原始派生 CSV 路径。

下一大步连接 Jetson 后再实施：

1. 核对 GPU、TensorRT、CUDA、设备时钟、Engine SHA256，先尝试反序列化现有 Engine，保存环境和兼容性证据。
2. 保留当前应用基线，另做同 Engine 的 trtexec 纯推理测试；只用 `--loadEngine`，记录真实输入张量、预热、正式次数和时间边界。TensorRT 10.16 的 `--warmUp` 单位为毫秒，`--iterations` 是最少次数，必须记录实际次数，不能误写成严格预热 50 次或正式恰好 400 次。
3. 正式测速不挂 profiler；逐层测试另用 `--dumpProfile --exportProfile --separateProfileRun`。不得把 profiler 下的延迟当成原始基线。
4. 同步采集温度、实际板级功耗、频率、功耗模式、CPU/GPU 利用率和系统 RAM；补推理进程 RSS、可用的引擎分配指标。启动/预热与正式窗口分开保存。
5. 有逐层证据后，再选择 Nsight Systems 诊断计算、空闲、同步与格式转换。Nsight Compute 是否可用、硬件计数器权限另行实际探测。

这些板端步骤尚未执行，不能把现有 Inspector 当成逐层性能 profile。当前环境未连接，不作“已确认当前兼容”的结论。

## 优化顺序与验收

| 优先级 | 当前证据 | 下一项措施 | 复杂度与精度风险 |
|---|---|---|---|
| 1 | TRT 事件区间约占端到端 65.23% | 先 profile，定位占时层和 kernel，再选择融合、同步或其他调整 | 诊断成本较低；后续改动风险按实际方案评估 |
| 2 | JPEG 读取解码约占 30.46%，逐图片差异明显 | 保持输入与检测配置，对解码实现/调度做单因素实验 | 调度复杂度中等；像素或顺序变化必须回归 |
| 3 | GPU 输入阶段约 1.24 ms、后处理约 0.42 ms | 先核对复制/分配是否有可观开销 | 预计端到端空间较小，避免优先重写 |
| 后续 | 尚无 INT8 实测 | 完成 FP16 定位与 best.pt 全量精度参照后，再研究 PTQ | 校准和精度风险更高，当前不启动 |

每轮只改变一个主要因素，保留原始 FP16；每项优化都对比端到端、阶段计时、P50/P95、资源与质量。无收益的修改如实记录。模块计算量、参数量和 Reformat 数量都不能直接替代逐层运行时间。

已有 FP16 全量 AP 对照的参考是 **TensorRT FP32**，并未完成原始 `best.pt` 的全量 AP。后续应固定数据、One-to-Many、预处理和 NMS，补齐原生 PyTorch 的 mAP50、mAP50–95、各类 AP、Precision/Recall 及小目标/密集场景分析；先明确使用官方 DET 口径还是额外诊断口径。

## 本地复现与结果位置

已完成结果保留在 `outputs/model_fp16_analysis_20261021/`。下列命令选择一个未占用目录；不需要 Jetson，也不构建 Engine：

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  analysis_run="outputs/model_fp16_analysis_$(date +%Y%m%d_%H%M%S)"
  .venv/bin/python tools/analyze_fp16_project.py structure --output "$analysis_run/structure"
  .venv/bin/python tools/analyze_fp16_project.py baseline --output "$analysis_run/baseline"
  .venv/bin/python tools/plot_fp16_analysis.py "$analysis_run"
  .venv/bin/python tests/fp16_project_analysis_test.py
  cat "$analysis_run/structure/ANALYSIS_COMPLETE.txt"
  cat "$analysis_run/baseline/ANALYSIS_COMPLETE.txt"
)
```

正确时看到结构分析、800 请求及 379 监控样本重算、图表生成三条 `PASS`，4 项检查为 `OK`。新目录内有结构报告与 JSON、逐模块/ONNX/Engine CSV，FP16 基线 JSON、逐请求/监控/逐图片 CSV，以及 PNG/SVG 图表。结构 JSON 可选；若有其他可信权重，应先建立对应身份和导出契约，不直接绕过哈希检查。

脚本默认拒绝覆盖已有结果；失败保留 `INCOMPLETE.txt`，不产生完成标记。历史实验和质量验收代码保持原样。

依据：[PyTorch 官方 FLOP Counter](https://docs.pytorch.org/docs/stable/generated/torch.utils.flop_counter.FlopCounterMode.html)、[TensorRT 10.16 选项源码](https://github.com/NVIDIA/TensorRT/blob/release/10.16/samples/common/sampleOptions.cpp)、[TensorRT 性能测试说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html)、[NVIDIA tegrastats 定义](https://docs.nvidia.com/jetson/archives/r34.1/DeveloperGuide/text/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html)。具体算子公式及 head 路径同时保存本地安装版本源码哈希。
