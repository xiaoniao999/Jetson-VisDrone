# 用 Nsight 查看实验报告

Jetson 上采集的报告可在 Linux 主机上打开。四路视频的时间线使用 Nsight Systems，单个 CUDA kernel 的计数器和 SASS 使用 Nsight Compute。实验主机使用 Systems 2026.6.1 和 Compute 2026.4.0。

| 报告 | 打开后看什么 |
|---|---|
| V013 的 `.nsys-rep` | 展开 NVTX 和 GPU stream，按 batch ID 对齐 `Video/InputUpload` 与 `Video/InferenceCall`，观察下一批传输与当前批推理的实际重叠。[轨迹与对照结果](video-h2d-overlap-comparison.md) |
| model.5 的 `.ncu-rep` | 在 Details 中查看 Warp State Statistics、Occupancy、访存和指令，结合独立计时对照。[完整指标](model5-full-2026-11-06.md) · [访存](model5-memory-2026-11-06.md) · [Roofline](model5-roofline-2026-11-05.md) |

通过查看器的 **File → Open** 选择报告。保留了原始实验输出的机器，也可以从仓库根目录运行以下脚本，分别打开默认的 V013 时间线和 model.5 完整报告。

```bash
bash tools/open_video_trace.sh
bash tools/open_compute_report.sh
```

两个脚本都接受报告文件路径。默认文件在本地 `outputs/` 下，源码包只提供对应的实验摘要。V013 的短轨迹用于核对重叠区间，正式吞吐和尾延迟取自关闭分析器的对照轮次。
