# D007：DeepStream 独立优化与 Graph 对照

在相同 attention 引擎、输入、15 Hz 采样、150/200/300 ms 期限和交付标准下，比较自研管线、DeepStream 原生 enqueue、DeepStream SDK Graph 扩展。后两组均采用 DeepStream 硬解、mux、预处理、nvinfer 与 parser/NMS。精度沿用该引擎的 DET-val 评测。

[D007 正式测量与诊断数据](../results/video-deepstream-native-optimization-2026-11-15.json)

温度门槛通过后连续执行自研→原生→原生 Graph→原生 Graph→原生→自研，各两轮 60 秒。GPU 温度中位数 78.609–81.516°C，仍有约2.91°C缓慢降温；三组两轮平均温度接近，GPU均1.020 GHz，CPU schedutil 未锁频，不能称为严格等温测试。此前 `final_*` 与 `matched_*` 有温升偏差，仅保留作探索记录，下面只用 `steady_*`。

| 路径 | 及时结果 FPS | 平均年龄 ms | 合并 P99 ms | 额外候选丢帧率 | 检测 CPU 等效核 | 检测 PSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| DeepStream 原控制 / enqueue | 57.667 | 151.714 | 196.107 | 3.671% | 0.592 | 873.325 |
| DeepStream SDK Graph 扩展 | 58.800 | 149.900 | 195.960 | 1.669% | 0.442 | 948.424 |
| 自研 NVMM / Graph（V021） | 58.367 | 144.449 | 191.149 | 2.503% | 0.388 | 861.071 |

FPS 只计输入窗口内及时完成的结果，P99 合并两轮交付帧；候选丢帧率不包含 24→15 Hz 计划跳帧。PSS 是检测进程页表口径。Graph 相对原生吞吐 +1.133 FPS，CPU 减少 25.28%，但 PSS 增加 75.099 MiB。

短时 Systems 证明每批相同 337 个模型 kernel，原生 337 次提交变成一次 Graph；选定版下一批准备 42/42 均提前于前批推理结束。去复制的直读方案虽数值正确，但逐批 `cuGraphicsUnregisterResource` 等待约 49 ms，故拒绝；立即准备冷态看似更快，热态 P99 回到约 240 ms，也拒绝。最终保留原 RGBA 复制和 sample-aware，复制开销仍在。

同一 SDK Graph 后端在 `graph_direct` 诊断分支的四个真实批、16 帧中，19,660,800 个输入 FP32 值、2,016,000 个 RAW 值逐位一致，922 个框对应通过；选定 `graph_copy` 复用 D006 原复制像素契约，本轮正式保留结果按源释放时刻还原素材身份对应。只是必要集成核对，不重测 AP。原有 61.095431 FPS 为独立模型容量，不等于视频整链持续吞吐；本轮也不等于四路实体 USB 或长期无人值守验收。

DeepStream 侧的运行器在独立工程中。本仓库提供自研管线、同帧校验结果和两组对照的测量数据。
