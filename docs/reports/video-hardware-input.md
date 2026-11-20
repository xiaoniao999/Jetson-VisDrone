# V020：借鉴 D005 的硬件输入路径（2026-11-13）

本轮在自研管线中接入 `nvv4l2decoder → NVMM/I420 → VIC RGBA → CUDA RGB/NCHW`，保留原采集、固定采样、候选替换、单 context TensorRT Graph 和结果交付。CPU 路径仍为缺省，可用 `--video-path nvmm` 显式选择硬件路径。模型仍是2026-11-06 attention Engine，未重建模型或重跑 AP。

进一步解释CPU、新鲜度与吞吐改善的来源，见[配对Nsight Systems原因分析](video-hardware-input-causes.md)，含真实时间线和相同采样tick的源帧核对。

## 为什么做这一项

[D005 数据](../results/video-deepstream-attention-2026-11-09.json) 的同条件数据表明，CPU JPEG 的前段年龄约 20.729 ms，原生硬解约 4.790 ms；CPU 占用约 2.324 / 0.567 核。模型服务时间仍约 68 ms/B4，所以本轮的主要目标是降低输入年龄和 CPU 消耗，不能从解码提速直接推导端到端 60 FPS。

没有搬入 DeepStream 的 `nvinfer` 或增加 context。只借鉴已经有证据的输入处理方法：全量解码压缩源；固定采样之后才做 RGBA 转换；持有 NVMM surface 到设备准备完成；推理消费设备 Tensor。

## 实现与内存所有权

```text
四路 V4L2 MJPEG 24 Hz
  → 复制压缩包并立即归还 V4L2 缓冲
  → 每路独立 appsrc/jpegparse/nvv4l2decoder，输出 NVMM/I420
  → 原固定 15 Hz 采样、可替换候选、150/200 ms 过期规则
  → 两个准备槽：VIC 640×360 RGBA + CUDA 114灰边/RGB/NCHW/byte÷255
  → ready event → D2D 至固定 Graph 输入 → 单 context 推理
  → 原有结果缓冲、NMS、JSONL 交付
```

每个准备槽拥有 4 张持久 RGBA surface、CUDA/EGL 映射、18.75 MiB FP32 设备 Tensor、独立 stream 与 ready event。两个槽合计 37.5 MiB 设备 Tensor，替代旧路径两个同尺寸 pinned CPU 输入缓冲；RGBA surface 和硬解池另占内存，最终披露实测 PSS、已知设备分配与系统可用内存旁证，不能只用这两个缓冲判断总内存下降。PSS 是进程页表可见的比例驻留内存，不能当作 CUDA/NVMM 的全部物理分配；整机可用内存也不能直接归因给单一进程。

压缩 JPEG 会复制；D2D 模型输入也仍存在。本轮消除的是 BGR 像素下载和运行期间每批模型输入 H2D，不能称全链零复制。CUDA Graph 输入地址固定，不重绑 TensorRT 输入、不增加第二个模型 context。下一批准备在独立 stream 上完成，但是否实际与当前推理的 GPU 活动重叠，要看 Systems 轨迹。

NVMM 样本持有解码器生命周期，直到 VIC/CUDA 读取结束才释放。唯一请求 PTS 在 jpegparse 后恢复并核对返回，避免 parser 改写 PTS 后错误关联帧。硬件解码失败后直接终止，不能将后续旧输出当作新输入；同时修复最后采样结束后才出现的 capture 错误可能漏报的问题，正常 join 后再次传播已存异常。

## 必要检查及证据

1. **板端编译**：主机没有 NVMM/CUDA SDK，必须在实际 Jetson 上验证 EGL/NvBufSurface ABI；已通过 CUDA 13.2 / GStreamer 1.24.2 编译。
2. **实际输入契约**：所有权和像素管线发生改变，必须验证帧对应、颜色通道、灰边和设备输入。使用 4 路各 3 张真实 JPEG，交替两个准备槽，补灰并保留旧 surface 后重放，共 5 组。
3. **同 Tensor 推理对照**：从实际设备准备结果下载 Tensor，再通过 pinned 和设备 D2D 两种入口送入同一 Graph。24,576,000 输入值及 2,520,000 RAW 输出值逐位一致；两槽互不覆盖、保留旧 surface 重放均通过。
4. **完整四路账本**：短测需核对所有源帧、候选、批次和结果，才能区分计划跳过、覆盖和真正过期，避免用日志尾部伪装完整 P99。
5. **短 Systems 轨迹**：用于确认 H2D 被消除、D2D 如实存在、下一批设备准备实际重叠；诊断轮不参与性能排名。

实际 VIC RGBA 对应的 RGB/NCHW、114 灰边和归一化 LUT 逐位通过。NVMM/VIC 与 OpenCV 的图像内容存在差异：12 图 RGB 像素字节 MAE **0.7310**、P99 **7**、max **30**；R/B 交换参照 MAE **22.6973**。同 Tensor RAW 一致只证明传递/推理正确，不证明两种解码/插值的 AP 等价；本轮未重测 AP。

证据：`outputs/video_nvmm_20261113_v1/contract_v1/report.json`（板端），主机归档后位于该目录的 `board/contract_v1/`；5 组实际 Tensor/RAW 一并保留。主机定向 `realtime_candidates_test` 验证 EOS 后错误传播。

## 对照条件与完整结果

固定同一 Engine `007c6b714106adc44a939818c14e4a916136118ea8f882bd67f7d7e9c8c91d41` 和 V019 的 15 库身份；复用已核对清单，不重复计算模型摘要。双方同一新二进制、同一发送器、四路 720p/24 Hz MJPEG、15 Hz 检测、sample-aware、compact、Graph/C1、同样的遥测与有界日志。

顺序 CPU A → NVMM A → NVMM B → CPU B，各 120 s。CPU 参数 lookup / 4 workers，硬件路径由 VIC 和一个准备线程执行；`effective_cpu_prepare_workers=0` 明确不冒充 4 个 CPU 图像准备线程。CPU/PSS 观察排除前 10 s，吞吐按整个源窗口内及时结果计数；结束后排空结果仍参与完整年龄统计。仍是同机虚拟 V4L2 摄像头，年龄不含曝光、真实 USB 和显示。

四轮均 exit 0，遥测缺失 0。两轮合并结果如下；P99 是每种路径全部已交付帧合并后的精确分位数，不是四舍五入直方图，也不是两轮 P99 的平均。

| 指标 | CPU | NVMM | 变化 |
|---|---:|---:|---:|
| 及时吞吐 | 57.8333 FPS | 59.2500 FPS | +2.45% |
| 平均帧年龄 | 157.746 ms | 143.759 ms | −13.987 ms |
| 合并 P95 | 196.640 ms | 180.736 ms | −15.903 ms |
| 合并 P99 | 205.187 ms | 190.786 ms | −14.401 ms |
| 最大年龄 | 222.555 ms | 197.134 ms | −25.421 ms |
| 候选覆盖丢帧 | 504 / 3.502% | 164 / 1.140% | −340 |
| 过期 / 晚结果 | 0 / 0 | 0 / 0 | 无 |
| 检测 CPU | 2.332 核 | 0.382 核 | −83.63% |
| 检测 PSS 样本均值 | 603.017 MiB | 899.694 MiB | +296.678 MiB |
| 检测+发送 PSS 均值合计 | 863.296 MiB | 1159.975 MiB | +296.679 MiB |

| 实际顺序，每轮120秒 | FPS | mean ms | P99 ms | 覆盖丢帧 | GPU温度中位数 |
|---|---:|---:|---:|---:|---:|
| CPU A | 58.300 | 157.228 | 205.050 | 196 | 68.7℃ |
| NVMM A | 59.400 | 142.729 | 190.038 | 64 | 73.5℃ |
| NVMM B | 59.100 | 144.794 | 191.252 | 100 | 75.6℃ |
| CPU B | 57.367 | 158.272 | 205.309 | 308 | 77.1℃ |

ABBA 减少顺序影响，但不能消除会话升温；不声称已证明热降频，也不拿历史 D005 的另一日数字替代本轮控制。

**账本与输入对应。** 四轮共 46,080 源帧全部采集解码，28,116 个结果、7,029 批；每轮每路源 ID 覆盖 100%、缺口 0，所有有效 mask=15，结果无重复，批次顺序完整。每轮 7,196 候选、4,324 固定采样计划跳过、启动空槽4、missed tick0。每轮恰有4帧窗口后排空，FPS 已排除，完整年龄分布包含。真实 JPEG/设备 Tensor 契约与运行期源→采样→批次→结果关联同时通过，作为没有串批的两类证据。

### 改善来自哪里

同一批已交付帧上的连续阶段均值可相加，独立阶段 P99 不能相加。

| 连续阶段，ms | CPU | NVMM |
|---|---:|---:|
| 源计划→解码完成 | 20.807 | 4.905 |
| 解码完成→固定采样 | 20.631 | 20.189 |
| 采样→取批 | 30.258 | 30.639 |
| 取批→准备完成 | 8.855 | 12.382 |
| 准备完成→推理提交 | 6.179 | 6.202 |
| 推理调用 | 68.763 | 67.129 |
| 推理完成→交付 | 2.252 | 2.314 |

主要确定收益是前段减少 **15.903 ms**；设备准备反而增加 **3.527 ms**。NVMM 独立阶段的 VIC host 调用约10.619 ms、pack event约2.314 ms，它们会交叠，event跨度也包含等待，不能把两项直接相加或当纯硬件工作时间。旧 H2D约0.761 ms，新 device-input事件约0.478 ms；后者包含ready依赖与D2D。GPU inference event 67.741→66.428 ms 是同场观测，不能据此推断某个 kernel 或内存带宽单独变快。

NVMM 两轮共3,555个相邻批，下一批准备都早于前批推理完成，平均提前约5.89 ms；CPU有53个相邻批准备偏晚。硬件准备虽比CPU准备长，但本轮双缓冲足以覆盖其服务时间。

### 内存与短时稳定性

NVMM 检测 CPU 两轮为0.380/0.383核。排除前10秒，比较 `[10,40)` 与 `[90,120)` 秒各6个PSS样本：NVMM中位数变化为+0.367/+0.357 MiB；CPU为+1.492/+0.191 MiB。硬件路径在这两个120秒观察窗没有持续大幅增长，但这不是30分钟或长期泄漏验收。

整机 MemAvailable 中位数按ABBA顺序为4061.906、3522.887、3532.074、3927.918 MiB。CPU前后自身有约134 MiB变化，所以不将整机差额全部归给硬解。**PSS增加约297 MiB是真实代价，不能称“内存也更优”。** 仅凭当前汇总不能将增量精确分解到解码池、CUDA/EGL、SDK映射或设备分配；下一项内存调查应记录启动阶段的分配/映射，再决定减少哪一部分，不能先盲减 surface 数造成池耗尽。

## Systems：确认实际设备重叠

单独20秒诊断，在约3.059秒采集窗口内，44个完整Graph（批149–192）每批337个kernel、337个唯一node，均通过实际CUDA launch correlation归属。45个完整PrepareBatch各有4个pack kernel；对可配对的模型批b与准备批b+1，**44/44发生真实GPU kernel交集**，合计11.685312 ms，占这些pack GPU时间的67.5001%。这是kernel执行区间的交集，排除了Graph内部空隙；JPEG/VIC硬件执行不在CUDA kernel统计里。

完整关联批里：**H2D=0**；D2D为44×19,660,800字节（每批18.75 MiB）；D2H为44×2,016,000字节。模型Graph未改变，输入地址保持固定。

导出包含NVTX/CUDA/CUPTI可能缺失和OSRT未收集的警告，不能宣称整份采集无遗漏。保留9个未归属pack：窗口内8个与两批过期补灰路径吻合，窗口后1个属于边界活动；不强行归入44个模型批。诊断启动附近发生过期补灰，正式四轮未发生过期；诊断数据不混入性能排名。44个完整Graph的节点覆盖成立，并不消除导出对其它活动的警告。

## 采用决定与复核

采用为**优先延迟和CPU占用的可选硬件路径**。本轮同时改善吞吐、新鲜度和CPU，但PSS上升；CPU仍保留为缺省和低内存对照，不宣称存在所有维度同时最优的配置。未达到持续60 FPS，未完成真USB、长期稳定性或新前处理AP验收。固定采样和单模型服务周期仍占主要年龄，当前证据不足以支持为了凑轮次继续改参数。

[结构化完整结果](../results/video-hardware-input-2026-11-13.json)。主机原始归档 `outputs/video_nvmm_20261113_v1/evidence.tar.gz` 包含实际二进制、输入/RAW、四轮全量日志、Systems `.nsys-rep`/SQLite、模型身份引用及 `source-v2.tar.gz`。仓库随后仅整理了一处warmup缩进，与实测源码忽略空白完全一致；记录见 `host_checks/source-format-note.txt`。

仅离线重算，不重新跑GPU：

```bash
python3 tools/review_video_nvmm.py \
  --runs outputs/video_nvmm_20261113_v1/board/{cpu_a,nvmm_a,nvmm_b,cpu_b} \
  --output outputs/video_nvmm_20261113_v1/analysis.json
python3 tools/review_video_nvmm_trace.py \
  --run-dir outputs/video_nvmm_20261113_v1/board/nvmm_trace \
  --output outputs/video_nvmm_20261113_v1/trace-analysis.json
```


## 代码入口

- `runtime/nvmm_mjpeg.cpp`：硬件解码、请求对应和原生样本所有权。
- `runtime/nvmm_preprocess.cu`：持久 surface、VIC、CUDA pack、ready event 和显式 D2D。
- `src/detect_video_realtime.cpp`：保留原调度并选择输入路径。
- `tools/run_video_uvc_stability.py`：启动参数与进程 CPU 累计秒遥测。
- `tests/nvmm_pipeline_contract_test.cpp`：真实 JPEG、两槽、灰边、RAW 与生命周期证据。
