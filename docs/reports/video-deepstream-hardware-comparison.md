# D006：最新自研硬件输入与全 DeepStream 对照（2026-11-15）

在相同输入和输出契约下，比较自研 Graph、自研 enqueue 和 DeepStream nvinfer enqueue。三组各测两轮 120 秒，另用 Nsight Systems 采集短轨迹。[D006 正式测量](../results/video-deepstream-hardware-2026-11-15.json)

## 公平性补充（2026-11-15）

D006 使用 SDK 9.2 原版 nvinfer 的 enqueue 路径。后续 D007 在同一输入协议下引入 SDK Graph 扩展，单独测量 Graph 对两条管线的影响。[D007 对照](video-deepstream-native-optimization.md)

DeepStream 采用一次额外的同尺寸 RGBA 复制、两个准备槽和旧版 mux。测试期间 GPU 温度和 CPU 频率有变化。输入准备的时间差包含多个阶段，单次对照无法分离出复制的耗时。

## 控制条件

自研使用 V021 二进制的 V020 NVMM / `sample-aware` 推荐路径，保留最新 Graph，并增加同二进制 enqueue 控制组；`sample-ready` 未采用。双方使用同一2026-11-06 attention Engine（模型独立容量61.095431 FPS）与同序15库，Engine SHA256为 `007c6b714106adc44a939818c14e4a916136118ea8f882bd67f7d7e9c8c91d41`。没有重建模型、重测AP或修改全局选用索引。

共同条件为四路相同720p/24 Hz循环JPEG、每路固定15 Hz采样、相同采样相位与 latest/pending 规则、B4/C1、两个准备组、6 ms准入余量和7/8 EWMA；准备/推理/结果期限为150/200/300 ms。图像执行一次 VIC bilinear I420→RGBA640×360，Tensor为RGB/NCHW FP32、相同主机float归一化LUT、上下140行灰114；11类解析/NMS和JSONL整行flush可用边界保持。

实际顺序为 Graph A → enqueue A → DeepStream A → DeepStream B → enqueue B → Graph B。各轮120秒，使用同一发送器、有界日志和资源采样，正式轮次不开 profiler。

## 正式结果

| 路径 | 及时结果 FPS | 结果年龄均值 ms | 合并P99 ms | 候选损失 | 检测CPU等效核 | 检测PSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| 自研 NVMM / Graph | 59.404 | 132.967 | 188.651 | 0.862% | 0.378 | 877.643 |
| 自研 NVMM / enqueue | 57.900 | 144.643 | 191.538 | 3.363% | 0.526 | 873.881 |
| 全 DeepStream / nvinfer enqueue | 58.233 | 150.923 | 196.258 | 2.807% | 0.575 | 890.715 |

FPS只计120秒输入窗口内完成且年龄≤300 ms的真实结果；P99合并两轮所有交付帧，包含末端排空，不能取两轮P99平均。候选损失分母为已选帧，24→15 Hz计划跳帧另列。PSS为每轮检测进程稳态中位数再平均，不是整板内存或全部显存。

两轮FPS分别为 Graph **59.875 / 58.933**，自研enqueue **58.100 / 57.700**，DeepStream **58.267 / 58.200**。本轮Graph的及时吞吐、P99、CPU和PSS均优于原生组；但两个enqueue组平均吞吐仅差**0.333 FPS**，小于自研enqueue两轮的0.400 FPS变化，不能据此断言框架吞吐存在稳定胜负。原生相对自研enqueue的合并P99高4.720 ms；具体差异见下方Systems分析。

六轮各发送11,520帧，进入解码账本数均为11,520；准备/推理过期和迟到均为0，候选损失来自覆盖。捕获计数在两框架中的边界不同，不能把账本差值解释成物理USB丢帧。

## Systems解释

三份轨迹分别得到44/44/42个完整关联批，均为337个模型kernel。Graph每批一次提交，两种enqueue均337次；Graph模型跨度66.022ms、内部空隙0.147ms，self/native enqueue分别67.869/67.992ms和0.624/0.635ms。两个enqueue的模型执行接近，没有证据说明nvinfer把同一Engine算得明显更慢。

原生相比自研enqueue，平均结果年龄多6.280ms，其中输入准备交付多5.261ms。轨迹显示取候选→最后mux输入10.020ms，收齐→mux输出仅0.120ms，mux→Tensor就绪7.486ms；不能把全部准备时间都称作GPU计算或组批等待。下一批准备在前批模型结束前完成的比例为43/43、43/43、41/41，均发生真实重叠，所以准备变慢主要影响帧的新鲜度，不等量增加吞吐周期。

自研有约0.413ms实D2D复制，原生没有这条固定输入复制；原生enqueue批间gap比自研enqueue少0.506ms，与其本轮吞吐略高方向一致。原生还保留整批解析/metadata后才交付结果的SDK边界，自研逐帧NMS后即可flush；NMS语义与结果行计时边界相同，早期帧可用时机仍有结构差异。

GPU温度中位数随顺序由69.109升至76.843°C，采样到的GPU频率均1.02GHz，CPU频率会变动。Graph首尾采样→取候选等待由12.176增至30.886ms，显示接近15Hz容量边缘时的相位/排队放大，不能把平均年龄变化全说成计算节省。Graph节点软件跟踪也会额外增加提交耗时，正式FPS/P99仍以无profiler六轮为准。原生排除1个缺应用边界批，末端15个未完成CUPTI事件及通用提示保留。

[正式四指标图](d006-figures/01-formal-comparison.png) · [连续阶段图](d006-figures/02-latency-stages.png) · [真实中段Systems时间线](d006-figures/03-nsight-timelines.png)。

## 输入一致性与全 DeepStream 边界

一批真实四帧按实际Tensor槽重排后，4,915,200个FP32输入值逐位相同，内容区误差为0；同输入504,000个RAW输出逐位相同，234个检测框的类别、置信度与原图坐标通过核对，最大坐标误差0。这是有限同帧接入证据，不构成新的数据集AP验证。

原生路径为 `v4l2src/jpegparse/nvv4l2decoder → appsink → 应用采样/TTL → appsrc → nvvideoconvert → nvstreammux → nvdspreprocess → nvinfer`。Tensor pack和11类解析使用项目提供的官方SDK接口适配；应用负责压缩帧脱离捕获缓冲、源时间戳恢复、调度和日志。生产未调用自研捕获器、`NvmmBatchPreprocessor` 或 `TensorRTExecutor`，没有分叉SDK。调用自研库的像素oracle只属于独立诊断进程。

残余结构差异必须保留：原生预处理池有一次同尺寸RGBA **nearest** 转换复制，自研有18.75 MiB D2D到固定推理输入；原生直接消费SDK Tensor池，捕获、线程和缓冲深度由各框架决定。原生载体实际为640×360，ROI按真实尺寸去除框坐标的140像素padding偏移并裁剪，输出再乘2恢复720p。Graph与enqueue差别由第三组控制，不能把全部优势归给框架本身。

完整失败修正记录和采集证据在主报告及 `deep/outputs/nvmm_native_20261115/`。对称顺序仍不能消除温度、负载与相位漂移；本次采用同板虚拟V4L2，不能称为真实USB总线/曝光延迟测量或长期无人值守验收。
