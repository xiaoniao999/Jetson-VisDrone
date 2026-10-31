**10-31 当前选用模型已确定：按用户明确指示采用 m8_m2unary_l5，先停止优化。** 用户原话“就用这个模型了先不优化了”。当前引擎7b2058c21fa6a10af9615c96c1bad58bfba403149a572deed9965a7c91d64ab3，B4/C1/CUDA Graph，两次正式全部合并60.019570 FPS；AP28.120879%、AP50 48.089781%，原精度门槛通过。用户已知复测及P99情况后选择采用，自动性能门槛未通过的历史记录保持不变，不再以该门槛阻止本次选用。引擎、ONNX和13份运行库已固定归档；不再推进model.14或其他优化、重建或重测，等待用户后续新任务。无活动GPU作业或待认证。当前模型选择以本段及current-selected-reference为准；运行中的部署服务未切换，视频端到端/长稳仍未单独验收。[当前模型索引](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-current-selected-reference.json)；[选用记录](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)；[模型文件](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/model.engine)。下方为保留的历史实验结果，旧“未采用”描述不代表当前选择。

**10-31 同一模型复测完成：本次60.076328 FPS，两次正式合并60.019570 FPS，平均容量到60但严格稳定验收未过。** 使用完全相同的m8_m2unary_l5引擎7b2058c2…、参照引擎及13份运行库，不重建或改精度。上次候选59.962919/参照59.716988 FPS，本次候选60.076328/参照59.868830 FPS；全部16轮、6400批/25600图合并为候选60.019570/参照59.792813 FPS（+0.379237%），未挑选较快轮次。八组配对七组更快，一组略慢；本次GPU P99增加0.351105 ms/B4，全部原始批次重新合并后GPU/RAW P99增加0.015579/0.045056 ms/B4，未满足预设全配对和尾延迟条件，候选仍未采用。模型和精度证据保持不变，原FP16相对精度门槛通过；两轮均三份审计一致、RAW/Event错误0。平均吞吐约60，不等于长期稳定60或视频端到端60。部署未替换，所有复测入口已结束，无待sudo或GPU作业，请勿重跑。[复测摘要](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RESULT_OVERVIEW.json)；[全部复测及合并数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RETEST_RESULT.json)。下方保留上轮历史结果。

**10-31 next60正式验收完成：候选59.962919 FPS，未达60，因P99回退不采用。** model.8四处残差融合＋model.2两处普通残差紧凑映射完成548张全验证及八轮Graph B4 C1正式配对；同轮参照59.716988 FPS，候选快0.411826%，四组配对均快，但GPU/RAW P99分别增加0.301025/0.289344 ms/B4，未满足预设尾延迟条件。候选AP28.120879%、AP50 48.089781%，比当前参照AP高0.047317个百分点；相对原FP16 B4 AP低0.413825个百分点，原整体/逐类门槛全部通过。权重、量化尺度、输入640与精度门槛保持；局部数值一致，整网重建8处Cask变化，548份RAW不逐位相同。3200批/12800图、2独立Profile、板端/本机/独立三份审计一致，RAW/Event错误0。短测60.299885 FPS不替代本次正式结果；不重复测速挑结果。当前研究参照仍为model.19融合Graph引擎6b4a3422…，旧次正式59.594667、本轮同引擎59.716988 FPS。部署未替换，视频端到端和长稳未验收。所有入口已结束、无待sudo或GPU作业，请勿重跑。下一研究优先model.14最近邻上采样及相邻量化/拼接搬运融合：参照独立Profile链约1.099664 ms/B4，仅代表可研究开销而非预期节省；实际编译已将量化前移，不能重复把此图改写当新优化。[本轮结论与下一方向](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FINAL_REVIEW.json)；[完整正式数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FULL_RESULT.json)；[当前状态](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/WORK_STATE.json)。

**10-31 model.6/model.13完整验收完成：采用m613_fused_l5为新C1研究参照。** 按用户条件先通过model.6再做model.13，局部整段耗时分别降低18.980575%/17.154532%，局部完整数值核对一致。八处C192残差融合保持原权重、尺度、640及精度门槛；同轮B4 C1 56.828925→58.022064FPS（+2.099527%）。四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.120879%、AP50 48.089781%，原整体及逐类门槛通过。完整重建有11处目标32Conv之外的Cask实现变化；548份RAW非逐位一致，整网效果不唯一归因插件。16轮/2Profile及三方审计完成，RAW物理/Event错误0；当前C1 58.022064FPS，60 FPS模型容量目标尚未达到。部署未替换，视频与长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部入口已结束，无待认证，不可重跑；下方旧进度段落为历史。

**10-31 model.6 局部验收通过，model.13按条件启动。** 四处C192残差融合保持权重/尺度，16个Conv实际tactic与现用整网一致；103,219,200个oracle INT8输出及9,830,400个完整邻域输出逐字节一致。带监控八轮配对4.289784→3.475558ms/B4（降低18.980575%），四配对全快，P95/P99与RSS改善；三方独立审计一致。仅局部收益，完整548val/整网C1尚待验收，53022参照未变。model.6入口已完成不可重跑；model.13正在独立验证。[model.6报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m6_20261031_v1/result.md)。

**10-31 model.5 稀疏硬件验证完成，未启动微调。** 仅隔离候选按输入C轴施加2:4，原量化器验证1,327,104组全部符合。TensorRT10.16.2.10在原3×3融合、去激活融合、等价打包1×1三种形式均eligible1/Chose0；HasSparseWeights=1不等于稀疏执行。12轮三方短测均值：原始2.986427ms、掩码dense2.984899ms、掩码sparse开关3.012097ms，无收益；两掩码引擎9,830,400个I8值一致仅证明实现一致，不是原模型无损。按“有收益再微调”前提停止，原精度线/权重/53022/C1 56.891761FPS保持。全部任务已结束，无待sudo，禁止重跑；当前组合结论不扩展为硬件或一切自定义内核不支持。[稀疏报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_sparse_20261031_v1/result.md)。

**10-31 model.5 无全局窗口研究已结束，未采用。** 新直接INT8 Tensor Core内核取消上一轮额外44.24MB/B4窗口，两版各9,830,400个S32与最终I8值核对一致。NCU两报告/26重放确认第一版共享读冲突8,628,285、动态指令较原生多76.65%、L1读sectors多37.80%；据此只改共享行映射。最后同轮三方短测：原生2.987490ms、直接版4.104833ms、修正版4.032107ms，仍比原生慢34.97%，不推进邻域/整网。NCU频率不同且无直接DRAM指标，不作极限/同频结论。采集入口两次错误已修复并成功采集，全部入口已结束，无待sudo，禁止重跑。当前53022/C1 56.891761FPS/AP28.073562%保持，原27core及上轮265文件未变。[本轮报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_direct_20261031_v1/result.md)。

**10-31 model.3/model.5 无损新机制实验结束，未采用。** 按用户“仍尽量无损，速度提升多少算多少”，保留原精度线。等价窗口打包＋1×1 INT8已实现，5项CPU检查通过、29,491,200个原生输出逐字节一致；当前tactic绑定后的ABBA探索短测，model.3 2.725580→4.421323ms、model.5 2.987186→3.683942ms，均更慢。独立Profile表明新增pack约1.748480/0.945903ms；model.5卷积本体仅省约0.238880ms。不是正式性能/整网结论，未进18Conv邻域或完整val，未改部署；全部入口已结束，无待sudo，禁止重启。当前53022/C1 56.891761FPS/AP28.073562%保持，60 FPS尚未实现。原始结果：[实验报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv35_pack_20261031_v1/result.md)。

**10-31 model.2完整验收完成：采用m2_fused_l5为新C1研究参照。** 四处C48完整后处理合并；原权重、尺度、640及精度线保持。同轮B4 C1 54.716403→56.891761FPS（+3.975695%），四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.073562%、AP50 48.073620%，原整体及逐类线通过；局部19Conv耗时降低14.373777%，不等同整模型收益。16轮C1/C2及2独立Profile已结束，三方摘要一致，RAW物理/Event错误0；完整14处Cask变化（19Conv内2/外12）单列。部署未替换；当前C1 56.891761FPS，到60还需5.46%吞吐提升，视频/长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部native/local/full入口已结束，无待认证，禁止重启；下方待采项与旧参照均为历史。

# 新对话交接：YOLO26x 模型深度性能优化

更新日期：2026-10-31。项目路径：`/home/zls/workspace/Jetson-VisDrone`。

这份交接用于继续现有模型优化，范围到模型阶段的精度、性能验收与交付为止。ModelOpt 量化已经完成，后续也已有多轮图与 Kernel 优化，不能从量化或早期49–50 FPS重新开始。本阶段不开发视频流水线。模型阶段结束后，使用[四路视频阶段交接](/home/zls/workspace/Jetson-VisDrone/docs/reports/handoff-post-optimization-video.md)。

当前快照已更新至model.6/model.13合并整网验收结果。历史段落中的“待运行”不能视为当前任务；先核对最新交接和实际活动进程。

## 1. 用户目标与协作要求

- 最终服务 Jetson Orin Nano Super 8GB 上的四路本地H.264检测：每路1280×720、15 FPS，总检测吞吐量至少60 FPS，优秀完整流水线容量至少72 FPS。原24 FPS/96 FPS/115 FPS目标已被替代。
- 当前保持YOLO26x、640×640、原学习权重及既有ModelOpt混合INT8/FP16成果，不换模型、不降分辨率、不训练，不因主机运行方便牺牲Jetson适用性。
- 主机GPU可用于量化、筛选与离线分析；Engine在Jetson原生构建，最终质量、速度和资源以板端证据为准。
- **新大步先说明做什么、产物、参数理由及正确结果，等用户确认再执行。** 已确认大步内必要的构建、验证与修复继续推进，不反复确认同一方案。
- 每轮最多一个有证据支持的单因素候选，完成实际实现与验证，不停留在计划，不无限扫描参数。
- 日志落盘，自行取回阅读和审计，不让用户粘贴整段。需要SSH/sudo密码时提供明确终端入口，只让用户在终端输入密码。
- 本次不创建独立工作区或新对话。未来多个对话如共用同一目录，写文件和板端任务仍需另外协调，本文不提供自动隔离。

## 2. 先读已有材料，继续维护原文档

| 材料 | 用途 |
|---|---|
| [HANDOFF](/home/zls/workspace/Jetson-VisDrone/HANDOFF.md) | 最新状态、协作约定、禁止重启的入口 |
| [README](/home/zls/workspace/Jetson-VisDrone/README.md) | 项目与目标总览 |
| [模型分析](/home/zls/workspace/Jetson-VisDrone/docs/model-analysis.md) | 模型来源、导出、Q/DQ、I/O、类别和图结构 |
| [精度验证](/home/zls/workspace/Jetson-VisDrone/docs/accuracy-validation.md) | 评测协议、逐类线及实际Engine质量 |
| [整模型性能优化报告](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md) | 已做实验、吞吐/尾延迟/资源和采用决定 |
| [开发部署](/home/zls/workspace/Jetson-VisDrone/docs/development.md) | 原生构建、测器、环境与恢复 |
| [CUDA Kernel性能分析报告](/home/zls/workspace/Jetson-VisDrone/docs/reports/cuda-kernel-performance-analysis.md) | 线程、地址、SASS、NCU和失败机制 |
| [量化误差传播分析](/home/zls/workspace/Jetson-VisDrone/docs/reports/quantization-error-propagation-2026-10-23.md) | 敏感度、框/分数/逐类AP与INT8计算代价 |
| [实验记录与保留规则](/home/zls/workspace/Jetson-VisDrone/docs/reports/experiment-records-and-retention-2026-10-29.md) | 原始记录、封存和失败保留 |

五份主文档继续维护；整模型报告已经是五份之一，不新建重复报告。CUDA专题与误差传播报告也继续维护。另一对话维护的[优化过程图](/home/zls/workspace/Jetson-VisDrone/docs/reports/optimization-process-map-2026-10-30.md)保留，不自行重写。

## 3. 当前参照与真实进度

model.6和model.13均完成局部及合并整网验证，采用m613_fused_l5为新C1研究参照。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_result.md)；[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。

| 项目 | 本轮选定参照 |
| --- | --- |
| Engine | `m613_fused_l5`，Batch4，Context1主评估 |
| Engine SHA256 | `7c6edf3786dacad27402592ec9133e30692545d2323aa9c3ff318c46e0a3fc8f` |
| ONNX SHA256 | `4bd3cc55b60e89af20a8b82dfc5c5845e82605dafb0834e4ed0977f83cc69ed2` |
| 主机Engine | `/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_pull/engines/m613_fused_l5/model.engine` |
| 板端Engine | `/home/zhang/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_model/engines/m613_fused_l5/model.engine` |
| C1模型容量 | 58.022064 FPS |
| C1 RAW Mean/P95/P99 | 68.922404/69.962560/70.790976 ms/B4 |
| C1 RSS均值 | 767.268 MiB |
| C2容量对照 | 58.095760 FPS |
| 548张val | AP 28.120879%，AP50 48.089781%；原整体及逐类门槛通过 |
| 有用MAC比例 | INT8 90.583635%，FP16 9.131294%，未知/混合0.285071% |
| 运行库 | 十份AArch64库及加载顺序见本轮RUNTIME_DELIVERY.json |

25W/id1、100ms监控；视频解码/预处理/传输/NMS/组批等待不计入模型FPS。实际尾延迟、温功频、RSS/HWM、context内存和独立Profile见完整结果。model.6/model.13局部逐值一致；整网Builder5有11处目标外Cask变化，不承诺整网逐位一致或唯一归因。

所有旧native/local/full入口均已结束，不可重跑。没有训练、部署替换或后续新模块实验；四路视频与1h/24h长稳尚未验收。

## 4. 已有量化、I/O及构建约束

ModelOpt混合INT8/FP16的敏感度与条件敏感度研究已完成，A/B通过过各自原生精度验收；B保留更多INT8，是当前优化链的量化起点。已有配方为ModelOpt 0.47.0、256张train、Entropy尺度，不要求新对话重新安装或校准。主机和Jetson兼容性分别验证，`cuda_available=true`不是实际模型执行资格。

需要解释“哪组计算引入误差 → 如何影响框/分数 → 哪些类别AP受影响 → 恢复高精度能恢复多少 → 牺牲多少有用INT8计算”。不能只追AP、Q/DQ数量或INT8比例。现阶段沿用合格尺度、权重和敏感FP16位置，不做无必要重复量化。

- 当前静态B4输入：`images`，FP32 NCHW `[4,3,640,640]`；输出`output0`，FP32 `[4,15,8400]`，4个xywh通道及11个类别分数，包含others。官方评测沿用十类协议，不改为10类输出。
- 图像契约：BGR8、居中letterbox、114 padding、原ties-to-even resize、RGB CHW、`/255`；沿用原decoder、坐标还原和class-aware NMS。完整AP评测低置信度配置与应用阈值分开。
- 本轮比较使用八份AArch64 Plugin：input_pack、concat_pack、concat_pack_m1、p3_layout、fp16_layout、stem_s2d、m4_linear96、m2_residual_pack。路径、SHA与加载顺序读取[runtime_extensions](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/full_model/runtime_extensions.json)，不能只复制Engine。
- 当前原生环境为TensorRT 10.16.2.10、CUDA13、Orin SM8.7；使用前核对实际版本、设备、库及警告，不假定环境不变。
- 沿用Builder5、tiling0、workspace 2048 MiB、maxAuxStreams0、avgTiming8、stronglyTyped、noTF32、详细Inspector及默认tactic shared上限。精确配方读取当前结果；不重做全局Builder搜索，新参数须解释理由。

## 5. 已完成与不得无依据重复的实验

| 工作 | 后续处理 |
|---|---|
| FP16/A/B，B1/2/4，C1/2容量与独立Profile | 已完成，按实际Engine身份复用；FP16 B2未过当时等价线，仅作诊断 |
| Builder3→5 | 已完成并沿用Level5，不全局扫参数 |
| 同Engine CUDA Graph、tiling1、全局64KiB | 已有结果：Graph当时C1仅小幅收益、C2无收益；tiling1/64KiB不采用。新Runtime有实质变化才研究新Graph假设 |
| C48补零、早期scalar/固定寻址残差融合 | 未过原精度或整模型性能线；Reformat更少不代表成功 |
| InputPacking、Concat m.0/m.1、P3布局、copy4、首层phase2、m4/m16 | 构成当前参照，分别查实测，不默认同形状可迁移 |
| InputPacking16B映射、单处C48 copy | 未过原局部晋级线，不重做同机制 |
| model.2 cv2、model.3、model.5局部Tactic | 已有数值合格而性能负结果，不只换相近tile/Tactic碰运气 |
| model.3自定义空间复用与地址预计算 | 未超过原生门槛，分支停止；仅比旧慢Plugin快不算通过 |
| P3 DW+SiLU融合与参数shared预算 | 融合局部负结果，参数预算不足已停；少一次global读取不必然快 |

以上不是宣称全部机制都已研究到极限。重访必须给出新证据和可区分的新机制。

## 6. 全图、Q/DQ、Reformat与候选排序

先用现有ONNX、Inspector、Profile、NCU/SASS及源码建立账本，区分原始ONNX算子、TensorRT融合层和实际CUDA Kernel。Reformat逐项列上下游、shape/dtype/format和时间，区分CHW4/CHW32/HWC8/HWC16、精度转换、同精度搬运及NoOp。按可追回时间与完整生产者—全部消费者代价排序；必要转换可能换来更快卷积，应保留。历史“130处/16.61ms/20.27%”不能冒充当前93处的结果。

Q/DQ分析包含尺度差异、多消费者、冗余边界及融合限制；不直接删除敏感边界。优先顺序：冗余计算/物化 → 搬运/布局 → 融合/QDQ → 有依据的局部Editable Timing Cache → 确有机会的CUDA Kernel/Plugin。

当前最新[热点价值复核](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m16_20261030_v1/HOTSPOT_PRIORITY_REASSESSMENT_20261031.md)是本轮前的候选排序；其中model.2已由用户授权并完成，其余未启动：

1. **model.2完整数据流及已有Plugin接口（本轮已完成，结果见第3节）。** 同一次Profile中Plugin/Reformat/kgen合计4.989754ms，约6.70%；研究减少重复物化/接口搬运，不重做旧单点scalar/寻址。包含必要算术，不是全部可消除时间。
2. **model.20敏感FP16 3×3/s2融合卷积效率取证。** 融合层约1.819543ms；先查实际Kernel、SASS、流量/工作与依赖，不默认有独立SiLU或Tensor Core优化机会。
3. **model.3/model.5新机制预算。** 融合层合计约6.179685ms，但已有多次负结果，只有明确新机制才回访。model.19最大copy0.422720ms、17处RF合计1.635367ms，降为低成本预算备用。

分组有重叠，不能相加为预计收益。卷积融合层约71%不是纯primitive时间或可回收份额。原封存model.19提案保持原样，新对话以最新价值复核区分历史提案与当前建议。

## 7. 从硬件指标判断Kernel瓶颈的方法

用户要求证明“为什么慢、改什么、为什么快”，不能只列Occupancy或若干计数器。

| 维度 | 必要证据与判读 |
|---|---|
| 线程与地址映射 | CTA/warp/lane到元素和地址的公式、活跃lane、边界/padding、每线程有效及重复工作 |
| 合并与向量化 | SASS实际读写宽度、每warp地址及request/sector/有效字节；区分请求减少、传输减少和缓存命中，源码向量类型不替代机器码 |
| 流量与复用 | MAC、必要字节、输入/权重/输出重用，结合L1/L2/DRAM；高L2命中或高读sector占比不自动证明带宽瓶颈 |
| 寄存器与shared | 实际REG、spill/local访存、shared容量/访问、bank conflict、barrier与驻留限制；低Occupancy不自动可加速 |
| Warp调度与依赖 | eligible/issued/active warp、issue、long/short scoreboard等，对应具体指令链；stall比例不是可直接省掉的时间 |
| Tensor Core与算术 | 核准IMMA/HMMA/DP4A、有效MAC、插零/填充与吞吐；指令族名称/格式不能证明有效Tensor Core工作或累加精度 |
| 流水线 | load/compute/store、阶段与异步重叠及依赖；cp.async、双缓冲、tile变化须有预算，不预设必快 |
| 整体收益 | 扣除额外准备、同步、格式转换、消费端退化和资源代价，再看完整邻域与Engine |

旧数据须匹配Engine、层/Kernel、源码/机器码和输入作用域才复用；缺什么补什么。静态SASS不冒充动态计数，NCU时间不当正常运行时延。能力缺项明确保留；预算不足以超过原生时停止，不为试验而试验。

## 8. 每轮流程与通过条件

1. 核对工作区、最新参照、原始证据、既有失败和活动任务。确认完整生产者—全部消费者范围、数学/Half舍入/量化/padding、可消除工作及资源预算；测速前固定邻域和门槛，失败后不缩范围。
2. 新大步确认后，在独立候选目录改一个机制，保留原图、库、Engine及失败，复用项目工具，不另造重复测器。
3. 做ONNX合法性/数值、原生生成/极值/真实逐值验证，布局复制要求位型一致，算术要求符合原生oracle，覆盖padding和全部消费者。局部一致不是完整AP合格。
4. 核对实际Tactic、格式、融合、Plugin/Kernel及相邻实现。局部C1四组正反配对，**完整固定邻域均值改善≥5%，且四配对全快**才晋级；必须相对原生，不相对旧慢Plugin。
5. 晋级后按原Builder5独立构建完整Engine，完整548张val及十类AP，同时遵守实际gate中指定FP16 B1/B4：AP损失≤0.5pp、AP50≤1pp、各类AP≤2pp；FP16等价线另为绝对AP差≤0.1pp。不四舍五入过线，不借父Engine的AP。
6. 用户曾表示精度可略让步，但后续逐轮约定保持原线；**没有新明确阈值前不自行放宽**。改模型/分辨率/训练也不在范围。
7. 板端同轮比较B4 C1/C2，C1为采用主依据，C2单列容量代价。比较有效完成图像FPS、RAW Mean/P95/P99、RSS/HWM、context设备内存要求、整板功耗、CPU/GPU/EMC频率及温度，Profile独立。现有完整协议为四配置各四轮、16正式轮及两份Profile；复用合格流程，不盲重启旧脚本。
8. 原RAW主时钟、物理包含关系、资源选窗、时钟观察、监控就绪/存活及真实输入闭包保持。不得删异常/加容差换通过，取回读完并核对三方摘要后决定。
9. Kernel快而邻域/Engine慢、精度失败、尾延迟/资源未过原gate，保留但不采用。完整构建的块外Tactic变化单列，不把全部吞吐/AP变化唯一归因目标Kernel。

精度问题和性能问题分别分析。trtexec排队吞吐、阻塞请求、驻留Tensor容量、完整请求、Profile、NCU及视频端到端分开；系统RAM/负载、进程RSS、含启动预热的HWM分开。分配日志变化不是隔离GPU峰值，短轮次不证明长稳、显著性或无降频。

## 9. 每轮记录、开放项与阶段结束交付

每轮记录新旧图/Engine/Plugin/测器SHA、参数理由、算子/格式/尺度变化、完整影响范围、逐值与逐类AP、有用INT8/FP16/未知MAC、邻域/整模型吞吐和尾部/资源、失败/采用决定及下一步。继承phase2插零每图206,438,400 MAC单列，不算新增有用INT8。

历史85/921计时异常尚未唯一定位，后续RAW验证不能逐条追认旧原因。兼容警告精确原因、原生PT全量/MATLAB parity、新Engine的test-dev与视频长稳按证据分别列开放项。冻结A/B历史test-dev通过不能推广至当前/未来Engine。

结束模型阶段应交付最终选定或保留的图/Engine及完整Plugin、加载顺序/兼容环境、I/O/前后处理、golden输入输出、完整质量/逐类线、同轮C1/C2性能资源、失败清单及可复现入口；更新五主文档、技术报告和HANDOFF，再移交视频。

“优化到极限”需要证据和停止条件，不是无限Concat/参数搜索。合理方向已无净收益仍低于目标，就如实交付缺口并确认后续路线，不宣布四路达标或自行换模型。当前C1到60/72 FPS分别还需约5.46%/26.56%吞吐提升，流水线另有成本。

## 10. 给新模型对话的首条消息

> 请先读取 `/home/zls/workspace/Jetson-VisDrone/docs/reports/handoff-model-optimization.md`，再核对最新HANDOFF、五份主文档、选定参照和原始结果。继续现有YOLO26x的ModelOpt混合精度深度性能优化，范围到模型验收交付，不开发视频。保留640、原权重/尺度及精度线，C1主评估、C2容量对照，不重做无收益实验。先告诉我下一大步、产物、参数理由和正确结果，等我确认再执行；确认后完成有依据的单因素实际实验，不停留在计划。
