**10-31 当前选用模型已确定：按用户明确指示采用 m8_m2unary_l5，先停止优化。** 用户原话“就用这个模型了先不优化了”。当前引擎7b2058c21fa6a10af9615c96c1bad58bfba403149a572deed9965a7c91d64ab3，B4/C1/CUDA Graph，两次正式全部合并60.019570 FPS；AP28.120879%、AP50 48.089781%，原精度门槛通过。用户已知复测及P99情况后选择采用，自动性能门槛未通过的历史记录保持不变，不再以该门槛阻止本次选用。引擎、ONNX和13份运行库已固定归档；不再推进model.14或其他优化、重建或重测，等待用户后续新任务。无活动GPU作业或待认证。当前模型选择以本段及current-selected-reference为准；运行中的部署服务未切换，视频端到端/长稳仍未单独验收。[当前模型索引](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-current-selected-reference.json)；[选用记录](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)；[模型文件](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/model.engine)。下方为保留的历史实验结果，旧“未采用”描述不代表当前选择。

**10-31 同一模型复测完成：本次60.076328 FPS，两次正式合并60.019570 FPS，平均容量到60但严格稳定验收未过。** 使用完全相同的m8_m2unary_l5引擎7b2058c2…、参照引擎及13份运行库，不重建或改精度。上次候选59.962919/参照59.716988 FPS，本次候选60.076328/参照59.868830 FPS；全部16轮、6400批/25600图合并为候选60.019570/参照59.792813 FPS（+0.379237%），未挑选较快轮次。八组配对七组更快，一组略慢；本次GPU P99增加0.351105 ms/B4，全部原始批次重新合并后GPU/RAW P99增加0.015579/0.045056 ms/B4，未满足预设全配对和尾延迟条件，候选仍未采用。模型和精度证据保持不变，原FP16相对精度门槛通过；两轮均三份审计一致、RAW/Event错误0。平均吞吐约60，不等于长期稳定60或视频端到端60。部署未替换，所有复测入口已结束，无待sudo或GPU作业，请勿重跑。[复测摘要](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RESULT_OVERVIEW.json)；[全部复测及合并数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RETEST_RESULT.json)。下方保留上轮历史结果。

**10-31 next60正式验收完成：候选59.962919 FPS，未达60，因P99回退不采用。** model.8四处残差融合＋model.2两处普通残差紧凑映射完成548张全验证及八轮Graph B4 C1正式配对；同轮参照59.716988 FPS，候选快0.411826%，四组配对均快，但GPU/RAW P99分别增加0.301025/0.289344 ms/B4，未满足预设尾延迟条件。候选AP28.120879%、AP50 48.089781%，比当前参照AP高0.047317个百分点；相对原FP16 B4 AP低0.413825个百分点，原整体/逐类门槛全部通过。权重、量化尺度、输入640与精度门槛保持；局部数值一致，整网重建8处Cask变化，548份RAW不逐位相同。3200批/12800图、2独立Profile、板端/本机/独立三份审计一致，RAW/Event错误0。短测60.299885 FPS不替代本次正式结果；不重复测速挑结果。当前研究参照仍为model.19融合Graph引擎6b4a3422…，旧次正式59.594667、本轮同引擎59.716988 FPS。部署未替换，视频端到端和长稳未验收。所有入口已结束、无待sudo或GPU作业，请勿重跑。下一研究优先model.14最近邻上采样及相邻量化/拼接搬运融合：参照独立Profile链约1.099664 ms/B4，仅代表可研究开销而非预期节省；实际编译已将量化前移，不能重复把此图改写当新优化。[本轮结论与下一方向](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FINAL_REVIEW.json)；[完整正式数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FULL_RESULT.json)；[当前状态](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/WORK_STATE.json)。

**10-31 model.6/model.13完整验收完成：采用m613_fused_l5为新C1研究参照。** 按用户条件先通过model.6再做model.13，局部整段耗时分别降低18.980575%/17.154532%，局部完整数值核对一致。八处C192残差融合保持原权重、尺度、640及精度门槛；同轮B4 C1 56.828925→58.022064FPS（+2.099527%）。四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.120879%、AP50 48.089781%，原整体及逐类门槛通过。完整重建有11处目标32Conv之外的Cask实现变化；548份RAW非逐位一致，整网效果不唯一归因插件。16轮/2Profile及三方审计完成，RAW物理/Event错误0；当前C1 58.022064FPS，60 FPS模型容量目标尚未达到。部署未替换，视频与长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部入口已结束，无待认证，不可重跑；下方旧进度段落为历史。

**10-31 model.6 局部验收通过，model.13按条件启动。** 四处C192残差融合保持权重/尺度，16个Conv实际tactic与现用整网一致；103,219,200个oracle INT8输出及9,830,400个完整邻域输出逐字节一致。带监控八轮配对4.289784→3.475558ms/B4（降低18.980575%），四配对全快，P95/P99与RSS改善；三方独立审计一致。仅局部收益，完整548val/整网C1尚待验收，53022参照未变。model.6入口已完成不可重跑；model.13正在独立验证。[model.6报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m6_20261031_v1/result.md)。

**10-31 model.5 稀疏硬件验证完成，未启动微调。** 仅隔离候选按输入C轴施加2:4，原量化器验证1,327,104组全部符合。TensorRT10.16.2.10在原3×3融合、去激活融合、等价打包1×1三种形式均eligible1/Chose0；HasSparseWeights=1不等于稀疏执行。12轮三方短测均值：原始2.986427ms、掩码dense2.984899ms、掩码sparse开关3.012097ms，无收益；两掩码引擎9,830,400个I8值一致仅证明实现一致，不是原模型无损。按“有收益再微调”前提停止，原精度线/权重/53022/C1 56.891761FPS保持。全部任务已结束，无待sudo，禁止重跑；当前组合结论不扩展为硬件或一切自定义内核不支持。[稀疏报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_sparse_20261031_v1/result.md)。

**10-31 model.5 无全局窗口研究已结束，未采用。** 新直接INT8 Tensor Core内核取消上一轮额外44.24MB/B4窗口，两版各9,830,400个S32与最终I8值核对一致。NCU两报告/26重放确认第一版共享读冲突8,628,285、动态指令较原生多76.65%、L1读sectors多37.80%；据此只改共享行映射。最后同轮三方短测：原生2.987490ms、直接版4.104833ms、修正版4.032107ms，仍比原生慢34.97%，不推进邻域/整网。NCU频率不同且无直接DRAM指标，不作极限/同频结论。采集入口两次错误已修复并成功采集，全部入口已结束，无待sudo，禁止重跑。当前53022/C1 56.891761FPS/AP28.073562%保持，原27core及上轮265文件未变。[本轮报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_direct_20261031_v1/result.md)。

# CUDA Kernel性能分析报告

## model.6/model.13 八处C192融合：完整验收（2026-10-31）

**10-31 model.6/model.13完整验收完成：采用m613_fused_l5为新C1研究参照。** 按用户条件先通过model.6再做model.13，局部整段耗时分别降低18.980575%/17.154532%，局部完整数值核对一致。八处C192残差融合保持原权重、尺度、640及精度门槛；同轮B4 C1 56.828925→58.022064FPS（+2.099527%）。四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.120879%、AP50 48.089781%，原整体及逐类门槛通过。完整重建有11处目标32Conv之外的Cask实现变化；548份RAW非逐位一致，整网效果不唯一归因插件。16轮/2Profile及三方审计完成，RAW物理/Event错误0；当前C1 58.022064FPS，60 FPS模型容量目标尚未达到。部署未替换，视频与长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部入口已结束，无待认证，不可重跑；下方旧进度段落为历史。

| 同轮配置 | FPS | RAW Mean/P95/P99 ms/B4 | RSS均值MiB | 整板功耗均值W |
| --- | ---: | --- | ---: | ---: |
| m2_fused_l5_c1 | 56.828925 | 70.369607/71.492288/72.531328 | 767.487 | 21.562 |
| m613_fused_l5_c1 | 58.022064 | 68.922404/69.962560/70.790976 | 767.268 | 21.716 |
| m2_fused_l5_c2 | 57.333350 | 139.456913/142.232864/145.429760 | 947.917 | 22.262 |
| m613_fused_l5_c2 | 58.095760 | 137.631319/140.090368/142.498912 | 944.289 | 22.241 |

独立Profile：八处后处理候选减参考-1.742345ms，32Conv自身-0.208105ms，其余层+0.125539ms。Profile插桩不混入正式FPS，层数不代表实际DRAM流量。数值DAG证明、尾延迟、完整温功频/RSS/HWM与实际卷积变化见完整结果。本轮没有新的NCU或整网CUDA映射。

## model.3/model.5 再次深入：等价窗口打包（2026-10-31）

**10-31 model.3/model.5 无损新机制实验结束，未采用。** 按用户“仍尽量无损，速度提升多少算多少”，保留原精度线。等价窗口打包＋1×1 INT8已实现，5项CPU检查通过、29,491,200个原生输出逐字节一致；当前tactic绑定后的ABBA探索短测，model.3 2.725580→4.421323ms、model.5 2.987186→3.683942ms，均更慢。独立Profile表明新增pack约1.748480/0.945903ms；model.5卷积本体仅省约0.238880ms。不是正式性能/整网结论，未进18Conv邻域或完整val，未改部署；全部入口已结束，无待sudo，禁止重启。当前53022/C1 56.891761FPS/AP28.073562%保持，60 FPS尚未实现。原始结果：[实验报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv35_pack_20261031_v1/result.md)。

## model.2 四处C48融合：完整验收结果（2026-10-31）

**10-31 model.2完整验收完成：采用m2_fused_l5为新C1研究参照。** 四处C48完整后处理合并；原权重、尺度、640及精度线保持。同轮B4 C1 54.716403→56.891761FPS（+3.975695%），四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.073562%、AP50 48.073620%，原整体及逐类线通过；局部19Conv耗时降低14.373777%，不等同整模型收益。16轮C1/C2及2独立Profile已结束，三方摘要一致，RAW物理/Event错误0；完整14处Cask变化（19Conv内2/外12）单列。部署未替换；当前C1 56.891761FPS，到60还需5.46%吞吐提升，视频/长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部native/local/full入口已结束，无待认证，禁止重启；下方待采项与旧参照均为历史。

四组尺度各16,252,928个有限Half×INT8组合有效输出逐值一致，padding为零，原生数学机器码相同；固定完整19Conv局部参考及候选实现保持，真实/生成输出逐字节一致。局部18.989487→16.259980ms，P95 19.3193→16.5386ms，P99 19.5811→16.9551ms，RSS均值516.015→501.640MiB。移除中间物化的235,929,600字节/B4仅为逻辑payload，不是实测DRAM。28REG/零spill是编译属性，无新增NCU效率结论。

| 同轮配置 | 完成FPS | RAW Mean/P95/P99 ms | RSS均值MiB | 整板功耗均值W |
| --- | ---: | --- | ---: | ---: |
| m16_linear_l5_c1 | 54.716403 | 73.087130/74.235488/74.848928 | 791.026 | 21.543 |
| m2_fused_l5_c1 | 56.891761 | 70.290906/71.690816/72.473184 | 779.425 | 21.550 |
| m16_linear_l5_c2 | 55.368713 | 144.406608/147.220352/150.385280 | 977.763 | 22.280 |
| m2_fused_l5_c2 | 57.230911 | 139.709097/142.613664/145.498688 | 958.344 | 22.251 |

25W/id1、100ms监控、保守正式资源内段；完整温度、频率、功耗、RSS/HWM、context设备内存与独立Profile账本见完整结果。C1是采用主依据，C2仅容量对照；常驻B4推理容量不包含视频解码、传输、预处理、NMS和组批等待。完整Builder5的实现变化已单列，AP和整体收益不能唯一归因四个Plugin。原始记录和失败准备保留。

## 后续热点价值复核：先考虑model.2完整数据流（2026-10-31）

当前m16 C1参照/54.550458FPS及原精度不变。按同一次127次、25W/id1、100ms独立Profile重新比较：model2块内非卷积路径4.989754ms约占全层6.70%，比model19单copy0.422720ms/0.57%更值得优先核查。其次是model20已融合FP16卷积的实际硬件效率取证；model3/5虽更大但既有负实验不重做。卷积融合层占约71%，不是纯primitive时间或可追回份额。

[完整成本、原资源窗口、旧失败约束与修订理由](../../outputs/modelopt_m16_20261030_v1/HOTSPOT_PRIORITY_REASSESSMENT_20261031.md)。这些是研究对象，不是已证实收益；model19降为低成本预算备用。原314封存提案不改，无新study/候选/GPU；下一大步仍待用户确认，原640/ModelOpt/精度与四路目标保持。

## model.16整模型验收完成：C1采用新研究参照（2026-10-31）

C1采用m16_linear_l5/55ae2140…，完整原精度/RAW/配对容量及尾延迟门槛通过。同轮B4 C1容量53.402979→54.550458FPS（+2.148719%），RAW Mean/P95/P99由74.885051/75.785440/76.522112→73.309537/74.389440/74.977472ms，四配对全快。

25W/id1、100ms保守正式内段，控制/候选GPU1001–1015MHz、EMC3199MHz；GPU℃min/mean/max 58.375/70.525/75.937与64.406/71.610/75.906，整板W 21.168/21.526/21.956与21.133/21.483/21.995，Runtime RSS 779.859/787.116/792.281与782.012/784.526/789.977MiB。[全部同轮资源、时钟与独立Profile账本](../../outputs/modelopt_m16_20261030_v1/full_result.md)。正式275raw三方摘要byteexact，6400批/25600图，RAW物理/Event错误0，578时钟样本/232次NTP成功；历史85/921等原因不因此关闭。

本轮没有新NCU或完整CUDA映射，保留同生产库机器码/原生text身份及原29REG/零spill证据的原作用域；旧动态sector/warp数据不冒充新model16实测，不声称高效率或DRAM饱和。新独立C1 Profile四原路径含12RF为2.121345ms，四Plugin+两gather为0.629105ms；全层76.251866→74.490180ms，原25Conv自身反增0.050947ms、其他层净减0.320393ms，无法把整体收益唯一归因某个Kernel或stall。

314份终态文件与3公开JSON封存并独立回读通过，原父seal及27core保持；本轮全部入口结束，无待认证或补采。当前C1到60仍需约9.99%吞吐提升，到72需31.99%；四路720p H264各15FPS、E2E/零丢帧与1h/24h未验收，部署未替换。下一仅提案[model.19完整图/布局证据与预算](../../outputs/modelopt_m16_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，未新建study/实现/GPU，等待新大步确认。下方待采集/旧当前参照均为历史。

## model.16完整548val通过，待整模型C1主评估（2026-10-31）

唯一完整Builder5/55ae2140…及548val完成，原FP16 B1/B4 AP/AP50/逐类线全部通过；AP28.120879%、AP50 48.089781%，有用INT8/FP16份额90.583635%/9.131294%保持，未降低门槛。548RAW与当前m4控制不完全相同，元数据全部相同；两版C1/C2 smoke逐值资格通过。

实际全层442→441、RF104→93、NoOp33→42；8个Cask实现变化（原25Conv内2/外6）及model8/Detect等布局变化已另列，不能唯一归因AP或后续完整收益。新完整性能尚未采、不采用，m4_linear仍参照。1973份完整质量/准备文件封存独立回读通过，原父证据与27core保持；25项回归、21caller、主机/板端84资产与2样本NTP探针通过，唯一run_full.sh待终端sudo，只16轮C1/C2及2新Profile、无重复构建/val/NCU。[全部逐类AP、实际变化、资源口径与入口](../../outputs/modelopt_m16_20261030_v1/full_preparation.md)。四路15/60/72目标保持；下方完整构建/评分进行中是历史。

## model.16完整25Conv C1通过，继续同一候选完整验证（2026-10-31）

原8轮C1和2独立Profile全部结束，121raw三方摘要byteexact；完整25Conv均值17.667770→16.145631ms（降低8.615343%），四配对全快，原≥5%线通过。25W/id1、100ms保守正式内段，控制/候选GPU1004–1014/1003–1013MHz、EMC3199MHz；完整同轮温功频/RSS/P95/P99及各自独立Profile资源见[本轮局部结果](../../outputs/modelopt_m16_20261030_v1/local_result.md)，不外推整模型FPS。

两份实际Profile仍保持全部25Conv Tactic/格式/融合，目标16项原路径2.122324→4Plugin+2gather的0.638156ms；132份局部结果封存并独立回读。仅继续同一候选独立完整Builder5/548val原整体及逐类线，当前已启动原生构建/导出，未采用，m4_linear保持；没有新CUDA或重复NCU。原640、权重/scale/敏感FP16、C1主/C2容量及四路15/60/72目标不变。下方局部待采/进行中为历史。

## model.16完整25Conv资格通过，待C1配对（2026-10-30）

唯一四处C96后处理候选已完成Jetson原生构建；参考25/25匹配当前完整Engine，候选25Conv Tactic/格式及相邻算术保持，生成/真实三出口逐字节一致。四新尺度原生有限域32份比较/835raw通过；局部Reformat19→7，但新增2个内部gather已纳入完整范围。没有新完整模型FPS/AP或采用结论，m4_linear_l5保持。

1196份资格文件封存并在writer退出后独立回读通过，原父证据和27core保持；31项工具/TTY检查、16caller及真实板端85资产通过；sudo仍需要交互密码，唯一local_v1/run_local.sh只采8C1/2Profile。复用同生产机器码，原生text身份已逐字节匹配；旧动态NCU不冒充model16实测，未声称高硬件效率。详见[完整范围、数值、机器码与唯一入口](../../outputs/modelopt_m16_20261030_v1/linear_preparation.md)。四路15/60/72和原精度门槛保持；下方待四尺度/待构建为历史。

## model.16已确认：完整25Conv证据与预算完成，进入新四尺度资格（2026-10-30）

原16Conv/34层/12RF与当前415map对齐，完整邻域预先固定为Resize14/Concat15生产者、全部16Conv、P3两头8Conv及m17→Concat18，共25Conv/两输入三输出。当前Engine内四份原生b564完整text与原八份逐字节相同，旧SASS只复用静态证据，动态指标仍属旧时段。copy-only归零条件账本4.0143%不足原5%，因此只选择完整C96后处理一机制，原scale/Half舍入/Concat与原25Conv保持要求不变。

12项检查与真实51输入/12外部/27core预检通过；当前仅新四scale原生Oracle/桥及全部有限Half×I8资格运行中，复用原probe/checker/7库、没有新CUDA/25Conv Engine/val或性能。初共享DQ元数据带入外部m5的预算已在CPU纠正并保留，原25Conv边界未变。详见[图/代码身份、成本与参数理由](../../outputs/modelopt_m16_20261030_v1/evidence_budget.md)。当前参照仍m4_linear_l5；原数值、完整邻域≥5%四配对及完整原精度/C1 RAW资源尾部门槛保持，四路15/60/72目标不变。下方model.16仅提案是历史。

## model.4完整验收完成：C1保留新参照（2026-10-30）

同一完整候选415kernel单批映射和C96融合核38指标/完整SASS完成，108raw、14重放三方摘要相同。一个实际目标的globalLD/ST38400/19200、L1读/写sector230400/76800、IMMA0/HMMA族19200全部匹配采集前预测。每warp raw8sector、skip/out各4，实测读/写每输出3/1B，无额外L1 payload；这是本调用的请求证据，不是DRAM或四处实测总和。HMMA族由一条RZ/立即数HFMA2.MMA常量构造，不算有用矩阵MAC。

29REG/分配32、零spill/实际local0，CTA上限blocks/REG/shared/warps=16/8/8/6，88.48% active warp、eligible1.91、issued0.63、long scoreboard63.80%，L1/L2吞吐9.42%/26.69%。现有证据不支持访存未合并或spill是主因，也不证明DRAM带宽饱和；保留global依赖与数学/转换流水线混合假设，无逐PC反事实，不称较高硬件效率或极限。全部同进程插桩时间/温功频/wrapper RSS见[CUDA硬件分析](../../outputs/modelopt_m4_20261030_v1/candidate_hardware_result.md)，不与正式或旧NCU混算。

四Plugin+gather在独立完整Profile的理想归零线性账本仅约0.82%，不宜仅因高scoreboard继续盲调这一单核。原完整模型C1实际门槛已通过，当前研究参照m4_linear_l5；正式AP/资源/尾部见[完整正式结果与同轮资源](../../outputs/modelopt_m4_20261030_v1/full_result.md)。下一只[model.16完整图/布局与收益预算](../../outputs/modelopt_m4_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，先较大完整路径证据预算。

下方待采集/待修复和旧参照为历史记录。

## model.4完整采集缺时钟观察：原批仅诊断，独立修复已预检（2026-10-30）

16轮Runtime和两份独立Profile均退出0，但私有caller漏同步独立时钟观察脚本，原严格守卫拒绝收尾，候选NCU未启动。原始270文件保持；隔离诊断保留全部RAW/身份/资源检查，不创建正式通过标记、不采用候选。完整548val的AP/逐类与控制仍相同，精度线未变，研究参照仍s2d_l5。

修复只在新formal_recovery_v1补齐21caller及实际子进程依赖/就绪守卫，原严格审阅器字节不变。12保护+7TTY检查、真实板端113正式/73硬件资产及两样本CPU/NTP试运行通过，尚无新GPU采集，sudo仍需终端密码。只重采受影响的16正式轮次；两份成功Profile按原始SHA/进程窗口复用，构建/val/局部/原生NCU不重做，再继续尚未开始的两份候选硬件报告。具体缺项、诊断数据和完整同轮资源见[修复与保留记录](../../outputs/modelopt_m4_20261030_v1/formal_repair.md)。下方待原run_full或“完整性能尚未采”为历史；唯一新入口run_full_repaired.sh。C1主、640/原精度与四路15FPS/60检测/72容量及E2E零丢帧1h24h目标保持。

## model.4完整548val通过，待C1主评估与单热点核验（2026-10-30）

唯一四处C96融合完整Builder5 Engine已完成548val，RAW/逐图元数据与当前s2d逐字节一致，独立重评分AP28.073562%、AP50 48.073620%，全部原FP16b1/b4整体/逐类门槛通过；有用INT8/FP16格式MAC仍90.583635%/9.131294%。新旧C1/C2 smoke一致，原控制548证据按当前封存源复用。没有放宽精度、改640/权重/尺度或训练，仍保留s2d参照，未采用候选。

原完整19Conv局部8C1/2Profile已过原≥5%且四配对线；完整构建有5处邻域外Cask Tactic变化，完整性能不得唯一归因四Plugin。Inspector476→442包含NoOp57→33，不能当34次复制/启动省；RF116→104、Plugin8→12、kgen105→103。完整C1吞吐/RAW尾部/RSS温功频率尚未采，C2只作容量代价。详见[完整精度、实际变化、硬件账本与唯一入口](../../outputs/modelopt_m4_20261030_v1/full_preparation.md)。

21项回归、真实host、板端正式81/硬件73资产及2个无Kernel过滤器语法探针通过；探针不证明实际GPU/重放权限，首次空报告失败保留。下一同一次sudo先16轮完整C1/C2＋2独立Profile，再仅候选映射和1个C96热点38指标/SASS。原3原生报告/425map/构建/数值/局部/val不重做；无新FPS/采用或视频验收。四路720p各15FPS/60检测/72容量及E2E、零丢帧、1h24h和85/921/兼容/Sanitizer开放项保持。下方待完整构建/val为历史。

## model.4完整19Conv C1门槛通过，进入完整模型验证（2026-10-30）

本轮8C1/2独立Profile全exit0，121raw三方summary byteexact。四配对均更快，原完整19Conv≥5%均值线通过；同轮温功频率/RSS、全部计数、尾部与独立Profile成本见[正式局部结果](../../outputs/modelopt_m4_20261030_v1/local_result.md)。正式两份Inspector仍保持全部19Conv原生Tactic/格式/融合。12RF消失但实际增加两片C96 gather，已计入，不按零RF声称零搬运或高硬件效率。

按原条件继续同一四处C96候选的独立完整Builder5、548val/原逐类线和完整Inspector审计；原控制548复用，新旧C1/C2 smoke检查同7库执行。当前尚无完整模型新AP/FPS或采用结论，s2d_l5 C1保持。局部结果不能外推全模型收益；640/原ModelOpt/精度、四路720p各15FPS/60检测/72容量及E2E零丢帧1h24h仍保持待验收。原755资格/128局部结果/135资格/248硬件和27core保持；下方待局部sudo/运行中均历史。

## model.4唯一C96候选完整19Conv已资格，待正式C1配对（2026-10-30）

四尺度全部有限Half×INT8组合、原生舍入/桥接、生产200条机器码，以及完整原19Conv生成/真实双出口逐值核验通过；两版全部19Conv的实际Tactic/格式/融合与当前s2d参照相同。唯一vector4/block256候选保留原权重/尺度，29REG/零spill；12RF消失但新增2个内部Concat gather，完整成本必须实测，不能据层数或静态资源宣称加速/高效率。

17项工具/TTY回归、16caller、真实主机前置和最终板端79资产通过。当前只待完整19Conv的8轮C1＋2独立Profile，真实sudo-n要求密码；不重做3原生硬件报告、构建、数值、val或旧NCU。没有新完整模型AP/FPS、采用或视频验收。原完整邻域≥5%且四配对全快才晋级完整Builder5/548val原逐类线/C1主/C2容量。详见[数学/图/机器码/范围、输入来源与唯一入口](../../outputs/modelopt_m4_20261030_v1/linear_preparation.md)。四路720p各15FPS/60检测/72容量和原E2E、零丢帧、1h/24h目标保持。下方待原生取证/候选尚未实现均为历史。

## model.4原生硬件闭合，唯一C96融合候选进入数值验证（2026-10-30）

三份报告239raw/114指标/39单批重放已三方审计一致，原425映射、Profile、构建、val和容量未重采。copy与SiLU+Add的L1 sector对应必要payload；末端cv2实际IMMA等价MAC与逻辑1×1一致，低occupancy不作为换Tactic理由。SiLU的HFMA2.MMA是常量构造，最终乘加为FP32 FMA，原Half舍入和尺度必须保持。

本轮只实施一套四处C96线性残差后处理，vector4/block256，减少中间DQ/copy/math/Q读写；不改Conv/权重/尺度，不假设内部视图连续或Concat桥接免费。原生编译29REG/零spill/无barrier仅是资源资格，不是硬件高效率或加速证明。小oracle首次函数身份守卫停止后，已提取实际ELF并逐表达式核准与完整原生SASS的全部打包算术DAG；函数地址实现不称相同，完整19Conv数值门槛保持。当前尚无新19Conv Engine、val或性能结论，参照仍s2d_l5。见[硬件证据、资源和预算](../../outputs/modelopt_m4_20261030_v1/hardware_result.md)。C1主评估、640/原精度、四路720p各15FPS/60检测/72容量及原E2E/零丢帧/1h24h目标保持。

## model.4已确认：完整图/布局证据完成，待三份原生指标（2026-10-30）

原16Conv/38层/12真实RF/34Kernel已对齐当前s2d及旧425映射；12RF分为4Half布局、4DQ、4Q，4NoOp不当复制节省。为保留输入生产者及输出卷积/跳接两消费者，候选前固定原19Conv与原Resize/Concat侧路，节点/权重/尺度抽取byteexact，无新增QDQ。没有局部19Conv Engine或其数值资格，不混称已有完整Inspector匹配为新局部通过。 不从类型名推向量宽度/TC利用率或以低occupancy定瓶颈；C96无padding给线性IO提供假设，但内部stride/alias和新增物化未知。只补copy、SiLU+Add、cv2各38/SASS，使用精确实际NVTX/函数及首payload守卫。 [完整范围、排序、资源与唯一认证入口](../../outputs/modelopt_m4_20261030_v1/preparation.md)。本次仅3份原生38指标/SASS，复用原425map/调用器/输入/输出；不新建Engine/val/容量/Profile。C1主、640/原精度及四路720p15/60检测/72容量和E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer开放。下方model.4待方案确认是历史。

## P3参数复用预算完成：停止该分支（2026-10-30）

用户确认的先预算已完成。参数约83%的读sector不等于83%的执行成本：对应load仅占约2.62%的动态warp指令，标量LDS替换保留这些指令，还增加shared工作、装载/写入与寄存器/同步风险。当前证据不足以支持原完整10Conv≥5%/四配对线，按约定不实现、不编译、不启动GPU；这不是新候选实测失败或不可能性证明。 已枚举2048种标量bank地址情形，broadcast与不同word同bank冲突分开；标量新增理想shared wavefront约43.23%。指令发射情景与Profile条件预算分别保留资源和分母，不跨上下文相减，不把stall百分比当可追回时间。 详见[请求、shared/REG、发射预算与停止理由](../../outputs/modelopt_p3_param_20261030_v1/budget.md)。C1主、640、原精度与四路720p15/60检测/72容量及E2E零丢帧1h24h目标保持；85/921/兼容/Sanitizer仍开放。下方参数研究待确认/待实施均为历史。

下一仅提案[model.4完整16Conv图与布局研究](../../outputs/modelopt_p3_param_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，优先减少较大范围的实际指令/计算或转换，复用现有425映射；未创建新候选或启动GPU，先按新大步协作要求确认。

## P3 DW＋SiLU本轮结束：不采用，保留s2d（2026-10-30）

原完整10Conv的8轮C1/2Profile及失败候选2硬件报告全部结束；121local/136hardware raw各自板端、自动取回主机、独立主机summary逐字节一致，无活动GPU或待补采/认证。原数值通过，正式四配对均更慢，未过原≥5%/四配对线；不采用、不晋级完整YOLO Engine/548val，s2d_l5/28c610继续作为C1研究参照。正式时间/尾部及同轮温功频率/RSS/HWM见[局部结果](../../outputs/modelopt_p3_dw_20261030_v1/local_result.md)，新插桩证据不覆盖正式结论。下方运行中/待认证/硬件待补均为历史。

逐warp地址预测与实测652320读请求/2961792读sector完全闭合；scale/bias贡献请求约94.19%、sector约82.98%。L2/中间流量减少和L1参数工作增加同时成立；实际40REG/零local spill/activewarp97.16%仍未带来收益。动态整数、shared与math/barrier压力已核准，缺逐PC时间反事实，不把stall比例当可追回时间。 **ISA修正：**此前把CUDA表达式概括为scalar IMAD不准确，实际SASS包含16处DP4A与IMAD/拆包，不能归因“完全失去DP4A”；原冻结报告保留，[新硬件报告](../../outputs/modelopt_p3_dw_20261030_v1/candidate_hardware_result.md)记录修正、完整资源与证据限制。

下一仅提案一次[参数复用单因素研究](../../outputs/modelopt_p3_dw_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)：先核算新增256B shared、LDS和寄存器预算，支持时最多做一候选，原数学/tile/grid/barrier保持；尚无新实现/GPU。必须相对原生完整10Conv过原≥5%及四配对线，才完整Builder5/548val/C1主评估，不能只快于旧慢Plugin。按协作要求等待确认。四路720p H264各15FPS/60检测/72容量及E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer仍开放。

## P3融合局部负结果已审计，保留s2d参照（2026-10-30）

8轮完整10Conv C1及2份独立Profile全部退出0，121raw与板端/自动取回主机/独立主机三份summary一致。数值资格仍通过，但四配对均更慢，未通过原≥5%及四配对门槛；不采用、不晋级完整Engine/548val。完整同轮时间与温功频率、RSS/HWM和独立Profile资源见[正式局部结果](../../outputs/modelopt_p3_dw_20261030_v1/local_result.md)。原9Conv实际Tactic/格式保持，Reformat仍3→3，NoOp4→3不当复制节省。下方运行中/待原局部采集均为历史。

原生DP4A与候选scalar IMAD、scale/bias重复请求及shared/激活依赖需要分别记账。当前SASS/地址枚举揭示参数标量读取可能抵消中间读写节省，动态指标尚未证明；低REG/零spill不等于高效率。只补失败候选map+38指标/SASS，不改机制或重采原生参考；历史原生完整Engine与当前邻域夹具的计时不能当同轮对照。 [诊断作用域、参数理由与唯一认证入口](../../outputs/modelopt_p3_dw_20261030_v1/counter_candidate_v1/preparation.md)。C1主评估、原精度和四路720p H264各15FPS/60检测/72容量及E2E/零丢帧/1h24h目标保持；85/921、兼容与Sanitizer缺项保持开放。

## 当前P3局部测速入口修复（2026-10-30）

主机启动前置错误引用ncu_plan.json，采集尚未启动。已改为独立run_local_repaired.sh，从measurement_identity读取并核准实际库配置；真实主机前置检查、8项TTY桩/失败回归和原110项板端检查通过。原1154资格、Engine、数值、已有结果与27core保持；仍只8轮完整10Conv C1/2Profile，当前无性能收益或采用结论。[新入口、漏检原因与验证范围](../../outputs/modelopt_p3_dw_20261030_v1/local_fusion_v1/launcher_repair_v1/repair.md)。下方旧run_local.sh为历史失败入口，不再运行。

## P3原生证据闭合，唯一融合候选完整10Conv已资格（2026-10-30）

425映射/三份原生指标与SASS/238raw/39重放已三方审计；DW实际DP4A，SiLU的HMMA族非零须结合常量HFMA2.MMA解释，不能当有用矩阵MAC。[原生硬件方法、资源与预算](../../outputs/modelopt_p3_dw_20261030_v1/hardware_result.md)。单一共享halo DW+SiLU CUDA/V3已实现，全部65kHalf位型及生成/极值/真实DW rawHalf和SiLU全bitwise一致；生产656条128bit编码与原型相同、40REG/3488Bshared/零spill。原生权重Q导出消除了37处Half除法歧义，原权重/尺度与精度线保持。

原完整10Conv参照已校准当前28c610全部Tactic/shape/format；候选9原Conv及其他融合算术保持，生成/真实cls/reg/neck全byteexact。16项检查/110项真实资产预检通过，下一仅8轮C1/2Profile；实际sudo需密码。[完整资格、原门槛和执行入口](../../outputs/modelopt_p3_dw_20261030_v1/fusion_preparation.md)。当前无正式性能、新完整AP/FPS或采用结论，不宣称候选动态硬件高效率；五主文档/双报告继续维护，四路720p15/60/72目标及原开放项保持。下方原生补采待运行/待确认均历史。

## P3映射已成功，目标绑定修复待补指标（2026-10-30）

实际425-Kernel映射揭示：原生DW一层启动helper+main，SiLU的TensorRT NVTX组合名与Myelin域别名分别存在。初始一层一Kernel/Inspector同名假设被守卫拦截，原30份映射raw独立审计通过并保留；两份指标未启动。新独立入口只补DW主核、helper和SiLU三报告，复用全部成功映射/Profile/Engine/数值；10项修复回归与180项真实资产预检通过，原103资格/27core保持，实际sudo仍需密码。[原因、身份、作用域与唯一补采入口](../../outputs/modelopt_p3_dw_20261030_v1/counter_resume_v1/repair.md)。当前无候选/新AP/FPS或硬件高效率结论，原完整10Conv与原精度/C1主门槛保持。下方首次入口待运行状态为历史。

## P3 depthwise 与 Myelin SiLU 原生取证（2026-10-30）

当前不假定DW使用Tensor Core或内存主导。先从当前完整Engine单批映射核准两个实际函数，再检查SASS向量load/store、整数/浮点累加、dequant+bias+Half转换和Cast/Mul/Tanh/Add DAG；用38指标核对动态Tensor/整数工作、sector/request、L2/shared/local、REG/CTA限制、eligible/issued与各stall分母。SASS校验已用真实无IMMA的copy报告回归，允许Tensor指标为0。[本轮证据与预算](../../outputs/modelopt_p3_dw_20261030_v1/preparation.md)保留原完整10Conv边界、必要流量预算、同份Profile资源和未知项。三报告未采、无候选或高效率结论；原27core及全部成功/失败记录保持。

## phase2本轮完成：C1采用新研究参照（2026-10-30）

**采用s2d_l5/Engine28c610…作为后续C1模型研究参照，部署未替换。** 16轮B4/C1C2、2独立Profile和候选2硬件报告全退出0，273formal/107hardware raw分别三方审计逐字节一致；C1聚合吞吐与四配对均改善，RAW/GPU P95/P99均降低，RSS下降，原精度线通过。C2容量收益单列，不覆盖C1选择；短测不称显著性、长期稳定或无节流。

本轮完整同轮FPS、Mean/P95/P99、温功频率min/mean/max与窗口、RSS/HWM、独立Profile和全部Tactic变化见[完整结果](../../outputs/modelopt_conv0_20261029_v1/full_result.md)。AP相对当前控制略降0.047316529pp，但548val/对原FP16b1/b4的AP/AP50/逐类线全部通过；有用INT8/FP16份额不变，插入零不算有用计算。实际首层IMMA减少60%，REG/shared及输出量保持，[硬件报告](../../outputs/modelopt_conv0_20261029_v1/hardware_result.md)保留历史参考与当前插桩各自完整资源，不能把矩阵工作比例当整模型加速。

当前C1容量仍低于60，达到60/72还需吞吐提升14.610022%/37.532026%；原四路720p H264各15FPS及E2E/零丢帧1h24h仍未验收。原copy4、全部失败、3077完整质量资格/654原资格、27core保持；所有本批入口禁止重启，无待补采或认证。完整13处计算Tactic变化含11处邻域外，不能唯一归因整体收益或AP差值。85/921/兼容/sanitizer开放项保持。

下一仅提案Detect P3的depthwise→独立FP16 SiLU边界研究；当前NoOp不当复制，先核准原生舍入、实际CUDA与完整预算，再最多一候选。尚未新study/GPU，需按既有大步协作要求确认。[当前前三研究位置、证据与正确结果](../../outputs/modelopt_conv0_20261029_v1/NEXT_DEEP_OPTIMIZATION.md)。下方本批待认证/运行中均为历史。

## model.0完整val通过，待同轮C1主评估（2026-10-30）

唯一phase2完整Builder5候选与两版548val/C1C2 smoke已完成。候选AP28.073562%、AP50 48.073620%，通过全部原FP16b1/b4与逐类精度线；相对当前copy4控制AP略降，完整逐类差值保留。有用INT8/FP16 MAC占比90.583635%/9.131294%保持，新增dense零MAC不算有用INT8。候选未采用，完整模型新性能尚未采集。

局部121raw与原≥5%/四配对线已通过。完整构建共13计算Tactic变化，含11处原18Conv邻域外变化，不能把整模型AP或性能差异唯一归因首层。硬件启动的旧export错误/失败raw保持，独立修复通过实际shell环境/argv回归及136项板端资产预检；正式16轮B4/C1C2和2独立Profile通过9项协议/43输入/46host及74资产预检。

一个新run_current.sh入口将先补未取得的候选map/38SASS，再采完整正式对照，预计12–20分钟；实际sudo-n需密码。只在C1容量/四配对、RAW/GPU P95/P99、RSS及完整温功频率验收后决定采用，C2单列容量代价。构建、548val、成功局部和旧参考硬件不重做。[完整质量、参数、编译变化与认证入口](../../outputs/modelopt_conv0_20261029_v1/full_quality.md)。原四路720p×15FPS/60检测/72容量及E2E零丢帧稳定性仍未验收，原copy4与85/921/兼容/sanitizer开放项保持。下方完整构建运行/待run_local均为历史。

## 从硬件指标形成可验证的瓶颈判断

本项目统一按下列证据链分析；每一列都要有实际图/Engine/Kernel身份，时间与资源窗口单列。下面model.0例子中的参考数据来自已审计的参考单批报告，新候选硬件尚未取得，不能提前填入预测值。

| 环节 | 需要的证据与账本 | 可以支持的判断 | 下一步验证与限制 |
| --- | --- | --- | --- |
| 语义与实际工作 | 原ONNX有用MAC、等价图新增零槽、实际IMMA/HMMA及标量指令分开。model.0原有用1,061,683,200/B4，实际IMMA4,096,000对应16,777,216,000矩阵MAC | 当前矩阵工作明显高于有用工作，值得研究改变表示以减工作 | M/N/K矩形只是计数等效，不是唯一每PC padding归因；不能用dense MAC或Tactic名称代替实际ISA计数 |
| 线程与访存 | 逐warp/lane地址、活跃lane、单指令字节跨度、32B sector覆盖、读写向量宽度，配合实际L1/L2请求/sector | 区分向量化、合并访问、缓存重用与重复请求。phase2单相位FP32读跨2像素；两条16B store的lane间隔32B | 静态地址模型与动态实测分开；新物理输出降75%不等于时延降75%。L2计数不能冒充DRAM流量，无可用直接DRAM计数时明确缺项 |
| 寄存器与驻留 | 每线程REG及分配粒度、CTA线程数、实际shared/driver保留、各驻留限制、grid/waves、local读写 | model.0原生Conv同时受REG/shared的驻留限制；新packing静态27reg/零local只是资格 | 低occupancy不推出低效率；提高驻留可能增加重取或指令，需完整消费者成本。静态零spill与实际local流量分别核对 |
| Tensor Core与线程几何 | IMMA形状、动态矩阵工作、HMMA、grid/CTA/warp布局、Tensor pipe活跃分母、边缘与padding | 判断是否减少无效矩阵工作、是否改变矩阵铺排或计算/标量比例 | 活跃百分比不是端到端有效利用率或TFLOPS，不能据此声称高效率/极限；SiLU/Q和地址控制仍属于同一融合Kernel |
| 指令与流水线 | 完整连续PC SASS、LDG/STG/LDGSTS/LDSM、barrier/dependency，动态整数/warp/内存指令，eligible/issued与long/short/MIO/wait等分母 | 建立“地址生成、异步搬运、shared操作、MMA、epilogue”候选依赖图 | 不把各stall百分比相加成可追回时间；无perPC采样/源码时不能唯一归因某条指令或声称流水线最优。stage数只是实现属性 |
| 生产者—消费者 | 原始图→融合层→CUDA函数，前后格式/shape、量化边界、cache/tactic、Reformat与实际launch数 | 判断改写是否把成本移到packing、copy或后续卷积；局部Kernel快不等于邻域快 | 相同层数/Kernel数不等于相同成本。必须计入完整原18Conv及全部输入准备，并核准未修改的17Conv/kgen |
| 时间与采用 | 同轮正逆四配对、全部导出count、Mean/P95/P99、RAW、温功频率/窗口与RSS/HWM；Profile/NCU独立 | 原≥5%且四配对快支持进入完整Engine，而不直接采用 | 保留短测/系统功率/managed I/O/enqueue-ahead限制；全548val与C1整模型验收单独通过，C2只作容量代价对照 |

这套方法允许负结果：如果成本预算不足、机器码未实现假设或完整邻域未过线，应停止该机制并保留原因。当前phase2只在原生数值与完整邻域门槛通过，完整Engine质量/性能和新硬件证据仍待闭合。[本轮同条件结果与资源](../../outputs/modelopt_conv0_20261029_v1/local_result.md)。

**10-30 phase2完整18Conv局部通过，独立完整模型验证中：** 121raw三方审计和原晋级线通过，数值保持与性能资格分判。[局部计时及完整资源](../../outputs/modelopt_conv0_20261029_v1/local_result.md)。新实际IMMA仍待补采，不能把条件预测当收益；launcher变量名替换错误在GPU前失败，原始记录保留，独立实际shell回归修复通过。全548val/AP/有用MAC扣零及C1主完整RAW/资源验收尚未结束，原精度和原copy4_l5保持。

## model.0：先减少矩阵工作，再验证硬件效率（2026-10-29）

当前只有原生资格，没有新性能或采用。参考IMMA4,096,000/矩阵MAC16,777,216,000，对原语义1,061,683,200/B4约15.80倍；计数等效N128/K320，但缺逐PC唯一padding归因。参考38指标/6664SASS及完整进程资源已审计，不从低Occupancy推出可加速比例。

唯一phase2候选将2×2像素放入12通道，原卷积稀疏重索引到2×2/s1；全部像素、量化公式/尺度和原权重值保持。新packing每线程32B，两次16B store，block256/gridcap4096规则保持；物理输出字节降75%，有效量化量相同。相邻lane沿原x跨2，每相位FP32读的完整warp地址模型触及8sector，可能增加分指令L1请求；不能把向量store当全部合并访问、把地址模型当实测流量或用75%字节差推时延。新静态27REG/stack/shared/local0，真实packing动态NCU尚缺，不能宣称高硬件效率。

完整18Conv数值、其他17Conv/kgen隔离及B1–4量化/padding均通过；新原生Cask几何随图改变，保留原生Conv+SiLU+Q。正式8C1/2Profile和仅候选首层map+38/SASS已准备，130项真实资产预检通过。通过实际IMMA/访存/资源/warp/执行依赖，再结合完整邻域配对判断；不同插桩时间不拼正式数据。完整数学、地址和资源账本见[本轮报告](../../outputs/modelopt_conv0_20261029_v1/s2d_preparation.md)，候选IMMA60%减少仅条件预测，不是测量结论。

## model.0缺项取证实际入口通过（2026-10-29）

**model.0首层缺项取证准备已通过真实板端预检，C1主评估；当前仅待交互sudo。** 18工具检查、19caller、29study/42host绑定和80项实际资产通过，无measurement/新GPU；原18Conv/37映射/Profile/Engine/输入及已有设备指标清单复用。只采首层38指标/SASS一份，不重建、不重采map/Profile/query，无候选或新性能/AP结果。

初次预检发现准备器共享字典使嵌套参考多一个launcher；采集器在GPU前拦截，失败两端保留。已改独立字典并新增真实文件一致性回归，守卫未放宽。当前实际sudo-n仍要求密码，日志自动取回由助手审计；不是再次确认方案。

尚无本目标新的动态IMMA/SASS，不从RGB物理CHW32补零或Tactic名称断言实际多算；先核实Tensor/标量路径、访存/寄存器/shared/warp/流水线再选最多一机制。[准备](../../outputs/modelopt_conv0_20261029_v1/preparation.md)。

## model.0首层实际工作取证准备（2026-10-29）

**model.0首层卷积大步已获“继续”确认，C1主评估；离线账本与单报告入口准备完成，待恢复SSH后板端实际预检。** 复用model1当前完整18Conv/37映射/Profile/生成真实输入，只补首层38指标/SASS一份，不重建或重采已有证据。逻辑RGB输入与CHW32物理padding的关系只作为假说，不先认定实际多算或硬件效率。17工具检查、19caller、29study/42host绑定通过；实际SSH返回认证失败，尚无新板端预检/采集或候选。

比较逻辑/实际工作、RGB输入通道、输出尾部、warp/向量读写、REG/shared/Tensor/MIO流水线；标量IDP与IMMA分别记账。先验证当前目标动态执行路径，再谈最多一个可行机制，不按Tactic名或低occupancy定结论。当前无新硬件或优化结果。[准备](../../outputs/modelopt_conv0_20261029_v1/preparation.md)。

## model.1原生证据与预算结论（2026-10-29）

**model.1原生取证已完成，当前没有足够依据选择优化候选；本轮不是新旧候选性能实验。** 1独立Profile/37-Kernel映射/38指标与6784行SASS全三子采集退出0，14次单批重放输出保持，124raw板端/wrapper/独立主机三方summary逐字节一致。无活动GPU/补采/待认证，本批run_evidence及原生构建/restore/diag禁止重启；copy4_l5、C1主评估保持。

实际IMMA矩阵工作比逻辑多3.703704%，只消除尾部的线性预算约占当前插桩邻域0.380290%，不足以支持原5%线；这是筛选模型，不是严格运行时上界。Q/DQ/Conv/SiLU/Q已融合、边界CHW32保持、无整零输入/输出通道；REG254/alloc256与shared81920同时限制软件2CTA，local sector0，不能由低occupancy断言免费加速。MIO/执行依赖需要更强机制与逐PC证据，现不猜一个最近Tactic或移植失败Plugin。

没有候选构建、正式容量/P95P99对照、完整548val/新AP/全模型份额或采用结论；精度与性能分别判断。原ModelOpt、640/YOLO26x、AP/AP50/逐类/RAW及四路720p H264各15/60检测/72容量/E2E零丢帧1h24h保持未验收，sanitizer/85/921/兼容OPEN。

已建立逻辑MAC→实际IMMA矩阵工作→L1/L2 sector/request与向量宽度→REG/shared双预算→Warp/MIO/执行依赖的判读链。实际IMMA4300800、HMMA0；写回sector字节恰好逻辑I8输出，STG64/LDG64/128/LDGSTS128已经存在。不能把吞吐百分比当有用峰值效率、把sector当DRAM或把聚合stall指定为SiLU/shared唯一原因。

[完整CUDA证据/资源、线性预算假设与限制](../../outputs/modelopt_conv1_20261029_v1/reference_evidence_result.md)。无本轮自定义Kernel或优化前后硬件对照；下一首层Conv研究与旧InputPacking研究区分，等待确认。

## model.1原生硬件取证准备（2026-10-29）

当前参考完整18Conv已匹配copy4，尚无本目标的当前38指标/SASS，不判断高硬件效率或唯一瓶颈。先检查实际IMMA/有用MAC与K尾部、必要流量与真实sector/request、load/store向量化/warp地址、寄存器shared及驻留、Warp eligible/issued与scoreboard/MIO、Tensor及流水线；名字/低occupancy或单项stall不直接证明优化空间。最多据实选择一个机制，不照搬已失败model3空间staging。

**model.1本大步已获确认，C1主评估；原生参考已通过，待定向硬件取证，尚未选择候选。** 原图提取完整18Conv/7Plugin，恢复当前copy4目标Tactic后全部18Conv实际Tactic/格式/融合匹配，生成/真实目标及完整邻域四组逐字节一致。1782cache只恢复1key，原数学/ModelOpt/640/Builder5保持。18项守卫、19caller与板端85项真实资产预检通过。下一仅1份完整邻域Profile、1份单批map和38指标/SASS，不做容量/完整val、不重跑旧研究；实际sudo-n需密码，唯一新本study的run_evidence.sh，日志自动取回。原生构建/restore/诊断已结束，禁止重启。

无新性能/AP/全模型比例或采用结论。证据支持时最多一个候选；原完整邻域>=5%且四配对快后才完整Builder5/548val原逐类/C1主RAW资源尾延迟、C2容量。四路720p15/60检测/72容量与原E2E零丢帧1h24h仍未验收，sanitizer/85/921/兼容OPEN。

[完整准备](../../outputs/modelopt_conv1_20261029_v1/preparation.md)。

## 地址预计算：机制兑现、净收益失败与预算校正（2026-10-29）

**本轮已全部完成：地址预计算候选不采用、不晋级完整模型，停止本空间staging/预计算分支，保留copy4_l5，C1主评估。** 三版原生数值相等，但新候选相对原生四配对全部更慢，原≥5%均值及四配对门槛失败。12C1/2独立Profile/2新硬件全16子采集退出0，165local/112hardware raw三方summary逐字节一致；新36映射/14单批replay/38指标/4472行SASS闭合。旧原生/慢Plugin硬件为历史匹配机制证据，未重采、不与当前formal拼时间/资源。

当前没有新完整Engine、548val/逐类AP、全模型MAC份额、完整FPS或C2结果；原数值与性能分判，原权重/尺度/敏感FP16/640和原精度/RAW线不放宽。旧286资格、1544上一轮、7334父及27core保持，所有本批入口禁止重启，无待GPU/认证/补采。四路720p15/60检测/72容量和原E2E零丢帧1h24h仍未验收，sanitizer/85/921/兼容OPEN。下方待认证/运行中是历史。

当前新实测REG229/alloc232、local0、shared81280B、软件CTA上限2、barrier16、同600CTA/128thread/IMMA工作。原13helper保持；静态metadata LDS移出重复MMA循环的实现资格成立。当前SASS4472条比旧3880条更长，动态warp67954572和整数thread1560030900比历史匹配旧Plugin少，但仍明显高于历史原生，不能只看静态代码长度判断工作。

当前shared读wavefront9015732，对历史旧14763054减少；short-scoreboard18.91%、wait42.18%、Tensor elapsed-active32.91%，仍有显著依赖/供给差距，非高硬件效率证明。L1读字节与历史旧相同，L2近同；本因素改变地址生成，并未带来payload/低层流量节省。所有历史/当前范围、各自25W/id1/100ms整进程温功频率及wrapper RSS/HWM在硬件报告，不能拼接formal。

预算校正：原19条片段混入仍依赖tap/cg/lane/pix的XOR和48B地址运算，且低估新增predicate/branch/解码；粗算212reg而实测229。原PC-visit估计不是动态指令或周期测量，实际warp减少13947288不能简单称精确PC归因。原预算封存不改，另有BUDGET_RECONCILIATION.json保存校正与新SASS链。

方法闭环为：先图/实际Kernel身份→必要工作与逐warp地址→寄存器/共享阈值与依赖链→编译SASS/实际动态证据→原生数值→完整邻域同轮判定。此次部分机制兑现但未过原生性能门槛，所以停止本分支；不将少shared读取误当整体加速，不再追加ILP/tile/cache/barrier变体。下一model.1须先补当前Tactic对应硬件证据。

[完整CUDA分析](../../outputs/modelopt_conv3_address_20261029_v1/hardware_result.md)和[三版当前同轮计时/资源](../../outputs/modelopt_conv3_address_20261029_v1/local_result.md)保持作用范围分离。


## model.3地址预计算：账本与原生资格通过（2026-10-29）

**本轮按确认已完成成本账本和唯一预计算候选的原生资格，C1主评估；正式三版同轮对照待终端sudo。** 新study `outputs/modelopt_conv3_address_20261029_v1`。生成/真实S32/I8及三版完整18Conv输出逐值一致，17原Conv实际实现保持；旧1148cache值不变、新增0key。仅空间metadata/地址循环外预计算，cache/tile/stage/barrier/MMA/quant保持。实际229reg、local0、同81280B shared/API2CTA；已识别metadata LDS移出重复MMA循环，不作为动态效率结论。

27项工具检查、18caller闭包、两个真实入口各89资产预检通过，无measurement；实际sudo-n需密码。唯一新run_local.sh采三版各四轮C1（共12）、原生/新候选2Profile、新候选map+38指标/SASS共2报告；旧硬件按身份作历史证据复用，不重采、不拼当前formal。原≥5%及四配对必须相对原生参考，才完整Builder5/548val原逐类/C1主RAW资源尾延迟/C2容量；仅快于旧慢Plugin不通过。尚无新性能/完整AP/采用。旧copy4保持，原640/量化/四路720p15/60检测/72容量和原E2E零丢帧1h24h、85/921/兼容/sanitizer缺项保持。下方“下一未确认”是历史。

[成本、SASS、寄存器及线程地址](../../outputs/modelopt_conv3_address_20261029_v1/preparation.md)。静态估算212reg而实际229，偏差保留；源码和SASS的静态4472条不冒充动态减少。已识别113处metadata LDS在两个重复MMA回边之外，尚无当前38指标/逐PC因果或高效率结论。13helper体与原版一致，名字/C入口/V3独立；旧硬件保持历史作用范围。


## model.3空间复用：完整硬件闭环与负结果（2026-10-29）

**本轮空间复用候选不采用、不晋级完整模型，继续保留copy4_l5，C1主评估。** 原生INT32/INT8及完整18Conv生成/真实数值通过，其余17Conv实际实现保持，但完整邻域四组配对全部更慢，原≥5%门槛失败。8C1/2独立Profile/4硬件报告全部完成，121local/213hardware raw三方逐字节审计一致，72映射Kernel/28次单批重放/76实际指标与完整SASS通过。原482资格/1准备JSON/6新源码、旧7334/779及27core保持；所有本批入口禁止重启。

本次没有新完整Engine、548val、逐类AP、完整模型FPS或C2结果，不把原父AP移给候选；权重/尺度/敏感FP16/额外矩阵MAC保持。sanitizer实际不可用不是通过，85/921/兼容仍OPEN；四路720p H264各15、60检测/72容量及原E2E零丢帧1h24h目标未验收。下方待认证/正在采集条目均为历史。

同轮NCU显示：L1读取sector字节降5.94%，L2读取升6.10%；dynamic warp指令3.04倍、整数thread指令3.59倍，shared读取wavefront升75.76%；相同IMMA下Tensor elapsed-active84.75%→30.08%，short-scoreboard0.81%→23.19%。原生/候选均25W/id1/100ms、13次单批application replay；完整温功频率min/mean/max和整进程窗口见硬件报告，不能与正式计时拼接。没有直接DRAM或逐PC因果采样。

实际REG240→186/alloc192、local0，寄存器/shared CTA上限仍2，active Warp接近。barrier资源1→16不等于驻留减半，barrier stall未增加。CPU模型只覆盖特定ldmatrix事务，完整Kernel还有metadata/输出/普通LDS，不能称无bank冲突。候选统一cp.async.cg/BYPASS与参考混合路径不同，可能影响L1/L2；缓存策略、sector放大和具体指令贡献未分离。不得把wait专门解释成cp.async等待，也不把static SASS变短误当动态工作减少。

下一提案先审计地址生成/shared依赖的可追回成本，再最多选择一个循环外预计算候选；达不到追平原生的依据则停止此分支，转向model.1等未充分取证位置。尚未启动下一图/Kernel/GPU。

## 方法与已测证据

| 检查维度 | 本次观测 | 支持的判断与边界 |
| --- | --- | --- |
| 工作量/融合/布局 | 两版600CTA、128thread，CHW32，IMMA各8294400、HMMA0，33973862400 MAC/B4；原Conv+SiLU+Q对应一个Plugin | 没有少算卷积或改量化来获益；原生7节点已融合，QDQ不是可直接删除的冗余计算 |
| 访存合并/宽度 | 候选cp.async16B、最终STG.128；写requests减半、L1写字节不变 | 宽向量减少发射请求，不代表有效payload或DRAM字节减半；全局标量STG在debug分支的静态存在不等于生产执行 |
| 全局请求与缓存 | L1读取sector字节仅降5.94%，L2读取反升6.10% | 逻辑空间去重未转化为低层流量收益；不同缓存路径/sector放大等贡献尚未分离 |
| shared/bank | 读取wavefront增75.76%；load冲突增，store冲突降 | CPU的特定ldmatrix8lane事务无冲突模型不能覆盖metadata gather、输出及全部LDS；无per-PC数据，不能把全部变慢归因bank冲突 |
| 寄存器/驻留 | REG240→186（实际alloc192）；无local spill；shared65536→81280B；软件寄存器/shared上限都2CTA | 寄存器下降没有跨越驻留阈值；不能由低Occupancy直接推导空闲算力 |
| barrier与Warp调度 | barrier资源1→16，但active Warp约16.54%→16.50%，barrier stall未增；issued略增、eligible略降 | 不支持“16个barrier直接使CTA减半”这一假设；资源属性不等于逐周期同时驻留证明 |
| Tensor Core供给 | 相同IMMA数，Tensor elapsed-active84.75%→30.08%；动态warp指令3.04倍、整数thread指令3.59倍 | 支持地址/控制/搬运与依赖开销使Tensor流水线供给变差；pipe-active不是峰值MAC效率 |
| 依赖与流水线 | short-scoreboard0.81%→23.19%，wait32.32%→43.00%，long-scoreboard降低 | 支持MIO/共享和执行依赖值得优先研究；wait不是cp.async等待的专用计数器，无生产者/消费者PC因果定位 |
| 完整邻域与精度 | 未插桩8C1四对均慢、数值通过、其余17Conv保持 | 最终不采用；不拿局部某个计数器改善代替完整性能与AP |


完整[SASS/字节/资源/解释边界](../../outputs/modelopt_conv3_reuse_20261029_v1/hardware_result.md)与[未插桩18Conv对照](../../outputs/modelopt_conv3_reuse_20261029_v1/local_result.md)分开保留。


## model.3空间重用候选原生资格通过（2026-10-29）

**本轮已获确认并完成独立原生资格，C1主评估；正式性能和新NCU待终端sudo认证。** 新study `outputs/modelopt_conv3_reuse_20261029_v1`，父copy4_l5保持。唯一空间去重staging候选已实际实现CUDA/V3：完整原18Conv生成/真实逐字节一致，其余17Conv实际Tactic/格式/融合保持，1145旧cache不改/新增3key；不是重跑旧最近Tactic或全局参数搜索。26项协议检查及两真实入口各89资产预检通过。

仅在原完整邻域≥5%均值且四配对都快后才完整Builder5/548val原逐类线与C1主RAW/资源/尾延迟、C2对照。当前没有新完整Engine/AP/FPS/采纳；旧已完成入口禁止重启。实际sudo-n需密码，唯一新入口本study的run_local.sh，8C1/2Profile/两目标38指标和SASS，日志自动取回。原四路720p H264各15FPS、60/72容量及原E2E零丢帧1h24h、85/921/兼容OPEN保持。下方“下一model3未确认”均为历史。

当前CUDA候选已实际编译和逐值验证：同128×128 tile/128thread/600CTA，唯一C32空间staging；48B行/XOR、双A缓冲、4组K32权重和N64组barrier。首次255寄存器/32B spill被拦截；按需tap寻址修正后186/local0/occupancy API两CTA，设备object链接前后SASS相同。初次调试memset流顺序错误已修复并保留。旧Tensor elapsed-active/L2高命中并不支持“DRAM瓶颈已证实”；本次38指标/实际映射/SASS仍待采集，不能声称高效率或极限。sanitizer实际不可用，非通过。完整[线程、字节、bank、依赖和验证账本](../../outputs/modelopt_conv3_reuse_20261029_v1/preparation.md)。


## 四处C48同库copy：Kernel机制与完整模型闭环（2026-10-29）

本轮已完整结束并采用C1研究参照；完整时延/资源同轮数据在[报告](../../outputs/modelopt_fp16_family_20261029_v1/full_result.md)，完整物理格式/RF/模块成本在runtime_accounts.json。局部独立reference仍HWC16、候选HWC8，但完整实际context两版四处均HWC8；不同作用范围显式保留。

复用同一纯copy库/机器码，在四处C48边界统一重接8条原输入边；每CTA32像素×6个16B片、192线程，warp0–3首C32、warp4–5有效后C16，源CHW32物理C64只读有效C48、输出HWC8/C48。uint4读写，无浮点算术/shared/barrier。新四处局部实际NSYS层/函数/几何核验，其他29个实际Kernel签名保持，两版均33launch；不把它说成完整Engine launch数。

原单点SASS/NCU已解释通用索引指令/shared中转减少，必要L1字节并未减少；requests下降/静态12对实际16寄存器来源差异/activeWarp降低和longscoreboard升高均保留，没有单看Occupancy断言瓶颈。本次不新采NCU，不把历史同库指标当作四个新目标动态效率报告，不声称高硬件效率/roofline/极限。完整Profile融合层也不是primitive Kernel隔离。

物理布局转换本身不能直接删掉：CHW32物理C64与HWC8物理C48的有效元素地址不同，必须保留真实重排或改变生产者/消费者的布局实现。当前保留原卷积Tactic与原生SiLU/Add，选择优化copy实现；没有证明强制卷积直接输出HWC8的完整邻域会更快。原生通用cuTENSOR与当前固定C48/shape的16B专用Kernel采用不同索引/shared路径，同库旧SASS/NCU证明机制，但不能由此断言TensorRT内部优化器有缺陷，或认为任何相邻算子融合都免费。

前三个卷积位置仍执行必要卷积工作；现有Tensor Core分块/流水线已经做了优化。历史SASS/NCU揭示寄存器、shared和输入/权重重取的实际约束，不能从低Occupancy推断免费加速，也没有已证明可直接删除QDQ的等价图消除。后续需先证明空间重用、资源阈值或索引/搬运减少的完整收益，再决定局部调度或Kernel实现；展开成其他图形式也必须先核算新增流量/零MAC，不重复已失败的近邻Tactic或全局上限搜索。

本次先通过完整15Conv生成/真实逐字节与原局部门槛，再独立Builder5、548val及16轮RAW完整对照。完整实际Profile中四copy/完整15Conv/区间外成本均保留；原15Conv与目标4Conv Tactic保持，块外6计算Tactic和其他融合/布局编排变化保留，整体收益不能唯一归因copy。完整已过精度与C1性能线，AP微变独立评分，有效INT8/FP16 MAC比例和额外矩阵计算0保持。

下一优先级为model.3空间重用、model.5寄存器/shared流水线、model.2.cv2的1×1 Tensor Core流水线，依据当前Profile和身份匹配的历史硬件证据排序。旧最近Tactic/输入权重交换/全局64KiB负例不重跑；需要证明实际工作/流量减少或资源阈值机制，不能预设tile或Plugin。NEXT_PRIORITY_EVIDENCE.json带本次Profile完整温功频率窗口，NEXT_STEP_PROPOSAL仅待确认，不启动新GPU。


## 四处C48 copy完整val通过，待正式整模型对照（2026-10-29）

独立Builder5与两版548val/C1C2输入smoke已全部完成，候选通过全部原AP/AP50/逐类线，原P3控制输出复现冻结结果。原96.9864192GMAC与有效INT8/FP16比例保持；候选不是靠增加FP16计算通过。完整构建存在6处邻域外Tactic变化，全部签名保留，不能把完整收益唯一归因四个copy。完整新性能尚未采集、原P3保留；C1主评估、C2容量对照。

9工具检查、43运行闭包、46host绑定与板端73真实资产预检通过；实际sudo-n需密码。唯一入口新study的run_full.sh：16轮B4C1/C2和2独立Profile，无新NCU，不重做局部、构建、val。身份、逐类AP、编译变化与唯一入口见[完整质量报告](../../outputs/modelopt_fp16_family_20261029_v1/full_quality.md)。下方正在完整构建/待局部认证均为历史，旧入口和本轮native/局部不可重启。


## 四处C48 copy局部通过，完整模型验证进行中（2026-10-29）

**本轮原8C1/2独立Profile全部结束、121raw三方审计一致，原完整15Conv晋级门槛通过。** 四组配对均更快，保留完整范围与原≥5%均值线。数值逐字节、15Conv Tactic/格式、原生融合与其他29实际Kernel签名保持；正式时延和温功频率/RSS/HWM、独立Profile逐点归因见[本轮局部报告](../../outputs/modelopt_fp16_family_20261029_v1/local_result.md)。不能把局部提升当作完整模型FPS。

完整Builder5已在原局部门槛通过后独立启动，候选完整图只有4bitcopy Plugin/8条输入边改写，原Conv/MatMul节点与权重尺度全部byteexact，外部IO与640保持。原P3保留、两版当前验证均同序预载5库；复用原RAW二进制/27core，548val与C1C2输入smoke结束并按原精度线审计后才准备整模型对照。当前没有新完整AP/FPS或采用结论，所有历史85/921/兼容OPEN。新study`modelopt_fp16_family_20261029_v1`，原单点1467与采集前215资格不变；本批run_local/native/映射不重启。下方等待局部sudo为历史。


## 四处C48布局copy已确认推进（2026-10-29）

**当前是独立四处规则实验，原单点终态保留；已完成原生资格，待交互sudo启动正式采集。** 新study `outputs/modelopt_fp16_family_20261029_v1`。生成/真实完整15Conv各39,321,600B逐字节一致，全部15Conv Tactic/格式与6native kgen保持；旧1713cache值不变、新增3key。RF10→6、Plugin2→6、NoOp6→8，实际33→33Kernel；四处准确Plugin函数/几何与其余29个实际Kernel签名已核准。复用同一原copy库/机器码及旧硬件机制证据，没有四份新NCU或新完整Engine/AP/FPS。

23检查、16caller、45host/36stage SHA与板端真实入口74资产通过。唯一入口为新study的`run_local.sh`；仅8轮完整15Conv C1与2独立Profile，完整日志自动取回，当前实际sudo-n需密码。原≥5%且四配对快后才完整Builder5/548val/原逐类线及C1主RAW尾延迟RSS资源、C2容量对照。保持C48 HWC16/HWC8物理同序但描述不同、数值和性能分别判定。原P3、640、量化/精度/RAW线、四路720p15/60检测/72容量与原E2E稳定性目标保持；85/921/兼容OPEN。

完整采集前身份、图/实际路径与硬件证据边界见[本轮准备](../../outputs/modelopt_fp16_family_20261029_v1/preparation.md)。下方“下一四处仅提案未启动”以及旧批运行/待认证条目是历史；所有旧单点入口禁止重启。


## FP16布局copy完整结论（2026-10-29）

本轮已全部结束：8轮完整15Conv C1、2独立Profile和4份合格硬件报告，121local/214hardware原始文件经板端、主机独立及wrapper主机三方审计，两个summary各自逐字节一致。两映射66Kernel、两目标各35指标、28次application replay和完整720/64行CSV SASS通过。初次误采的另一层同名copy及105失败raw保留，不参与正确目标对照；共15个实际子采集退出0，其中14份合格逻辑采集和1份被身份审计拒绝的报告。

**候选不晋级，原P3完整模型保留，C1主评估/C2容量对照。** 完整邻域四对均快但均值未达原≥5%门槛；纯copy位型与完整15Conv生成/真实结果一致，没有精度失败证据，性能资格独立判定。未构建完整候选Engine，不运行548val/AP或完整C1C2，不把原P3 AP或局部速度填给候选。最终四路720p H.264各15FPS、60检测/72优秀容量和原E2E/零丢帧/1h24h目标仍未验收。

完整新JSON：[本轮终态](../results/modelopt-fp16-layout-performance-2026-10-29.json)。原LOCAL_RESULT_FROZEN是较早局部快照，其中“hardware pending”保留为当时状态；现在硬件已完成，无待sudo/待续采，本批所有入口禁止重启。原准备933文件/1JSON/5源码、READY和原失败均不修改，修复使用独立副本。下方待认证/进行中条目都是历史。

### 实际copy硬件结论

两份限定单批映射共66个实际Kernel、两个正确目标各35项指标、28次application replay，以及完整CSV SASS均通过板端、主机独立和wrapper主机复审。214份硬件raw摘要逐字节一致；原105份失败raw独立封存，错误层指标不参与对照。15个实际子采集进程退出0，其中14份合格逻辑采集、1份错误层报告被拒绝；最初collector身份校验失败不是成功采集。

| 硬件工作/资源 | 原生cuTENSOR copy | 16B直接copy |
|---|---:|---:|
| CTA / block线程 | 6,400 / 128 | 3,200 / 192 |
| 实际NCU寄存器 / 分配 | 40 / 40 | 16 / 16 |
| 用户shared / 含driver字节 | 4,224 / 5,248 | 0 / 1,024 |
| CTA限制：register/shared/warps | 12 / 12 / 12 | 21 / 16 / 8 |
| 最小限制×每CTA warp | 48 warp | 48 warp |
| local load/store sector | 0 / 0 | 0 / 0 |
| L1 read/write sector字节 | 9,830,400 / 9,830,400 | 相同 |
| global read/write requests | 51,200 / 51,200 | 19,200 / 19,200 |
| sector/request（读/写） | 6 / 6 | 16 / 16 |
| L2 read/write sector字节 | 9,844,992 / 9,830,816 | 9,833,984 / 9,830,816 |
| dynamic warp instructions | 12,832,512 | 602,112 |
| predicated整数thread instructions | 207,667,200 | 11,264,000 |
| shared读/写wavefront | 209,383 / 214,755 | 0 / 0 |
| shared读/写bank conflict | 4,016 / 3,380 | 0 / 0 |
| active warp% | 97.2454 | 86.9739 |
| eligible / issued每active cycle | 3.23446 / 0.82960 | 0.09114 / 0.05778 |
| long scoreboard / barrier stall% | 30.4834 / 4.4012 | 78.0371 / 0 |
| 完整静态SASS行 | 720 | 64 |

**从地址、指令宽度到实际访存。** 每CTA处理32个像素×6个16B片，192线程/6warp；前四warp把第一C32分成每像素4片，后两warp把有效后C16分成2片。warp内部是连续片分配，不是一个lane搬一个完整像素。每warp各512B有效读写，16个32B sector正好覆盖，19,200个warp×16sector×32B=9,830,400B。实际读写request均19,200、对应单条LDG128和单条STG128；读写sector字节与地址模型吻合。原生L1也已经等于必要有效字节，不存在本次消除的大量无效L1 payload。原6sector/request与候选16不能直接比较为合并效率恶化：指令宽度/活跃lane不同，原生缺逐PC动态lane分布；必要字节没有增加。

候选的16B由源C32分组64B、有效后C16分组32B以及输出C48像素96B的共同对齐推导；tile32令CTA恰为6整warp，800tile覆盖25600像素无尾块，batch用grid.z。选择192线程服务这个映射，不代表完成block最优搜索。输入分配13,107,200B，但有效C48只读9,830,400B，16个padding通道不读；输出无padding。L2读仅少0.111813%，写不变，不能称DRAM流量减少或带宽翻倍。

**通用索引和shared转置是本轮可以消除的工作。** 原生已有64bit向量读写、shared转置、同步和通用条件索引；TensorRT并非没有优化。固定C48映射用两次warp一致分支和16B直接搬运，不需要shared中转或FP算术。动态warp指令下降95.307918%，predicated整数线程指令下降94.575937%，shared服务与barrier stall消失，支持专用化减少通用索引/转置成本。原生bank conflict较少，不能把收益唯一归因为bank冲突；静态720→64也不是逐PC时间归因。

**寄存器、Warp与剩余限制。** 实际NCU REG40→16、分配40→16，local访问均0。资格阶段cuobjdump静态REG12与NSYS字段16、实际NCU16来源不同，元数据差异原因尚未解释，不能简单称寄存器舍入已证实。原生65536B shared carveout，候选16384B；这些是实际配置，用户shared分别4224/0B。按实际最小CTA资源限制，两版理论均48 resident warp，REG下降没有增加理论warp上限。候选active warp反而降低，eligible/issued下降，long scoreboard比例上升；代码工作大幅减少后发射率不应当作越高越好。剩余load→store依赖和较少独立工作与访存等待暴露相符，但没有证明DRAM带宽饱和、唯一瓶颈或达到高硬件效率。

**三种时长分开。** NCU目标时长只用于插桩诊断，不作为正式速度；独立TensorRT Profile的目标copy与全部层加和单列；未插桩完整15Conv正式四配对才用于原5%门槛。单copy实际改善并未足以使完整邻域晋级，不能将局部指标外推成完整Engine FPS或四路容量。所有原精度、RAW、资源和尾延迟规则保持。

以下为各NCU报告整进程资源，含加载、预热和重放，不是目标Kernel独立功耗；系统RAM/load与进程RSS分开，NCU wrapper RSS不是目标Runtime RSS，HWM包含启动和预热，没有独立GPU分配峰值。全部35×2原单位指标、LaunchStats、各重放SHA和RSS在JSON及all_metrics.md。

| NCU整进程，25W/id1/100ms | CPU°C min/mean/max | GPU°C min/mean/max | 板W min/mean/max | CPU/GPU/EMC MHz范围 | 样本 |
|---|---|---|---|---|---:|
| map_reference | 59.843/60.808/62.593 | 61.656/62.757/65.125 | 6.089/9.931/21.133 | 709–1728 / 1005–1019 / 2133–3199 | 85 |
| reference_copy_schedule | 51.312/54.797/57.625 | 52.062/56.756/61.281 | 6.019/10.939/21.129 | 556–1728 / 1005–1019 / 2133–3199 | 759 |
| map_packed | 55.250/56.129/57.781 | 56.812/58.173/60.906 | 5.979/9.932/21.245 | 729–1728 / 1005–1019 / 2133–3199 | 78 |
| packed_copy_schedule | 55.218/57.163/59.062 | 56.843/59.344/62.375 | 5.979/11.001/21.362 | 595–1728 / 1005–1019 / 2133–3199 | 769 |

方法依据[NVIDIA Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#sections-and-rules)；聚合stall不是单指令因果，Occupancy不能单独用于判优。

正式完整邻域/Profile的时延、P95/P99及温功频率/RSS/HWM另见[整模型性能报告](../performance-optimization.md#fp16布局copy完整结论2026-10-29)，不与NCU时长拼接。前节已建立地址/向量化/驻留/Warp/流水线到完整性能的判断表，本轮用实际目标验证了其中的请求/sector预算和指令假设；未宣称高硬件效率或极限。

### 接下来真正值得研究的三个位置

| 排序 | 位置 | 慢在哪里、TensorRT为何未自动消除 | 实施边界 |
|---|---|---|---|
| 1 | model.2中四处同形状C48 FP16布局copy | 生产卷积CHW32与原生SiLU/Add消费者像素排列不同，转换有语义需求；通用cuTENSOR已有向量化/shared转置但保留了索引与通用分支。本轮证明单点可专用化，单点完整邻域预算不足晋级 | 一个统一图改写规则复用已验证16B copy，不更改原生算术；四处组合需独立验证，不能将单点收益直接乘4 |
| 2 | model.3 stride2空间staging/复用 | 原生已融合DQ/Conv/bias/SiLU/Q并使用TensorCore异步staging；旧专用Tactic没有实质减少所需输入服务，邻近tile切换未过线 | 只有能减少实际重取的新数据复用机制才继续，深入Kernel/fragment，不重复已失败切换 |
| 3 | model.5 staging/寄存器/shared协同 | 旧权重重取下降被输入重取与更多指令抵消，96KiB/shared和寄存器仍卡原驻留阈值，简单降REG未必改变实际并发 | 需要真实总工作下降或越过资源阈值；先证据，不再全局64KiB或无依据tile搜索 |

图层面可以精确表达边界与插入等值实现，但不能免费删除生产者—消费者的必要排列，也不能随意删Q/DQ。当前copy收益来自实际Kernel专用化；stride2/权重复用机会需要Kernel/staging或生产者—消费者协同。没有证据证明当前原生Kernel达到绝对极限，也没有证据支持无界参数搜索。

**下一大步仅提出四处C48纯copy统一替换，尚未启动，等待用户确认。** 当前同轮reference Inspector/完整Profile和33-kernel映射核准四处C48/HW160×160、同cuTENSOR函数和相同launch几何；原始同轮Profile及整进程温功频率账本见本批next_family_evidence.json。这里只用于排序，不把单点收益乘4预测未来速度。

固定原P3、YOLO26x640、B4、量化权重/尺度/敏感FP16和Builder5；沿用同一个已验证16B源码/库/192线程映射，只用一条图改写规则处理m2.m0.m0、m0.m1、m1.m0、m1.m1四个cv2原始输出，所有原生Conv/SiLU/Add/Q保持。独立生成候选，不覆盖本轮或原Engine。

产物：四处图→层→Kernel/格式与生产者—消费者账本、独立ONNX/Engine身份、生成/真实完整15Conv检查、8轮C1完整邻域/2独立Profile及完整资源；若原门槛通过，才独立完整Builder5、548val/原逐类线和完整C1主吞吐/RAW P95P99/RSS/资源、C2容量代价。正确结果仍是原生语义及实现隔离通过、完整未缩小15Conv均值改善≥5%且四对快，完整模型再过原质量/RAW/资源/尾延迟线；否则保留负结果，不降线或变更模型。

这是复用已证实机制的**新成组图实验**，不是为了让本轮单点负晋级结果过线而改阈值；本轮原决定保持。现有NCU可解释同代码机制，不冒充四处新实测；只有图/函数/格式变化确需补证据才定向采集。该候选可能仅带来增量收益，不能承诺达到60模型FPS或72完整系统容量。NEXT_STEP_PROPOSAL.json为提案状态，未创建新study/图/Engine，未启动新GPU任务。

85/921计时原因与兼容警告仍OPEN，27core/原RAW/同序原四库/P3身份保持；不开发视频、不训练、不换YOLO26x、不降640或精度、不部署/commit/push。


## FP16布局copy局部结果与硬件补采（2026-10-29）

8轮完整15Conv C1计时与2份独立Profile全部结束，121份原始文件经主机独立、板端和wrapper主机三方审计，summary逐字节一致。候选四组配对均更快，但均值改善未达到原≥5%线，**不晋级完整YOLO26x Engine/548val/C1C2**。保留原P3，C1主评估/C2容量对照，不能将局部收益当作整模型FPS。数值资格通过、性能晋级未过分别记录。

当前局部结论已封存，硬件解释尚待补采；不是已完成两版动态硬件验收。原完整模型/640/ModelOpt尺度和敏感FP16/精度门槛、最终四路720p各15FPS与60检测/72优秀容量目标保持。完整同轮数据及资源见[局部结果JSON](../results/modelopt-fp16-layout-local-performance-2026-10-29.json)，下方准备/待首次认证均为保留历史，本批run_local/native入口禁止重启。

### 从硬件现象到瓶颈的判断顺序

| 环节 | 本轮需要核对的证据 | 当前能够判断什么 |
|---|---|---|
| 语义和必要流量 | C48、输入C64分配；有效读9,830,400B和输出9,830,400B，独立half位型/完整邻域一致 | 实际工作未减少；去除无关通用路径，不能称减少必要payload |
| 线程与地址 | 每CTA32像素×6个16B片，block192；warp0–3搬前C32，warp4–5搬后C16；逐lane源/目的地址集合 | CPU穷举覆盖全部有效位、无padding读取；预测每warp读写各16个32B sector，待目标实际报告验证 |
| 向量化与合并 | 生产库SASS候选LDG128/STG128，原生已用64bit向量/shared转置；核actual L1 request/sector及L2总量 | 不能把原生称为未向量化，向量宽度增大不自动保证总流量/时间下降 |
| 寄存器与驻留 | 静态REG12/零shared/local；NSYS记录16，待实际LaunchStats的寄存器/分配/限制 | 不把静态与运行字段混合，也不凭较低REG/较高Occupancy断言性能瓶颈已消除 |
| Warp与流水线 | active/eligible/issued、long/short scoreboard、MIO、barrier、wait/notselected；结合实际指令和内存服务 | 需要正确目标的35指标；聚合stall不是逐PC因果分账，不由单项升降断言访存瓶颈或高效率 |
| 端到端受益范围 | 未插桩完整15Conv四配对与原晋级门槛，插桩Profile独立 | 当前只支持局部改善但未晋级；不能由单copy改善推算完整Engine或四路容量 |

copy无矩阵计算，本轮不以Tensor Core利用率判优；卷积的Tensor Core/fragment/staging证据仍在此前m2/m3/m5章节。NCU应用重放保证相同执行路径与缓存前序的条件需逐次验证，计数器采集本身有插桩/重放开销。方法依据[NVIDIA Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#sections-and-rules)，本表把实际证据、地址预测和待测项分开，没有宣称达到硬件极限或较高硬件效率。

### 采集故障与最小修复

首份参考mapping正确取得33个实际Kernel，但参考指标报告落在`model.2.m.0.m.1.cv2`，目标应是`model.2.m.1.m.0.cv2`。两处函数名相同；旧正则`m.1.*m.0`在长层名的不同重复片段中匹配了错误顺序。严格函数+层身份审计正确拦截后停止，候选未启动；不能把错误层指标迁移为本目标硬件结论。原105份失败记录、执行日志和二进制报告封存，原始caller/plan不改。

独立`counter_repair_v1`将筛选改为TensorRT domain中的锚定完整首段`model.2.m.1.m.0.cv2.conv.weight`，在真实33条mapping中唯一命中。另发现继承自卷积的SASS校验误要求IMMA；copy检查改为真实LDG/STG、不得含Tensor Core计算，并保持精确函数、完整CSV/连续PC、35项payload、重放输出、资源、身份全部严格检查。修复在原文件的独立副本上，CUDA源码/生产库/Engine未改；旧22项准备测试未覆盖这两个实际copy问题，不能据旧通过报告宣称已覆盖。

17项新增回归使用真实33条mapping、错误同名层、已有报告720行copy SASS，以及带来源的候选生产库静态SASS测试夹具；反例覆盖错误层/函数、缺范围/指令、PC缺口等。候选夹具仅是CPU解析测试，不冒充候选实际NCU。板端真实补采入口107资产、无推理/无sudo预检通过。复用有效参考mapping和已成功的设备query；只补正确参考35指标/SASS、候选mapping及候选35指标/SASS共3份报告。首正确参考身份/全部payload/重放/SASS/资源通过后才运行候选。不重复8轮/2Profile/构建/数值，不继续完整Engine或val。

唯一补采入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_layout_20261029_v1/run_counter_repaired.sh`。工具实际sudo检查要求密码，需原交互终端认证；日志自动取回，助手读取。没有重新确认实验方案的要求，也不扩大为新优化实验。参考[NVIDIA NVTX过滤规则](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#nvtx-filtering)。

正式完整邻域/独立Profile的全部时延及温功频率、RSS/HWM见[整模型性能报告](../performance-optimization.md#fp16布局copy局部结果与硬件补采2026-10-29)。


## FP16 C48直接向量copy：源码与硬件证据准备（2026-10-29）

本新大步已获确认，按C1主评估推进；原P3仍为完整模型参照。当前只完成独立候选的原生资格与正式采集准备，尚无正式收益、当前NCU或完整模型AP。完整证据见[准备JSON](../results/modelopt-fp16-layout-preparation-2026-10-29.json)，目录`outputs/modelopt_fp16_layout_20261029_v1/`。以下旧m5“下一步待确认”均是历史。

目标是model.2.m.1.m.0.cv2输出FP16 CHW32→HWC8，逻辑[4,48,160,160]、输入物理C64、输出物理C48。保留原生Conv、SiLU、DQ、Add、Q与完整model2到外层Concat/Q；原15Conv邻域110节点与旧m1邻域逐字节相同，复用生成/真实输入，未重跑prefix。只插一个bitwise Plugin并改原Sigmoid/Mul两个输入边，其余节点、初始化值和Q/DQ原样，额外零MAC0，不改有效INT8/FP16计算比例。

### 原生路径与一个有依据的候选

当前33-Kernel单批Nsight Systems已把参考copy绑定到实际cuTENSOR permutationKernelPLC3；不是独立Identity oracle中的Myelin ReshTranReshMoveSlic。对应库SM87 SASS720静态行，有64bit向量读写、通用索引/转换分支、shared读写及两条静态barrier；条件路径不等于当前形状都执行，不能由静态指令数直接分配耗时。原参考当前NSYS grid2×800×4/block128、寄存器字段40、shared4224B。现有TensorRT已做通用向量化转置，不是没有向量化或可以直接删除布局转换。

唯一候选按C48物理几何做16B直接gather/scatter，跳过shared转置：每CTA32像素×6个16B片=192线程/6warp，前四warp搬C0..31、后两warp搬C32..47，分支在warp内一致；grid800×1×N，HW25600整除32，无尾块或运行时除法。每warp预测读/写各16个32B sector/512B有效数据，输入C48..63 padding不读取，输出覆盖恰好一次。必要读与写各9,830,400B；这是地址预算，不是DRAM实测或收益保证。选择192线程源于有效片数，未做参数搜索，也不声称最优block。

候选实际SASS有一条LDG128和一条STG128，静态REG12、LOCAL/SHARED/STACK0，无barrier和浮点算术；当前NSYS寄存器元数据为16，与静态来源分开记录，待NCU实际分配字段核对，不据此推导驻留或高效率。两版当前完整邻域均33个实际Kernel；实际15Conv Tactic/格式、六个原生kgen Tactic保持，RF10→9、Plugin2→3、NoOp6→5。NoOp减少不当成一次CUDA Kernel消除。

### 数值、格式边界与原失败

生成/真实完整邻域各39,321,600B全部逐字节一致，原参考还复现旧合格输出。B1..4的全部65,536种half位型，包括NaN payload、±0、subnormal，全部通过，输出前后64B guard与输入不改；检查器所用设备指令PC/opcode/机器编码与原生产库逐行相同，完整生产Engine的B4路径另行验证。不能把这写成四份TensorRT B1..4 oracle Engine都通过。

首次独立B1 Plugin oracle在格式协商失败：实际回调只收到0/1/2/3/6/11，未提供CHW32；已成功邻域实际descriptor是FP16格式5→2，输出一致。头文件允许FP16CHW32，因此只记录当前独立夹具的枚举差异，不扩大成全平台不支持或已解决兼容问题。我的直接调用共享库host符号假设也不成立；该失败没有执行位型GPU检查。随后采用原源码且机器码严格相同的独立CUDA检查器完成测试，原生产库/Engine未重建，原失败、诊断与CPU别名/过滤器修正记录均保留。

原局部HWC16与完整P3 HWC8在C48物理顺序相同，格式描述仍显式区分；当前参考从实际producer→copy拓扑绑定，不依赖新旧Tensor别名相同。8个新图cache key允许新增，1705→1713，所有原key值未变，全部15Conv保持原P3选择；不是所有key都命中的宣称。

### 正式采集准备与正确结果

22项工具检查、18caller闭包、主机65/暂存54项身份及两个真实入口各91资产预检通过；每版≥50批且≥2秒RAW预热后正式一批输出与函数绑定通过。继续沿用原监控、时间窗、RSS和官方NCU API/完整CSV SASS审计；35项为原30个访存/Warp/shared指标加5个流水线stall，不采本copy无关的3个Tensor Core指标。正式段与独立Profile/NCU分开，资源窗口沿用正式保守内部/诊断整进程规则。

唯一待交互认证入口：

```bash
bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_layout_20261029_v1/run_local.sh
```

脚本只采8轮完整15Conv C1邻域、2份独立Profile、两限定单批映射和两个copy各35项指标及SASS，预计5–15分钟；首份实际计数器payload/层/函数/资源/重放不合格停止第二目标，日志自动取回助手读取。不会重做成功构建、原生数值、旧实验或完整val。工具连接实际sudo -n仍明确需要密码，完整GPU/EMC监控和NCU要求用户交互终端认证，不是再次确认方案。

单copy在历史同邻域Profile占比有限（含全部资源的promotion_budget.json仅作预算），原≥5%晋级门槛有难度；本轮不缩小完整范围、不拼接不同批次计时、不降低门槛。原生资格与完整邻域均值改善≥5%且四配对都快，才继续独立Builder5、548val/原逐类线和整模型C1主吞吐/RAW P95P99/RSS/全部资源、C2容量对照。否则保留局部与硬件负结果，不自动扩大到四处copy。

YOLO26x/640、原精度0.5/1/2pp与RAW0.01ms、四路本地H264720p各15/60检测/72优秀容量及原E2E零丢帧1h24h目标保持。85/921原因与兼容警告仍OPEN；无视频/训练/换模型/全局参数/部署/commit/push。



## model.5线程布局与复用干预结论（2026-10-29）

10-28启动的单因素实验已完成并自动取回。候选未通过原局部晋级门槛，保留原P3完整Engine；C1继续作为主要评估配置，C2单列容量对照。目标及完整18Conv生成/真实四组输出逐字节一致，精度资格与性能资格分别判断。本轮没有新完整Engine、548val/AP或全模型C1/C2数据。

8轮完整邻域、2份独立Profile及4份硬件报告均完成，14个逻辑采集退出0；121份local和213份hardware原始文件经主机独立审计，local/counter两份summary各自与板端及wrapper主机审计逐字节一致。两份映射72个Kernel、两个目标各38指标、28次application replay及完整CSV SASS均通过。10-29实时SSH认证已过期，当前板端活动无法再核；本批所有结束/退出码/审计文件已取回，不因连接失效重跑或请求本轮认证。

原Builder5配方、YOLO26x640、混合精度权重/尺度/敏感FP16、原AP0.5pp/AP501pp/逐类2pp与RAW0.01ms保持。有效INT8/FP16计算占比未改；局部IMMA实际工作量另行核对，不冒充新完整模型MAC验收。四路本地720p H.264各15FPS、总检测60FPS/优秀容量72FPS及原E2E/零丢帧/1h24h目标仍未验收。

### 干预与隔离

完整邻域为m4cv2生产者+m5目标+完整m6消费者共18Conv，从原m4Concat-Q到原m6cv2-Q，不新增Q边界。实际37层仅目标TacticName/Value两字段改变，1704个cache key仅改0x267c…；其余17Conv、12Reformat、6kgen、1NoOp、全部格式/融合保持。原邻域Engine SHA83a20494…，候选9e646511…；单目标分别671d68d0…/8dd47a5f…，完整身份和四组输出SHA见公开JSON。

唯一候选128×256×64/stage4/2×4warps→256×128×64/stage4/4×2warps，两者都是3×3专用、8warp。选择依据是验证权重与输入复用的交换，不是最近Tactic或低Occupancy搜索：减少权重重取同时增加输入重取，未预设收益。Builder5、stronglyTyped/noTF32、tiling0、workspace2048MiB、avgTiming8/aux0固定用于隔离；原生表排名与内部cost不是正式性能结论。

### model.5 权重与输入复用取舍的硬件结论

两份单批映射共72个Kernel、两个目标各38项指标、28次application replay，213份硬件原始文件两端审计一致。完整CSV SASS含uniform/PT谓词及连续16B PC，原版6496行、候选6608行；原8轮计时/2份Profile/4份硬件报告共14个逻辑采集全部退出0，没有重采。10-29实时SSH认证已过期，当前板端活动无法再核，但本批结束日志、全部执行退出码及板端/主机审计文件已自动取回。

| 实际指标/预算 | 原128×256 | 候选256×128 |
|---|---:|---:|
| grid / block | 3×50×1 / 256线程 | 6×25×1 / 256线程 |
| CTA / waves per SM | 150 / 18.75 | 相同 |
| 动态IMMA / HMMA | 8,294,400 / 0 | 相同 |
| IMMA换算dense MAC/B4 | 33,973,862,400 | 相同 |
| REG实际 / 分配 | 244 / 248 | 240 / 240 |
| user shared / 含driver | 98,304 / 99,328B | 相同 |
| REG / shared CTA限制 | 1 / 1 | 相同 |
| local load/store sectors | 0 / 0 | 相同 |
| 动态warp instructions | 20,819,952 | 21,400,752 |
| predicated thread整数指令 | 402,551,040 | 417,492,480 |
| L1 read sector bytes | 397,157,376 | 394,954,752 |
| L1 write sector bytes | 4,915,200 | 相同 |
| L2 read sector bytes | 340,954,464 | 343,109,696 |
| L2 write sector bytes | 4,915,616 | 相同 |
| Tensor活跃% / active warps% | 89.121 / 16.688 | 82.799 / 16.650 |
| eligible / issued per active cycle | 0.4056 / 0.2853 | 0.3864 / 0.2731 |
| MIO / math throttle stall% | 1.814 / 36.861 | 7.447 / 34.074 |
| barrier / short scoreboard stall% | 2.700 / 0.875 | 3.015 / 1.114 |

**计算与线程布局。** 实际grid证实空间tile128→256、输出通道tile256→128，stage4及8warp保持，warp片段布局2×4→4×2。IMMA数量与逻辑MAC相等，没有增加dense Tensor padding计算。寄存器减少未越过驻留阈值：96KiB shared与寄存器均仍限制每SM一个CTA，且两版无local访存。低active warp不能单独导出还能加速；两版Tensor活跃也不能作整机效率或极限证明。

**复用与访存合并。** 权重CTA请求预算265,420,800→132,710,400B，但输入130,507,776→261,015,552B；合计395,928,576→393,725,952B。L1实际总读仅少0.554597%，恰好少2,202,624B，与模型差额相同；两版实测都比模型多1,228,800B，尚未逐buffer/逐PC解释。L2读反而多0.632117%，权重足迹大于L2不等于L2已饱和，不能称缓存或DRAM收益。理想CTA内空间去重输入预算68,014,080→126,996,480B是算法机会，不是实际shared复用或可兑现性能。

两版均有128-bit LDGSTS、普通LDG128/64、LDSM.16.M88.4、IMMA.16832、DEPBAR和融合SiLU/Q；TensorRT已做向量化异步staging和融合。异步load静态路径由BYPASS命名8/普通6条变4/12条（仅静态条数，LDGDEPBAR是依赖屏障不是load），精确lane/fragment布局没有厂商源码与逐PC动态证据。读sector/request15.8009→15.7479混合不同指令、边界谓词，不能直接当字节利用率；写STG64的8sector/request及总输出payload吻合理想聚合预算，不能证明每个PC/warp都理想。

**寄存器、Warp调度与流水线。** 动态warp指令多2.789632%、整数线程指令多3.711688%；Tensor活跃比例降低6.322个百分点，MIO等待增加5.633个百分点，eligible/issued减少。shared读conflict均0、读wavefront均8,333,183，写wavefront425,397→413,726但conflict367,797→384,926。服务量、冲突和stall分母各异，不能用其中一个升降确定唯一瓶颈。结果与候选staging/片段/寻址调度代价更高相符，但没有将耗时唯一拆分到某条指令。

**结论。** 原版已把DQ、卷积、bias、SiLU与Q融合，前后都是INT8 CHW32；目标位置没有可免费删除的Reformat或Q/DQ。本轮没有改图、权重、尺度或INT8/FP16计算比例。正式完整邻域四配对均慢、原晋级线失败；独立Profile目标也慢，但总层加和接近持平，不能拼接成精确因果分账。保留P3，不构建完整候选、不重做548val、不填入旧AP冒充候选精度。

以下是NCU各报告整进程资源，含加载、预热和重放；不是目标Kernel独立功耗，也不替代正式计时的内部资源窗口。NCU wrapper RSS不是目标Runtime RSS。NCU时长不作为正式速度结论；无直接DRAM计数器，无高效率/极限/长期稳定/无节流结论。

| NCU整进程，25W/id1/100ms | CPU°C min/mean/max | GPU°C min/mean/max | 板W min/mean/max | CPU/GPU/EMC MHz范围 | 样本 |
|---|---|---|---|---|---:|
| map_reference | 54.562/55.291/57.312 | 55.968/57.320/60.625 | 5.979/9.974/22.065 | 729–1728 / 1005–1019 / 2133–3199 | 83 |
| reference_tensor_schedule | 52.125/53.747/56.093 | 53.093/55.657/59.750 | 5.938/11.291/22.492 | 365–1728 / 1004–1019 / 2133–3199 | 766 |
| map_packed | 51.593/52.456/54.375 | 52.406/53.973/57.625 | 5.979/10.074/22.182 | 729–1728 / 1006–1019 / 2133–3199 | 75 |
| packed_tensor_schedule | 51.250/52.643/54.437 | 52.000/54.388/58.000 | 5.979/11.371/22.298 | 365–1728 / 1005–1019 / 2133–3199 | 746 |

全部38×2指标见本批all_metrics.md和公开JSON；各报告的RSS、系统RAM、load及重放输出明细保留在原始summary。

全部38×2原单位指标见[公开JSON](../results/modelopt-conv5-performance-2026-10-28.json)及本批all_metrics.md。正式邻域/Profile结果与全部资源见[整模型报告](../performance-optimization.md#model5复用取舍完整结论2026-10-29)。

### 后续前三个研究位置与下一大步

| 优先级 | 位置 | 慢在哪里及尚缺证据 | 可实施机制 |
|---|---|---|---|
| 1 | model.2.m.1.m.0.cv2输出FP16 CHW32→HWC8 | 原P3独立Profile中仍为最高单项Reformat；C48生产卷积与原生残差算术消费格式不同，布局有实际需求。当前该copy的SASS/逐warp地址证据缺失 | 只做同精度bitwise布局copy，保留原Conv和原生SiLU/Add/Q；先核原生地址/向量路径，再决定唯一固定形状copy候选 |
| 2 | model.3的stride2空间输入复用 | 旧专用寻址实验没有减少实际读写量，未过原5%线；空间重叠去重只是算法预算 | 需要真正改变staging/fragment复用并计算同步、寄存器和消费者代价，不重复generic→special切换 |
| 3 | model.5的staging/资源调度 | 本轮权重重取下降被输入重取与更多指令抵消；96KiB/shared与寄存器仍限制1CTA | 只有新机制能减少总工作或跨越实际资源阈值才再研究，不重复tile交换或64KiB全局上限 |

这些不是免费删除ONNX节点的机会。m5的DQ/Conv/bias/SiLU/Q已融合，前后CHW32；m2目标copy虽然同为FP16，生产与消费所需排列不同，直接删除会把代价转移给相邻算子。图改写主要用于保持正确格式边界/插入独立实现，收益须来自实际Kernel或生产者—消费者协同。

**下一新大步仅建议第一项，尚未启动，按既有协作要求等待确认。** 选择一个m.1.m.0输出copy，以当前P3为参照；先用已有Inspector/Profile核准输入/输出与全部消费者，补缺失原生copy映射/SASS，再最多一个有依据的固定形状bitwise转置版本。C48物理CHW32输入按C64分配，HWC8输出物理C48；保持逻辑48通道和完整边界，不把16个输入padding当有效值。不先盲选tile/block，不改量化公式、SiLU或残差舍入。

产物：图→层→Kernel与字节/warp地址账本、独立源码/库、所有FP16位型与padding及生成/真实完整邻域检查、SASS/REG/spill/定向NCU、8轮完整生产者—消费者对照和全部温功频率。正确结果：原生bitidentity、相邻Conv Tactic/格式/融合隔离通过，完整邻域均值改善≥5%且四配对都快，才继续独立Builder5、548val/原逐类线和整模型C1主吞吐/RAW P95P99/RSS/资源、C2容量对照；否则保留负结果。

区别于旧残差Plugin：旧版把SiLU、DQ、Add、Q纳入自定义算术；本建议只替换同精度layout copy，保留原生算术路径，不重做旧寻址、16B输入映射或Concat融合。没有承诺整模型FPS或高硬件效率。详见本批NEXT_STEP_PROPOSAL.json和next_position_evidence.json（含原P3旧Profile的完整资源，旧数据仅排序，不拼接本轮速度）。

原P3 Engine30b8339b…/图a96f7f…、原RAW7bf4bc…及同序四库保留，27核心未改；85/921计时原因与兼容警告仍开放。无视频/训练/换模型/降640/精度放宽/全局搜索/部署/commit/push。


## model.5权重复用候选：原生资格完成（2026-10-28）

本轮C1主评估、C2容量对照；本阶段只测C1原生完整邻域。缺失m4ConcatQ夹具已完成，15Conv生成/真实原生签名匹配，1Conv producer两输出SHA与上轮合格m4cv2输出一致，无全模型prefix重跑。一次18Conv cache采集1704key完成，原18个Conv构建Tactic均与P3匹配；22个实际有效Cask Tactic中原版仍排第一。

只选择第三名的`t1r3s3`256×128×64/stage4/4×2warps（0xafad4a0ea10d6400），对照原128×256×64/stage4/2×4（0xad8a45d1c06da185）。两者均8warps、32768 tile面积和96KiB理想stage预算，权重/尺度/QDQ/Conv/SiLU不变；不默认第二名generic，因为那会重复寻址专用化方向，不减少数据。未采用旧64KiB或靠低占用选小tile。

选择依据是权重CTA重取265,420,800→132,710,400B，同时输入130,507,776→261,015,552B，整体395,928,576→393,725,952B仅是接近不变的模型预算，非DRAM。假设是权重/输入局部性的交换，不能声称总搬运减半或加速已知；tile/warp片段映射也改变，不做唯一权重归因。旧同函数报告CPU导出206个启动字段：256线程、grid3×50、REG244/allocated248、userShared98304B/含driver99328B，REG与shared均1CTA限制；这是历史同函数证据，不冒充当前新测。旧14指标和原资源完整保留，无新GPU采样。

四组目标/完整邻域生成真实输出逐字节一致；37个实际context层仅目标TacticName/Value变化，1704cache仅一key改变，其余17Conv和全部格式/融合保持。两版同原检查器SHA，无重新编译，均通过≥50批且≥2秒RAW预热/正式一批和输出SHA。26项工具检查、18caller闭包、主机76/暂存66身份及两个真实板端入口各102资产预检通过。

唯一待入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_20261028_v1/run_local.sh`。实际sudo -n仍需密码，用户交互终端认证，预计5–15分钟。采8轮完整邻域/2独立Profile、两限定单批映射/两个目标各38指标及完整CSV SASS；首次reference实际payload/函数/层/资源/重放失败停止第二目标。日志自动取回助手读取。不重做原生cache/构建/数值/旧NCU，无正式measurement目录或活动GPU。

Builder5、stronglytyped/noTF32、tiling0、workspace2048MiB、avgTiming8、aux0保持原验收配方以隔离唯一Tactic因素；不是全局最优证明。当前无新完整模型、548val/AP、正式收益或采用。原生通过与完整邻域均值≥5%且四配对都快后才完整Builder5/548val/逐类原线/C1主要吞吐与RAW尾延迟/RSS资源、C2对照。原精度0.5/1/2pp、RAW0.01ms、四路720p各15/60检测/72容量及原E2E/零丢帧/1h24h目标不变。



## model.5卷积与前后布局研究（2026-10-28，已确认）

用户确认按C1主评估推进，C2保留容量对照。新批次`outputs/modelopt_conv5_20261028_v1/`，上轮model3 779文件/3JSON/4源码及原P3 8872/5/9已回读保持，27核心不改。此步不复用旧model3候选或64KiB负方案。

实际目标是INT8 CHW32 `[4,768,80,80]` → `[4,768,40,40]` 的3×3/stride2/pad1 Conv+SiLU+Q，已经使用`t1r3s3` 128×256×64/stage4/2×4warps。m4cv2生产者与m6cv1消费者均INT8 CHW32，目标DQ、weightQ/DQ、bias、SiLU、Q已原生融合，不能重复m3通用→专用或旧64KiB实验。

旧Builder5同函数NCU与当前目标签名的形状、格式、TacticName/Value、weights和activation相同，复用14指标与整进程资源作为历史证据。旧Engine/激活不是当前P3，旧报告无SASS，不作为本轮同条件硬件或时间比值。

完整邻域取原m4Concat-Q，保留m4cv2+m5+完整m6共18Conv，结束于m6原Q。m6cv1通过Split/Concat共享Q，保留消费者以免新增任意边界。缺m4Concat-Q夹具，当前仅从已有合格m3激活提取15Conv原m4前缀；再用1Conv生产者核对输出SHA与旧合格m4cv2一致。两组生成/真实输入复用，无全模型prefix重跑。

逻辑GEMM M6400/N768/K6912，B4工作量33,973,862,400MAC，INT8权重5,308,416B、输入19,660,800B、输出4,915,200B。权重足迹大于4MiBL2是几何事实，不证明缓存瓶颈。预测3×50/150CTA、256线程、IMMA8,294,400需实际映射验证；空间/CTA input与weight重取账本在graph/derivation.json。先原生格式/cache与融合实况，再最多一个有依据单因素，尚未选候选或预设tile/Plugin。

当前native_cache.py后台执行缺失夹具与18Conv原生cache，复用1145key；实际20输入/27core/4库/两个工具真实接口无推理预检通过。先查完成/失败标记和native_cache_session.log，不重启或并发GPU。无新正式性能/NCU/完整548val/AP。原生资格、完整邻域≥5%且四配对快后才完整Builder5/548val/原逐类线；整模型C1主吞吐/RAW尾延迟/RSS资源，C2单列容量代价。四路720p各15/60检测/72容量与原精度RAW要求保持。


## model.3专用寻址干预：指令减少不等于净加速（2026-10-28）

本轮一个候选已全部结束，不晋级完整Engine，保留原P3。原生四组生成/真实输出逐字节一致；完整邻域虽四配对都快，但未达原5%门槛。精度资格与性能资格分开判断，没有新548val/AP、完整模型测速或部署替换。8轮/2Profile/4硬件报告的121+213份原始文件、72映射Kernel/28重放/76指标全部两端独立审计，host与board summary逐字节一致，14逻辑采集退出0，无活动GPU。本批所有入口禁止重启。

按用户最新要求，后续以C1为主要评估配置，C2保留容量对照。既有P3完整Engine身份、历史C2采用范围和“P3相对m1的C1收益未建立”结果保持；当前改变的是后续评估优先级，独立运行策略JSON记录原因。本轮局部/硬件本来就是C1，无需重复采样。原始权重、尺度、敏感FP16、640、AP0.5pp/AP501pp/逐类2pp和RAW0.01ms保护不变；最终四路720p各15、60/72与原延迟/零丢帧/1h24h目标未验收。

### model.3 SASS与硬件干预结论

本轮两份映射共72个实际Kernel、两目标各38项指标、28次application replay均通过函数/层/单批范围、重放输出和资源检查；213份硬件原始文件主机独立审计与板端逐字节一致。14个逻辑采集进程（10计时/Profile+4硬件）全部退出0；不把API导出/重放OS进程混成14个物理进程。两版SASS完整解析6984/6664个连续16B PC行，含uniform/PT谓词，无需修复或GPU重采。

| 指标/预算 | 通用实现 | 3×3专用实现 |
|---|---:|---:|
| 实际grid / block | 3×200×1 / 128线程 | 相同 |
| 实际CTA / waves per SM | 600 / 37.5 | 相同 |
| 动态IMMA / HMMA | 8,294,400 / 0 | 相同 |
| IMMA换算dense MAC/B4 | 33,973,862,400 | 相同 |
| REG实际 / 分配 | 240 / 240 | 相同 |
| user shared / 含driver | 65,536 / 66,560B | 相同 |
| REG / shared CTA限制 | 2 / 2 | 相同 |
| local load/store sectors | 0 / 0 | 相同 |
| 动态warp instructions | 26,897,952 | 24,790,752 |
| 动态predicated thread integer instructions | 495,360,000 | 465,415,680 |
| L1 read / write sector bytes | 531,091,968 / 9,830,400 | 相同 |
| L2 read sector bytes | 468,447,808 | 469,315,008 |
| Tensor活跃% / active warps% | 84.773 / 16.558 | 84.265 / 16.556 |
| eligible / issued per active cycle | 0.4717 / 0.3461 | 0.4327 / 0.3172 |
| barrier / short scoreboard / MIO stall% | 3.691 / 0.804 / 4.145 | 6.085 / 1.456 / 4.827 |

寻址/谓词简化假设得到部分支持：静态IADD3、IMAD、ISETP/PLOP3条目减少，动态总指令减少7.834%、整数线程指令减少6.045%。但寄存器/驻留/访存量没有改变，不能把减少指令等同净收益。两版已实现128-bit LDGSTS异步搬运、LDSM/IMMA、stage4/DEPBAR和融合SiLU/Q，TensorRT已经承担主要矩阵流水线，专用实现未再减少数据或卷积计算。

访存合并：输出STG64对应全warp理想8sector/request，本轮聚合写指标均为8且字节正好等于输出payload，支持该聚合写预算；不证明每个PC/warp均理想。读指标均15.7487sector/request，混合LDGSTS128/LDG128/LDG64与边界谓词，没有逐PC活跃lane，不能直接判定未合并。shared读conflict下降、math throttle下降，同时barrier/short scoreboard/MIO增加；任何单项改善都不能推出唯一瓶颈或加速。

空间复用账本：实际grid验证128输出位置/CTA的假设，原始有效input请求模型263,213,568B、weight请求265,420,800B，合计528,634,368B；L1实测比模型多2,457,600B且两版相同，未逐buffer/逐PC归因。理想CTA内去重输入预算154,460,160B，是算法机会而非现有实际流量或可兑现收益；需要改变staging/fragment布局并付出同步和寄存器代价。两版均未利用更多这种复用。L1/L2不等于DRAM，现有指标不能建立带宽roofline或全硬件高效率证明。

NCU time仅为单批重放诊断，不替代正式4配对结果；以下资源为各报告整进程，包含加载、预热及重放，不是目标Kernel独立功耗。wrapper RSS不是目标Runtime RSS。

| NCU整进程，25W/id1/100ms | CPU°C min/mean/max | GPU°C min/mean/max | 板W min/mean/max | CPU/GPU/EMC MHz范围 | 样本 |
|---|---|---|---|---|---:|
| map_reference | 55.375/56.207/57.750 | 56.812/58.327/61.406 | 6.019/10.038/21.712 | 364–1728 / 1005–1019 / 2133–3199 | 82 |
| reference_tensor_schedule | 52.375/54.188/56.781 | 53.437/56.202/60.437 | 5.938/11.059/21.871 | 363–1728 / 999–1019 / 2133–3199 | 769 |
| map_packed | 51.718/52.690/54.156 | 52.593/54.208/57.562 | 5.979/9.900/21.323 | 709–1729 / 1006–1019 / 2133–3199 | 85 |
| packed_tensor_schedule | 51.500/52.583/54.250 | 52.281/54.289/57.687 | 5.938/11.046/21.712 | 364–1729 / 999–1019 / 2133–3199 | 765 |

全部38项指标见本批all_metrics.md，原始API/完整SASS及重放记录保留。正式邻域略快但独立Profile目标略慢，维持原5%筛选拒绝晋级，不构建完整模型或重新评AP。

正式完整邻域/独立Profile及其全部资源见[整模型性能报告](../performance-optimization.md#model3完整结论与c1主评估修订2026-10-28)。C1作为主评估是用户修订，不由本轮NCU推导C2性能。

下一新大步只建议model.5的3×3/stride2及生产者—消费者布局/复用研究，尚未启动，需确认。先核旧NCU/实际Tactic身份、完整邻域与必要工作/流量账本，再补缺失格式/cache/SASS与计数器；最多一个有明确可减少工作/流量或资源假设的候选，不默认再换最近Tactic。原生资格与完整邻域≥5%/四配对后才完整Builder5/548val/逐类线；C1为主要同轮吞吐/RAW尾延迟/RSS/资源取舍，C2单列容量代价。前三位置和成功线在NEXT_STEP_PROPOSAL.json：model5、m2剩余Reformat新机制、m3空间operand staging。后两项不得重复旧残差/地址/16B/Concat或本轮专用切换。

原P3 Engine`30b8339b…`/图`a96f7f…`、原RAW`7bf4bc…`/同序四库、27核心和原85/921/兼容警告开放状态保持。局部数值一致不冒充完整val通过，Tensor活跃不冒充高硬件效率/极限，不把短测当长期稳定或无节流。无视频/训练/换模型/降640/精度放宽/全局搜索/部署/commit/push。


## model.3 stride2单因素研究（2026-10-28，已确认执行）

用户确认按单因素推进。当前参照仍为P3 `30b8339b…`、图`a96f7f…`和原RAW Runtime/四库；前轮cv2负结果封存保持。本轮不涉及视频、训练、换模型、降低640或放宽原精度线。

实际目标是INT8 CHW32 `[4,384,160,160]` → `[4,384,80,80]` 的3×3/stride2/pad1 Conv+SiLU+Q。原生融合已包含输入DQ、权重Q/DQ、bias、SiLU及输出Q，因此不把删除这些边界或新增Plugin当作默认优化。已有同几何原生表只有一组INT8 CHW32格式具备有效Tactic，共22个；复用该表及原595-key缓存，不重采目标搜索。为新增消费者补全局部缓存后1145 key，原目标key逐字节保持，18个Conv构建期Tactic与P3一致；执行上下文全部18Conv实际格式已与P3逐项一致，四组生成/真实输出逐字节通过。

邻域从原model.2 Concat-Q开始，保留m2 cv2生产者、m3目标及完整model.4消费者，18个Conv，结束于m4 cv2原Q输出`[4,768,80,80]`。m4 cv1的Q通过Split/Concat共享尺度，不能凭空新增Q输出或只保留一半消费结果来缩短计时。所有原节点/初始化值抽取前逐字节核对，生成和真实激活复用已有合格m2路径，未重新运行prefix。

本轮唯一候选：`0x698ab7d6de17ffeb`通用implicit GEMM → `0x01cd56dfbdb5c0ee`的`t1r3s3`专用实现，保持128×128×64、stage4、2×2 warps、全部权重/尺度/融合和数据格式。旧Builder表把原版排第一、专用版第二，没有既定加速预期；同tile控制用于检验空间寻址/谓词实现差异，不重复全局参数或tile搜索。

Batch4逻辑工作量33,973,862,400 MAC；其中有效非padding输入乘法33,691,336,704，边界零值282,525,696。每图空间采样239²，平均输入空间复用239²/160²，最多4次；输入39,321,600B、输出9,830,400B、权重1,327,104B。上述是工作量/最低payload账本，不是实际DRAM。两版都是implicit GEMM，不能声称候选消除了显式im2col缓冲。预测grid3×200/600CTA与IMMA8,294,400仅待验证，不能由函数名当作实测。

硬件研究对照将核对准确层+函数+单批范围；完整CSV SASS含uniform/PT谓词、全PC连续性、地址/谓词整数指令、LDGSTS/LDSM/IMMA和DEPBAR；对照动态IMMA/整数指令、寄存器分配与CTA限制、local spill、读取sector/请求、L2、共享冲突/服务wavefront、Tensor活跃与Warp stall。各指标允许反证“专用寻址更省”的假设；更高occupancy或更少某stall不能单独证明收益，没有直接DRAM/逐PC动态归因或高效率结论。

原生资格结果：两版目标及完整邻域共八组原生输出中，四组reference/candidate逐字节一致，目标reference还与旧合格m3输出SHA相同；39运行层仅目标TacticName/TacticValue两字段变化，1145cache仅一key变化。两版复用同一已合格cudaProfilerStart/Stop检查器，无重新编译，均通过≥50批/≥2秒RAW预热及正式一批输出核对。26项工具检查、18caller闭包、两实际入口各102资产通过，主机76/暂存66身份闭合。实际sudo -n仍需密码，等待用户交互终端执行本批run_local.sh。没有正式性能/新NCU或完整548val，不能称完整质量和高硬件效率已通过。

产物位于`outputs/modelopt_conv3_20261028_v1/`及本轮准备JSON。先原生生成/真实目标和18Conv邻域逐字节、全部实际格式/Tactic与一key两字段隔离，再8轮完整邻域/2独立Profile及4份限定硬件报告。原≥5%均值、四配对都快后才条件继续完整Builder5/548val/原逐类线/B4C1C2 RAW、资源和尾延迟验收；无净收益保留负结果。当前没有正式时延、完整模型新AP或四路达标结论。


## model2 cv2两版完整硬件证据与负结果2026-10-28

本轮已完成两版完整硬件证据和独立审计；负结果不采用候选。正式邻域时延/尾部/温功频率及质量分层见[整模型终态](../performance-optimization.md#model2-cv2完整结论与下一步2026-10-28)，[完整JSON](../results/modelopt-conv2-performance-2026-10-28.json)保存原单位、LaunchStats、全部38×2指标、源码/report SHA和采用决定。下面“参考硬件待续采”是历史，不重启旧入口。

### 先用实际映射排除错误计算模型

17Conv/41层局部只改变目标TacticName/Value，595缓存只改一个key，四组生成/真实byteexact；35-kernel×2完整单批映射把同一Cask融合层分别绑定128×128×64与256×64×64函数。两份目标各13次应用重放、两映射各1次，共28次；每次≥50批/≥2sRAW预热、正式1批，输出SHA一致。actual38metricpayload、层/函数、GPU身份和资源全部过原审计器。API在板端提取，主机按二进制SHA/records/重放/资源复核，未伪称host二进制重新导出。

原grid3×800×1，候选6×400×1，CTA2400/block128/4warp均保持。结合空间M102400、输出C384，实际与空间tile128→256、通道tile128→64相符，所有轴整除。两版dynamic IMMA均3,686,400/HMMA0，按16×8×32的算术账本等于15,099,494,400MAC，未见额外Tensor Core padding工作；不能沿用“256通道覆盖384造成33%浪费”的未经验证预测。物理坐标仍可swizzle，未完整恢复vendor每个lane的fragment/地址映射。

### 复用账本与真实流量互相核对

| 同一完整B4目标 | 原128空间×128通道 | 候选256空间×64通道 |
|---|---:|---:|
| 全局最小输入/权重B | 39,321,600 / 147,456 | 相同 |
| CTA输入请求模型B | 39,321,600×3=117,964,800 | ×6=235,929,600 |
| CTA权重请求模型B | 147,456×800=117,964,800 | ×400=58,982,400 |
| CTA合计请求模型B | 235,929,600 | 294,912,000 |
| L1 load request | 537,600 | 652,800 |
| L1 read sector | 7,680,000 | 9,523,200 |
| L1 read B | 245,760,000 | 304,742,400 |
| L2 read sector×32B | 237,309,952 | 295,825,408 |
| L1 store request / sector | 153,600 / 1,228,800 | 相同 |
| L1 write B | 39,321,600 | 相同 |

模型输入请求翻倍、权重请求减半，净operand预算+25%；实际L1读取+24%，两者差额均58,982,400B，模型之外余量均9,830,400B。支持输入与权重复用之间取舍失衡的解释，但仅测到全Kernel总量，未逐buffer/逐PC证明具体加载次数。L2读取+24.6576%，命中率等指标不等于带宽饱和，L2 sector也不当直接DRAM字节。

写回总量仍恰等全部物理输出，每request8sector与32lane×8B的STG64预算吻合，没有通过减少输出或漏算获得低流量。L1 request与普通SASS global-load动态计数统计域不同，异步LDGSTS也发出请求，不能把两者比值当访存不合并。需要按相同有效工作量、真实指令宽度和全量sector共同判断。

### 寄存器、shared、Tensor与warp流水线

| LaunchStats/工作 | 原版 | 候选 |
|---|---:|---:|
| REG实际 / 分配 | 244 / 248 | 246 / 248 |
| dynamic shared / driver B | 65,536 / 1,024 | 81,920 / 1,024 |
| 含driver每块B | 66,560 | 82,944 |
| register/shared驻留上限CTA | 2 / 2 | 2 / 2 |
| grid / 总CTA | 3×800 / 2400 | 6×400 / 2400 |
| block / waves每SM | 128 / 150 | 128 / 150 |
| local load/store sector | 0 / 0 | 0 / 0 |

两版shared/REG均限制2CTA；allocatedREG248没有降低，shared还增加25%，未取得更多驻留。原16.484%→候选16.667% active warp略升，Tensor活跃55.929%→53.718%反而下降。减少REG而保持shared不变仍不能越过当前shared限制；这些数据不证明occupancy是唯一速度瓶颈。local sector0且完整SASS没有LDL/STL，未见spill；launch stack不当spill字节。

动态warp指令24,001,152→24,893,952（+3.72%）；shared store wavefront1,352,755→1,890,349，store conflict277,555→431,149。short-scoreboard/mio上升，long-scoreboard、shared load conflict和wait却下降，候选仍慢。由此不能以“某个stall下降”判定成功，更不能把所有stall百分比相加或换成可省时间。新增读取/staging与shared服务量、没有改善驻留和Tensor工作，和完整邻域负结果一致；没有逐PC采样，不能把退化精确拆给每条global/shared/epilogue指令。

### 源码与SASS的证据边界

完整CSV每条带PC指令都解析并核对，原版6040行、候选6104行。早期CPU汇总6025漏掉15条`@!PT`谓词行，被误称完整；现已在独立离线分析支持uniform/常量谓词后更正，首失败与原快照保留，采集器及其严格SASS门槛未改，GPU不重采。白名单识别数与全部带PC行数分别记录。`@!PT`等静态不执行路径和多个备用分支不能当作实际动态工作。

| 静态opcode | 原版 | 候选 | 可支持的解释 |
|---|---:|---:|---|
| LDGSTS.E.BYPASS.LTC128B.128 | 20 | 28 | 更多异步staging代码；不是每线程一定执行该次数 |
| LDSM.16.M88.4 | 24 | 24 | 原生已有矩阵shared读 |
| IMMA.16832.S8.S8 | 64 | 64 | Tensor族/warp tile计算路径保持，dynamic计数另验证 |
| DEPBAR.LE | 4 | 4 | 已有stage同步/依赖等待机制，不能说完全没有流水线 |
| MUFU.TANH / F2IP.S8.F32.NTZ | 512 / 256 | 512 / 256 | SiLU/Q epilogue已融合，包含备用路径 |
| STG.E.64 | 64 | 64 | 已向量写回；静态64不等于每warp动态64次 |

[NVIDIA二进制指令说明](https://docs.nvidia.com/cuda/cuda-binary-utilities/)及[warp矩阵定义](https://docs.nvidia.com/cuda/archive/11.8.0/parallel-thread-execution/index.html)用于解释指令语义；本项目具体opcode、资源和计数均来自已绑定实际报告。当前无vendor CUDA源码/逐PC动态stall，不能臆造精确lane→fragment图或宣称已达高效率/极限。

### 全部目标指标与独立诊断资源

| 实际硬件指标 | 原128×128 | 候选256×64 |
|---|---:|---:|
| `gpu__time_duration.sum` (ns) | 1656896.000000 | 2045248.000000 |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` (count/ratio) | 537600.000000 | 652800.000000 |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum` (count/ratio) | 153600.000000 | 153600.000000 |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` (sector) | 7680000.000000 | 9523200.000000 |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum` (sector) | 1228800.000000 | 1228800.000000 |
| `l1tex__throughput.avg.pct_of_peak_sustained_elapsed` (%) | 48.534575 | 50.512177 |
| `lts__t_sector_hit_rate.pct` (%) | 85.703328 | 88.199292 |
| `lts__t_sectors_op_read.sum` (sector) | 7415936.000000 | 9244544.000000 |
| `lts__t_sectors_op_write.sum` (sector) | 1228813.000000 | 1228813.000000 |
| `lts__throughput.avg.pct_of_peak_sustained_elapsed` (%) | 34.481976 | 33.413079 |
| `sm__cycles_elapsed.avg.per_second` (hz) | 994509009.617985 | 838830792.158213 |
| `sm__warps_active.avg.pct_of_peak_sustained_active` (%) | 16.484195 | 16.666672 |
| `smsp__warps_eligible.avg.per_cycle_active` (warp) | 0.643793 | 0.632256 |
| `smsp__inst_issued.avg.per_cycle_active` (inst/cycle) | 0.454402 | 0.449732 |
| `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` (%) | 10.868039 | 8.925907 |
| `smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct` (%) | 0.469737 | 0.944680 |
| `smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct` (%) | 4.384064 | 4.075959 |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` (sector) | 0.000000 | 0.000000 |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum` (sector) | 0.000000 | 0.000000 |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` (%) | 55.929185 | 53.718283 |
| `smsp__inst_executed.sum` (inst) | 24001152.000000 | 24893952.000000 |
| `smsp__thread_inst_executed_per_inst_executed.ratio` (count/ratio) | 32.000000 | 32.000000 |
| `smsp__thread_inst_executed_pred_on.sum` (inst) | 759433216.000000 | 788002816.000000 |
| `smsp__sass_thread_inst_executed_op_integer_pred_on.sum` (inst) | 303513600.000000 | 321024000.000000 |
| `smsp__sass_inst_executed_op_global_ld.sum` (inst) | 76800.000000 | 76800.000000 |
| `smsp__sass_inst_executed_op_global_st.sum` (inst) | 153600.000000 | 153600.000000 |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` (count/ratio) | 100788.000000 | 82867.000000 |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` (count/ratio) | 277555.000000 | 431149.000000 |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` (count/ratio) | 4104262.000000 | 4084919.000000 |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum` (count/ratio) | 1352755.000000 | 1890349.000000 |
| `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed` (%) | 55.929185 | 53.718283 |
| `sm__inst_executed_pipe_tensor_op_imma.sum` (inst) | 3686400.000000 | 3686400.000000 |
| `sm__inst_executed_pipe_tensor_op_hmma.sum` (inst) | 0.000000 | 0.000000 |
| `smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct` (%) | 1.748778 | 2.801977 |
| `smsp__warp_issue_stalled_barrier_per_warp_active.pct` (%) | 4.172775 | 3.781602 |
| `smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct` (%) | 3.943430 | 6.729923 |
| `smsp__warp_issue_stalled_wait_per_warp_active.pct` (%) | 31.195073 | 30.052931 |
| `smsp__warp_issue_stalled_not_selected_per_warp_active.pct` (%) | 9.798589 | 9.333599 |

上述duration是NCU插桩单目标，不当正式FPS。参考两报告复用于CPU源码格式修复前，候选晚些采集，实际温度不同；独立资源如下，不用两个NCU时长的比值替代原平衡8轮计时。每组C1、application strict/grid、clock/cache none、boost dynamic、25W/id1/100ms：

| NCU整进程，25W/id1/100ms | CPU°C min/mean/max | GPU°C min/mean/max | 板W min/mean/max | CPU/GPU/EMC MHz范围 | 样本 |
|---|---|---|---|---|---:|
| map_reference | 55.406/56.270/57.625 | 57.156/58.403/61.312 | 6.009/9.903/20.934 | 729–1728 / 1005–1019 / 2133–3199 | 83 |
| reference_tensor_schedule | 53.062/54.579/56.937 | 54.218/56.611/60.343 | 5.929/10.965/21.172 | 364–1728 / 1005–1019 / 2133–3199 | 754 |
| map_packed | 46.750/47.935/49.406 | 46.750/48.388/51.562 | 5.898/9.833/20.930 | 729–1728 / 1004–1017 / 2133–3199 | 84 |
| packed_tensor_schedule | 47.375/50.303/52.812 | 47.406/51.424/55.812 | 5.898/10.919/21.086 | 364–1728 / 1001–1019 / 2133–3199 | 767 |

资源覆盖整进程加载/预热/重放，wrapper RSS不是目标Runtime RSS或独立GPU峰值。213硬件raw、4报告/70mapping/2target/28replay/76metrics和121局部raw两端审计一致；本轮无新C2硬件、直接DRAM、长期稳定性或四路视频证明。

**最终判断：拒绝候选，保留原P3参照。** 当前方法已经建立“必要工作与假设→准确层/函数→SASS与硬件计数→归一化流量/驻留/流水线→未插桩邻域门槛→条件全模型”的可检验链条。它证明这次改变的资源与流量取舍没有收益，未证明原Kernel绝对最优或唯一瓶颈。下一阶段仅建议model.3 3×3/stride2，先当前精确图与邻域/有效原生表，再最多一个有依据候选，等待用户确认；不继续无界cv2试tile或Concat重复。

## model2 cv2参考Kernel实际证据与续采2026-10-28

完整邻域正式负结果已在[整模型报告](../performance-optimization.md#model2-cv2局部负结果与硬件续采2026-10-28)与[机器数据](../results/modelopt-conv2-local-result-2026-10-28.json)分别记录。这里只是参考目标的新实测；候选映射与38指标仍待续采，不能作前后硬件对比或宣称已达极限。

实际35-Kernel完整邻域映射唯一绑定model.2 cv2融合层与Inspector函数；单目标应用重放13次，均≥50批/2sRAW预热、正式1批，真实输出SHA保持。参考38指标、准确NVTX层/函数、二进制report SHA与SASS共同绑定。CLI自动换行造成的源码误判已用同report CPU CSV导出修复，原严格解析器未放宽；无参考GPU重采。完整静态listing为6025条，原采集器白名单识别4593条，不能把4593当全部指令。

### 工作与资源账本

block128，即4warp；grid3×800×1=2400 CTA，实际8SM，报告waves/SM150。它支持128通道tile覆盖384通道、另一维128覆盖102400空间批次位置的模型；SASS存在CTA坐标swizzle，仍不把物理X/Y直接当逐lane逻辑地址。实际SASS有64条静态IMMA.16832.S8.S8；动态IMMA3,686,400/HMMA0，按16×8×32的warp矩阵操作账本得到15,099,494,400MAC，恰好吻合有效B4卷积。该算术核对与[NVIDIA warp矩阵指令定义](https://docs.nvidia.com/cuda/archive/11.8.0/parallel-thread-execution/index.html)一致，不把warp指令当32份独立矩阵工作，不把Tensor活动百分比当峰值TOPS利用率。

实际REG244/分配248，dynamic shared65536B、static0、driver1024B、实际每块66560B；LaunchStats报告register/shared驻留上限都为2CTA，warp上限12CTA。两驻留CTA共8warp，按报告warp上限账本对应16.667%理论占用，实测active16.484%。这证明当前资源约束下驻留已接近上限；没有证明增加occupancy一定更快。只降REG而不改变64KiB shared，仍无法越过2CTA限制。local load/store sector均0，完整静态listing没有LDL/STL，未见spill；launch stack1024不能当实际spill字节。

### 合并访问与复用

L1写1,228,800 sector=39,321,600B，恰等于全部物理输出；153600 store request/动态global-store warp指令，平均8sector/request，与STG.E.64的32lane×8B账本一致。支持总体写回合并良好，尚未证明每条warp地址模式或整个Kernel高效率。

L1读7,680,000 sector=245,760,000B；L2读7,415,936 sector=237,309,952B，L2写1,228,813 sector=39,322,016B，L2命中85.703%。若每CTA读取128×384输入和384×128权重各一次，2400块operand请求预算235,929,600B；与实测L1总量的差约4.17%，并未逐PC解释全部额外流量。全局最小输入+权重只有39,469,056B，CTA重复读取属于分块复用层次，不能把理想最小payload误当实际Kernel请求。高L2命中也不证明DRAM或L2已饱和；没有直接DRAM计数器。

静态路径包含LDGSTS.E.BYPASS.LTC128B.128（20条）、LDGDEPBAR（3）、DEPBAR.LE（4）、LDSM.16.M88.4（24）和普通LDG.E.128/64。说明已有异步全局→shared、共享矩阵读与同步流水线，而非简单缺向量化。L1 load request537600与普通SASS global-ld计数76800属于不同统计域，混有异步路径，不能直接据两者比值断言load没有合并。静态指令有多种分支，20条不等于每线程实际执行20次。

### Tensor流水线和epilogue

Tensor活跃55.929%、eligible0.644/issued0.454、long-scoreboard10.868%、short1.749%、barrier4.173%、mio3.943%、wait31.195%、not-selected9.799%、math-throttle4.384%。这些分母不同、不能相加，不直接换算可节约时间。动态warp指令24,001,152、平均32线程/指令，pred-on线程759,433,216。当前同时存在Tensor发射/依赖等待、准备与epilogue工作，不能从wait最大或occupancy较低就唯一判定瓶颈。

SASS可见MUFU.TANH（512条静态）、FFMA/FMUL、F2IP.S8.F32.NTZ（256）和STG.E.64（64）；与Inspector的SWISH+Q融合一致。静态包含备用/不同尾部路径，512不等于每个输出执行512次；未采逐PC动态或stall，不拆成虚假的SiLU耗时占比。也尚未完整恢复vendor实现每个lane到矩阵fragment/全局地址的映射。

NCU目标duration1,656,896ns，只作插桩诊断，不与正式计时拼接成加速比；资源覆盖整进程加载/预热/13次重放，频率与正式内部窗口分开：

| NCU C1参考，25W/id1/100ms整进程 | CPU°C min/mean/max | GPU°C min/mean/max | 板W min/mean/max | CPU/GPU/EMC MHz范围 | 样本 |
|---|---|---|---|---|---:|
| 参考38指标 | 53.062/54.579/56.937 | 54.218/56.611/60.343 | 5.929/10.965/21.172 | 364–1728 / 1005–1019 / 2133–3199 | 754 |

系统RAM/功耗/负载与wrapper RSS分开，wrapper RSS不是目标Runtime RSS、GPU峰值或C2竞争数据。当前派生账本、原始metric单位和所有资源完整保存在JSON。待候选真实报告后再核验tile轴方向、IMMA/必要流量/寄存器shared及调度差异；不将256通道边界可能填充的预测写成实测。

## model2 cv2 Tensor Core证据计划2026-10-28

本大步已获用户确认，原生资格已完成，当前尚无新NCU/SASS/正式计时，不声称达到高硬件效率。范围与完整工作量见[整模型报告](../performance-optimization.md#model2-cv2-tensor-core研究准备2026-10-28)，[准备JSON](../results/modelopt-conv2-local-preparation-2026-10-28.json)保存实际Engine、cache、输入、检查器与采集计划。

原生实际映射为ONNX model.2 cv2的DQ/1×1 Conv/bias/SiLU/Q→一个Cask融合层→Inspector选定的Tensor16×8×32族CUDA函数；真实Kernel仍须本轮单批映射确认。逻辑B4 M102400/N384/K384、15.0994944G有效MAC；39.3216MB输入和等大输出，147456B INT8权重。源bias FP16与原生Float分开，最低payload不包含bias/scale；不能用383.281操作/B的理想账本推断真实带宽或峰值效率。

| 问题 | 当前可用依据 | 本轮验证与反证 |
|---|---|---|
| 访存合并与向量化 | CHW32实际格式、固定有效字节；未取得当前库Kernel汇编 | 实际SASS的global/shared宽度、每条warp指令与活跃线程，结合load/store request、32B sector和等量有效工作；sector/request不能单独排名 |
| 输入/权重复用 | 每输入可复用384输出通道、每权重可复用102400空间批次位置 | L1请求/sector、L2触及与命中、实际grid及tile方向；L2触及不当DRAM字节 |
| 寄存器与spill | tile面积/warp数保持，理想每线程累加元素128；不等于实际REG | LaunchStats实际/分配REG、block资源上限、local ld/st sector、SASS local路径；低occupancy不等于REG瓶颈或可消除浪费 |
| shared与流水线 | stage4保持，理想四stageoperand为64→80KiB | 实际静态/动态shared、驻留与wave、SASS的LDGSTS/LDG/STS/LDS/DEPBAR/BAR，结合shared wavefront/conflict及short-scoreboard/barrier/mio/wait；静态stage数不是充分重叠证明 |
| Tensor Core有效工作 | 有效MAC固定，不能免费增加计算 | IMMA/HMMA动态计数与真实指令形状、grid/边界padding、Tensor活跃和math throttle；先核实tile轴，才能量化额外填充计算 |
| warp调度与尾波 | 实际设备8SM，四warp/CTA为待核验的Tactic描述 | 实际block/grid、waves/SM、active/eligible/issued、long/short-scoreboard、not-selected；百分比stall不能相加或直接当可省时间 |
| epilogue与总收益 | SiLU/bias/scale/Q已经融合，不可省略 | SASS整数/FP32/特殊函数路径、dynamic warp/thread指令与完整17Conv邻域；目标快而邻域慢仍拒绝 |

唯一备选将128×128 tile与2×2 warp布局改为256×64与4×1，其余量化/融合保持；这是原生表第二名，原Tactic第一，尚无收益结论。哪一个tile轴对应输出通道必须由grid与实际指令证明：若384通道沿256轴，边界可能引入额外计算；若轴相反则预算不同。两种均是待验证假设，不把名称当作源代码。

595个cache key只变1个，真实41层只变目标Tactic两字段，其他层逐项一致。生成/真实目标与完整17Conv邻域全部byteexact。原14指标旧报告仅作历史问题线索，函数名一致不把旧硬件结果迁移到新环境；旧报告未导入SASS，已验证不能冒充源码证据。

当前新增38指标协议在既有30项访存/shared/指令/调度上补Tensor活跃、IMMA/HMMA和五种stall。单独报告两份映射、两份目标计数器；目标导入cubins/SASS，保留完整原始汇编与静态指令清单，动态计数来自实际metric。没有PC sampling，不作逐PC stall归因；无vendor CUDA源码，不臆造线程到寄存器fragment的精确映射。

独立诊断checker源只增加正式单批profiler边界，原预热和输出逻辑保持，真实输出已验证；这既避开预热，又防止同一函数在其他Conv上的调用被误采。参考目标全部实际payload/SASS/重放输出/资源合格后才继续候选，失败不重跑已完成计时。未插桩完整邻域、独立Profile与NCU整进程资源分开；Wrapper RSS不当目标Runtime RSS或GPU分配峰值。原≥5%/四配对、完整val及后续C1/C2门槛保持。

P3完整局部/硬件/Builder5/548val及正式C1/C2均已完成；保留P3候选为后续Batch4/Context2模型优化参照。完整同轮吞吐、尾部和资源见[整模型结果](../performance-optimization.md#p3整模型正式结果与取舍2026-10-28)。局部共享零冲突预测未获实测支持，已修正；无高效率或极限结论。

**10-28当前终态：InputPacking16B前后动态实验已结束，候选不采用。** 源码→SASS→实际request/sector/warp指令→完整消费者邻域的证据链已完成，证明写合并改善仍可能被额外warp工作抵消，未证明v1达到高效率或极限。见[前后动态证据与负结果](#inputpacking16b前后动态证据与负结果2026-10-28)；下方“待采”均为此前准备历史。

持续维护，更新于2026-10-28。用户要求新增的第二份技术总结。整模型的FPS、AP、延迟、功耗、资源与采用决定继续维护在[整模型性能优化报告](../performance-optimization.md)，本报告维护“GPU硬件现象→可检验瓶颈→CUDA设计→数值正确性→硬件与性能干预结果”的技术证据。五份主文档继续更新，二者互相引用。

## P3布局实际硬件证据与理想模型修正

同一完整B4工作，纯INT8 CHW32→HWC16，输入/输出各9,830,400B。原生CUTENSOR permutationKernelPLC3与候选visdrone_p3_layout::transposeC32ToHWC16由两份实际19-kernel邻域映射唯一绑定；各单目标11次应用重放，两个映射各1次，共24次，三输出cls/reg/neck每次SHA一致。API在板端提取，主机按报告SHA、records、重放和资源独立审计；不是host重新解码二进制。

候选的固定索引、uint4全局/共享读写和两种warp映射把通用置换改为专用共享转置。源/SASS静态REG20/shared5120；actual LaunchStats为原生REG40/分配40→候选20/分配24，用户shared8448→5120B、含driver为9472→6144B，carveout135168→65536B。block128/grid12×100×4→block256/grid200×3×4，总线程614400保持，waves/SM50保持；register/shared/warp驻留上限12/14/12块→10/10/6块，实际active warp98.078→94.347%。不是通过盲目提高occupancy取得收益。两版local ld/st sector均0；launch stack1024不代表实际spill或静态STACK。

### 完整工作量归一化

| 实际目标指标 | 原生copy | 专用共享转置 |
|---|---:|---:|
| `gpu__time_duration.sum` (ns) | 547360.000000 | 300448.000000 |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` (count/ratio) | 384000.000000 | 19200.000000 |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum` (count/ratio) | 76800.000000 | 19200.000000 |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` (sector) | 1536000.000000 | 307200.000000 |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum` (sector) | 307200.000000 | 307200.000000 |
| `l1tex__throughput.avg.pct_of_peak_sustained_elapsed` (%) | 32.099064 | 14.360135 |
| `lts__t_sector_hit_rate.pct` (%) | 50.631181 | 50.013907 |
| `lts__t_sectors_op_read.sum` (sector) | 315728.000000 | 307320.000000 |
| `lts__t_sectors_op_write.sum` (sector) | 307213.000000 | 307213.000000 |
| `lts__throughput.avg.pct_of_peak_sustained_elapsed` (%) | 15.629077 | 26.893448 |
| `sm__cycles_elapsed.avg.per_second` (hz) | 1014928018.123356 | 1014584886.569390 |
| `sm__warps_active.avg.pct_of_peak_sustained_active` (%) | 98.077753 | 94.346848 |
| `smsp__warps_eligible.avg.per_cycle_active` (warp) | 2.928938 | 0.108466 |
| `smsp__inst_issued.avg.per_cycle_active` (inst/cycle) | 0.794105 | 0.080817 |
| `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` (%) | 37.053854 | 65.953041 |
| `smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct` (%) | 0.002048 | 0.015929 |
| `smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct` (%) | 10.338795 | 0.111051 |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` (sector) | 0.000000 | 0.000000 |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum` (sector) | 0.000000 | 0.000000 |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` (%) | 78.578682 | 7.958893 |
| `smsp__inst_executed.sum` (inst) | 13965312.000000 | 774912.000000 |
| `smsp__thread_inst_executed_per_inst_executed.ratio` (count/ratio) | 32.000000 | 32.000000 |
| `smsp__thread_inst_executed_pred_on.sum` (inst) | 428445696.000000 | 24784896.000000 |
| `smsp__sass_thread_inst_executed_op_integer_pred_on.sum` (inst) | 259276800.000000 | 17203200.000000 |
| `smsp__sass_inst_executed_op_global_ld.sum` (inst) | 384000.000000 | 19200.000000 |
| `smsp__sass_inst_executed_op_global_st.sum` (inst) | 76800.000000 | 19200.000000 |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` (count/ratio) | 9697.000000 | 2832.000000 |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum` (count/ratio) | 5753.000000 | 1697.000000 |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` (count/ratio) | 317677.000000 | 80162.000000 |
| `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum` (count/ratio) | 320047.000000 | 78497.000000 |

候选global LD/ST各19200request、307200sector，完全吻合源/SASS地址模型。原生读384000request/1536000sector，写76800/307200：候选读请求/写请求分别少95%/75%，L1读sector触及少80%，L1写sector保持。原生sector/request4与候选16不能脱离每条指令宽度和完整工作量判断谁更合并；本轮按等量物理输入输出归一化。原生库函数未取得实际SASS，不用C++模板名推断它的每条指令或源码。

L2读315728→307320sector，即10,103,296→9,834,240B，仅下降约2.6631%；L2写保持307213sector，即9,830,816B。不能说DRAM减少80%，本设备没有取得直接DRAM计数器。动态warp指令13,965,312→774,912（少94.45%）、pred-on线程428,445,696→24,784,896、整数线程259,276,800→17,203,200。支持消除通用控制/寻址工作的解释，但整数指令并非全是地址，也没有逐PC唯一归因。

### 共享内存预测被实际结果修正

源模型理想shared LD/ST各76800wavefront、bank conflict0；实际候选为80162/78497wavefront，分别高4.3776%/2.2096%，conflict为2832/1697，均非零。原生对应317677/320047wavefront、9697/5753conflict。不能保留“零冲突已证明”的说法，也不能把所有超额wavefront唯一归因某条共享指令：没有逐PC counters，当前指标来自整个选定Kernel不同pass。padding只是在理想warp/128B事务模型中避开别名，硬件仍显示额外服务成本，值得未来有依据的单因素研究。

候选eligible0.1085/issued0.0808低于原生2.9289/0.7941，SM吞吐7.9589%低于78.5787%；long-scoreboard升至65.9530%，math-throttle降至0.1111%。更少指令、较少L1触及使部分利用率下降，仍然加速，不能因为issued/SM下降判退化，也不能从stall百分比直接换算可节省时间。当前数据支持剩余访问依赖等待，尚未定位global/shared具体指令或证明带宽饱和。copy没有TensorCore计算，消费Conv Tactic另行保持。按[NVIDIA指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#sections-and-rules)，调度/访存/占用与完整工作量及真实计时共同判断。

### 插桩资源与未插桩筛选分开

NCU目标时长原生547360ns、候选300448ns；这两次重放诊断只作定位，不当作正式加速比。完整邻域未插桩通过原6.5265%/四配对门槛后才继续完整Engine；独立TensorRT Profile又是第三种插桩范围。

| NCU整进程，25W/id1/100ms | CPU°C min/mean/max | GPU°C min/mean/max | 板W min/mean/max | CPU/GPU/EMC MHz范围 | 样本 |
|---|---|---|---|---|---:|
| map_reference | 55.625/56.370/57.906 | 57.281/58.467/61.218 | 6.009/10.005/21.362 | 395–1728 / 1001–1019 / 2133–3199 | 80 |
| reference_memory_schedule | 53.187/54.723/56.875 | 54.531/56.777/60.593 | 5.979/11.035/21.712 | 363–1728 / 1003–1019 / 2133–3199 | 637 |
| map_packed | 52.812/53.683/55.218 | 53.937/55.448/58.281 | 5.898/10.118/21.362 | 671–1728 / 1005–1019 / 2133–3199 | 79 |
| packed_memory_schedule | 52.531/53.530/55.281 | 53.531/55.386/58.437 | 5.938/11.065/21.635 | 365–1728 / 1004–1019 / 2133–3199 | 644 |

以上NCU资源覆盖各整进程加载/预热/重放，不是正式内部窗口；wrapper RSS不是目标Runtime/GPU分配峰值。24次重放均≥50批/≥2sRAW预热，formal1批，cache/clock-control none、pipeline-boost dynamic、application strict/grid、C1，三输出SHA逐次校验。未作C2硬件或长稳验证。

本轮证明一个已验证的专用布局搬运方案能改善完整局部邻域，并未证明高硬件效率或达到极限。完整AP、B4C1/C2与整Engine采用仍待后续；详见[整模型报告](../performance-optimization.md#p3局部正式结果与条件完整模型验证)及[全部机器可读数据](../results/modelopt-p3-local-performance-2026-10-28.json)。

## Detect P3纯布局搬运候选：硬件假设与证据边界

当前仅选一个C32→HWC16字节搬运候选，见[实际选择依据与参数](../performance-optimization.md#本轮实际候选与原生进度)。它不做量化或卷积，不增加矩阵MAC，不为提高Tensor Core占用引入工作；原生DW缺C32格式的限制已经由实际表确认。

线程输入映射为group32=blockY×4+tid/64、pixel=blockX×32+(tid/2)%32、half=tid%2；每8lane连续加载128B。写共享位置[pixelWithinTile][groupWithinTile×2+half]，同步后以pixelWithinTile=tid/8、part=tid%8读取，再写每像素连续128B通道段。共享每行10个uint4，在本地址模型中每8lane/128B事务覆盖32个不同bank；实际SASS的共享/全局指令都是128-bit。整个B4工作预测L1读写各19200request/307200sector、shared理想读写各76800wavefront；均待实测，不能填成NCU结果。

静态REG20/shared5120/零LOCAL与STACK不证明高驻留。必须检查实际carveout、分配后REG、shared/warp block限制、bank conflict/wavefront、eligible/issued/stall，以及完整10Conv邻域是否净改善。加入shared访问和一次barrier可能抵消global合并收益。当前B1/2/3/4字节oracle和生成完整邻域通过；真实激活仍在准备，没有动态硬件/时延结论。

## 记录方式与证据等级

每个自定义Kernel记录版本/源与库SHA、输入与真实布局、线程/warp到元素的映射、必要读写与填充、实际SASS、寄存器分配与spill、共享内存、grid尾波、eligible/issued/stall、缓存层级、Tensor管线、正确性及完整邻域/Engine结果。按直接观察、有限支持、待干预验证、不可用四类区分。

源码描述意图，SASS描述该二进制的静态实现，NCU记录绑定函数/launch在特定重放环境中的行为。硬件指标必须由受控干预和未插桩计时验证，不能把低Occupancy或高stall百分比直接换算成可减耗时。[NVIDIA Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)说明采集与重放会改变执行环境，因此计数器、独立TensorRT Profile、正式Runtime计时分开。

## 全部自定义Kernel清单

| Kernel与版本 | 实际工作与线程映射 | 已有证据 | 当前结论 |
|---|---|---|---|
| [图片CUDA预处理](../../src/cuda_image_preprocess.cu)，`preprocessKernel` | 一个线程处理640×640中的一个输出像素，1D block256/grid1600；letterbox采样后分别写RGB三个FP32 NCHW平面；上传由外部同stream管理 | 已有输入/检测回归与整图片请求测量；本报告尚无绑定该函数的SASS/NCU指标 | 输出写地址由源码可见，实际输入采样sector、寄存器及stall不可用；暂不做新GPU实验 |
| [残差融合version2](../../tools/residual_fusion/residual_quantize.cu)，`residualQuantize` | 一个线程处理一个物理CHW32元素，C48物理C64；运行时除模求通道，FP32 SiLU和原FP16残差舍入；block256/grid≤4096 | 静态REG19、LOCAL/SHARED/STACK0；SASS存在运行时整数商校正及条件helper；完整原生正确性、val和同轮Engine已完成 | 整模型无收益，不采用；静态helper记录不代表每元素实际执行 |
| [固定寻址version3](../../tools/residual_fusion/residual_quantize_fixed.cu)，`residualQuantize` | 固定C48/HW160×160，最大索引6,553,600，uint32常量除法/位操作；保持原算术、同线程几何 | 静态REG19→17，SASS记录456→216；局部隔离对照与完整val/Engine已完成，未取得该函数动态NCU | 局部改善未转成整模型收益，不采用；静态指令记录减少不等于动态指令或时间等比例减少 |
| [输入packing version1](../../tools/input_pack/input_quantize_pack.cu)，`inputQuantizePack` | 每线程一个像素，读FP32 NCHW三通道，量化3字节并完整写物理C32；block256/grid4096，grid-stride循环 | 当前源/SASS/实际单批NCU及原生输入、完整首层和全模型证据齐备 | 16B写映射单因素已完成并拒绝，原v1保留；仍未证明高效率 |
| [输入packing16B version2](../../tools/input_pack/input_quantize_pack_piece.cu)，`visdrone_input_pack_piece::inputQuantizePack` | 每线程一个16B输出片，偶lane量化RGB，全部lane公共128-bit store；block256/原像素推导grid≤4096保持 | 原生量化/padding/完整首层及Batch1/2/3/4通过；SASS、两版各26项实际NCU及8轮完整邻域完成 | 不采用：L1写sector减半但读取request翻倍、warp工作增加；不触发完整Engine/val，原v1与m.1保持 |
| [Concat m.0 version1](../../tools/concat_pack/concat_quantize_pack.cu)，`concatQuantizePack` | 每线程写4个INT8；混合FP16 HWC8残差与INT8 CHW32卷积分支，输出C96 CHW32；block256/grid4096 | 有限half oracle、生成/真实完整邻域、SASS、NCU与完整val/Engine分别完成 | 保留为后续C2模型参照；不是GPU效率上限证明 |
| [Concat m.1独立version1](../../tools/concat_pack_m1/concat_quantize_pack_m1.cu)，`visdrone_concat_pack_m1::concatQuantizePack` | 本轮只继承首版线程映射；独立Plugin名与原m.1尺度0.085205078125，m.0尺度0.07818603515625不共享 | 当前独立oracle与生成/真实完整model.2邻域逐值通过，15Conv Tactic及外层Q融合保持；实际静态REG10/LOCAL/SHARED/STACK0；局部原筛选与独立完整548val均已通过；完整RF125→122，所选7Conv Tactic保持，块外11Tactic变化；正式C1/C2已结束，完整同轮成本/资源与取舍见新增小节；仍无动态m.1 NCU | 不迁移m.0的性能或动态硬件结论；m.1 half倒数11.734375已独立核对，完整外层Concat/Q上下文保留 |

残差负结果的证据见[version2原始总结](../results/modelopt-residual-fusion-performance-2026-10-27.json)、[version3局部证据](../results/modelopt-address-local-performance-2026-10-27.json)与[version3整模型结果](../results/modelopt-address-performance-2026-10-27.json)。这些报告保留全部正式温功频率，静态记录不作运行时效率百分比。

## InputPacking16B前后动态证据与负结果（2026-10-28）

这是同一真实B4工作的新旧Kernel前后干预，不是旧InputPacking与Concat跨Kernel对照。源/SASS、生成/真实逐值与消费卷积资格见前文；只改变线程映射，所有物理输出和算术保留。当前4份实际NCU报告全部通过，主机复审187原始文件/24重放输出/资源和报告SHA，52项目标指标齐备。原生NVIDIA报告API在板端提取，主机没有伪称重新解码二进制报告。

每份mapping各1重放、每份指标各11重放，共24个实际进程；每次≥50批且≥2秒RAW预热、正式1批、输出52,428,800B逐字节一致。C1/application replay/strict/grid，clock-control none/cache-control none/pipeline-boost dynamic；历史ConcatDiagnostic只是限定NVTX范围名，实际函数另绑定。无直接DRAM指标、无C2竞争或完整Engine性能。

### 访存合并改善，warp工作量增加

| 当前实际B4指标 | 原v1 | 16B v2 |
|---|---:|---:|
| `gpu__time_duration.sum` (ns) | 1170592.000000 | 1338688.000000 |
| `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` (count/ratio) | 153600.000000 | 307200.000000 |
| `l1tex__t_requests_pipe_lsu_mem_global_op_st.sum` (count/ratio) | 102400.000000 | 102400.000000 |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` (sector) | 614400.000000 | 614400.000000 |
| `l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum` (sector) | 3276800.000000 | 1638400.000000 |
| `l1tex__throughput.avg.pct_of_peak_sustained_elapsed` (%) | 18.988119 | 16.856117 |
| `lts__t_sector_hit_rate.pct` (%) | 73.000051 | 72.724562 |
| `lts__t_sectors_op_read.sum` (sector) | 614592.000000 | 614600.000000 |
| `lts__t_sectors_op_write.sum` (sector) | 1661397.000000 | 1638413.000000 |
| `lts__throughput.avg.pct_of_peak_sustained_elapsed` (%) | 25.580601 | 22.654696 |
| `sm__cycles_elapsed.avg.per_second` (hz) | 1013153173.778738 | 1014152662.905770 |
| `sm__warps_active.avg.pct_of_peak_sustained_active` (%) | 92.979899 | 96.255881 |
| `smsp__warps_eligible.avg.per_cycle_active` (warp) | 0.132185 | 0.259358 |
| `smsp__inst_issued.avg.per_cycle_active` (inst/cycle) | 0.111780 | 0.193219 |
| `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct` (%) | 89.966244 | 88.411054 |
| `smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct` (%) | 1.437261 | 0.147575 |
| `smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct` (%) | 0.044889 | 0.145761 |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` (sector) | 0.000000 | 0.000000 |
| `l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum` (sector) | 0.000000 | 0.000000 |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` (%) | 11.097318 | 19.205710 |
| `smsp__inst_executed.sum` (inst) | 4209566.000000 | 8337240.000000 |
| `smsp__thread_inst_executed_per_inst_executed.ratio` (count/ratio) | 31.120148 | 19.258242 |
| `smsp__thread_inst_executed_pred_on.sum` (inst) | 128852831.000000 | 156772703.000000 |
| `smsp__sass_thread_inst_executed_op_integer_pred_on.sum` (inst) | 45260917.000000 | 61644917.000000 |
| `smsp__sass_inst_executed_op_global_ld.sum` (inst) | 153600.000000 | 307200.000000 |
| `smsp__sass_inst_executed_op_global_st.sum` (inst) | 102400.000000 | 102400.000000 |

所有4项地址预测与实测一致：store request保持102400，store sectors3276800→1638400；load request153600→307200，load sectors614400保持。v1每warp32像素，两条128-bit store各触及32sector；v2每warp16像素，一条公共128-bit store触及16sector，按同32像素需两个warp。store sectors/request32→16，load sectors/request4→2；后者由每次只有16lane读取解释，不是输入字节减半。必要输入19,660,800B与完整C32输出52,428,800B都保持。

L2写sector1661397→1638413，相对物理输出字节1.014036→1.000008，减少约1.3834%；L2读614592→614600基本保持。L1 sector是每条指令触及的32B块计数，并非唯一地址或DRAM流量。[NVIDIA指标定义](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#l1-texture-cache)要求在活跃线程数和访问宽度相同的条件下比较sector/request；本轮显式按完整B4工作归一化。

### 线程布局、寄存器与调度证据

动态warp指令4209566→8337240，约1.980546倍；整体平均active threads/inst31.120148→19.258242，pred-on线程指令128852831→156772703，整数线程指令45260917→61644917。SASS global load指令与load request都翻倍，store指令保持102400。支持“合并写入收益被更多warp读取/循环/控制与较少活跃lane抵消”的解释。整体线程比不是某条load/store的lane掩码，整数指令不全是地址；未采PC级延迟，不能将慢因唯一分摊到某条地址、分支或除法指令。

静态REG18、launch REG18、粒度分配后24均保持，LOCAL/SHARED/STACK静态0，实际local ld/st sector0。launch occupancy限制：register10blocks、shared8blocks、warp6blocks，仍由warp限制更紧；没有依据盲目限寄存器。launch报告driver共享内存1024B/块与静态用户共享0分别记录，launch stack_size1024也不等于静态stack或实际spill。block256/grid4096/8SM/85.333waves保持。

active warp92.979899→96.255881%、eligible0.132185→0.259358、issued0.111780→0.193219、SM吞吐11.097318→19.205710%均上升，但需要执行的warp工作更多，执行时间仍增加。long-scoreboard89.966244→88.411054%仍高，说明本采样中依赖等待多，不能换算可节省百分比或证明DRAM饱和。L1/L2吞吐反而下降。没有Tensor Core操作的packing不靠提高Tensor占用解决；消费Conv另保持原生Tensor Core Tactic。

### 插桩时延与诊断资源

当前指标报告的单Kernel时长1170592→1338688ns；这是两次独立重放诊断，不与未插桩邻域、独立TensorRT Profile或历史Kernel时长相除作为同一加速比。各NCU整进程资源包含加载/预热/重放，遥测100ms、时间戳边界≤1秒；wrapper RSS是监控到的包装进程，不是目标Runtime或GPU分配峰值。

| NCU整进程，25W/id1 | CPU°C min/mean/max | GPU°C min/mean/max | 板级W min/mean/max | CPU/GPU/EMC MHz范围 | 样本 |
|---|---|---|---|---|---:|
| map_reference | 53.031/53.614/54.500 | 54.125/54.978/56.281 | 5.938/8.789/15.862 | 729–1728 / 1005–1019 / 2133–3199 | 83 |
| reference_memory_schedule | 50.937/52.115/53.875 | 51.593/53.166/55.593 | 5.898/9.273/16.150 | 729–1728 / 1003–1019 / 2133–3199 | 651 |
| map_packed | 50.656/51.305/52.187 | 51.218/52.148/53.343 | 5.938/8.674/15.429 | 729–1728 / 1003–1019 / 2133–3199 | 80 |
| packed_memory_schedule | 50.468/51.145/52.000 | 50.937/51.986/53.500 | 5.938/9.154/15.862 | 728–1728 / 1000–1019 / 2133–3199 | 647 |

真正筛选使用完整“FP32准备＋全部padding＋消费Conv/SiLU/Q”的8轮未插桩邻域，四组都慢，故停止完整Engine阶段。全部时延/尾部/温功频率/RSS/HWM和Profile资源在[整模型报告](../performance-optimization.md#16b映射正式结果拒绝候选保留原输入packing)；本轮没有全模型AP/FPS结果，不因访存某项改善采用。

### 由本轮建立的判断流程

1. 固定语义和完整工作量：先按输入像素、全部物理padding和消费者定义比较单位。
2. 源码推导每warp地址与活跃lane，再看实际SASS的load/store宽度、汇合位置、寄存器和编译器辅助路径。
3. 用实际request/sector与SASS全局指令核验地址假设，分清L1触及、L2传输及不可用的DRAM。
4. 同时检查动态warp/线程指令、lane参与率、整数工作、eligible/issued和stall；吞吐百分比增加也可能只是额外工作。
5. 检查REG分配粒度/驻留限制、local spill和共享内存，结合活跃warp与实际尾波，避免从occupancy单项判断。
6. 将变化放回完整消费者邻域未插桩计时；通过原筛选后再完整Engine/val/RAW与资源对照。

这条证据链证明当前16B映射不值得采用，没有证明v1已经高效或到极限。后续应按既定顺序研究Detect P3布局/Tactic，InputPacking的进一步流水化/向量读取只有在新证据支持且单独确认后才继续。完整机器可读数据见[本轮JSON](../results/modelopt-input-mapping-performance-2026-10-28.json)。

## InputPacking：从地址到实际sector

绑定源码SHA `0cf2f82a3732050a70e2cf03d10492960c0b9df9f09d3998e7d5ff9770fb621c`，库SHA `2c46fcc0a5f4a73d8043f0a2b4449e4ef9c01ea373a245775777edb92cb78b00`。FP32 NCHW输入[4,3,640,640]；每像素先读三个连续平面中的相同位置，按原尺度与当前原生舍入量化，然后执行两次16B输出写入：`out[2*pixel]`含3个量化字节和13个零，`out[2*pixel+1]`为16个零。

必要输入19,660,800B、逻辑INT8输出4,915,200B、物理CHW32输出52,428,800B。后者是消费卷积的真实布局，不能省略29个padding通道或免费移到计时外。

一个warp的第一条128-bit store地址为`32*lane`，第二条为`32*lane+16`；每条触及32个32B sector而仅写512B，合起来覆盖1024B。静态SASS中的128-bit宽度与warp访存合并是两个问题。动态NCU恰好得到102,400次store request和3,276,800个L1 store sector，即32sector/request；L1 store sector字节为物理输出的2倍，但L2写仅约1.014263倍。**已经证明的是每条指令的半sector覆盖，没有证明DRAM流量加倍。**

load为153,600 request/614,400sector，即4sector/request，与三条标量FP32连续平面读取吻合。不能因L1 store sector偏大，预先认定只要换成更多线程就一定更快。下一次应只改变写入映射，同时检查活跃lane、输入读取代价、地址指令、寄存器、eligible/stall，以及准备+首层卷积的总时间。

## Concat m.0：减少中间准备，但保留量化语义

绑定源码SHA `adf3d316e7e4d734fe3a158fa6566691432139c6b5b8eaad6ec63d2195b66e4e`，库SHA `cf12276eb7154fad4803d374cb2a3e1935929e62bc8d7e96182a3d93a0ad7ccb`。每个word对应4个输出通道：通道<48从HWC8读取4个half，通道≥48从物理C64的CHW32分支读取4个INT8，写入C96 CHW32；word→batch/channel/pixel采用固定160×160、C48/C96几何。

残差端使用原生测得的half倒数与half2乘法舍入再RNE；卷积分支保留原生Conv+SiLU+Q。每支路全部63,488个有限half位型检查及生成/真实完整邻域分别逐值通过；不能用一个统一FP32公式替换两端，也不能假定m.1尺度有相同原生实现。

必要A读9,830,400B、B读4,915,200B、输出9,830,400B。每线程4B输出让完整warp写128B/4sector；动态store为76,800 request/307,200sector，与4sector/request吻合。C48跨CHW32通道组的B侧读取产生部分sector，L1总读sector字节为必要输入的4/3；L2写约为物理输出1.000042倍。以后研究B侧映射应包含A侧读取、分支掩码与消费者成本，不能只优化一个计数器。

本次减少中间量化/布局准备，完整Engine仍有部分相邻卷积成本增加与块外Tactic变化。局部、完整模型和计数器分别记录在[局部结果](../results/modelopt-concat-local-2026-10-28.json)、[完整模型结果](../results/modelopt-concat-performance-2026-10-28.json)及[动态硬件证据](../results/modelopt-concat-hardware-2026-10-28.json)。本报告不把它们的计时口径拼成一个加速比。

## 已取得的调度与资源指标

以下两列是不同Kernel的各自证据，**不是同一Kernel优化前后**。两者均为GA10B、8SM、block256/grid4096，名义85.33 waves/SM。实际NCU2026.1.1/application replay，strict/grid，clock-control none/cache-control none/pipeline-boost dynamic，限定单批NVTX范围；每次重放≥50批且≥2秒预热，输出SHA与对应原生参考一致。

| 指标 | InputPacking v1 | Concat m.0 v1 |
|---|---:|---:|
| 静态REG / launch报告 / 分配后寄存器数 | 18 / 18 / 24 | 10 / 16 / 16 |
| 寄存器 / shared / warps驻留block上限 | 10 / 8 / 6 | 16 / 8 / 6 |
| active warps % | 93.268 | 90.468 |
| eligible warps / active cycle | 0.132497 | 0.363617 |
| issued instructions / active cycle | 0.112017 | 0.251066 |
| long-scoreboard stall % | 90.293 | 85.905 |
| LSU throttle % | 1.250 | 0.010872 |
| math throttle % | 0.045495 | 0.874630 |
| L1 / L2 / SM吞吐占对应峰值 % | 18.989 / 25.606 / 11.127 | 11.505 / 27.277 / 25.877 |
| local load / store sectors | 0 / 0 | 0 / 0 |
| 静态shared / launch driver shared B | 0 / 1024 | 0 / 1024 |

高活跃但eligible较低、long-scoreboard较高，有限支持访存依赖与延迟隐藏假设；未证明唯一根因、DRAM带宽饱和或还有多少可达性能。当前寄存器/shared驻留上限高于warp上限，没有依据直接限寄存器；local sector为0是此次路径的直接观察，不能概括所有版本与输入。静态REG10与launch报告16分别保留；分配粒度与两类元数据的口径不能混为一谈。两个packing不是矩阵计算，不能为追求Tensor Core占用引入额外矩阵工作。

## 计数器采集的资源窗口

25W/id1、100ms监测；下表均为min/mean/max，覆盖独立NCU整进程，包含启动、预热、多次重放和间隙，时间边界不确定性≤1秒。不是每Kernel功耗或每次正式调用资源，不能计算单Kernel能耗。两个目标各10次实际应用重放，另3份单批映射，总23次；201份raw、35个实际kernel记录及40项目标指标已闭合复核。

| 目标 | CPU°C | GPU°C | 板级W | CPU MHz | GPU MHz | EMC MHz | 样本 |
|---|---|---|---|---|---|---|---:|
| input_pack | 46.562/48.545/50.312 | 46.312/48.724/51.187 | 6.179/9.647/16.334 | 729–1728 | 1002–1018 | 2133–3199 | 557 |
| concat_pack | 48.968/50.867/52.750 | 49.125/51.886/55.406 | 6.219/11.002/20.428 | 671–1728 | 1003–1019 | 2133–3199 | 554 |

本机没有匹配NCU二进制报告API；板端官方API导出的实际记录、报告SHA、重放、输出与资源已由主机独立核对，不宣称主机重导出了二进制。GA10B未取得直接DRAM计数器，不填零、不把L2字节当DRAM，也不画伪DRAM roofline。

## 后续单因素研究顺序与验收

1. **m.1 Concat融合（已完成，完整取舍见下方）**：使用独立原尺度与原生oracle；局部保留整个model.2至外层Concat/Q，以保留m.1 cv3实际量化融合。两条支路及准备、外层上下文和消费者都计入成本，不假定与m.0相同收益。局部逐值与至少5%/四配对筛选通过后才完整val与C1/C2整模型。
2. **InputPacking线程映射与访存（m.1后优先）**：源码→逐warp地址/掩码与必要字节→实际SASS→定向NCU→仅一次映射干预→数值/完整邻域→全模型。与v1同轮比较sector、真实向量宽度、地址指令、寄存器/spill、eligible/issued/stall及CPU/GPU温功频率；当前尚无优化后硬件数据，明确待采，不用“Input vs Concat”代替前后对照。
3. **Detect P3布局与局部Tactic**：共同生产者→Reformat→depthwise消费者邻域；验证布局对消费Conv的净影响，先核对当前SDK可编辑Timing Cache能力与候选，不盲搜全局Builder。
4. **model.2/model.5 Tensor Core卷积**：实际Conv函数/shape/tile、有效MAC与IMMA/HMMA、数据复用、寄存器/shared、eligible与流水线一起分析。旧64KiB提高驻留却退化的反例保留；不以低Occupancy直接推断可加速，不先写自定义卷积。

此顺序是后续优先级，当前第1项完整实验已结束，取舍见下方m.1正式更新；局部数值/资源见[m.1结果](../results/modelopt-concat-m1-local-2026-10-28.json)。后续大步按项目协作要求具体化产物与正确结果后再确认。m.1结束后转入第2项研究，不无限扩展Concat融合。最终仍服务四路720p各15FPS/60FPS检测与72FPS完整容量，模型微基准不替代系统验收。

## 每轮新增记录格式

| 项目 | 必须记录的内容 |
|---|---|
| 身份与问题 | Kernel/source/library/Engine/input SHA；参考版本和实际热点；模型位置与调用范围 |
| 工作与映射 | 有效/物理shape、dtype/format/stride；线程→元素/warp掩码；必要读写与中间搬运 |
| 假设与反证 | 哪个观察支持哪种瓶颈、竞争解释、一个最小修改、预期指标变化及可能失败方式 |
| 实现 | 修改的索引/向量/算术/流水线；实际SASS宽度/地址序列；寄存器/LOCAL/shared/launch资源 |
| 前后硬件指标 | 同一输入/同轮/同计数器口径，未取得项标不可用；重放/预热/缓存/频率策略和原始报告 |
| 正确性与效果 | oracle、真实输入、完整邻域、全val/逐类；未插桩计时/完整资源；整模型采用或拒绝 |
| 结论边界 | 观察/有限支持/待验证/不可用分别列出；负结果与原失败保留；下一项受控干预 |

## 实测结果与待验证项

先观察原生量化与布局准备，再用有限 half oracle 约束算术。混合输入的量化/拼接 Kernel 保留 Conv 侧融合。由 warp 地址预测 sector，并用 NCU 验证。采用与否由完整邻域和整模型的同轮对照决定。残差固定寻址的负结果说明局部更快并不保证Engine更快。

InputPacking 线程映射的瓶颈、硬件效率上限、DRAM 饱和情况及四路视频吞吐仍待验证。第2项受控实验将对照优化前后的硬件指标和整体收益。

方法参考：[CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)用于访存合并/工作量分析；[Ampere Tuning Guide](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)用于资源/异步流水线的架构思路。Orin的CC8.7和真实查询属性优先，不能套用指南中其他Ampere型号的容量数值。

## m.1完整质量更新（2026-10-28）

独立完整Engine e4ff8c…已通过548张原质量线，AP28.070673%，比m.0低0.050206pp；有效INT8/FP16 MAC保持。局部独立oracle与完整model.2逐值一致不等于完整模型输出相同，块外11Tactic/20原生签名变化已记录。新增Plugin沿用线程映射但使用独立m.1尺度，静态REG10/零spill并不证明动态效率。本轮没有新的m.1 NCU，不迁移旧m.0计数器；正式16轮/2Profile已结束，取舍见下方正式更新。详见[完整质量和参数](../results/modelopt-concat-m1-native-quality-2026-10-28.json)。下一阶段仍优先InputPacking源码/SASS/实际计数器的一次线程映射干预。

## m.1完整Engine正式更新与下一项受控干预（2026-10-28）

C2四组配对容量都提高，RAW/GPU批P95/P99不退化，原精度/计时/资源均通过，保留m.1为后续Batch4/Context2模型优化参照。 实际同轮FPS、AP、尾延迟、温功频率、RSS与分账见[整模型正式结果](../performance-optimization.md#m1整模型正式结果与取舍2026-10-28)及[完整JSON](../results/modelopt-concat-m1-performance-2026-10-28.json)，不将局部/插桩时间作整Engine容量。原1191节点/有效MAC保持，完整RF125→122/kgen105→104，块外11Tactic/20签名改变单列。

本轮只扩展到m.1 Concat边界，未改线程映射，没有新动态m.1 NCU；独立原尺度oracle和静态REG10/零spill约束正确性与编译身份，不证明硬件高效率。原旧m.0/InputPacking的20项指标仍是独立诊断证据，没有当成当前前后对照。残差寻址负结果与两次Concat的完整模型取舍继续分别保留。

下一大步优先InputPacking的一次16B输出片线程映射干预。v1每线程像素两条128-bit store，各warp指令为32B lane stride；候选每线程16B片，偶片量化RGB、奇片零填充，只有实际SASS汇合为一条公共store才可预期连续半sector合并。block256/gridcap4096、编译/量化/尺度/物理padding/消费Conv均保持，避免混入参数搜索。

地址推导（未编译/未测量）：B4 store request可能保持102400，L1 store sector可能3276800→1638400；半warp输入量化会使load request可能153600→307200、读sector仍614400，并增加warp循环/地址/算术issue成本。原L2写已近52,428,800B物理输出，因此不预称DRAM减半，也不能仅凭sector下降判断加速。

应依次产出逐warp地址/掩码与必要字节表、实际SASS/REG/spill/launch、合成/真实量化及全部padding/完整首层逐值、同轮v1/v2完整准备+Conv和定向NCU的request/sector/active lane/eligible/issued/stall/缓存指标。缺项显式标注，重放/Profile/未插桩计时及资源窗口分开。完整邻域≥5%且四配对更快、原生逐值通过后，才完整Builder5/548val/原精度线/整模型C1C2；整Engine退化则不采用。该建议现已获用户确认，原生资格与采集准备见下节，不继续无限Concat。

## InputPacking16B单因素准备：直接观察与待验预测（2026-10-28）

新源[input_quantize_pack_piece.cu](../../tools/input_pack/input_quantize_pack_piece.cu)，SHA48d9c4ae…，独立version2库786404fc…；v1库2c46fc…与当前m.1完整参照保留。只改线程映射，quantize()与enqueue()（含原像素数推导grid）逐字节相同。B4 block256/grid4096，全部29个padding通道仍写零。新源namespace避免与v1符号相互覆盖，两版同顺序四库预加载。

直接静态观察：v1两条STG.E.128，v2在BSSY/BSYNC分支汇合后0x6c0一条公共STG.E.128；各3条标量LDG、REG18/STACK0/SHARED0/LOCAL0。静态记录224→232包含除法helper，不能当每像素动态指令或认定寄存器瓶颈解决。原生生成/真实有效值与padding、两组完整首层逐值、支持的1/2/3/4batch和两份实际单批诊断均通过，尚无性能结论。

预测与竞争解释：每warp写地址差由32B变16B，L1 store sector可能减半，但半warp量化会增加load request、warp循环/地址/整数和算术issue。L2原已近物理输出，DRAM收益未知。保留原20项指标，新增warp指令总数、整体线程/指令比、pred-on线程总数、整数线程指令、global load/store warp指令共6项；后两项与request/sector并读，整体比率不冒充每条load/store的活跃lane，整数指令不全是地址指令。寄存器/驱动shared/驻留/grid/warp软件元数据也从实际report导出。

采集只做两个单Kernel映射与两份各26指标，应用strict/grid重放，≥50批且2秒预热、正式仅1批，每次raw必须一致；第一份实际payload全合格后第二目标。完整邻域8轮和2Profile先独立采，温功频率/资源窗口沿用原协议。动态数据尚未取得，未提供不可用的直接DRAM指标或高效率百分比。后续必须用“源码地址→真实SASS→实际请求/sector与调度→未插桩完整邻域→全模型”完成干预闭环。

[完整资格/参数/预测/原生证据](../results/modelopt-input-mapping-preparation-2026-10-28.json)。本轮已获确认，无需再次确认方案；必要sudo认证仍在交互终端完成，完整日志自动取回。


## P3完整模型质量更新

候选完成独立Builder5和548val原精度线；局部10Conv的锁定Tactic不等于全模型锁定，实际完整Inspector变化单独保留。NCU仍仅对应已完成的局部两Kernel，不移为整模型C2效率结论。正式RAW吞吐、尾部与资源尚待采集，见[完整质量JSON](../results/modelopt-p3-native-quality-2026-10-28.json)。


## P3完整Engine正式更新（2026-10-28）

C2四配对吞吐全提高、RAW/GPU P95/P99均不退化，原质量/计时/资源审计通过，保留P3候选为后续Batch4/Context2模型优化参照。 完整16轮及2Profile的同轮FPS/AP/尾部/温功频率、RSS和P3区间/生产者/块外分账见[整模型正式结果](../performance-optimization.md#p3整模型正式结果与取舍2026-10-28)和[JSON](../results/modelopt-p3-performance-2026-10-28.json)。局部独立同Tactic的6.5265%不能移作整模型收益；完整构建所选2Tactic、块外7Tactic/18签名变化保留。

本轮4份NCU只属于两版局部完整邻域的单批copy诊断，formal full-stage未新增NCU。source/SASS/20或40REG及分配粒度、shared/warp限制、global request/sector、shared wavefront/conflict、动态指令/eligible/issued/stall与完整计时分开。实测bank冲突非零，不能称零冲突、高效率、DRAM饱和或已到极限；更低SM/eligible与加速并存，由工作量差异解释。

下一步仅建议model.2 cv2 INT8 Tensor Core Conv+SiLU+Q效率研究：先真实当前形状/融合/Tactic/函数与算术和复用账本、局部cache有效策略、SASS/寄存器/shared/调度和Tensor/访存流水线，再选择一份有依据的局部候选。原model.2驻留限制与model.5高Tensor活跃是旧独立证据，不能迁移为新Engine计数器；不因低occupancy重写Conv，不无限Concat/全局参数搜。下一大步尚未启动，先确认。
