**10-31 当前选用模型已确定：按用户明确指示采用 m8_m2unary_l5，先停止优化。** 用户原话“就用这个模型了先不优化了”。当前引擎7b2058c21fa6a10af9615c96c1bad58bfba403149a572deed9965a7c91d64ab3，B4/C1/CUDA Graph，两次正式全部合并60.019570 FPS；AP28.120879%、AP50 48.089781%，原精度门槛通过。用户已知复测及P99情况后选择采用，自动性能门槛未通过的历史记录保持不变，不再以该门槛阻止本次选用。引擎、ONNX和13份运行库已固定归档；不再推进model.14或其他优化、重建或重测，等待用户后续新任务。无活动GPU作业或待认证。当前模型选择以本段及current-selected-reference为准；运行中的部署服务未切换，视频端到端/长稳仍未单独验收。[当前模型索引](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-current-selected-reference.json)；[选用记录](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)；[模型文件](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/model.engine)。下方为保留的历史实验结果，旧“未采用”描述不代表当前选择。

**10-31 同一模型复测完成：本次60.076328 FPS，两次正式合并60.019570 FPS，平均容量到60但严格稳定验收未过。** 使用完全相同的m8_m2unary_l5引擎7b2058c2…、参照引擎及13份运行库，不重建或改精度。上次候选59.962919/参照59.716988 FPS，本次候选60.076328/参照59.868830 FPS；全部16轮、6400批/25600图合并为候选60.019570/参照59.792813 FPS（+0.379237%），未挑选较快轮次。八组配对七组更快，一组略慢；本次GPU P99增加0.351105 ms/B4，全部原始批次重新合并后GPU/RAW P99增加0.015579/0.045056 ms/B4，未满足预设全配对和尾延迟条件，候选仍未采用。模型和精度证据保持不变，原FP16相对精度门槛通过；两轮均三份审计一致、RAW/Event错误0。平均吞吐约60，不等于长期稳定60或视频端到端60。部署未替换，所有复测入口已结束，无待sudo或GPU作业，请勿重跑。[复测摘要](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RESULT_OVERVIEW.json)；[全部复测及合并数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RETEST_RESULT.json)。下方保留上轮历史结果。

**10-31 next60正式验收完成：候选59.962919 FPS，未达60，因P99回退不采用。** model.8四处残差融合＋model.2两处普通残差紧凑映射完成548张全验证及八轮Graph B4 C1正式配对；同轮参照59.716988 FPS，候选快0.411826%，四组配对均快，但GPU/RAW P99分别增加0.301025/0.289344 ms/B4，未满足预设尾延迟条件。候选AP28.120879%、AP50 48.089781%，比当前参照AP高0.047317个百分点；相对原FP16 B4 AP低0.413825个百分点，原整体/逐类门槛全部通过。权重、量化尺度、输入640与精度门槛保持；局部数值一致，整网重建8处Cask变化，548份RAW不逐位相同。3200批/12800图、2独立Profile、板端/本机/独立三份审计一致，RAW/Event错误0。短测60.299885 FPS不替代本次正式结果；不重复测速挑结果。当前研究参照仍为model.19融合Graph引擎6b4a3422…，旧次正式59.594667、本轮同引擎59.716988 FPS。部署未替换，视频端到端和长稳未验收。所有入口已结束、无待sudo或GPU作业，请勿重跑。下一研究优先model.14最近邻上采样及相邻量化/拼接搬运融合：参照独立Profile链约1.099664 ms/B4，仅代表可研究开销而非预期节省；实际编译已将量化前移，不能重复把此图改写当新优化。[本轮结论与下一方向](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FINAL_REVIEW.json)；[完整正式数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FULL_RESULT.json)；[当前状态](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/WORK_STATE.json)。

**10-31 model.6/model.13完整验收完成：采用m613_fused_l5为新C1研究参照。** 按用户条件先通过model.6再做model.13，局部整段耗时分别降低18.980575%/17.154532%，局部完整数值核对一致。八处C192残差融合保持原权重、尺度、640及精度门槛；同轮B4 C1 56.828925→58.022064FPS（+2.099527%）。四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.120879%、AP50 48.089781%，原整体及逐类门槛通过。完整重建有11处目标32Conv之外的Cask实现变化；548份RAW非逐位一致，整网效果不唯一归因插件。16轮/2Profile及三方审计完成，RAW物理/Event错误0；当前C1 58.022064FPS，60 FPS模型容量目标尚未达到。部署未替换，视频与长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部入口已结束，无待认证，不可重跑；下方旧进度段落为历史。

**10-31 model.6 局部验收通过，model.13按条件启动。** 四处C192残差融合保持权重/尺度，16个Conv实际tactic与现用整网一致；103,219,200个oracle INT8输出及9,830,400个完整邻域输出逐字节一致。带监控八轮配对4.289784→3.475558ms/B4（降低18.980575%），四配对全快，P95/P99与RSS改善；三方独立审计一致。仅局部收益，完整548val/整网C1尚待验收，53022参照未变。model.6入口已完成不可重跑；model.13正在独立验证。[model.6报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m6_20261031_v1/result.md)。

**10-31 model.5 稀疏硬件验证完成，未启动微调。** 仅隔离候选按输入C轴施加2:4，原量化器验证1,327,104组全部符合。TensorRT10.16.2.10在原3×3融合、去激活融合、等价打包1×1三种形式均eligible1/Chose0；HasSparseWeights=1不等于稀疏执行。12轮三方短测均值：原始2.986427ms、掩码dense2.984899ms、掩码sparse开关3.012097ms，无收益；两掩码引擎9,830,400个I8值一致仅证明实现一致，不是原模型无损。按“有收益再微调”前提停止，原精度线/权重/53022/C1 56.891761FPS保持。全部任务已结束，无待sudo，禁止重跑；当前组合结论不扩展为硬件或一切自定义内核不支持。[稀疏报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_sparse_20261031_v1/result.md)。

**10-31 model.5 无全局窗口研究已结束，未采用。** 新直接INT8 Tensor Core内核取消上一轮额外44.24MB/B4窗口，两版各9,830,400个S32与最终I8值核对一致。NCU两报告/26重放确认第一版共享读冲突8,628,285、动态指令较原生多76.65%、L1读sectors多37.80%；据此只改共享行映射。最后同轮三方短测：原生2.987490ms、直接版4.104833ms、修正版4.032107ms，仍比原生慢34.97%，不推进邻域/整网。NCU频率不同且无直接DRAM指标，不作极限/同频结论。采集入口两次错误已修复并成功采集，全部入口已结束，无待sudo，禁止重跑。当前53022/C1 56.891761FPS/AP28.073562%保持，原27core及上轮265文件未变。[本轮报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_direct_20261031_v1/result.md)。

**10-31 model.3/model.5 无损新机制实验结束，未采用。** 按用户“仍尽量无损，速度提升多少算多少”，保留原精度线。等价窗口打包＋1×1 INT8已实现，5项CPU检查通过、29,491,200个原生输出逐字节一致；当前tactic绑定后的ABBA探索短测，model.3 2.725580→4.421323ms、model.5 2.987186→3.683942ms，均更慢。独立Profile表明新增pack约1.748480/0.945903ms；model.5卷积本体仅省约0.238880ms。不是正式性能/整网结论，未进18Conv邻域或完整val，未改部署；全部入口已结束，无待sudo，禁止重启。当前53022/C1 56.891761FPS/AP28.073562%保持，60 FPS尚未实现。原始结果：[实验报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv35_pack_20261031_v1/result.md)。

**10-31 model.2完整验收完成：采用m2_fused_l5为新C1研究参照。** 四处C48完整后处理合并；原权重、尺度、640及精度线保持。同轮B4 C1 54.716403→56.891761FPS（+3.975695%），四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.073562%、AP50 48.073620%，原整体及逐类线通过；局部19Conv耗时降低14.373777%，不等同整模型收益。16轮C1/C2及2独立Profile已结束，三方摘要一致，RAW物理/Event错误0；完整14处Cask变化（19Conv内2/外12）单列。部署未替换；当前C1 56.891761FPS，到60还需5.46%吞吐提升，视频/长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部native/local/full入口已结束，无待认证，禁止重启；下方待采项与旧参照均为历史。

# 模型分析：从 best.pt 到 TensorRT FP16

## 后续热点价值复核：先考虑model.2完整数据流（2026-10-31）

当前m16 C1参照/54.550458FPS及原精度不变。按同一次127次、25W/id1、100ms独立Profile重新比较：model2块内非卷积路径4.989754ms约占全层6.70%，比model19单copy0.422720ms/0.57%更值得优先核查。其次是model20已融合FP16卷积的实际硬件效率取证；model3/5虽更大但既有负实验不重做。卷积融合层占约71%，不是纯primitive时间或可追回份额。

[完整成本、原资源窗口、旧失败约束与修订理由](../outputs/modelopt_m16_20261030_v1/HOTSPOT_PRIORITY_REASSESSMENT_20261031.md)。这些是研究对象，不是已证实收益；model19降为低成本预算备用。原314封存提案不改，无新study/候选/GPU；下一大步仍待用户确认，原640/ModelOpt/精度与四路目标保持。

## model.16整模型验收完成：C1采用新研究参照（2026-10-31）

C1采用m16_linear_l5/55ae2140…，完整原精度/RAW/配对容量及尾延迟门槛通过。同轮B4 C1容量53.402979→54.550458FPS（+2.148719%），RAW Mean/P95/P99由74.885051/75.785440/76.522112→73.309537/74.389440/74.977472ms，四配对全快。

25W/id1、100ms保守正式内段，控制/候选GPU1001–1015MHz、EMC3199MHz；GPU℃min/mean/max 58.375/70.525/75.937与64.406/71.610/75.906，整板W 21.168/21.526/21.956与21.133/21.483/21.995，Runtime RSS 779.859/787.116/792.281与782.012/784.526/789.977MiB。[全部同轮资源、时钟与独立Profile账本](../outputs/modelopt_m16_20261030_v1/full_result.md)。正式275raw三方摘要byteexact，6400批/25600图，RAW物理/Event错误0，578时钟样本/232次NTP成功；历史85/921等原因不因此关闭。

实际完整Context Inspector及两份新Profile均为全层442→441、RF104→93、Plugin12→16、NoOp33→42；NoOp不是复制/启动省。按名称17RF消失/6新增/10同名实现或格式字段变化，8个Cask变化原25Conv内2、外6。所有441层、93RF实际Shape/DataType/Format/耗时和模块归属依据在full_analysis_review/runtime_accounts，缺元数据的kgen不宣称Kernel身份已匹配。

314份终态文件与3公开JSON封存并独立回读通过，原父seal及27core保持；本轮全部入口结束，无待认证或补采。当前C1到60仍需约9.99%吞吐提升，到72需31.99%；四路720p H264各15FPS、E2E/零丢帧与1h/24h未验收，部署未替换。下一仅提案[model.19完整图/布局证据与预算](../outputs/modelopt_m16_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，未新建study/实现/GPU，等待新大步确认。下方待采集/旧当前参照均为历史。

## model.16完整548val通过，待整模型C1主评估（2026-10-31）

唯一完整Builder5/55ae2140…及548val完成，原FP16 B1/B4 AP/AP50/逐类线全部通过；AP28.120879%、AP50 48.089781%，有用INT8/FP16份额90.583635%/9.131294%保持，未降低门槛。548RAW与当前m4控制不完全相同，元数据全部相同；两版C1/C2 smoke逐值资格通过。

实际全层442→441、RF104→93、NoOp33→42；8个Cask实现变化（原25Conv内2/外6）及model8/Detect等布局变化已另列，不能唯一归因AP或后续完整收益。新完整性能尚未采、不采用，m4_linear仍参照。1973份完整质量/准备文件封存独立回读通过，原父证据与27core保持；25项回归、21caller、主机/板端84资产与2样本NTP探针通过，唯一run_full.sh待终端sudo，只16轮C1/C2及2新Profile、无重复构建/val/NCU。[全部逐类AP、实际变化、资源口径与入口](../outputs/modelopt_m16_20261030_v1/full_preparation.md)。四路15/60/72目标保持；下方完整构建/评分进行中是历史。

## model.16完整25Conv C1通过，继续同一候选完整验证（2026-10-31）

原8轮C1和2独立Profile全部结束，121raw三方摘要byteexact；完整25Conv均值17.667770→16.145631ms（降低8.615343%），四配对全快，原≥5%线通过。25W/id1、100ms保守正式内段，控制/候选GPU1004–1014/1003–1013MHz、EMC3199MHz；完整同轮温功频/RSS/P95/P99及各自独立Profile资源见[本轮局部结果](../outputs/modelopt_m16_20261030_v1/local_result.md)，不外推整模型FPS。

两份实际Profile仍保持全部25Conv Tactic/格式/融合，目标16项原路径2.122324→4Plugin+2gather的0.638156ms；132份局部结果封存并独立回读。仅继续同一候选独立完整Builder5/548val原整体及逐类线，当前已启动原生构建/导出，未采用，m4_linear保持；没有新CUDA或重复NCU。原640、权重/scale/敏感FP16、C1主/C2容量及四路15/60/72目标不变。下方局部待采/进行中为历史。

## model.16完整25Conv资格通过，待C1配对（2026-10-30）

唯一四处C96后处理候选已完成Jetson原生构建；参考25/25匹配当前完整Engine，候选25Conv Tactic/格式及相邻算术保持，生成/真实三出口逐字节一致。四新尺度原生有限域32份比较/835raw通过；局部Reformat19→7，但新增2个内部gather已纳入完整范围。没有新完整模型FPS/AP或采用结论，m4_linear_l5保持。

1196份资格文件封存并在writer退出后独立回读通过，原父证据和27core保持；31项工具/TTY检查、16caller及真实板端85资产通过；sudo仍需要交互密码，唯一local_v1/run_local.sh只采8C1/2Profile。原参考三Tactic对齐与7项加载阶段时间元数据的守卫记录均保留，未重建成功prefix。详见[完整范围、数值、机器码与唯一入口](../outputs/modelopt_m16_20261030_v1/linear_preparation.md)。四路15/60/72和原精度门槛保持；下方待四尺度/待构建为历史。

## model.16已确认：完整25Conv证据与预算完成，进入新四尺度资格（2026-10-30）

原16Conv/34层/12RF与当前415map对齐，完整邻域预先固定为Resize14/Concat15生产者、全部16Conv、P3两头8Conv及m17→Concat18，共25Conv/两输入三输出。当前Engine内四份原生b564完整text与原八份逐字节相同，旧SASS只复用静态证据，动态指标仍属旧时段。copy-only归零条件账本4.0143%不足原5%，因此只选择完整C96后处理一机制，原scale/Half舍入/Concat与原25Conv保持要求不变。

12项检查与真实51输入/12外部/27core预检通过；当前仅新四scale原生Oracle/桥及全部有限Half×I8资格运行中，复用原probe/checker/7库、没有新CUDA/25Conv Engine/val或性能。初共享DQ元数据带入外部m5的预算已在CPU纠正并保留，原25Conv边界未变。详见[图/代码身份、成本与参数理由](../outputs/modelopt_m16_20261030_v1/evidence_budget.md)。当前参照仍m4_linear_l5；原数值、完整邻域≥5%四配对及完整原精度/C1 RAW资源尾部门槛保持，四路15/60/72目标不变。下方model.16仅提案是历史。

## model.4完整验收完成：C1保留新参照（2026-10-30）

当前C1研究参照改为m4_linear_l5/1deeb738…：四处C96 DQ/copy/SiLUAdd/Q融合，保留原FP32 gate/FMA及Half skip/sum舍入，原Concat/Q及两处新增gather成本均保留。完整548val/RAW元数据和逐类AP与控制一致，原精度线保持；有用INT8/FP16 MAC90.583635%/9.131294%，继承phase2插零不计有用INT8。完整476→442层中NoOp57→33不算复制省；RF116→104，原19Conv外5处Cask Tactic变化明确保留，不能唯一归因整体收益。

同份成功独立Profile的四残差完整路径含新增gather为2.132011→0.627837ms，原19Conv自身+0.098288ms，其余所有层−0.183288ms；原19Conv自身不是完整邻域，原Resize/Concat侧路未删除。原生与候选Profile资源、实际126/127次、正式C1结果见[完整正式结果与同轮资源](../outputs/modelopt_m4_20261030_v1/full_result.md)。下一位置按完整成本/可减少工作/风险综合排序：model.16 C96残差边界、model.2 C48及opaque Plugin边界、model.20已融合FP16 Conv+SiLU；只model.16证据预算提案[model.16完整图/布局与收益预算](../outputs/modelopt_m4_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，未开工。

下方待采集/待修复和旧参照为历史记录。

## model.4完整采集缺时钟观察：原批仅诊断，独立修复已预检（2026-10-30）

16轮Runtime和两份独立Profile均退出0，但私有caller漏同步独立时钟观察脚本，原严格守卫拒绝收尾，候选NCU未启动。原始270文件保持；隔离诊断保留全部RAW/身份/资源检查，不创建正式通过标记、不采用候选。完整548val的AP/逐类与控制仍相同，精度线未变，研究参照仍s2d_l5。

修复只在新formal_recovery_v1补齐21caller及实际子进程依赖/就绪守卫，原严格审阅器字节不变。12保护+7TTY检查、真实板端113正式/73硬件资产及两样本CPU/NTP试运行通过，尚无新GPU采集，sudo仍需终端密码。只重采受影响的16正式轮次；两份成功Profile按原始SHA/进程窗口复用，构建/val/局部/原生NCU不重做，再继续尚未开始的两份候选硬件报告。具体缺项、诊断数据和完整同轮资源见[修复与保留记录](../outputs/modelopt_m4_20261030_v1/formal_repair.md)。下方待原run_full或“完整性能尚未采”为历史；唯一新入口run_full_repaired.sh。C1主、640/原精度与四路15FPS/60检测/72容量及E2E零丢帧1h24h目标保持。

## model.4完整548val通过，待C1主评估与单热点核验（2026-10-30）

唯一四处C96融合完整Builder5 Engine已完成548val，RAW/逐图元数据与当前s2d逐字节一致，独立重评分AP28.073562%、AP50 48.073620%，全部原FP16b1/b4整体/逐类门槛通过；有用INT8/FP16格式MAC仍90.583635%/9.131294%。新旧C1/C2 smoke一致，原控制548证据按当前封存源复用。没有放宽精度、改640/权重/尺度或训练，仍保留s2d参照，未采用候选。

原完整19Conv局部8C1/2Profile已过原≥5%且四配对线；完整构建有5处邻域外Cask Tactic变化，完整性能不得唯一归因四Plugin。Inspector476→442包含NoOp57→33，不能当34次复制/启动省；RF116→104、Plugin8→12、kgen105→103。完整C1吞吐/RAW尾部/RSS温功频率尚未采，C2只作容量代价。详见[完整精度、实际变化、硬件账本与唯一入口](../outputs/modelopt_m4_20261030_v1/full_preparation.md)。

21项回归、真实host、板端正式81/硬件73资产及2个无Kernel过滤器语法探针通过；探针不证明实际GPU/重放权限，首次空报告失败保留。下一同一次sudo先16轮完整C1/C2＋2独立Profile，再仅候选映射和1个C96热点38指标/SASS。原3原生报告/425map/构建/数值/局部/val不重做；无新FPS/采用或视频验收。四路720p各15FPS/60检测/72容量及E2E、零丢帧、1h24h和85/921/兼容/Sanitizer开放项保持。下方待完整构建/val为历史。

## model.4完整19Conv C1门槛通过，进入完整模型验证（2026-10-30）

本轮8C1/2独立Profile全exit0，121raw三方summary byteexact。四配对均更快，原完整19Conv≥5%均值线通过；同轮温功频率/RSS、全部计数、尾部与独立Profile成本见[正式局部结果](../outputs/modelopt_m4_20261030_v1/local_result.md)。正式两份Inspector仍保持全部19Conv原生Tactic/格式/融合。12RF消失但实际增加两片C96 gather，已计入，不按零RF声称零搬运或高硬件效率。

按原条件继续同一四处C96候选的独立完整Builder5、548val/原逐类线和完整Inspector审计；原控制548复用，新旧C1/C2 smoke检查同7库执行。当前尚无完整模型新AP/FPS或采用结论，s2d_l5 C1保持。局部结果不能外推全模型收益；640/原ModelOpt/精度、四路720p各15FPS/60检测/72容量及E2E零丢帧1h24h仍保持待验收。原755资格/128局部结果/135资格/248硬件和27core保持；下方待局部sudo/运行中均历史。

## model.4唯一C96候选完整19Conv已资格，待正式C1配对（2026-10-30）

四尺度全部有限Half×INT8组合、原生舍入/桥接、生产200条机器码，以及完整原19Conv生成/真实双出口逐值核验通过；两版全部19Conv的实际Tactic/格式/融合与当前s2d参照相同。唯一vector4/block256候选保留原权重/尺度，29REG/零spill；12RF消失但新增2个内部Concat gather，完整成本必须实测，不能据层数或静态资源宣称加速/高效率。

17项工具/TTY回归、16caller、真实主机前置和最终板端79资产通过。当前只待完整19Conv的8轮C1＋2独立Profile，真实sudo-n要求密码；不重做3原生硬件报告、构建、数值、val或旧NCU。没有新完整模型AP/FPS、采用或视频验收。原完整邻域≥5%且四配对全快才晋级完整Builder5/548val原逐类线/C1主/C2容量。详见[数学/图/机器码/范围、输入来源与唯一入口](../outputs/modelopt_m4_20261030_v1/linear_preparation.md)。四路720p各15FPS/60检测/72容量和原E2E、零丢帧、1h/24h目标保持。下方待原生取证/候选尚未实现均为历史。

## model.4原生硬件闭合，唯一C96融合候选进入数值验证（2026-10-30）

三份报告239raw/114指标/39单批重放已三方审计一致，原425映射、Profile、构建、val和容量未重采。copy与SiLU+Add的L1 sector对应必要payload；末端cv2实际IMMA等价MAC与逻辑1×1一致，低occupancy不作为换Tactic理由。SiLU的HFMA2.MMA是常量构造，最终乘加为FP32 FMA，原Half舍入和尺度必须保持。

本轮只实施一套四处C96线性残差后处理，vector4/block256，减少中间DQ/copy/math/Q读写；不改Conv/权重/尺度，不假设内部视图连续或Concat桥接免费。原生编译29REG/零spill/无barrier仅是资源资格，不是硬件高效率或加速证明。小oracle首次函数身份守卫停止后，已提取实际ELF并逐表达式核准与完整原生SASS的全部打包算术DAG；函数地址实现不称相同，完整19Conv数值门槛保持。当前尚无新19Conv Engine、val或性能结论，参照仍s2d_l5。见[硬件证据、资源和预算](../outputs/modelopt_m4_20261030_v1/hardware_result.md)。C1主评估、640/原精度、四路720p各15FPS/60检测/72容量及原E2E/零丢帧/1h24h目标保持。

## model.4已确认：完整图/布局证据完成，待三份原生指标（2026-10-30）

原16Conv/38层/12真实RF/34Kernel已对齐当前s2d及旧425映射；12RF分为4Half布局、4DQ、4Q，4NoOp不当复制节省。为保留输入生产者及输出卷积/跳接两消费者，候选前固定原19Conv与原Resize/Concat侧路，节点/权重/尺度抽取byteexact，无新增QDQ。没有局部19Conv Engine或其数值资格，不混称已有完整Inspector匹配为新局部通过。 同份完整Profile线性预算中，四个copy即使归零也仅约3.84%，故copy-only先筛出；优先研究残差完整路径与末端Conv，当前尚未选候选。全部时间附同次资源，不混正式/NCU，亦不称可达加速上界。 [完整范围、排序、资源与唯一认证入口](../outputs/modelopt_m4_20261030_v1/preparation.md)。本次仅3份原生38指标/SASS，复用原425map/调用器/输入/输出；不新建Engine/val/容量/Profile。C1主、640/原精度及四路720p15/60检测/72容量和E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer开放。下方model.4待方案确认是历史。

## P3参数复用预算完成：停止该分支（2026-10-30）

用户确认的先预算已完成。参数约83%的读sector不等于83%的执行成本：对应load仅占约2.62%的动态warp指令，标量LDS替换保留这些指令，还增加shared工作、装载/写入与寄存器/同步风险。当前证据不足以支持原完整10Conv≥5%/四配对线，按约定不实现、不编译、不启动GPU；这不是新候选实测失败或不可能性证明。 当前s2d_l5/28c610保持，没有新Engine、整模型FPS/AP或采用收益；后续应优先减少实际指令/计算和完整布局成本。 详见[请求、shared/REG、发射预算与停止理由](../outputs/modelopt_p3_param_20261030_v1/budget.md)。C1主、640、原精度与四路720p15/60检测/72容量及E2E零丢帧1h24h目标保持；85/921/兼容/Sanitizer仍开放。下方参数研究待确认/待实施均为历史。

下一仅提案[model.4完整16Conv图与布局研究](../outputs/modelopt_p3_param_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，优先减少较大范围的实际指令/计算或转换，复用现有425映射；未创建新候选或启动GPU，先按新大步协作要求确认。

## P3 DW＋SiLU本轮结束：不采用，保留s2d（2026-10-30）

原完整10Conv的8轮C1/2Profile及失败候选2硬件报告全部结束；121local/136hardware raw各自板端、自动取回主机、独立主机summary逐字节一致，无活动GPU或待补采/认证。原数值通过，正式四配对均更慢，未过原≥5%/四配对线；不采用、不晋级完整YOLO Engine/548val，s2d_l5/28c610继续作为C1研究参照。正式时间/尾部及同轮温功频率/RSS/HWM见[局部结果](../outputs/modelopt_p3_dw_20261030_v1/local_result.md)，新插桩证据不覆盖正式结论。下方运行中/待认证/硬件待补均为历史。

图上DW/Sigmoid/Mul三节点→1Plugin，原9Conv实际实现与原权重/尺度/Half边界保持；真实RF仍3→3，NoOp减少不当复制收益。当前原生DW与独立SiLU确实分离，但Inspector只证明选中实现，不能唯一推定TensorRT为何没有选择保持原舍入的一体epilogue，更不能宣称任意融合都会更快。 **ISA修正：**此前把CUDA表达式概括为scalar IMAD不准确，实际SASS包含16处DP4A与IMAD/拆包，不能归因“完全失去DP4A”；原冻结报告保留，[新硬件报告](../outputs/modelopt_p3_dw_20261030_v1/candidate_hardware_result.md)记录修正、完整资源与证据限制。

下一仅提案一次[参数复用单因素研究](../outputs/modelopt_p3_dw_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)：先核算新增256B shared、LDS和寄存器预算，支持时最多做一候选，原数学/tile/grid/barrier保持；尚无新实现/GPU。必须相对原生完整10Conv过原≥5%及四配对线，才完整Builder5/548val/C1主评估，不能只快于旧慢Plugin。按协作要求等待确认。四路720p H264各15FPS/60检测/72容量及E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer仍开放。

## P3融合局部负结果已审计，保留s2d参照（2026-10-30）

8轮完整10Conv C1及2份独立Profile全部退出0，121raw与板端/自动取回主机/独立主机三份summary一致。数值资格仍通过，但四配对均更慢，未通过原≥5%及四配对门槛；不采用、不晋级完整Engine/548val。完整同轮时间与温功频率、RSS/HWM和独立Profile资源见[正式局部结果](../outputs/modelopt_p3_dw_20261030_v1/local_result.md)。原9Conv实际Tactic/格式保持，Reformat仍3→3，NoOp4→3不当复制节省。下方运行中/待原局部采集均为历史。

候选将DW/Sigmoid/Mul三节点替换为固定融合Plugin，保留其余图/权重与9Conv实现；静态地址/SASS指出16处scale/bias标量LDG，需实际L1与动态整数工作验证。NoOp不是可删除搬运，图上少节点不等于实际净收益。 [诊断作用域、参数理由与唯一认证入口](../outputs/modelopt_p3_dw_20261030_v1/counter_candidate_v1/preparation.md)。C1主评估、原精度和四路720p H264各15FPS/60检测/72容量及E2E/零丢帧/1h24h目标保持；85/921、兼容与Sanitizer缺项保持开放。

## 当前P3局部测速入口修复（2026-10-30）

主机启动前置错误引用ncu_plan.json，采集尚未启动。已改为独立run_local_repaired.sh，从measurement_identity读取并核准实际库配置；真实主机前置检查、8项TTY桩/失败回归和原110项板端检查通过。原1154资格、Engine、数值、已有结果与27core保持；仍只8轮完整10Conv C1/2Profile，当前无性能收益或采用结论。[新入口、漏检原因与验证范围](../outputs/modelopt_p3_dw_20261030_v1/local_fusion_v1/launcher_repair_v1/repair.md)。下方旧run_local.sh为历史失败入口，不再运行。

## P3原生证据闭合，唯一融合候选完整10Conv已资格（2026-10-30）

425映射/三份原生指标与SASS/238raw/39重放已三方审计；DW实际DP4A，SiLU的HMMA族非零须结合常量HFMA2.MMA解释，不能当有用矩阵MAC。[原生硬件方法、资源与预算](../outputs/modelopt_p3_dw_20261030_v1/hardware_result.md)。单一共享halo DW+SiLU CUDA/V3已实现，全部65kHalf位型及生成/极值/真实DW rawHalf和SiLU全bitwise一致；生产656条128bit编码与原型相同、40REG/3488Bshared/零spill。原生权重Q导出消除了37处Half除法歧义，原权重/尺度与精度线保持。

原完整10Conv参照已校准当前28c610全部Tactic/shape/format；候选9原Conv及其他融合算术保持，生成/真实cls/reg/neck全byteexact。16项检查/110项真实资产预检通过，下一仅8轮C1/2Profile；实际sudo需密码。[完整资格、原门槛和执行入口](../outputs/modelopt_p3_dw_20261030_v1/fusion_preparation.md)。当前无正式性能、新完整AP/FPS或采用结论，不宣称候选动态硬件高效率；五主文档/双报告继续维护，四路720p15/60/72目标及原开放项保持。下方原生补采待运行/待确认均历史。

## P3映射已成功，目标绑定修复待补指标（2026-10-30）

实际425-Kernel映射揭示：原生DW一层启动helper+main，SiLU的TensorRT NVTX组合名与Myelin域别名分别存在。初始一层一Kernel/Inspector同名假设被守卫拦截，原30份映射raw独立审计通过并保留；两份指标未启动。新独立入口只补DW主核、helper和SiLU三报告，复用全部成功映射/Profile/Engine/数值；10项修复回归与180项真实资产预检通过，原103资格/27core保持，实际sudo仍需密码。[原因、身份、作用域与唯一补采入口](../outputs/modelopt_p3_dw_20261030_v1/counter_resume_v1/repair.md)。当前无候选/新AP/FPS或硬件高效率结论，原完整10Conv与原精度/C1主门槛保持。下方首次入口待运行状态为历史。

## 当前 P3 DW/SiLU 图与范围已核准（2026-10-30）

已确认本轮研究。固定原model16生产者、P3两个头及model17另一消费分支的10Conv，原图未改。DW输入I8 HWC16、输出Half HWC16，独立SiLU与FP16 PW间的两处“重排”实际是NoOp。必要载荷可省预算39,321,600B/B4，不是实测DRAM；原生累加/反量化、Half舍入和SiLU内部DAG尚缺实际ISA证据。[本轮证据与预算](../outputs/modelopt_p3_dw_20261030_v1/preparation.md)保留图、元数据、完整时间/资源与未知项，不能由Tactic名推断IMMA或访存主导。

## phase2本轮完成：C1采用新研究参照（2026-10-30）

**采用s2d_l5/Engine28c610…作为后续C1模型研究参照，部署未替换。** 16轮B4/C1C2、2独立Profile和候选2硬件报告全退出0，273formal/107hardware raw分别三方审计逐字节一致；C1聚合吞吐与四配对均改善，RAW/GPU P95/P99均降低，RSS下降，原精度线通过。C2容量收益单列，不覆盖C1选择；短测不称显著性、长期稳定或无节流。

本轮完整同轮FPS、Mean/P95/P99、温功频率min/mean/max与窗口、RSS/HWM、独立Profile和全部Tactic变化见[完整结果](../outputs/modelopt_conv0_20261029_v1/full_result.md)。AP相对当前控制略降0.047316529pp，但548val/对原FP16b1/b4的AP/AP50/逐类线全部通过；有用INT8/FP16份额不变，插入零不算有用计算。实际首层IMMA减少60%，REG/shared及输出量保持，[硬件报告](../outputs/modelopt_conv0_20261029_v1/hardware_result.md)保留历史参考与当前插桩各自完整资源，不能把矩阵工作比例当整模型加速。

当前C1容量仍低于60，达到60/72还需吞吐提升14.610022%/37.532026%；原四路720p H264各15FPS及E2E/零丢帧1h24h仍未验收。原copy4、全部失败、3077完整质量资格/654原资格、27core保持；所有本批入口禁止重启，无待补采或认证。完整13处计算Tactic变化含11处邻域外，不能唯一归因整体收益或AP差值。85/921/兼容/sanitizer开放项保持。

下一仅提案Detect P3的depthwise→独立FP16 SiLU边界研究；当前NoOp不当复制，先核准原生舍入、实际CUDA与完整预算，再最多一候选。尚未新study/GPU，需按既有大步协作要求确认。[当前前三研究位置、证据与正确结果](../outputs/modelopt_conv0_20261029_v1/NEXT_DEEP_OPTIMIZATION.md)。下方本批待认证/运行中均为历史。

## model.0完整val通过，待同轮C1主评估（2026-10-30）

唯一phase2完整Builder5候选与两版548val/C1C2 smoke已完成。候选AP28.073562%、AP50 48.073620%，通过全部原FP16b1/b4与逐类精度线；相对当前copy4控制AP略降，完整逐类差值保留。有用INT8/FP16 MAC占比90.583635%/9.131294%保持，新增dense零MAC不算有用INT8。候选未采用，完整模型新性能尚未采集。

局部121raw与原≥5%/四配对线已通过。完整构建共13计算Tactic变化，含11处原18Conv邻域外变化，不能把整模型AP或性能差异唯一归因首层。硬件启动的旧export错误/失败raw保持，独立修复通过实际shell环境/argv回归及136项板端资产预检；正式16轮B4/C1C2和2独立Profile通过9项协议/43输入/46host及74资产预检。

一个新run_current.sh入口将先补未取得的候选map/38SASS，再采完整正式对照，预计12–20分钟；实际sudo-n需密码。只在C1容量/四配对、RAW/GPU P95/P99、RSS及完整温功频率验收后决定采用，C2单列容量代价。构建、548val、成功局部和旧参考硬件不重做。[完整质量、参数、编译变化与认证入口](../outputs/modelopt_conv0_20261029_v1/full_quality.md)。原四路720p×15FPS/60检测/72容量及E2E零丢帧稳定性仍未验收，原copy4与85/921/兼容/sanitizer开放项保持。下方完整构建运行/待run_local均为历史。

## model.0局部通过，完整模型验证中（2026-10-30）

完整18Conv的8轮C1及2独立Profile已结束，121raw板端、终端主机、独立主机审计逐字节一致，原≥5%与四配对门槛通过。完整同轮Mean/P95/P99及温功频率/RSS窗口见[局部结果](../outputs/modelopt_conv0_20261029_v1/local_result.md)；不换算整模型或视频FPS。独立Profile中输入准备与首层卷积方向均改善，其余17Conv/kgen实际实现保持。

唯一完整Builder5已按原门槛通过后启动，完整图只是已资格phase2重排，原学习权重值/尺度与外部640保持；548val、原逐类线和C1/C2输入检查自动进行，尚无完整AP/性能/采用结论。候选硬件映射首试因launcher的LD_PRELOAD变量名被占位替换破坏，在shell阶段失败；旧失败保留。独立修复已通过原坏脚本失败/两份新脚本环境与argv的实际CPU shell回归，只补未取得的候选map/38SASS，不重跑成功局部。原copy4_l5、C1主策略及四路720p×15FPS/60检测/72容量和原E2E零丢帧稳定性目标保持。

## model.0等价phase2候选已完成原生资格（2026-10-29）

**唯一候选已实际实现并原生验证，C1主评估；正式性能尚未采集，不采用候选。** 外部640全部像素、原量化尺度/权重值保持；内部DCR相位重排与稀疏2×2/s1精确等价于原首层3×3/s2。生成/真实首层及完整18Conv逐字节一致，B1–4量化/全部padding通过，其余17Conv实际Tactic/格式/融合保持。33项图与协议检查、两个真实入口各130资产预检通过，当前sudo-n明确需密码。

原生参考实际IMMA矩阵工作远高于有用MAC，支持本机制研究；候选实际矩阵工作与性能仍待验证。新增零槽的dense MAC不能冒充有用INT8份额；新Kernel静态27reg/local0不证明动态高效率。唯一run_local.sh只采8C1/2独立Profile/候选map+38SASS，旧参考硬件、Engine与数值工作不重采。原完整邻域≥5%且四配对后才完整Builder5/548val原逐类/C1 RAW尾延迟RSS温功频率/C2容量，数值与性能分别判定。

[本轮机制、参数理由、资格、失败与认证入口](../outputs/modelopt_conv0_20261029_v1/s2d_preparation.md)；[机器可读资格](results/modelopt-conv0-s2d-preparation-2026-10-29.json)。原copy4_l5/原精度及四路720p15FPS、60检测/72容量与E2E零丢帧稳定性目标保持，85/921/兼容/sanitizer仍开放。下方model0待参考报告/无候选/原生运行中是历史，本步不再确认方案。

## model.0真实入口已预检（2026-10-29）

**model.0首层缺项取证准备已通过真实板端预检，C1主评估；当前仅待交互sudo。** 18工具检查、19caller、29study/42host绑定和80项实际资产通过，无measurement/新GPU；原18Conv/37映射/Profile/Engine/输入及已有设备指标清单复用。只采首层38指标/SASS一份，不重建、不重采map/Profile/query，无候选或新性能/AP结果。

初次预检发现准备器共享字典使嵌套参考多一个launcher；采集器在GPU前拦截，失败两端保留。已改独立字典并新增真实文件一致性回归，守卫未放宽。当前实际sudo-n仍要求密码，日志自动取回由助手审计；不是再次确认方案。

[本轮准备与参数](../outputs/modelopt_conv0_20261029_v1/preparation.md)；[资格JSON](results/modelopt-conv0-preparation-2026-10-29.json)。原数值/精度/RAW资源/原邻域5%四对线与四路目标保持；旧SSH待恢复及17检查条目为历史。

## model.0首层卷积准备（2026-10-29）

**model.0首层卷积大步已获“继续”确认，C1主评估；离线账本与单报告入口准备完成，待恢复SSH后板端实际预检。** 复用model1当前完整18Conv/37映射/Profile/生成真实输入，只补首层38指标/SASS一份，不重建或重采已有证据。逻辑RGB输入与CHW32物理padding的关系只作为假说，不先认定实际多算或硬件效率。17工具检查、19caller、29study/42host绑定通过；实际SSH返回认证失败，尚无新板端预检/采集或候选。

[范围、参数理由与晋级线](../outputs/modelopt_conv0_20261029_v1/preparation.md)；[当前准备状态](results/modelopt-conv0-preparation-2026-10-29.json)。原ModelOpt/640/精度RAW及四路目标保持，历史已清理张量按保留回执处理；当前研究资产保持。下方model0仅提案/待确认是历史，当前仅待连接认证。

## model.1原生取证结论（2026-10-29）

**model.1原生取证已完成，当前没有足够依据选择优化候选；本轮不是新旧候选性能实验。** 1独立Profile/37-Kernel映射/38指标与6784行SASS全三子采集退出0，14次单批重放输出保持，124raw板端/wrapper/独立主机三方summary逐字节一致。无活动GPU/补采/待认证，本批run_evidence及原生构建/restore/diag禁止重启；copy4_l5、C1主评估保持。

实际IMMA矩阵工作比逻辑多3.703704%，只消除尾部的线性预算约占当前插桩邻域0.380290%，不足以支持原5%线；这是筛选模型，不是严格运行时上界。Q/DQ/Conv/SiLU/Q已融合、边界CHW32保持、无整零输入/输出通道；REG254/alloc256与shared81920同时限制软件2CTA，local sector0，不能由低occupancy断言免费加速。MIO/执行依赖需要更强机制与逐PC证据，现不猜一个最近Tactic或移植失败Plugin。

没有候选构建、正式容量/P95P99对照、完整548val/新AP/全模型份额或采用结论；精度与性能分别判断。原ModelOpt、640/YOLO26x、AP/AP50/逐类/RAW及四路720p H264各15/60检测/72容量/E2E零丢帧1h24h保持未验收，sanitizer/85/921/兼容OPEN。

[当前完整证据、资源和候选排序](../outputs/modelopt_conv1_20261029_v1/reference_evidence_result.md)；[结构化结果](results/modelopt-conv1-reference-evidence-2026-10-29.json)。下一model0原生首层Conv仅提案，复用本轮18Conv/37映射/Profile，仅补匹配目标硬件；按新大步先说明并确认。下方“待sudo/正在采集”均为历史。

## model.1原生取证准备（2026-10-29）

**model.1本大步已获确认，C1主评估；原生参考已通过，待定向硬件取证，尚未选择候选。** 原图提取完整18Conv/7Plugin，恢复当前copy4目标Tactic后全部18Conv实际Tactic/格式/融合匹配，生成/真实目标及完整邻域四组逐字节一致。1782cache只恢复1key，原数学/ModelOpt/640/Builder5保持。18项守卫、19caller与板端85项真实资产预检通过。下一仅1份完整邻域Profile、1份单批map和38指标/SASS，不做容量/完整val、不重跑旧研究；实际sudo-n需密码，唯一新run_evidence.sh，日志自动取回。原生构建/restore/诊断已结束，禁止重启。

无新性能/AP/全模型比例或采用结论。证据支持时最多一个候选；原完整邻域>=5%且四配对快后才完整Builder5/548val原逐类/C1主RAW资源尾延迟、C2容量。四路720p15/60检测/72容量与原E2E零丢帧1h24h仍未验收，sanitizer/85/921/兼容OPEN。

目标为INT8 CHW32的3×3/stride2，逻辑16986931200MAC/B4；DQ/Conv/SiLU/Q已融合，不能凭层名断定额外padding或有可删copy。完整model2含16Conv，旧15Conv夹具不含cv1；原CPU计数失败已保存并修正。

[原生邻域、成本账本与取证准备](../outputs/modelopt_conv1_20261029_v1/preparation.md)；[结构化资格](results/modelopt-conv1-preparation-2026-10-29.json)。下方旧“下一model1仅提案”均为历史。

**数据保留规则（2026-10-29）：已按用户明确要求清理本机历史张量与缓存约63.85 GiB。实验过程、代码、命令、参数、日志、指标、结论及模型/当前工作资产保留，新实验精度与性能门槛不变。旧FROZEN/READY记录是清理前的历史状态，不再作为全量原始数据仍在盘的证明；已删除路径见[实验索引与清理回执](reports/experiment-records-and-retention-2026-10-29.md)。**

## model.3地址预计算收尾：停止此分支（2026-10-29）

**本轮已全部完成：地址预计算候选不采用、不晋级完整模型，停止本空间staging/预计算分支，保留copy4_l5，C1主评估。** 三版原生数值相等，但新候选相对原生四配对全部更慢，原≥5%均值及四配对门槛失败。12C1/2独立Profile/2新硬件全16子采集退出0，165local/112hardware raw三方summary逐字节一致；新36映射/14单批replay/38指标/4472行SASS闭合。旧原生/慢Plugin硬件为历史匹配机制证据，未重采、不与当前formal拼时间/资源。

当前没有新完整Engine、548val/逐类AP、全模型MAC份额、完整FPS或C2结果；原数值与性能分判，原权重/尺度/敏感FP16/640和原精度/RAW线不放宽。旧286资格、1544上一轮、7334父及27core保持，所有本批入口禁止重启，无待GPU/认证/补采。四路720p15/60检测/72容量和原E2E零丢帧1h24h仍未验收，sanitizer/85/921/兼容OPEN。下方待认证/运行中是历史。

[图/Kernel/地址与实测校正](../outputs/modelopt_conv3_address_20261029_v1/hardware_result.md)。当前17Conv原生实现与数学保持，实际新IMMA8294400/HMMA0、33973862400MAC/B4。metadata移出MMA循环减少共享读取，但总动态工作和依赖仍高于历史匹配原生；不继续改tile/cache/stage/barrier。model.1下一位置来自当前父图/Inspector/Profile，缺少实际硬件，不从名称推断padding或收益。


## model.3地址预计算：账本与原生资格通过（2026-10-29）

**本轮按确认已完成成本账本和唯一预计算候选的原生资格，C1主评估；正式三版同轮对照待终端sudo。** 新study `outputs/modelopt_conv3_address_20261029_v1`。生成/真实S32/I8及三版完整18Conv输出逐值一致，17原Conv实际实现保持；旧1148cache值不变、新增0key。仅空间metadata/地址循环外预计算，cache/tile/stage/barrier/MMA/quant保持。实际229reg、local0、同81280B shared/API2CTA；已识别metadata LDS移出重复MMA循环，不作为动态效率结论。

27项工具检查、18caller闭包、两个真实入口各89资产预检通过，无measurement；实际sudo-n需密码。唯一新run_local.sh采三版各四轮C1（共12）、原生/新候选2Profile、新候选map+38指标/SASS共2报告；旧硬件按身份作历史证据复用，不重采、不拼当前formal。原≥5%及四配对必须相对原生参考，才完整Builder5/548val原逐类/C1主RAW资源尾延迟/C2容量；仅快于旧慢Plugin不通过。尚无新性能/完整AP/采用。旧copy4保持，原640/量化/四路720p15/60检测/72容量和原E2E零丢帧1h24h、85/921/兼容/sanitizer缺项保持。下方“下一未确认”是历史。

[逐warp地址与SASS链账本](../outputs/modelopt_conv3_address_20261029_v1/preparation.md)。CopyPlan11源offset与FragmentPlan12个10bit base保存不变几何，padding单列；921600片段lane/tap及268160复制片地址相等。原生7节点已融合，实际17Conv/QDQ/权重尺度不改，不是无依据删除量化边界。


## model.3空间复用完整收尾：候选不晋级（2026-10-29）

**本轮空间复用候选不采用、不晋级完整模型，继续保留copy4_l5，C1主评估。** 原生INT32/INT8及完整18Conv生成/真实数值通过，其余17Conv实际实现保持，但完整邻域四组配对全部更慢，原≥5%门槛失败。8C1/2独立Profile/4硬件报告全部完成，121local/213hardware raw三方逐字节审计一致，72映射Kernel/28次单批重放/76实际指标与完整SASS通过。原482资格/1准备JSON/6新源码、旧7334/779及27core保持；所有本批入口禁止重启。

本次没有新完整Engine、548val、逐类AP、完整模型FPS或C2结果，不把原父AP移给候选；权重/尺度/敏感FP16/额外矩阵MAC保持。sanitizer实际不可用不是通过，85/921/兼容仍OPEN；四路720p H264各15、60检测/72容量及原E2E零丢帧1h24h目标未验收。下方待认证/正在采集条目均为历史。

[完整邻域结果](../outputs/modelopt_conv3_reuse_20261029_v1/local_result.md)、[图到Kernel与实测账本](../outputs/modelopt_conv3_reuse_20261029_v1/hardware_result.md)。原7节点已融合，候选通过V3替换这一完整融合区；Reformat12→12，实际两版36Kernel，未减少卷积工作。空间唯一像素逻辑预算没有直接变为L2流量收益。


## model.3空间重用候选原生资格通过（2026-10-29）

**本轮已获确认并完成独立原生资格，C1主评估；正式性能和新NCU待终端sudo认证。** 新study `outputs/modelopt_conv3_reuse_20261029_v1`，父copy4_l5保持。唯一空间去重staging候选已实际实现CUDA/V3：完整原18Conv生成/真实逐字节一致，其余17Conv实际Tactic/格式/融合保持，1145旧cache不改/新增3key；不是重跑旧最近Tactic或全局参数搜索。26项协议检查及两真实入口各89资产预检通过。

仅在原完整邻域≥5%均值且四配对都快后才完整Builder5/548val原逐类线与C1主RAW/资源/尾延迟、C2对照。当前没有新完整Engine/AP/FPS/采纳；旧已完成入口禁止重启。实际sudo-n需密码，唯一新入口本study的run_local.sh，8C1/2Profile/两目标38指标和SASS，日志自动取回。原四路720p H264各15FPS、60/72容量及原E2E零丢帧1h24h、85/921/兼容OPEN保持。下方“下一model3未确认”均为历史。

当前父图提取的1Conv/18Conv与旧图byteexact，逐层签名匹配后复用旧Inspector/SASS/NCU和历史真实夹具。TensorRT已融合Conv/SiLU/Q，暂无可直接删除的必要QDQ；本候选深入Kernel。保留128×128输出tile、IMMA工作量和CHW32，C32空间去重、48B共享行/XOR、双A缓冲/4份K32权重。bank模型不是实际效率证明，详见[机制账本](../outputs/modelopt_conv3_reuse_20261029_v1/preparation.md)。


## 四处C48 copy正式收尾：C1采用新研究参照（2026-10-29）

**本轮16轮完整模型B4/C1C2、2独立Profile全部结束，273raw三方审计一致，C1通过原采用线。** 四组吞吐配对均改善，RAW/GPU P95/P99均降低，RSS基本持平；平均板W略高的观察保留。精度548val全过原门槛，有效INT8/FP16比例保持；模型、640、权重尺度和敏感FP16未改。当前选copy4_l5/Engine50a03…作后续C1研究参照，原P3/失败结果保留，无部署替换。

全部同轮FPS、Mean/P95/P99、温功频率min/mean/max/窗口、RSS/HWM和独立Profile账本见[完整结果](../outputs/modelopt_fp16_family_20261029_v1/full_result.md)。C2单列容量/内存/尾延迟代价，不覆盖C1选择。完整6处邻域外Tactic及融合/布局变化保留，不能把整体收益唯一归因copy。原始273文件、6400批/25600图、0RAW失败/0Event错误和实际context格式已核验，85/921/兼容仍OPEN，不宣称显著性、高效率/极限/无节流或长期稳定。

当前仍低于60必要模型容量，更不代替四路720p H264各15FPS、72优秀容量及原E2E/零丢帧/1h24h验收。下一仅提案model.3空间重用/流水线研究，先说明产物与正确结果并确认；没有新图/Kernel/GPU。本批所有run_full/native/局部/映射入口禁止重启，以下待认证/运行中为历史。


## 四处C48 copy完整val通过，待正式整模型对照（2026-10-29）

独立Builder5与两版548val/C1C2输入smoke已全部完成，候选通过全部原AP/AP50/逐类线，原P3控制输出复现冻结结果。原96.9864192GMAC与有效INT8/FP16比例保持；候选不是靠增加FP16计算通过。完整构建存在6处邻域外Tactic变化，全部签名保留，不能把完整收益唯一归因四个copy。完整新性能尚未采集、原P3保留；C1主评估、C2容量对照。

9工具检查、43运行闭包、46host绑定与板端73真实资产预检通过；实际sudo-n需密码。唯一入口新study的run_full.sh：16轮B4C1/C2和2独立Profile，无新NCU，不重做局部、构建、val。身份、逐类AP、编译变化与唯一入口见[完整质量报告](../outputs/modelopt_fp16_family_20261029_v1/full_quality.md)。下方正在完整构建/待局部认证均为历史，旧入口和本轮native/局部不可重启。


## 四处C48 copy局部通过，完整模型验证进行中（2026-10-29）

**本轮原8C1/2独立Profile全部结束、121raw三方审计一致，原完整15Conv晋级门槛通过。** 四组配对均更快，保留完整范围与原≥5%均值线。数值逐字节、15Conv Tactic/格式、原生融合与其他29实际Kernel签名保持；正式时延和温功频率/RSS/HWM、独立Profile逐点归因见[本轮局部报告](../outputs/modelopt_fp16_family_20261029_v1/local_result.md)。不能把局部提升当作完整模型FPS。

完整Builder5已在原局部门槛通过后独立启动，候选完整图只有4bitcopy Plugin/8条输入边改写，原Conv/MatMul节点与权重尺度全部byteexact，外部IO与640保持。原P3保留、两版当前验证均同序预载5库；复用原RAW二进制/27core，548val与C1C2输入smoke结束并按原精度线审计后才准备整模型对照。当前没有新完整AP/FPS或采用结论，所有历史85/921/兼容OPEN。新study`modelopt_fp16_family_20261029_v1`，原单点1467与采集前215资格不变；本批run_local/native/映射不重启。下方等待局部sudo为历史。


## 四处C48布局copy已确认推进（2026-10-29）

**当前是独立四处规则实验，原单点终态保留；已完成原生资格，待交互sudo启动正式采集。** 新study `outputs/modelopt_fp16_family_20261029_v1`。生成/真实完整15Conv各39,321,600B逐字节一致，全部15Conv Tactic/格式与6native kgen保持；旧1713cache值不变、新增3key。RF10→6、Plugin2→6、NoOp6→8，实际33→33Kernel；四处准确Plugin函数/几何与其余29个实际Kernel签名已核准。复用同一原copy库/机器码及旧硬件机制证据，没有四份新NCU或新完整Engine/AP/FPS。

23检查、16caller、45host/36stage SHA与板端真实入口74资产通过。唯一入口为新study的`run_local.sh`；仅8轮完整15Conv C1与2独立Profile，完整日志自动取回，当前实际sudo-n需密码。原≥5%且四配对快后才完整Builder5/548val/原逐类线及C1主RAW尾延迟RSS资源、C2容量对照。保持C48 HWC16/HWC8物理同序但描述不同、数值和性能分别判定。原P3、640、量化/精度/RAW线、四路720p15/60检测/72容量与原E2E稳定性目标保持；85/921/兼容OPEN。

完整采集前身份、图/实际路径与硬件证据边界见[本轮准备](../outputs/modelopt_fp16_family_20261029_v1/preparation.md)。下方“下一四处仅提案未启动”以及旧批运行/待认证条目是历史；所有旧单点入口禁止重启。


## FP16布局copy完整结论（2026-10-29）

本轮已全部结束：8轮完整15Conv C1、2独立Profile和4份合格硬件报告，121local/214hardware原始文件经板端、主机独立及wrapper主机三方审计，两个summary各自逐字节一致。两映射66Kernel、两目标各35指标、28次application replay和完整720/64行CSV SASS通过。初次误采的另一层同名copy及105失败raw保留，不参与正确目标对照；共15个实际子采集退出0，其中14份合格逻辑采集和1份被身份审计拒绝的报告。

**候选不晋级，原P3完整模型保留，C1主评估/C2容量对照。** 完整邻域四对均快但均值未达原≥5%门槛；纯copy位型与完整15Conv生成/真实结果一致，没有精度失败证据，性能资格独立判定。未构建完整候选Engine，不运行548val/AP或完整C1C2，不把原P3 AP或局部速度填给候选。最终四路720p H.264各15FPS、60检测/72优秀容量和原E2E/零丢帧/1h24h目标仍未验收。

完整新JSON：[本轮终态](results/modelopt-fp16-layout-performance-2026-10-29.json)。原LOCAL_RESULT_FROZEN是较早局部快照，其中“hardware pending”保留为当时状态；现在硬件已完成，无待sudo/待续采，本批所有入口禁止重启。原准备933文件/1JSON/5源码、READY和原失败均不修改，修复使用独立副本。下方待认证/进行中条目都是历史。

实际Profile39/38层与各自原生资格逐字节相同：15Conv Tactic/格式、6个native kgen Tactic保持；RF10→9、Plugin2→3、NoOp6→5，实际两版仍各33Kernel。局部reference HWC16与候选HWC8在C48字节顺序相同，fullP3是HWC8，描述差异保留；没有将格式元数据差异藏在“完全相同”中。原必要有效字节/算法MAC没有减少，收益机制是替换同精度Kernel的通用索引/shared中转。完整同轮数字和资源见[性能报告](performance-optimization.md#fp16布局copy完整结论2026-10-29)。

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

当前局部结论已封存，硬件解释尚待补采；不是已完成两版动态硬件验收。原完整模型/640/ModelOpt尺度和敏感FP16/精度门槛、最终四路720p各15FPS与60检测/72优秀容量目标保持。完整同轮数据及资源见[局部结果JSON](results/modelopt-fp16-layout-local-performance-2026-10-29.json)，下方准备/待首次认证均为保留历史，本批run_local/native入口禁止重启。

实际Profile两版分别39/38层，与各自原生资格Inspector逐字节相同；15Conv Tactic/格式和6个原生kgen Tactic保持。RF10→9/Plugin2→3/NoOp6→5，原33-kernel映射与候选资格33-kernel映射均保留，不能由NoOp计数推导Kernel减少。原局部HWC16、候选HWC8在C48物理顺序等价，原P3完整模型HWC8，描述差异未隐藏。TensorRT不能免费消除生产者和原生SiLU/Add消费者间的排列需求；本轮是局部Kernel专用化，不是删除必要Q/DQ或降低精度。

### 采集故障与最小修复

首份参考mapping正确取得33个实际Kernel，但参考指标报告落在`model.2.m.0.m.1.cv2`，目标应是`model.2.m.1.m.0.cv2`。两处函数名相同；旧正则`m.1.*m.0`在长层名的不同重复片段中匹配了错误顺序。严格函数+层身份审计正确拦截后停止，候选未启动；不能把错误层指标迁移为本目标硬件结论。原105份失败记录、执行日志和二进制报告封存，原始caller/plan不改。

独立`counter_repair_v1`将筛选改为TensorRT domain中的锚定完整首段`model.2.m.1.m.0.cv2.conv.weight`，在真实33条mapping中唯一命中。另发现继承自卷积的SASS校验误要求IMMA；copy检查改为真实LDG/STG、不得含Tensor Core计算，并保持精确函数、完整CSV/连续PC、35项payload、重放输出、资源、身份全部严格检查。修复在原文件的独立副本上，CUDA源码/生产库/Engine未改；旧22项准备测试未覆盖这两个实际copy问题，不能据旧通过报告宣称已覆盖。

17项新增回归使用真实33条mapping、错误同名层、已有报告720行copy SASS，以及带来源的候选生产库静态SASS测试夹具；反例覆盖错误层/函数、缺范围/指令、PC缺口等。候选夹具仅是CPU解析测试，不冒充候选实际NCU。板端真实补采入口107资产、无推理/无sudo预检通过。复用有效参考mapping和已成功的设备query；只补正确参考35指标/SASS、候选mapping及候选35指标/SASS共3份报告。首正确参考身份/全部payload/重放/SASS/资源通过后才运行候选。不重复8轮/2Profile/构建/数值，不继续完整Engine或val。

唯一补采入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_layout_20261029_v1/run_counter_repaired.sh`。工具实际sudo检查要求密码，需原交互终端认证；日志自动取回，助手读取。没有重新确认实验方案的要求，也不扩大为新优化实验。参考[NVIDIA NVTX过滤规则](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#nvtx-filtering)。



## FP16 CHW32→HWC8布局copy准备（2026-10-29）

本新大步已获确认，按C1主评估推进；原P3仍为完整模型参照。当前只完成独立候选的原生资格与正式采集准备，尚无正式收益、当前NCU或完整模型AP。完整证据见[准备JSON](results/modelopt-fp16-layout-preparation-2026-10-29.json)，目录`outputs/modelopt_fp16_layout_20261029_v1/`。以下旧m5“下一步待确认”均是历史。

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



## model.5复用取舍完整结论（2026-10-29）

10-28启动的单因素实验已完成并自动取回。候选未通过原局部晋级门槛，保留原P3完整Engine；C1继续作为主要评估配置，C2单列容量对照。目标及完整18Conv生成/真实四组输出逐字节一致，精度资格与性能资格分别判断。本轮没有新完整Engine、548val/AP或全模型C1/C2数据。

8轮完整邻域、2份独立Profile及4份硬件报告均完成，14个逻辑采集退出0；121份local和213份hardware原始文件经主机独立审计，local/counter两份summary各自与板端及wrapper主机审计逐字节一致。两份映射72个Kernel、两个目标各38指标、28次application replay及完整CSV SASS均通过。10-29实时SSH认证已过期，当前板端活动无法再核；本批所有结束/退出码/审计文件已取回，不因连接失效重跑或请求本轮认证。

原Builder5配方、YOLO26x640、混合精度权重/尺度/敏感FP16、原AP0.5pp/AP501pp/逐类2pp与RAW0.01ms保持。有效INT8/FP16计算占比未改；局部IMMA实际工作量另行核对，不冒充新完整模型MAC验收。四路本地720p H.264各15FPS、总检测60FPS/优秀容量72FPS及原E2E/零丢帧/1h24h目标仍未验收。

### 干预与隔离

完整邻域为m4cv2生产者+m5目标+完整m6消费者共18Conv，从原m4Concat-Q到原m6cv2-Q，不新增Q边界。实际37层仅目标TacticName/Value两字段改变，1704个cache key仅改0x267c…；其余17Conv、12Reformat、6kgen、1NoOp、全部格式/融合保持。原邻域Engine SHA83a20494…，候选9e646511…；单目标分别671d68d0…/8dd47a5f…，完整身份和四组输出SHA见公开JSON。

唯一候选128×256×64/stage4/2×4warps→256×128×64/stage4/4×2warps，两者都是3×3专用、8warp。选择依据是验证权重与输入复用的交换，不是最近Tactic或低Occupancy搜索：减少权重重取同时增加输入重取，未预设收益。Builder5、stronglyTyped/noTF32、tiling0、workspace2048MiB、avgTiming8/aux0固定用于隔离；原生表排名与内部cost不是正式性能结论。

目标m5是INT8 CHW32[4,768,80,80]→[4,768,40,40]，3×3/stride2/pad1。实际grid/IMMA验证几何账本，输入/权重复用交换没有减少必要计算；原native融合和全部Q/DQ边界保持。当前证据能否定这个候选，不能证明原版达到硬件极限。完整正式/Profile/NCU及温功频率见[性能报告](performance-optimization.md#model5复用取舍完整结论2026-10-29)与[Kernel报告](reports/cuda-kernel-performance-analysis.md)。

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


## model.3完整结论与C1主评估修订（2026-10-28）

本轮一个候选已全部结束，不晋级完整Engine，保留原P3。原生四组生成/真实输出逐字节一致；完整邻域虽四配对都快，但未达原5%门槛。精度资格与性能资格分开判断，没有新548val/AP、完整模型测速或部署替换。8轮/2Profile/4硬件报告的121+213份原始文件、72映射Kernel/28重放/76指标全部两端独立审计，host与board summary逐字节一致，14逻辑采集退出0，无活动GPU。本批所有入口禁止重启。

按用户最新要求，后续以C1为主要评估配置，C2保留容量对照。既有P3完整Engine身份、历史C2采用范围和“P3相对m1的C1收益未建立”结果保持；当前改变的是后续评估优先级，独立运行策略JSON记录原因。本轮局部/硬件本来就是C1，无需重复采样。原始权重、尺度、敏感FP16、640、AP0.5pp/AP501pp/逐类2pp和RAW0.01ms保护不变；最终四路720p各15、60/72与原延迟/零丢帧/1h24h目标未验收。

### 计算图、格式与优化机制

独立邻域18Conv=m2 cv2生产者+m3目标+完整m4消费者，原节点/初始化值逐字节抽取，输入INT8 CHW32[4,384,160,160]、输出m4原Q [4,768,80,80]。m3本身输出[4,384,80,80]；不能因m4首层Q通过Split/Concat传播而人为新增Q切边。原生生成/真实目标及完整邻域四组byteexact，目标reference还与旧m3输出SHA相同。

同128×128×64/stage4/2×2warps的generic→t1r3s3切换：1145个cache key仅改0xf039…一项，实际39层仅m3的TacticName/Value两字段，其余17Conv及12RF/6kgen/3NoOp和格式/融合保持。m3输入DQ、weightQ/DQ、bias、SiLU、outputQ已经原生融合，前后均CHW32，无可直接删除的目标布局转换；本轮没有修改精度边界或减少必要卷积。

真实SASS和动态整数指令支持专用寻址的简化，但实际grid/IMMA/读写量/寄存器和共享资源保持。空间采样存在重叠，CTA内理想去重账本只是可能的后续算法空间，不等于TensorRT漏掉一个免费图优化；改变staging/fragment布局需付出同步和资源代价。Tensor管线活跃与各类stall同时存在，没有唯一计算/访存瓶颈证明。

完整同轮计时、Profile、硬件数据及温功频率分别记录在[性能报告](performance-optimization.md#model3完整结论与c1主评估修订2026-10-28)和[Kernel报告](reports/cuda-kernel-performance-analysis.md)。全部源/失败和资格保留，无新全模型AP/MAC精度比例验收；原始图与敏感FP16不变。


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


**10-28当前model.2 cv2实验全部结束，不采用备选Tactic，保留原P3完整模型参照。** 原生生成/真实四组byteexact通过；完整17Conv邻域原筛选失败，故无新完整Engine/548val/AP/C1C2。8轮/2Profile及4硬件报告、70映射action/28重放/76指标已两端独立审计。真实grid/IMMA排除额外padding计算，更多读取与shared服务量没有换来驻留收益，不能由occupancy或单个stall改善推断加速。五主文档和双报告已维护；全部本批入口禁止重启，当前无GPU任务。见[最终结果与完整资源](performance-optimization.md#model2-cv2完整结论与下一步2026-10-28)。下一新大步仅建议model.3 3×3/stride2研究，待确认；四路60/72仍未验收。

**10-28当前model.2 cv2局部筛选已失败，保留原P3完整模型参照。** 8轮/2Profile和121项原始文件两端审计一致，四组候选均慢，不触发完整Engine/548val/C1C2。参考两份硬件报告已成功采到；源码校验因CLI长函数名自动换行误判，已用同report CPU CSV导出恢复，原严格解析器不改，参考38指标/13重放/资源全过。只剩候选2份报告，需运行独立续采入口；旧run_local勿重启。详见[本轮局部结果与续采](performance-optimization.md#model2-cv2局部负结果与硬件续采2026-10-28)。没有新完整AP或FPS、没有精度放宽、没有视频验收。

**10-28当前：model.2 cv2 Tensor Core单因素研究已确认，局部原生资格完成，待正式采集认证。** 目标INT8 1×1 Conv+SiLU+Q，CHW32[4,384,160,160]。输入DQ/权重量化/Conv/SiLU/Q已融合；原生表33个有效CHW32 Tactic，仅选择第二名256×64×64/4×1替换原128×128×64/2×2，stage4与四warp保持。完整17Conv邻域运行期41层只有目标TacticName/Value变化；595 cache key只变1个，四组生成/真实目标及邻域输出byteexact。无图/QDQ/权重/尺度/精度回退改变，无新完整Engine或AP/性能结论；原P3参照保持。详见[账本、选择依据与边界](performance-optimization.md#model2-cv2-tensor-core研究准备2026-10-28)与[硬件方法](reports/cuda-kernel-performance-analysis.md#model2-cv2-tensor-core证据计划2026-10-28)。下方“下一步待确认”为旧P3快照。

**10-28当前终态：P3完整实验已结束，保留P3候选为后续Batch4/Context2模型优化参照。** 原548val/全部原精度线、16轮B4C1/C2和2Profile、273项正式原始清单已两端独立审计，18进程退出0。所有本批入口勿重启，无剩余GPU/采集任务；完整数据及温功频率见[正式结果](performance-optimization.md#p3整模型正式结果与取舍2026-10-28)和[JSON](results/modelopt-p3-performance-2026-10-28.json)。下一大步仅建议model.2 cv2 Tensor Core效率研究，待确认；四路60/72与视频验收仍未完成。

InputPacking16B线程映射已完成实际硬件与完整邻域实验，候选不采用。实际store sector减半、load request翻倍、动态warp指令接近翻倍；消费Conv Tactic保持但Plugin成本增加，不能用更少sector或更高SM利用率推导净加速。全图仍只改输入Plugin version1→2，1191节点/weights/scales/IO/有效MAC保持；没有新完整Engine/AP，继续原m.1和v1输入packing参照。见[本轮实测与分账](performance-optimization.md#16b映射正式结果拒绝候选保留原输入packing)及[独立Kernel报告](reports/cuda-kernel-performance-analysis.md#inputpacking16b前后动态证据与负结果2026-10-28)。

m.1完整模型运行期Inspector/独立Profile与质量性能均已核对：保留m.1为后续Batch4/Context2模型优化参照。原图1191节点、权重/尺度/ConvMatMul/IO及有效INT8/FP16 MAC90.583635%/9.131294%保持；RF125→122、kgen105→104。七个所选Conv Tactic保持，但块外11Tactic/20签名变化及父生产层、其余模块成本均单独记账，不能用局部或删层数推导Engine净收益。 见[本轮正式结论](performance-optimization.md#m1整模型正式结果与取舍2026-10-28)。

此前m.0 Concat完整模型的运行期Inspector与独立Profile已核对，候选e568f196…通过完整val与同轮C1/C2检查，保留为后续Batch4/Context2模型优化参照。RF129→125，七个所选Conv Tactic保持，但部分Conv成本上升、块外12Tactic/22签名改变，均纳入完整邻域与模型分账。有效INT8/FP16 MAC90.583635%/9.131294%保持，未知/混合0.285071%，无新增零MAC。见[完整模型结果与剩余前三处](performance-optimization.md#10-28完整模型正式结果与采用决定)、[实际运行期完整Reformat与上下游](../outputs/modelopt_concat_20261027_v1/full_analysis_review/runtime_neighborhoods.json)及[硬件证据](results/modelopt-concat-hardware-2026-10-28.json)。

纯Q/Concat移动已被TensorRT规范化成相同工作，未为其重复测速；实际单因素Plugin保留原残差算术、cv2 SiLU/Q融合和原尺度，只合并m.0双分支量化/拼接存储。m.1与m.0尺度不同，不可直接复用；同格式字符串不证明stride/offset相同。高活跃warps、SASS向量指令与低寄存器都不能单独证明高效率，完整硬件方法与不可用项已记录，当前未达到极限的结论也未被建立。

输入量化/packing实验已完成：保持YOLO26x/640、原B学习值/尺度，仅改输入边界，Engine SHA ca0d49b40c3331342fbcd06b7ba31f95d13f446be9a0d92d28c1339f26d75b9c。完整val原门槛通过，实际INT8/FP16有效MAC90.583635%/9.131294%保持，16轮/2份Profile已审计；决定限定Batch4/Context2保留为后续模型优化参照，Context1收益未确立。精确输入→首层Conv→下一Conv前邻域与块外Tactic变化分别记账，不由Reformat计数或局部收益推断整体，见[本轮正式结果](results/modelopt-input-pack-performance-2026-10-27.json)。

固定形状寻址完整实验已结束：version3将48×160×160 CHW32地址特化，保留原数值算术和尺度。局部逐值参考及预定性能筛选通过，新Builder5 Engine的548张val全部原质量线通过；正式16轮/2份Profile已独立审计，决定不采用为Engine优化基线。Reformat与块外Tactic分别核对，不以节点数、静态指令或低occupancy代替整Engine收益。详见[本轮结果](performance-optimization.md#固定形状残差寻址2026-10-27)。

本文件按同一份权重的部署过程展开：**best.pt → 融合后的 PyTorch 推理路径 → FP32 ONNX → TensorRT FP32 → TensorRT 混合 FP16**。每一步回答：为什么做、模型里有什么、改变了什么、怎样验证、当前结论和下一步。

**当前系统目标已于2026-10-26改为四路各15 FPS、总≥60 FPS、优秀容量≥72 FPS**，视频1280×720/H.264、模型640×640及全部精度线保持，见[当前标准](results/four-stream-targets-2026-10-26.json)。先保留YOLO26x及已验收ModelOpt B图/权重/尺度/敏感位置；默认level5保留为对照，当前后续Context2优化参照为已验收m.1 Concat e4ff8c…（含输入packing与m.0融合），父m.0 e568f196…保留；完整终态见顶部，全局64KiB候选不采用。之前基于96 FPS缺口提出的YOLO26l训练评估暂缓，先按新目标复核现有x的优化空间与视频开销，仍不足时再评估小模型并重新验证绝对精度。本次改标准不触发导出、量化、构建或训练。

FP32 和 FP16 Engine 都从同一个 FP32 ONNX 分别构建；先讲 FP32，再用它作为精度降低的对照。模型结构证据采集于 2026-10-21，Engine 与完整质量实验来自 2026-10-19；2026-10-22 完成现有 FP16 Engine 的独立测速与逐层 Profile，没有重新导出或构建模型。

## 阅读顺序与共同边界

原48通道残差布局融合已完成：只替换第一条残差SiLU/DQ/Add/Q为CHW32 Plugin，权重、尺度和原有效MAC不变，不补零；原生子图4915200有效元素逐值一致，完整548张val全部原质量线通过。但16轮同条件对照未带来整Engine容量提升，当前实现不采用。构建/运行期分别对照Inspector，Reformat130→126；块外12处Tactic/20处原生签名也变化，不能把全部数值/性能差唯一归因于Plugin。TensorRT原先已融合SiLU+Add，剩余布局边界连接Cask Conv、Myelin和Q；新Plugin跨过边界但通用标量实现成本较大。离线SASS确认动态整数寻址序列，静态REG19/LOCAL0/SHARED0不证明运行时瓶颈。下一步先固定形状寻址并保持已验证舍入，再做包含布局的隔离邻域对照。见[融合实验](performance-optimization.md#原48通道残差布局融合2026-10-27)。

10-27用户已另行授权现有YOLO26x的完整图/Engine分析及一次实际优化；本轮不换模型、训练或开发视频。当前[离线全图分析](results/modelopt-deep-graph-analysis-2026-10-27.json)及局部补零候选已完成，原生构建/完整val与诊断性能均已完成，补零候选未过AP门槛，不采用，详见文末；原量化敏感度与尺度继续保留。

| 顺序 | 本阶段要回答的问题 | 主要证据与当前状态 |
|---|---|---|
| 1. best.pt | 网络怎样计算？原始对象与实际推理路径有什么区别？ | 真实权重、源码、CPU 前向、逐模块参数/FLOPs；完整 PT 精度参照待补 |
| 2. FP32 ONNX | 导出了哪些算子和检测分支？是否保留 PT 的计算语义？ | ONNX checker、shape、算子/初始化张量和 FLOPs；PT→ONNX 的完整数值/质量验证待补 |
| 3. TensorRT FP32 | TensorRT 怎样实现这张图？后端转换是否改变检测质量？ | 既有构建记录、Inspector、ONNX↔TRT FP32 全量质量对照 |
| 4. TensorRT 混合 FP16 | 哪些张量使用 Half？降低精度是否有效且可接受？ | Inspector、FP32↔FP16 全量质量、同批次性能及 10-22 独立计时/逐层实测 |
| 5. 汇总与下一步 | 哪些结论已经成立？下一个实验如何验证问题？ | 转换对照表、证据目录与优化优先级 |

比较固定 batch=1、640×640、11 类、raw One-to-Many 和外部 class-aware NMS。数值验证尽量复用完全相同的预处理输入张量；部署接口见[附录中的契约](#附录-c部署契约)。同一图片不等于相同输入，像素和插值差异须先排除。

完整精度评测使用 conf=.001、IoU=.7、候选上限 8400；部署回归和速度测试使用 .25/.7/300，两者分别记录。详细 AP/逐类差值集中在[精度文档](accuracy-validation.md)，全部延迟、内存、利用率、温度、实际功耗和频率集中在[性能文档](performance-optimization.md)。本文件解释结构变化和验证关系。

## 1. best.pt

### 1.1 为什么分析

先确定真正使用的权重、检测分支、特征图与计算量，避免把文件名、模型卡或 YAML 配置当成实际执行行为。已有 `model_structure.json` 只用于交叉检查，分析仍从可信 checkpoint 和真实源码出发。

### 1.2 文件与工具

权重为仓库同级 `visdrone-assets/models/yolo26x-visdrone/best.pt`，SHA256 为 `0292dfafe94d08ba9db9cecbef482f1c0dc156e1575284cd2ba6f28547723936`。来源与类别映射见附录；当前权重身份以这个哈希为准。

[analyze_fp16_project.py](../tools/analyze_fp16_project.py) 校验身份后，用 Ultralytics 8.4.163 加载并执行 `.float().eval()`；通过 PyTorch CPU hooks 记录形状，用官方 FlopCounterMode 计数，再检查 `.fuse()` 后的推理对象。分析环境是 Python 3.12.14、PyTorch 2.14.0+cpu、4 线程。CPU 前向用于结构计数，其耗时不能作为 Jetson 性能。

`.pt` 是 checkpoint 格式，文件扩展名本身不规定运行精度；这里明确用 FP32 做结构与融合检查。已有 Python/PyTorch FP32 速度基线属于另一次板端实验。

### 1.3 模型中有什么

Backbone 0–10 逐级下采样：Conv 调整空间/通道，C3k2 通过分支和内部块融合特征，SPPF 串联三次池化，C2PSA 加入注意力。Neck 11–22 做两次 Upsample+Concat 的自顶向下融合，再做两次 stride-2 Conv+Concat 的自底向上融合，输出模块 16/19/22 的三尺度特征。

模块 10 的 C2PSA 以及模块 22 的 C3k2 内部都有 PSA 注意力。三个 Attention 输入均为 [1,384,20,20]，有 400 个空间 token；Q/K/V 投影、两次矩阵乘和 Softmax、位置编码、投影与残差共同完成计算。六次 MatMul 合计 0.552960 GFLOPs，QKV/投影卷积另计，不能把这六次矩阵乘代表整个注意力成本。

```mermaid
flowchart LR
    I["1×3×640×640"] --> B["Backbone 0–10"]
    B --> N["Neck 11–22"]
    N --> P3["16: 384×80×80"]
    N --> P4["19: 768×40×40"]
    N --> P5["22: 768×20×20; includes PSA"]
    P3 --> D["Detect 23: One-to-Many"]
    P4 --> D
    P5 --> D
    D --> O["1×15×8400"]
    O --> M["External class-aware NMS"]
```

下面是**融合推理路径**的参数与 Conv/MatMul 计算量；融合前后的差异在下一小节解释。逐模块表的“输入来自”描述前驱路由，完整输入/输出形状保存在机器可读结果中。

| 分组 | 推理参数 | Conv/MatMul GFLOPs |
|---|---:|---:|
| backbone | 28,823,808 | 111.084134 |
| neck | 23,687,616 | 68.842598 |
| detect | 3,134,829 | 14.046106 |

| 模块 | 类型 | 输入来自 | 推理参数 | Conv/MatMul GFLOPs | 输出 shape |
|---:|---|---|---:|---:|---|
| 0 | Conv | -1 | 2,688 | 0.530842 | [1, 96, 320, 320] |
| 1 | Conv | -1 | 166,080 | 8.493466 | [1, 192, 160, 160] |
| 2 | C3k2 | -1 | 388,416 | 19.818086 | [1, 384, 160, 160] |
| 3 | Conv | -1 | 1,327,488 | 16.986931 | [1, 384, 80, 80] |
| 4 | C3k2 | -1 | 1,550,976 | 19.818086 | [1, 768, 80, 80] |
| 5 | Conv | -1 | 5,309,184 | 16.986931 | [1, 768, 40, 40] |
| 6 | C3k2 | -1 | 5,018,112 | 16.043213 | [1, 768, 40, 40] |
| 7 | Conv | -1 | 5,309,184 | 4.246733 | [1, 768, 20, 20] |
| 8 | C3k2 | -1 | 5,018,112 | 4.010803 | [1, 768, 20, 20] |
| 9 | SPPF | -1 | 1,475,712 | 1.179648 | [1, 768, 20, 20] |
| 10 | C2PSA | -1 | 3,257,856 | 2.969395 | [1, 768, 20, 20] |
| 11 | Upsample | -1 | 0 | 0.000000 | [1, 768, 40, 40] |
| 12 | Concat | [-1, 6] | 0 | 0.000000 | [1, 1536, 40, 40] |
| 13 | C3k2 | -1 | 5,607,936 | 17.930650 | [1, 768, 40, 40] |
| 14 | Upsample | -1 | 0 | 0.000000 | [1, 768, 80, 80] |
| 15 | Concat | [-1, 4] | 0 | 0.000000 | [1, 1536, 80, 80] |
| 16 | C3k2 | -1 | 1,698,048 | 21.705523 | [1, 384, 80, 80] |
| 17 | Conv | -1 | 1,327,488 | 4.246733 | [1, 384, 40, 40] |
| 18 | Concat | [-1, 13] | 0 | 0.000000 | [1, 1152, 40, 40] |
| 19 | C3k2 | -1 | 5,313,024 | 16.986931 | [1, 768, 40, 40] |
| 20 | Conv | -1 | 5,309,184 | 4.246733 | [1, 768, 20, 20] |
| 21 | Concat | [-1, 10] | 0 | 0.000000 | [1, 1536, 20, 20] |
| 22 | C3k2 | -1 | 4,431,936 | 3.726029 | [1, 768, 20, 20] |
| 23 | Detect | [16, 19, 22] | 3,134,829 | 14.046106 | [1,15,8400] + 内部特征字典 |

Detect 的实际对象为 `nc=11`、`reg_max=1`、`DFL=Identity`、`end2end=False`。三尺度空间位置数为 80²+40²+20²=8400，4 个 xywh 通道加 11 个类别分数，形成 decoded 输出 `[1,15,8400]`；后处理在模型外执行。

FLOP 口径为 2 FLOPs/MAC、不含 bias，只统计 Conv 与 bmm/MatMul。激活、BN、Softmax、池化、Resize、Concat、解码和复制未计入，表中零计数不代表没有运行或访存成本。

### 1.4 为推理做了什么处理

| 项目 | 原始 checkpoint 对象 | fuse 后的推理路径 |
|---|---:|---:|
| 参数 | 58,833,978 | 55,646,253 |
| BatchNorm2d 模块 | 178 | 0 |
| Conv/MatMul GFLOPs | 208.018944 | 193.9728384 |
| One-to-One 分支 | 保留且原始 forward 会执行 | 已删除 |
| 实际检测输出 | One-to-Many 解码 | One-to-Many 解码 |

实际源码中，原始 forward 在 one2one 层存在时会执行两套 head，但此 checkpoint 仅选择 one2many 解码；`fuse()` 删除不用的 One-to-One 分支并折叠 Conv-BN。BN 折叠把推理时固定的均值、方差与缩放合并进卷积权重和偏置，省去独立 BN 计算。

YAML 中 `end2end=True`，实际加载对象却是 `Detect.end2end=False`，因此以真实对象和输出为准。Ultralytics PyTorchBackend 默认同样执行 fuse，不能由原始对象的双分支推断旧 Python 测速执行了多余检测头。

**这里的参数减少与计算路径变化已经发生在 PT 推理准备/导出阶段，不能计为 FP16 的优化收益。**

### 1.5 和谁比较，已经验证了什么

融合前后使用同一个零输入张量比较 decoded 输出，`allclose(atol=1e-3, rtol=1e-4)` 通过，最大绝对差 0.01831055、平均绝对差约 0.00005773。allclose 同时使用绝对和相对容差，这不是逐位一致，也不替代真实图片或全量精度验收。

旧结构文件的 24 个顶层模块路由、类型、参数量和形状全部交叉核对一致。PT 融合路径与 ONNX 的独立 Conv/MatMul 计数也相同；此项证明静态计数一致，不代表已证明所有数值输出一致。

### 1.6 发现的问题与下一步

高 Conv/MatMul 计算量候选包括模块 16 C3k2（21.706 GFLOPs）、2/4 C3k2（各 19.818）和 13 C3k2（17.931）；参数最多的是模块 13（5,607,936）。模块 0、2、15 的逻辑 FP32 输出各为 39,321,600 字节。它们是后续 profile 候选，尚不能认定为真实运行瓶颈或峰值内存。

下一项正确性工作：固定融合后的 raw One-to-Many PT 路径，读取与 ONNX 完全相同的真实输入张量，比较原始坐标/类别分数和共享 NMS 后的检测；再用相同图片清单、GT、预处理及评测协议建立完整 PT 质量参照。记录误差分布、逐类 AP、Precision/Recall 和小目标/密集场景；开始前明确验收容差，不用零输入通过代替完整验证。

![逐模块计算量与参数](results/model_modules-2026-10-21.svg)

## 2. FP32 ONNX

### 2.1 为什么导出与分析

把已选定的 PyTorch 推理路径表达为可检查的算子图，作为 ONNX Runtime 参考和两个 TensorRT Engine 的共同输入。先确认导出语义，后面才能区分后端变化与精度变化。

### 2.2 文件与导出配置

- 文件：`models/visdrone-yolo26x.onnx`。
- SHA256：`0fa60b36521d04ca65b6647dcb12c760f0eb0656dd8f891f41ef9cc458122847`。
- [导出契约](../models/visdrone-yolo26x.json)：Ultralytics 8.4.163、opset 17、静态 batch1/640、`dynamic=False`、`simplify=False`、`quantize=32`、`nms=None`。
- 已有导出入口：`tools/export_visdrone.py`；当前复用产物，无需重导出。

### 2.3 图中有什么

| 项目 | 实际结果 |
|---|---|
| 输入 | `images`，FP32 `[1,3,640,640]` |
| 输出 | `output0`，FP32 `[1,15,8400]` |
| 节点 | 630 |
| 初始化张量元素 | 55,646,253，与融合 PT 参数量一致 |
| 初始化张量字节数 | 222,585,012；不是运行内存峰值 |
| Conv/MatMul | 193.9728384 GFLOPs，与融合 PT 相同口径计数一致 |
| 不存在的节点 | BatchNormalization、One-to-One 命名节点、NonMaxSuppression |

| ONNX 算子 | 数量 | 在当前网络中的作用 |
|---|---:|---|
| Conv | 166 | 主干、特征融合、检测头和注意力投影 |
| Sigmoid / Mul | 148 / 153 | SiLU 展开及其他逐元素计算；Mul 不全属于 SiLU |
| Add | 42 | 残差与其他加法 |
| Concat / Split | 32 / 12 | 分支拆分、特征与输出组合 |
| MatMul / Softmax | 6 / 3 | 注意力计算 |
| MaxPool / Resize | 3 / 2 | SPPF 池化与上采样 |
| Reshape / Transpose | 15 / 6 | 张量组织 |
| Constant / Shape / Gather | 34 / 1 / 1 | 常量及形状处理 |
| Div / Slice / Sub | 2 / 2 / 2 | 解码与张量处理 |

C3k2、C2PSA、Detect 是 PyTorch 组合模块，导出后由这些基础算子表达，不能只按 ONNX 节点名称寻找同名完整模块。完整逐节点形状与计算量保存在结构结果目录。

### 2.4 相比 PT 改变了什么

Conv-BN 折叠及无用 One-to-One 分支移除已在上一阶段完成；ONNX 中没有 BN 节点与 one2one 命名节点与之吻合。当前配置没有启用额外 ONNX simplify，不把“已导出”自动表述为新获得的加速。

导出固定 raw One-to-Many。当前 Ultralytics 8.4.163 的 `nms=None` 选择该输出，`nms=False` 会选择可用的 NMS-free head；升级依赖必须重新核对参数语义。图里没有 NMS，仍需要共享的外部后处理。这里保留了与融合 PT 相同的网络计算路径，主要变化是表示和执行后端。

### 2.5 和谁比较，已经验证了什么

ONNX checker 通过，形状推断确认固定 I/O；独立算子公式得到的 Conv/MatMul FLOPs 与 PT 完全一致。ONNX 完整 val/test-dev 质量结果已经建立，并作为 TRT FP32 的参照，见[全量结果](accuracy-validation.md#onnx-fp32-与-fp16-全量结果)。

当前记录尚未补齐融合 PT↔ONNX 在真实图片和完整数据集上的直接数值/精度对照。因此不能把后续 ONNX↔TensorRT 对照通过，反推为 PT→ONNX 已完成全部验收。

### 2.6 发现的问题与下一步

导出图的结构契约已经明确；剩余问题是补齐上一小节的 PT 参考。比较时先确认相同输入、相同检测分支和 raw 输出有限值，再分别检查坐标、类别分数、NMS 临界值变化及最终指标。

下一模型阶段复用同一 ONNX 检查既有 TRT FP32：确认来源哈希、I/O 与质量对照，分析 TensorRT 对这张图采用了哪些实现，不重新进行已完成的导出。

## 3. TensorRT FP32 Engine

### 3.1 为什么先检查 FP32

先用 FP32 构建配置观察 TensorRT 的图优化、算子实现和输出质量，再在相同 ONNX 基础上比较 FP16，便于追溯误差和性能变化。应用语言、预处理及后处理的变化应单独列出。

### 3.2 Engine 身份与已有构建配置

- 板端文件：`/home/zhang/Jetson-VisDrone/outputs/trt_quality_20261019_v2/engine/model.engine`。
- SHA256：`3512fe707a55ef11f918a43f50cf6a41753e2c0c8e8f03e1d52ce8b096d53374`。
- ONNX 来源：与第 2 节相同，哈希一致。
- 构建 profile：`fp32_io_no_tf32`；历史命令使用 `--noTF32 --profilingVerbosity=detailed`，没有 `--fp16`，使用 `--skipInference` 保存 Engine 和层图。
- 历史设备：Orin、计算能力 8.7；CUDA runtime/driver 接口版本均记录为 13020。

本地 `outputs/pipeline_20261019_abcd/engines/fp32/` 保存 `engine.json`、`command.json`、`build.log` 和 `layers.json`；[公开质量记录](results/tensorrt-fp32-quality-2026-10-19.json)也保存身份、配置、Inspector 摘要及结果。Engine 二进制在板端，本机没有 TensorRT；读取历史记录不等于重新验证当前板端兼容性。

### 3.3 Engine 中有什么

固定输入 `images [1,3,640,640]` 与 raw 输出 `output0 [1,15,8400]`，I/O 均为 FP32，外部 NMS 保持不变。Inspector 有 **601 个层条目**、张量格式 Float **1261 次出现**。

层类型包括 CaskConvolution 87、CaskGemmConvolution 65、PointWiseV2 153、NoOp 183、Reformat 83，以及 pooling、gemm、Resize、kgen 等。层记录还包含输入输出形状、格式和部分 tactic 信息；这表示 TensorRT 的执行表示，与 PT 顶层模块和 ONNX 节点不是同一种计数单位。

### 3.4 相比 ONNX 做了什么优化

实际层名能看到注意力投影卷积与残差 Add 的合并，例如 `/model.10/m/m.0/attn/proj/conv/Conv + /model.10/m/m.0/Add`。Inspector 同时记录卷积 tactic、逐元素层及格式转换；这些说明 TensorRT 选择了具体执行实现。

630 个 ONNX 节点变为 601 个 Engine 条目，不能按差值计算 FLOPs 节省或加速比例。BN 已在 PT/ONNX 前处理阶段折叠，不能再次计为 TensorRT 新完成的收益。Float 格式统计和禁用 TF32 是可验证配置；Inspector 未逐层报告所有计算精度，不能由此断言每个融合指令和累加器的精度。

### 3.5 和谁比较，已经验证了什么

与 ONNX 对照的完整 val 548 张、test-dev 1610 张已通过同协议评测。AP50–95 差值为 **+0.000060 / −0.000001 个百分点**，满足本项目明确选择的绝对 AP 差≤0.1 个百分点检查线；这条检查线是工程约定，不是 VisDrone 官方标准。

FP32 每个划分的 8 图 smoke 中，实际输入最大绝对误差为 0。完整指标、输入/源码身份和逐类差值见[精度文档](accuracy-validation.md#onnx-fp32-与-fp16-全量结果)与[FP32 JSON](results/tensorrt-fp32-quality-2026-10-19.json)。通过完整指标检查不等于每个框和分数逐位相同。

已有 Python→C++/TensorRT 的性能实验同时改变后端、调用语言、后处理与内存实现，因此不能把其全部收益归因于 TensorRT 图优化；条件和结果集中在[性能演进](performance-optimization.md#python-起点与-c-部署)。

### 3.6 发现的问题与下一步

当前记录证明后端转换的完整质量差异很小，但没有这些 FP32 层的真实耗时，Reformat/NoOp 数量也不能代替运行成本。不能依据“601 层”就决定改哪一层。

下一阶段与 mixed FP16 比较时保持同一 ONNX、C++/CUDA 预处理、输入和后处理。历史同批次实验中的 C→D 正是这组精度配置对照；需要继续补充独立 Engine 计时及逐层证据，而不是从不同工作负载的历史批次拼接速度提升。

## 4. TensorRT 混合 FP16 Engine

### 4.1 为什么分析现有 FP16

现有Engine已完成构建和全量质量检查，关键基线与一次逐层Profile也已完成。后续ModelOpt首版完成主机CUDA校准、Q/DQ导出与Jetson原生构建，首版val精度失败；条件敏感度研究随后得到两版原生val通过的候选，且同轮纯推理和独立Profile通过审计，完整应用计时仍未通过。后文分别记录这些阶段，不以纯推理收益替代精度或应用验收。具体优化按证据选择，每次改变一个主要因素。

### 4.2 Engine 身份与已有构建配置

- 板端文件：`/home/zhang/Jetson-VisDrone/outputs/trt_fp16_20261019/engine/model.engine`。
- SHA256：`561dc85a3f279875dcf8751236ed4c09bebba2f6b5d860daa54961e7fc07870b`。
- ONNX、历史设备和 trtexec 二进制身份与 FP32 构建记录匹配。
- 构建 profile：`fp16_mixed_fp32_io_no_tf32`；在原配置基础上允许 `--fp16`，固定 `--inputIOFormats=fp32:chw --outputIOFormats=fp32:chw` 并禁用 TF32。

本地证据为 `outputs/pipeline_20261019_abcd/engines/fp16/`，公开身份与质量摘要见[FP16 JSON](results/tensorrt-fp16-quality-2026-10-19.json)。这是允许 FP16 并保留 FP32 路径的混合 Engine；本机只检查已有 Inspector，没有加载或重建 Engine。

### 4.3 Engine 中有什么

输入与完整输出仍为 FP32 `[1,3,640,640]` 和 `[1,15,8400]`，内部有 Half 与 Float 张量。Inspector 的 **334 个条目**中，Half 格式出现 **676 次**，Float **51 次**；这是输入/输出描述中的出现次数，不能当成独立张量数、层精度比例或内存总量。

| Inspector 类型 | TRT FP32 条目 | mixed FP16 条目 |
|---|---:|---:|
| CaskConvolution | 87 | 88 |
| CaskGemmConvolution | 65 | 38 |
| CaskJitConv | 0 | 26 |
| PointWiseV2 | 153 | 41 |
| Reformat | 83 | 68 |
| NoOp | 183 | 47 |
| CaskPooling | 3 | 3 |
| kgen | 15 | 12 |
| gemm | 6 | 6 |
| Resize | 2 | 2 |
| Constant | 3 | 3 |
| Shuffle | 1 | 0 |
| 合计 | 601 | 334 |

保存的 Inspector 对名为 `output0` 的层输出还记录了 `[1,11,8400]` 和 `[1,4,8400]` 两个片段，这是优化后 Concat 输出别名的表示。它们不是两个新的完整输出绑定。后续工具从实际运行日志再次检查 `output0 1x15x8400`，区分层图描述与运行时接口。

### 4.4 相比 FP32 改变了什么

第一层实际记录显示：FP32 输入先经 Reformat 变为 Half，再进入 Half 卷积；更深层可看到 Conv+SiLU、卷积+残差和部分并行分支的合并。注意力可见 gemm 与降低后的 Softmax kernel，Concat 等也可能通过别名或融合避免独立移动。

降低精度会改变可用 tactic、融合和格式布局，因此本阶段的 601→334 不是单纯“每层换成一半位宽”。网络表达的 Conv/MatMul 计算任务沿用同一 ONNX，不能把 FP16 写成 FLOPs 自动减半；Engine 文件大小、共享内存峰值和耗时也必须实测。

Half/Float 描述不能证明每个累加器或融合指令都是半精度。68 个 Reformat 的真实时间已在 10-22 独立 Profile 中汇总；卷积实现合计耗时更高。具体时间和资源见性能文档，实际拷贝与 kernel 时间线仍未取得，不能仅由格式转换数量推断瓶颈。

### 4.5 和谁比较，已经验证了什么

与 TRT FP32 完整质量对照已经通过：val/test-dev 的 AP50–95 变化分别为 **−0.004436 / −0.005084 个百分点**，在同一项目检查线内。逐类 AP/AR、AP50 与 AP75 仍有变化，不能概括为所有指标完全不变；原生 PT 的全量精度参照尚未完成。

同批次 C++/TensorRT FP32/CUDA 与 mixed FP16/CUDA 性能对照也已完成。正式延迟、长尾、资源监控、温度/功耗/频率和测试限制统一见[四阶段性能对照](performance-optimization.md#加入-mixed-fp16-的同批次四阶段2026-10-19)。旧 FP16 质量 JSON 中的 `performance_pending` 是当时状态，后续测速以独立性能结果为准，保留原 JSON。

应用里的 CUDA-event 推理区间与 10-22 独立 trtexec/逐层 Profile 均已测。新批次复用同一 accepted Engine，固定真实输入与 FP32 I/O；三轮正式计时、独立逐层实测、资源和进程 RSS 已通过审计，并保留 Engine/context 的分配日志。独立微基准与应用请求边界不同，不能拼接计算一次新的优化收益；长时稳定性仍待验证。

### 4.6 发现的问题与下一步

10-22 的[独立实测](performance-optimization.md#fp16-独立测速与逐层结果2026-10-22)补齐了此前缺失的证据：

1. 三轮正式计时与一次独立逐层 Profile 通过，现有 Engine/输入/质量 gate 身份一致；监控、进程 RSS 和测量边界完整。
2. 卷积家族是主要时间来源；模块归属中 model.2 C3k2 居首，其次是 model.16 C3k2，再到 model.23 Detect。单个融合层以 model.5、model.3 的 Conv+SiLU 最突出，说明模块整体排名与单层排名需要分开。
3. 334 个 Profile 条目均能匹配 Inspector，但 12 个 kgen 条目缺少可直接还原的 PT 模块归属，保留为 unattributed；不将其随意归给某个注意力模块。
4. 当前范围已足以提出首版 INT8 PTQ 对照。先核对实际量化支持并冻结校准与对照条件，不以完整 Nsight、全部 Reformat 消除或所有 FP16 优化为前置要求；量化敏感性另按输出误差与质量分析。

原始目录为 `outputs/fp16_profile_20261022_142237_depsfix/measurement/`，已生成 `PROFILE_COMPLETE.txt`；副本独立审计重算结果与原文件一致。首次导入失败的旧批次单独保留。新性能证据不替代原生 PT 全量质量参照。

2026-10-23 用户明确下一路线采用 NVIDIA ModelOpt，并以 Jetson 结果为主。首选主机 RTX 2070 SUPER 的隔离工具环境对同一 accepted FP32 ONNX 做 ModelOpt CUDA 校准和显式 Q/DQ 导出，再由 Jetson 原生 TensorRT 构建与验证；维持 raw O2M 与初版 FP32 I/O，是为了隔离量化这一主要因素。离线校准不要求在目标 GPU 上执行，但张量、图变换和数值误差须核对。首版关闭 Autotune，后续如需基于速度选布局，使用目标 Orin 的计时另留候选。不能用旧 ORT 的 MinMax/仅 Conv 图代表 ModelOpt，也不把耗时层当作量化敏感层。版本、范围、Entropy、256 图及 FP16/FP32 路径的理由见[参数记录](performance-optimization.md#modelopt-路线与参数选择2026-10-23)，ModelOpt 256 图 CUDA 校准与 Jetson 原生 Engine 已完成：Q/DQ 图为 1358 节点，含 363 个 Q 和 363 个 DQ；166 组 Conv 权重检查为按输出通道的有符号 INT8。Orin Inspector 有 169 个含 INT8 计算格式的条目（165 CaskConvolution、1 CaskJitConv、3 gemm），不是所有融合指令或累加器均已证明为 INT8。四图输入均与冻结参照 max_abs=0，输出形状和有限性通过；完整 val AP 已从 FP16 的28.507261%降到21.320954%，首版精度失败；同板纯推理审计通过，应用计时审计失败待查。结果见[本轮JSON](results/modelopt-int8-first-comparison-2026-10-23.json)，不以可加载或纯推理变快代替部署验收。

用户随后确认敏感度与误差传播研究，已完成[专题分析](reports/quantization-error-propagation-2026-10-23.md)：固定ModelOpt首版尺度的主机干预显示框回归激活比末端权重更敏感；Jetson只回退三个末端输入边界，仍有166个INT8计算格式条目，AP从21.320954%升至25.323985%，但仍不合格。匹配高精度控制也比原mixed FP16低0.140981pp，说明图/高精度路径变化必须独立记账。主机中间输出、原生融合Engine和post-head输出反事实是三个不同证据范围，不将Q/DQ边界或误差排序直接等同于目标GPU的瓶颈/敏感算子。

后续条件敏感度已完成：复用首轮17个对照，新增19个主机筛查和两版Orin完整val。第19组方案AP28.073212%，精简并恢复既有FP16卷积权重精度的方案AP28.082309%，两版全部质量线通过。原Conv/MatMul总96.9864192 GMAC；精确Inspector映射分别有85.475166%/90.583635% MAC具备INT8输入/权重格式，14.239764%/9.131294%具备FP16格式，六个MatMul的0.285071%保持未知/混合。分别为130/142个明确INT8 Conv，不能用剩余293/280对Q/DQ或133/145个INT8计算格式条目替代MAC比例。

精简版回退59对激活和24对权重，权重回退只针对原已转FP16的卷积，不进一步减少静态INT8 MAC资格；其余尺度/权重初始化字节不变，没有重新量化。去掉激活Q/DQ会使部分Conv以FP16处理反量化INT8权重，所以“权重仍有INT8 Q/DQ”不代表卷积仍以INT8执行。两版同轮实测表明更多INT8的一版存在更多Reformat，并未自动更快，具体数字及完整监控见[性能主文档](performance-optimization.md)。[新JSON](results/modelopt-conditional-precision-2026-10-23.json)保存高精度计算位置、MAC、逐类质量和模型身份；[精度—计算代价图](results/modelopt-precision-budget-2026-10-23.svg)区分主机资格与原生格式。搜索不证明全局最小集合、全部指令/累加器INT8或最终部署最优。

## 5. 转换结论、优化顺序与复现

### 各次转换的验证关系

| 对照 | 主要变化 | 已有证据 | 尚需补齐 |
|---|---|---|---|
| 原始 PT → fuse PT | Conv-BN 折叠、删除不用的 O2O 分支 | 参数/分支/FLOPs 和零输入 allclose | 真实图片及完整质量参照 |
| fuse PT → FP32 ONNX | 组合模块变为基础算子图，固定部署接口 | checker、形状、参数/Conv-MatMul 计数一致 | 相同输入的直接数值比较与 PT 全量质量 |
| FP32 ONNX → TRT FP32 | TensorRT 融合、tactic、布局与执行后端 | Inspector、完整 val/test-dev 质量 | 需要时补独立 FP32 层耗时；不能由层数推定速度 |
| 同源 TRT FP32 ↔ mixed FP16 | 内部精度许可、tactic/融合/布局变化 | Inspector、完整质量、同批次 C→D 性能；FP16 独立基线/逐层与进程内存 | 按需要补 kernel 时间线、独占内存解释和长时验证，均非首版 INT8 前置 |

这里既记录已经做过的推理准备和构建优化，也保留尚未证明的假设。不能把同一项 BN 融合在 PT、ONNX、TensorRT 三处重复计算收益，也不能把静态候选写成已解决的瓶颈。

### 接下来具体优化什么

| 顺序 | 问题与分析证据 | 下一步措施 | 怎样验证 |
|---|---|---|---|
| 已完成 | FP16 独立计时与逐层实测已取得 | 复用现有 Engine，三轮纯推理与一次 Profile 分开采集 | 副本审计通过，原始证据保持不变，建立层和模块耗时参照 |
| 首版对照已记录 | ModelOpt 原生运行通过，val精度失败；纯推理收益通过，应用计时审计失败 | 保留候选与FP16，下一大步先诊断量化误差及应用计时异常 | 固定条件比较 FP16/INT8 精度、纯推理、端到端、内存和功耗；不预设更快 |
| 继续补齐 | PT→ONNX 的全量验证链路未闭合 | 固定融合 PT、真实输入、raw head 和共享 NMS，建立完整参照；不阻塞首版 INT8 可行性对照 | 原始输出误差、AP/逐类指标与小目标/密集场景；完成前不宣称相对 best.pt 最终验收 |
| 性能按实测选择 | 解码有开销和长尾，卷积与 Reformat 已有实测，尚无 kernel 时间线 | 根据 Profile 和 INT8 对照检查解码、布局、复制、分配或同步，每次改变一个主要因素 | 同像素/同检测结果与同条件性能复测；无收益如实记录 |
| 精度单独分析 | 量化敏感层未必是耗时层 | 若 INT8 掉点，先排除输入/head/后处理差异，再检查校准、量化尺度和逐层误差，必要时保留 FP16 路径 | 按预先约定的整体、逐类和场景指标验收，不能仅由 FP16 耗时解释精度损失 |

真实内存占用、缓冲复用与数据流实现见[性能文档的内存章节](performance-optimization.md#内存与数据流实现及验证边界)。逻辑特征图字节数不是同时存活峰值、TensorRT workspace 或实测共享内存；参数量也不能直接换算进程占用。

### 证据与复现入口

[机器可读结构结果](results/model-structure-2026-10-21.json)保存权重/ONNX/源码哈希、逐模块参数和分组 FLOPs。本地 `outputs/model_fp16_analysis_20261021/structure/` 保存完整嵌套模块、逐 ONNX 节点、逐 Engine 层 JSON/CSV；父模块包含子模块，不能将层级表全部行再相加。

[FP32 质量记录](results/tensorrt-fp32-quality-2026-10-19.json)与[FP16 质量记录](results/tensorrt-fp16-quality-2026-10-19.json)记录 Engine 身份、输入来源和完整对照；[四阶段性能结果](results/optimization-four-stage-2026-10-19.json)独立记录同批次测速。整理文档时保留这些原始证据，不改历史状态字段。

复现结构分析使用[已有本地分析命令](performance-optimization.md#复现分析与性能实验)，当前只读 Inspector，不需要重新构建。源码与方法依据包括本地固定版本 Ultralytics、[PyTorch FLOP Counter](https://docs.pytorch.org/docs/stable/generated/torch.utils.flop_counter.FlopCounterMode.html)和 [TensorRT 图融合说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/benchmarking.html)。这些方法说明不替代当前模型的实际 profile。

## 附录 A：外部资产与来源

默认资产根目录是仓库同级 `visdrone-assets/`，可通过 `VISDRONE_ASSETS` 指定。原始数据、标注、权重与第三方代码保存在资产目录，导出模型和实验结果写入项目的 `models/` 与 `outputs/`。

- 模型仓库：`dronefreak/visdrone-yolo26x`。
- revision：`2daccb9375d2fce7d176f2555b7bef18ad93eac3`。
- 文件：`models/yolo26x-visdrone/best.pt`。
- SHA256：`0292dfafe94d08ba9db9cecbef482f1c0dc156e1575284cd2ba6f28547723936`。

上游文件清单见资产包的 `metadata/model-info.json`；数据来源、镜像与下载状态见 `metadata/dataset-sources.json` 和 `metadata/download-status.json`。原始入口是 [VisDrone 官方仓库](https://github.com/VisDrone/VisDrone-Dataset)，模型来源是 [模型仓库](https://huggingface.co/dronefreak/visdrone-yolo26x)。

`tools/inspect_visdrone_assets.py` 扫描文件数量、核对权重哈希并报告未完成的 `.part`。完整性检查与部署验收分别记录；DET 基线和 VID-val 实验可使用已下载的对应划分。

## 附录 B：类别映射

模型索引从 **0** 开始；VisDrone 原始标注类别从 **1** 开始。

| 模型索引 | 原标注类别 | 类名 |
| --- | --- | --- |
| 0 | 1 | pedestrian |
| 1 | 2 | people |
| 2 | 3 | bicycle |
| 3 | 4 | car |
| 4 | 5 | van |
| 5 | 6 | truck |
| 6 | 7 | tricycle |
| 7 | 8 | awning-tricycle |
| 8 | 9 | bus |
| 9 | 10 | motor |
| 10 | 11 | others（非官方十类目标） |

选定权重的 `model.names` 和 Detect head 均为 11 类，包含 `others`；模型卡列出 10 个目标类。运行时保留完整 11 类输出，官方十类任务的评测按协议处理 `others`。原标注类别 0 表示忽略区域，不参与模型类别索引。

DET 标注还包含 score/有效性、遮挡与截断字段。VID 使用不同的记录格式，需单独解析。评测按所选协议处理忽略区域与有效标注。

## 附录 C：部署契约

- 输入：`images`、FP32、NCHW `1×3×640×640`。
- 预处理：BGR8 → 居中 letterbox（114 填充，ties-to-even resize）→ RGB CHW → `/255`。
- 输出：`output0`、FP32、`1×15×8400`；前 4 通道是输入坐标系 xywh，后 11 通道是类别分数。
- 后处理：每候选选择最高分数类别，执行 class-aware NMS 与坐标还原。部署回归和性能测试固定 conf `0.25`、IoU `0.7`、max_det `300`；完整精度评测另行配置候选筛选参数。
- Runtime 接受固定 FP32 I/O。内部层精度与 I/O 类型分别管理；I/O 类型变化时同步调整缓冲契约。

检测入口接受上述 raw 输出布局，遇到 `1×300×6` 等 NMS-free 布局时返回契约错误。导出器固定 `ultralytics==8.4.163`：该版本以 `nms=None` 选择 raw one-to-many，`nms=False` 选择可用的 NMS-free head。导出后核对 shape、dtype 和 names metadata；升级依赖时重新验证导出参数的语义。

raw one-to-many 与 one-to-one/NMS-free 分支具有不同的推理语义，质量结果按检测 head 和评测配置分别记录。NMS-free 分支的支持需要对应 decoder；模型卡分数作为上游资料引用。

固定 checkpoint 的加载结果为 `nc=11`、`end2end=False`，参数量为 58,833,978。导出图结构、元数据与质量测试共同用于验证部署配置。

## 附录 D：数据角色与质量评测

- DET-train：后续代表性校准抽样，固定清单、哈希与随机种子。
- DET-val：部署冒烟、调试与敏感度诊断。
- DET-test-dev：有公开 GT，可作为固定最终对照。社区权重的训练/调参数据使用范围以发布者披露信息为限，评测报告记录这一来源限制。
- DET/VID-test-challenge：缺少完整公开 GT，用于推理输出和系统负载测试。
- VID：连续帧序列，用于视频负载；质量评测单独进行。

四图 bundle 包含一张 DET-val 场景、横/竖奇数尺寸派生图和空白图，用于预处理与部署回归。完整质量评测使用单独的数据清单，并与校准、诊断数据隔离。

完整精度工具保留原始标注，并标明采用官方 DET、Ultralytics/COCO-style 或明确命名的诊断协议及其差异。量化质量评测使用适当的低置信度候选设置，检查 max_det 截断，并分别报告各协议的指标。

当前 `tools/evaluate_visdrone.py` 与 `tools/score_visdrone_official.py` 使用 `visdrone-det-toolkit-0054457-python-port`，移植固定官方源码，保留重复 evalClass 权重、全部 GT 召回分母以及检测文件原行序预算。原 `visdrone-det-python-macro-v1` 仅保留为历史诊断记录，不再作为主精度基线。移植已通过独立逐行 Python 参考与边界测试，尚未完成 MATLAB 运行时数值对照。配置、版本与验证范围见 [精度与正确性验证](accuracy-validation.md)。


## 当前原生重建与结构核验（2026-10-24）

用户确认应用性能验收后，为处理当前加载警告，在新目录用原FP32 ONNX/FP16配方和冻结A/B Q/DQ/原强类型配方建立三份当前原生副本。A/B没有重新校准或改变保留精度位置，实际Inspector复核INT8/FP16 MAC仍为85.475166%/14.239764%及90.583635%/9.131294%，六个MatMul的0.285071%保留未知/混合。新旧Engine融合/策略和数值存在变化，所以当前三版重新做八图输入与548图val，全部质量线通过；AP详见[精度文档](accuracy-validation.md)，身份见[本轮JSON](results/modelopt-application-acceptance-2026-10-24.json)。

已有Profile已按输入/输出格式、维度和相邻层映射Reformat：名称中的cast_to_fp16不能替代Inspector实际数据类型，INT8→INT8也可能是布局搬运。旧Profile仍绑定旧Engine；当前新A/B已各做一份独立Profile，Reformat为151/167条；不能把旧层时间拼到新应用时延。新布局/尺度优化尚未开始，当前同轮短测与数据审计通过，完整资源条件及动态频率边界见性能文档。

## 冻结候选的test-dev确认（2026-10-24）

同一当前FP16/A/B Engine、ONNX、尺度和原生MAC预算继续保持。新增1610张test-dev确认对照全部通过原精度线；这是既有候选的验证，没有新结构、校准或融合优化。完整数字与逐类差值见[精度文档](accuracy-validation.md#冻结候选的-test-dev-对照2026-10-24)，本次有界持续运行已独立通过，完整资源和范围见性能文档；历史85条原因仍未知，没有生产修复或最终部署通过。

## 多批量副本与结构边界（2026-10-25）

用户已授权四路720p目标的第一阶段。固定batch2/4从原FP32 ONNX和已冻结A/B Q/DQ分别派生，15处保持批维度的Reshape形状常量首项1→2/4，IO为[N,3,640,640]→[N,15,8400]。中间shape注释重新推导，全部初始化参数、Q/DQ和其余计算节点逐字节核对。四项图转换保护测试通过，但不代表原生精度/性能通过。

旧batch1 Engine和研究不改写，新增六份Engine使用原生构建及逐批成员质量验收。实际Inspector格式与MAC权重已经逐份复核，结果见下文；不能由精度位置不变直接推断原生格式。当前状态见[四路阶段计划](results/four-stream-capacity-plan-2026-10-25.json)。


六份固定batch新Engine已原生构建并取回日志及Inspector；A/B在batch2/4的INT8/FP16 MAC比例分别保持85.475166%/14.239764%与90.583635%/9.131294%，另0.285071%未知/混合。FP16 batch2/4的166个Conv（99.714929% MAC）为FP16输入/权重格式，六个MatMul仍不据此推断累加器精度。全部九份Engine实际aux streams均为0；context1/2因此采用1/2条测器主stream，不把默认MaxAuxStreams=-1直接当作实际流数。设备内存需求按Engine API另记，不作为进程独占GPU峰值。完整val仅FP16 batch2越过原0.1pp等价线，A/B新批量全部通过，详见精度文档；容量已采集，921条计时异常待复核；完整资源与诊断结果见性能文档。


九份独立Profile与两份成功Nsight时间线已取得。B batch4的Reformat为173个，Profile约占27.12%，卷积类型融合层约占60.60%；这是实测融合层时间，不是由层数或MAC推断。B明确INT8 MAC仍为90.583635%，带INT8输入/权重计算的融合层时间约占49.93%，带FP16计算的约10.68%；其余包含格式转换、非计算层、未归属与混合条目，不能把时间百分比当作INT8指令比例。具体时间与全部温度/功耗/频率在性能文档及[结果JSON](results/four-stream-model-capacity-2026-10-25.json)。当前无精度位置、量化尺度或网络结构优化，也未证明某个自定义算子必要。


## 原生布局与提交方式的单因素研究（2026-10-25，进行中）

本步保持ModelOpt B batch4的权重/尺度/回退位置和ONNX字节不变。已有Profile的Reformat按数据类型拆分后，B大部分成本来自相同类型的布局搬运/复制，不能等同为量化或反量化。新的control_t0（builder3/tiling0）与tiling_t1（builder3/tiling1）只改变跨算子tiling搜索级别；两者aux0、workspace2GiB、avgTiming8、noTF32和强类型一致。tiling=1为首个非零探索值，可能增大构建时间、改变融合与tactic，尚未证明Orin最优。[NVIDIA tiling说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/multi-device.html)。

CUDA Graph另复用同一旧B Engine、独立context和固定IO地址，只改变提交方式。捕获前先普通enqueue刷新状态，Event不捕获到Graph，实际捕获/推理成功后仍需完整输出与质量审计；不把Graph当减少MAC或改变精度。[NVIDIA Graph约束](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html#cuda-graphs)。新Engine的实际INT8/FP16/未知MAC预算和完整val均已分别核验，不由ONNX未改自动继承。


两份新Engine原生MAC格式预算均保持INT8=90.583635%、FP16=9.131294%，另0.285071%未知/混合（6个MatMul，部分归属随融合改变）。tile1 AP28.055536%，低于控制28.116036%，但全部质量线通过；不能从相同MAC预算推定数值或速度一致。Graph的548张raw与普通提交逐值一致，计时修正RAW版也完成全部输出一致性重验，模型计算未改变。新Profile与正式性能待采集，不凭新Inspector层数预测收益。


### 本轮原生结构与实测的对应

独立Profile已完成。旧B/control_t0/tiling1的Inspector条目分别464/450/568，其中Reformat均173；tiling1的kgen由60增加至147、gemm由6增加至27。条目增减包含融合、命名与执行拆分变化，不能当原始算子或MAC变化。三版原生INT8/FP16 MAC仍90.583635%/9.131294%，未知/混合0.285071%，未证明累加器/指令精度。

同轮Profile的Reformat均约占27%，没有随tiling1显著下降；model.2仍为最大已归属模块，另保留未归属融合。Graph消除了大量CPU提交API耗时，却没有带来同等容量增益，说明不能把enqueueV3的CPU调用时长全部当作GPU空等或可直接回收的墙钟。正式容量、服务分位数、全部资源与诊断边界统一见[性能主文档](performance-optimization.md#图布局调度正式结果2026-10-25)和[结果JSON](results/modelopt-layout-performance-2026-10-25.json)。


## 已确认的builder level3→5对照（2026-10-25）

保持ModelOpt B batch4 ONNX SHA b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224，未改权重/尺度/回退位置。复用已验收level3控制，新level5原生构建完成；Inspector条目450→455，Reformat173→130，kgen60→105。条目变化包含融合与拆分，不表示减少43个Reformat就能直接换算速度。实际Conv/MatMul原生INT8/FP16 MAC仍90.583635%/9.131294%，六个MatMul的0.285071%仍未知/混合；不能由接口格式推断全部指令/累加器精度。

完整val通过，具体AP与余量见精度文档。后续NCU会先实际映射kernel/NVTX，再选model.2 cv2、预选高耗时model.5卷积及首层CHW4→CHW32搬运。后者必须同时验证实际函数，不能从images_cast_to_fp16的别名认定FP16。GA10B缺少直接DRAM计数器，拟采SM/Tensor管线、L1/L2、停顿和IMMA/HMMA族计数；只代表选定kernel，不是全模型MAC或C2竞争证据。正式性能/计数器数据尚未取得。

10-26恢复后两版Engine与原27份核心身份均不变，设备报告的totalGlobalMem增加4096字节，其他已记录CUDA/TRT属性相同；两版加载均出现兼容性警告。四组八图输入/输出及两版各548张raw/metadata与各自旧结果逐字节一致，未增加FP16位置或重新量化。重新绑定当前设备快照不会消除警告，也不能证明内存字段就是警告根因；后续计数器/性能仅解释当前环境的同轮执行，兼容性最终验收另记。

10-26独立Profile和正式同轮对照已完成。Reformat计账下降与kgen计账上升同时存在，条目边界变化不能当原始计算消失，实际原生MAC预算复核仍不变；层分账、模块归属和对应完整资源见[正式结果](performance-optimization.md#原生builder深搜同轮结果2026-10-26)。NCU两份映射为空，尚无SM/Tensor/L1/L2等真实热点指标，不能据利用率或Profile推断具体单元饱和。当前只准备进程跟踪修复后的计数器补采，未增加FP16位置或修改Q/DQ图。

后续补采取得两版各512个实际kernel；因CLI富NVTX CSV转义/格式不兼容，原解析失败，已用官方二进制报告API离线恢复。model.2 cv2、model.5及真实ncqhw4ToNc32hw32均已与TensorRT域/层名绑定，NVTX表达式也在原报告中验证，该六项补采现均超时，实际报告各有1个正确kernel但全部14项指标缺失，不能用于单元饱和或带宽因果判断。单批修复现已完成，6份报告/84指标均有效，54次重放raw逐字节一致；546项清单与两端审计通过。model.2 cv2/ model.5实际寄存器分配均248/线程，共享内存含驱动65/97KiB，分别限2/1块每SM；Tensor活跃约56%/89%，因此低占用不能统一解释为低效率。转换kernel的访问依赖与指令族另记，不作FP16卷积或DRAM饱和归因；细表见性能终态。两版所选卷积实际函数相同，但仅凭函数名仍不能推断完整指令/累加器精度或具体单元饱和。另更正预选说明：model.5是代表性高耗时卷积，本轮最大单个融合Conv为model.3；不修改原冻结计划或追加未授权采样。


## 64KiB策略上限候选开始（2026-10-26）

保留ModelOpt B batch4 ONNX SHA b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224、权重/尺度/FP16回退位置，只改变TensorRT tactic共享内存池上限。builder5默认上限Engine作为控制，不再以level3控制混入第二个构建因素。新候选尚在构建，需重新检查Inspector实际Conv/MatMul格式和548张val；图相同不代表原生计算精度预算或数值输出相同。64KiB包含驱动保留，候选内核是否改变须由实际Profile/映射与资源证明，不能只凭命令判断全部kernel均已替换。见[准备JSON](results/modelopt-shmem-preparation-2026-10-26.json)。


64KiB原生候选已构建并完成Inspector映射：172个Conv/MatMul、每图96.9864192 GMAC口径保持，142个Conv为INT8输入/权重格式、24个Conv为FP16输入/权重格式；6个MatMul仍未知/混合（含多层归属），实际INT8/FP16 MAC保持90.583635%/9.131294%。完整val AP28.094529%、全部线通过，未增加FP16位置。实际kernel是否改善驻留/管线和整体容量仍待独立Profile/新映射与同轮实测，不能凭Inspector条目数量或上限命令判定。见[准备JSON](results/modelopt-shmem-preparation-2026-10-26.json)。


首次正式启动在读顶层ncu_plan.json时失败，未实例化测速Engine或开始正式推理；原清单只验列出项哈希，漏项现已修复，完整76项输入和板端真实入口无推理预检通过。此修复只涉及Python采集工具、文件清单和认证前预检，两份Engine、ModelOpt B图、64KiB单因素参数及两份C++ Runtime身份不变，不重做量化/构建/完整val；原生格式预算与精度结论保持，性能结论仍待新数据。见[修复记录](results/modelopt-shmem-preparation-2026-10-26.json)。


### 64KiB实际内核与计算预算终态（2026-10-26）

正式/Profile及六热点全部取回审计。相同B图的原生INT8/FP16/未知MAC保持90.583635%/9.131294%/0.285071%，所选model.2 cv2与model.5的IMMA/BMMA族warp计数均与默认相同、HMMA/HFMA2.MMA族0。实际函数名显示tile分别128×128×64 / 128×256×64变为64×64×64，launch grid从2400/150块变为9600/1200块；共享内存含驱动65/97KiB变49KiB，寄存器分配248变96/线程，驻留块2/1变3。warp活跃提高，Tensor管线活跃却从55.83%/89.67%降至37.23%/41.17%，且独立整模型实测退化，说明占用率不能单独决定tactic选择。未唯一分解数据复用、调度和管线各项因果，也不由函数名推断完整指令/累加器精度。

布局copy实际函数/启动资源保持同一实现，Reformat绝对耗时近似；占比下降来自分母变大。未通过增加FP16计算换精度；默认/64KiB AP均过线，本轮不采用64KiB。完整计时与温功频率在[性能终态](performance-optimization.md#64kib共享内存上限完整结果与取舍2026-10-26)和[JSON](results/modelopt-shmem-performance-2026-10-26.json)，不将NCU插桩时间当正式FPS。

## 单个C3子块的补零嵌入（2026-10-27）

本轮完整审计区分1192个ONNX节点、455个原生融合/存储条目和既有实际CUDA函数。ModelOpt B有142对权重量化与138对激活量化，原59处激活回退及24处既有FP16权重恢复全部保留；它们是已验收联合集合，不代表每个位置都单独证明不可再动。没有直接DQ→Q或同源同参重复对；三个等尺度attention Reshape已是原生NoOp，权重量化主要在构建时固化，不能由280对节点推算280次运行转换。

首个候选只改变`model.2.m.0`内部宽度，通过零通道嵌入保持原96通道输入和96通道输出。原48个有效隐藏通道保留，新增通道的权重/偏置为零；SiLU(0)=0，残差零通道相加仍为零，原激活Q/DQ为正标量尺度、对称零点，故零通道保持零。最终投影将原Concat的两段48通道映射到新128通道的[0:48]和[64:112]，其他列权重为零。

| 改动范围 | 数量 | 原权重shape → 候选shape | 保持与补齐 |
|---|---:|---|---|
| 两条1×1入口Conv | 2 | [48,96,1,1] → [64,96,1,1] | 原48输出行不变，额外行/偏置零 |
| 两个残差Bottleneck的3×3 Conv | 4 | [48,48,3,3] → [64,64,3,3] | 原有效子矩阵不变，额外输入/输出为零 |
| 最后1×1投影 | 1 | [96,96,1,1] → [96,128,1,1] | 两段输入列正确重排，输出96不变 |

原有效Conv/MatMul预算仍96.9864192 GMAC/图，补零增加1.8087936 GMAC，候选逻辑预算98.7952128 GMAC，增加1.864997%；不能把新增零MAC当更多有效INT8覆盖。原有效MAC格式和新增填零MAC格式分别用Inspector映射。原权重及原通道尺度逐值保留，只对新增零输出通道补正的权重量化尺度1和零点0；节点运算、边界和外部FP32绑定不改，不新增Pad/Slice核来完成嵌入，也不重新校准/训练。48通道原本已经执行INT8 Tensor Core tactic，64不是硬性支持门槛；它只是针对已见CHW32/Concat搬运的最近较大对齐候选。

新[派生工具](../tools/modelopt_channel_alignment.py)检查共享参数、group/axis、零点、学习值嵌入、外部绑定与ONNX合法性。5项保护通过；真实局部输入裁片的FP64算术参考逐值一致，但8图实际主机CUDA输出不逐值一致，说明新的归约/量化路径仍需原生验证。候选SHA c89f287197c9eb6a331e84a137aaca783a904e623f09c09c65761caee8250d15，父图SHA仍b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224。Jetson原生Engine已构建，548张val AP28.011383%，相对FP16 b4损失0.523320pp，未过0.5pp门槛；16轮/2份独立Profile诊断现已完成，两端审计一致，候选不采用，也不把算术意图当作原生数值等价；完整证据在新批次`outputs/modelopt_deep_20261027_v1/`。

本轮构建/运行期Inspector分别同类核对，原7个改动Conv均被精确映射，块外另有14处Tactic与24处原生签名变化；不能把AP或整体容量差唯一归因于局部隐藏通道。运行期Reformat总数130→129，所选残差/Concat邻域的格式变化、逐层成本与相邻算子总成本见[性能结果](performance-optimization.md#本轮独立profile布局及编译连带变化)及[结果JSON](results/modelopt-deep-performance-2026-10-27.json)。仍保留原59个激活回退和24个FP16权重回退；补零不提高原有效INT8计算覆盖。下一步回到原48宽度，研究精确保留SiLU/Add/量化舍入与尺度的布局融合，避免用更多零计算换取对齐。


## P3完整图与运行期更新（2026-10-28）

新图1193节点，原权重/尺度/ConvMatMul参数/640/IO保持，只新增纯INT8C32→HWC16 Plugin及同尺度分支DQ，重接第一P3 DW。完整RF122→120/Plugin3→4，所选2处、块外7处Tactic及18原生签名改变保留，原生有效INT8/FP16 MAC90.583635%/9.131294%、未知混合0.285071%保持；不能把整体净差唯一归因copy。原生表已证CHW32输入DW无可用策略，所需格式转换不可直接删除。实际运行期/全RF上下游与所选区间分账见[正式结果](performance-optimization.md#p3整模型正式结果与取舍2026-10-28)。
