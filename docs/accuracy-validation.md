**10-31 当前选用模型已确定：按用户明确指示采用 m8_m2unary_l5，先停止优化。** 用户原话“就用这个模型了先不优化了”。当前引擎7b2058c21fa6a10af9615c96c1bad58bfba403149a572deed9965a7c91d64ab3，B4/C1/CUDA Graph，两次正式全部合并60.019570 FPS；AP28.120879%、AP50 48.089781%，原精度门槛通过。用户已知复测及P99情况后选择采用，自动性能门槛未通过的历史记录保持不变，不再以该门槛阻止本次选用。引擎、ONNX和13份运行库已固定归档；不再推进model.14或其他优化、重建或重测，等待用户后续新任务。无活动GPU作业或待认证。当前模型选择以本段及current-selected-reference为准；运行中的部署服务未切换，视频端到端/长稳仍未单独验收。[当前模型索引](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-current-selected-reference.json)；[选用记录](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)；[模型文件](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/model.engine)。下方为保留的历史实验结果，旧“未采用”描述不代表当前选择。

**10-31 同一模型复测完成：本次60.076328 FPS，两次正式合并60.019570 FPS，平均容量到60但严格稳定验收未过。** 使用完全相同的m8_m2unary_l5引擎7b2058c2…、参照引擎及13份运行库，不重建或改精度。上次候选59.962919/参照59.716988 FPS，本次候选60.076328/参照59.868830 FPS；全部16轮、6400批/25600图合并为候选60.019570/参照59.792813 FPS（+0.379237%），未挑选较快轮次。八组配对七组更快，一组略慢；本次GPU P99增加0.351105 ms/B4，全部原始批次重新合并后GPU/RAW P99增加0.015579/0.045056 ms/B4，未满足预设全配对和尾延迟条件，候选仍未采用。模型和精度证据保持不变，原FP16相对精度门槛通过；两轮均三份审计一致、RAW/Event错误0。平均吞吐约60，不等于长期稳定60或视频端到端60。部署未替换，所有复测入口已结束，无待sudo或GPU作业，请勿重跑。[复测摘要](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RESULT_OVERVIEW.json)；[全部复测及合并数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RETEST_RESULT.json)。下方保留上轮历史结果。

**10-31 next60正式验收完成：候选59.962919 FPS，未达60，因P99回退不采用。** model.8四处残差融合＋model.2两处普通残差紧凑映射完成548张全验证及八轮Graph B4 C1正式配对；同轮参照59.716988 FPS，候选快0.411826%，四组配对均快，但GPU/RAW P99分别增加0.301025/0.289344 ms/B4，未满足预设尾延迟条件。候选AP28.120879%、AP50 48.089781%，比当前参照AP高0.047317个百分点；相对原FP16 B4 AP低0.413825个百分点，原整体/逐类门槛全部通过。权重、量化尺度、输入640与精度门槛保持；局部数值一致，整网重建8处Cask变化，548份RAW不逐位相同。3200批/12800图、2独立Profile、板端/本机/独立三份审计一致，RAW/Event错误0。短测60.299885 FPS不替代本次正式结果；不重复测速挑结果。当前研究参照仍为model.19融合Graph引擎6b4a3422…，旧次正式59.594667、本轮同引擎59.716988 FPS。部署未替换，视频端到端和长稳未验收。所有入口已结束、无待sudo或GPU作业，请勿重跑。下一研究优先model.14最近邻上采样及相邻量化/拼接搬运融合：参照独立Profile链约1.099664 ms/B4，仅代表可研究开销而非预期节省；实际编译已将量化前移，不能重复把此图改写当新优化。[本轮结论与下一方向](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FINAL_REVIEW.json)；[完整正式数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FULL_RESULT.json)；[当前状态](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/WORK_STATE.json)。

**10-31 model.6/model.13完整验收完成：采用m613_fused_l5为新C1研究参照。** 按用户条件先通过model.6再做model.13，局部整段耗时分别降低18.980575%/17.154532%，局部完整数值核对一致。八处C192残差融合保持原权重、尺度、640及精度门槛；同轮B4 C1 56.828925→58.022064FPS（+2.099527%）。四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.120879%、AP50 48.089781%，原整体及逐类门槛通过。完整重建有11处目标32Conv之外的Cask实现变化；548份RAW非逐位一致，整网效果不唯一归因插件。16轮/2Profile及三方审计完成，RAW物理/Event错误0；当前C1 58.022064FPS，60 FPS模型容量目标尚未达到。部署未替换，视频与长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部入口已结束，无待认证，不可重跑；下方旧进度段落为历史。

**10-31 model.6 局部验收通过，model.13按条件启动。** 四处C192残差融合保持权重/尺度，16个Conv实际tactic与现用整网一致；103,219,200个oracle INT8输出及9,830,400个完整邻域输出逐字节一致。带监控八轮配对4.289784→3.475558ms/B4（降低18.980575%），四配对全快，P95/P99与RSS改善；三方独立审计一致。仅局部收益，完整548val/整网C1尚待验收，53022参照未变。model.6入口已完成不可重跑；model.13正在独立验证。[model.6报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m6_20261031_v1/result.md)。

**10-31 model.5 稀疏硬件验证完成，未启动微调。** 仅隔离候选按输入C轴施加2:4，原量化器验证1,327,104组全部符合。TensorRT10.16.2.10在原3×3融合、去激活融合、等价打包1×1三种形式均eligible1/Chose0；HasSparseWeights=1不等于稀疏执行。12轮三方短测均值：原始2.986427ms、掩码dense2.984899ms、掩码sparse开关3.012097ms，无收益；两掩码引擎9,830,400个I8值一致仅证明实现一致，不是原模型无损。按“有收益再微调”前提停止，原精度线/权重/53022/C1 56.891761FPS保持。全部任务已结束，无待sudo，禁止重跑；当前组合结论不扩展为硬件或一切自定义内核不支持。[稀疏报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_sparse_20261031_v1/result.md)。

**10-31 model.5 无全局窗口研究已结束，未采用。** 新直接INT8 Tensor Core内核取消上一轮额外44.24MB/B4窗口，两版各9,830,400个S32与最终I8值核对一致。NCU两报告/26重放确认第一版共享读冲突8,628,285、动态指令较原生多76.65%、L1读sectors多37.80%；据此只改共享行映射。最后同轮三方短测：原生2.987490ms、直接版4.104833ms、修正版4.032107ms，仍比原生慢34.97%，不推进邻域/整网。NCU频率不同且无直接DRAM指标，不作极限/同频结论。采集入口两次错误已修复并成功采集，全部入口已结束，无待sudo，禁止重跑。当前53022/C1 56.891761FPS/AP28.073562%保持，原27core及上轮265文件未变。[本轮报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_direct_20261031_v1/result.md)。

**10-31 model.3/model.5 无损新机制实验结束，未采用。** 按用户“仍尽量无损，速度提升多少算多少”，保留原精度线。等价窗口打包＋1×1 INT8已实现，5项CPU检查通过、29,491,200个原生输出逐字节一致；当前tactic绑定后的ABBA探索短测，model.3 2.725580→4.421323ms、model.5 2.987186→3.683942ms，均更慢。独立Profile表明新增pack约1.748480/0.945903ms；model.5卷积本体仅省约0.238880ms。不是正式性能/整网结论，未进18Conv邻域或完整val，未改部署；全部入口已结束，无待sudo，禁止重启。当前53022/C1 56.891761FPS/AP28.073562%保持，60 FPS尚未实现。原始结果：[实验报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv35_pack_20261031_v1/result.md)。

**10-31 model.2完整验收完成：采用m2_fused_l5为新C1研究参照。** 四处C48完整后处理合并；原权重、尺度、640及精度线保持。同轮B4 C1 54.716403→56.891761FPS（+3.975695%），四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.073562%、AP50 48.073620%，原整体及逐类线通过；局部19Conv耗时降低14.373777%，不等同整模型收益。16轮C1/C2及2独立Profile已结束，三方摘要一致，RAW物理/Event错误0；完整14处Cask变化（19Conv内2/外12）单列。部署未替换；当前C1 56.891761FPS，到60还需5.46%吞吐提升，视频/长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部native/local/full入口已结束，无待认证，禁止重启；下方待采项与旧参照均为历史。

# 精度与正确性验证

## 后续热点价值复核：先考虑model.2完整数据流（2026-10-31）

当前m16 C1参照/54.550458FPS及原精度不变。按同一次127次、25W/id1、100ms独立Profile重新比较：model2块内非卷积路径4.989754ms约占全层6.70%，比model19单copy0.422720ms/0.57%更值得优先核查。其次是model20已融合FP16卷积的实际硬件效率取证；model3/5虽更大但既有负实验不重做。卷积融合层占约71%，不是纯primitive时间或可追回份额。

[完整成本、原资源窗口、旧失败约束与修订理由](../outputs/modelopt_m16_20261030_v1/HOTSPOT_PRIORITY_REASSESSMENT_20261031.md)。这些是研究对象，不是已证实收益；model19降为低成本预算备用。原314封存提案不改，无新study/候选/GPU；下一大步仍待用户确认，原640/ModelOpt/精度与四路目标保持。

## model.16整模型验收完成：C1采用新研究参照（2026-10-31）

C1采用m16_linear_l5/55ae2140…，完整原精度/RAW/配对容量及尾延迟门槛通过。同轮B4 C1容量53.402979→54.550458FPS（+2.148719%），RAW Mean/P95/P99由74.885051/75.785440/76.522112→73.309537/74.389440/74.977472ms，四配对全快。

25W/id1、100ms保守正式内段，控制/候选GPU1001–1015MHz、EMC3199MHz；GPU℃min/mean/max 58.375/70.525/75.937与64.406/71.610/75.906，整板W 21.168/21.526/21.956与21.133/21.483/21.995，Runtime RSS 779.859/787.116/792.281与782.012/784.526/789.977MiB。[全部同轮资源、时钟与独立Profile账本](../outputs/modelopt_m16_20261030_v1/full_result.md)。正式275raw三方摘要byteexact，6400批/25600图，RAW物理/Event错误0，578时钟样本/232次NTP成功；历史85/921等原因不因此关闭。

候选完整548val AP28.120879%、AP50 48.089781%，原FP16 b1/b4整体及逐类线全部通过；相对本轮m4控制AP+0.047317pp，10类增减分别记录。548RAW与控制0份逐字节相同、元数据548同；C1/C2 smoke相同。权重/scale和敏感FP16不改，有用INT8/FP16份额90.583635%/9.131294%保持；不降低门槛，不把AP变化当作已证明的量化误差恢复。

314份终态文件与3公开JSON封存并独立回读通过，原父seal及27core保持；本轮全部入口结束，无待认证或补采。当前C1到60仍需约9.99%吞吐提升，到72需31.99%；四路720p H264各15FPS、E2E/零丢帧与1h/24h未验收，部署未替换。下一仅提案[model.19完整图/布局证据与预算](../outputs/modelopt_m16_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，未新建study/实现/GPU，等待新大步确认。下方待采集/旧当前参照均为历史。

## model.16完整548val通过，待整模型C1主评估（2026-10-31）

唯一完整Builder5/55ae2140…及548val完成，原FP16 B1/B4 AP/AP50/逐类线全部通过；AP28.120879%、AP50 48.089781%，有用INT8/FP16份额90.583635%/9.131294%保持，未降低门槛。548RAW与当前m4控制不完全相同，元数据全部相同；两版C1/C2 smoke逐值资格通过。

实际全层442→441、RF104→93、NoOp33→42；8个Cask实现变化（原25Conv内2/外6）及model8/Detect等布局变化已另列，不能唯一归因AP或后续完整收益。新完整性能尚未采、不采用，m4_linear仍参照。1973份完整质量/准备文件封存独立回读通过，原父证据与27core保持；25项回归、21caller、主机/板端84资产与2样本NTP探针通过，唯一run_full.sh待终端sudo，只16轮C1/C2及2新Profile、无重复构建/val/NCU。[全部逐类AP、实际变化、资源口径与入口](../outputs/modelopt_m16_20261030_v1/full_preparation.md)。四路15/60/72目标保持；下方完整构建/评分进行中是历史。

## model.16完整25Conv C1通过，继续同一候选完整验证（2026-10-31）

原8轮C1和2独立Profile全部结束，121raw三方摘要byteexact；完整25Conv均值17.667770→16.145631ms（降低8.615343%），四配对全快，原≥5%线通过。25W/id1、100ms保守正式内段，控制/候选GPU1004–1014/1003–1013MHz、EMC3199MHz；完整同轮温功频/RSS/P95/P99及各自独立Profile资源见[本轮局部结果](../outputs/modelopt_m16_20261030_v1/local_result.md)，不外推整模型FPS。

两份实际Profile仍保持全部25Conv Tactic/格式/融合，目标16项原路径2.122324→4Plugin+2gather的0.638156ms；132份局部结果封存并独立回读。仅继续同一候选独立完整Builder5/548val原整体及逐类线，当前已启动原生构建/导出，未采用，m4_linear保持；没有新CUDA或重复NCU。原640、权重/scale/敏感FP16、C1主/C2容量及四路15/60/72目标不变。下方局部待采/进行中为历史。

## model.16完整25Conv资格通过，待C1配对（2026-10-30）

唯一四处C96后处理候选已完成Jetson原生构建；参考25/25匹配当前完整Engine，候选25Conv Tactic/格式及相邻算术保持，生成/真实三出口逐字节一致。四新尺度原生有限域32份比较/835raw通过；局部Reformat19→7，但新增2个内部gather已纳入完整范围。没有新完整模型FPS/AP或采用结论，m4_linear_l5保持。

1196份资格文件封存并在writer退出后独立回读通过，原父证据和27core保持；31项工具/TTY检查、16caller及真实板端85资产通过；sudo仍需要交互密码，唯一local_v1/run_local.sh只采8C1/2Profile。局部三出口数值与完整检测精度分开；未运行548val，不预报AP不变，原整体/逐类线保持。详见[完整范围、数值、机器码与唯一入口](../outputs/modelopt_m16_20261030_v1/linear_preparation.md)。四路15/60/72和原精度门槛保持；下方待四尺度/待构建为历史。

## model.16已确认：完整25Conv证据与预算完成，进入新四尺度资格（2026-10-30）

原16Conv/34层/12RF与当前415map对齐，完整邻域预先固定为Resize14/Concat15生产者、全部16Conv、P3两头8Conv及m17→Concat18，共25Conv/两输入三输出。当前Engine内四份原生b564完整text与原八份逐字节相同，旧SASS只复用静态证据，动态指标仍属旧时段。copy-only归零条件账本4.0143%不足原5%，因此只选择完整C96后处理一机制，原scale/Half舍入/Concat与原25Conv保持要求不变。

12项检查与真实51输入/12外部/27core预检通过；当前仅新四scale原生Oracle/桥及全部有限Half×I8资格运行中，复用原probe/checker/7库、没有新CUDA/25Conv Engine/val或性能。初共享DQ元数据带入外部m5的预算已在CPU纠正并保留，原25Conv边界未变。详见[图/代码身份、成本与参数理由](../outputs/modelopt_m16_20261030_v1/evidence_budget.md)。当前参照仍m4_linear_l5；原数值、完整邻域≥5%四配对及完整原精度/C1 RAW资源尾部门槛保持，四路15/60/72目标不变。下方model.16仅提案是历史。

## model.4完整验收完成：C1保留新参照（2026-10-30）

m4_linear_l5完整548val全部RAW和逐图元数据与控制s2d_l5逐字节一致；独立重评分AP28.073562%、AP50 48.073620%，10类AP对控制变化均0。原FP16b1/b4 AP、AP50及逐类门槛全部通过，没有放宽标准、改640、权重/尺度或训练；新旧C1/C2各8张输入/输出smoke一致。原控制完整548只按原封存来源复用并绑定，不重复GPU验证。

严格修复正式RAW与候选硬件均三方一致后，本轮C1采用候选为研究参照，精度/性能分别验收。失败首批270raw仍仅诊断，原时钟漏依赖没有通过补写样本冒充修复；新批次550同期样本、220次NTP属性读取正常。质量源、门槛与正式同轮资源见[完整正式结果与同轮资源](../outputs/modelopt_m4_20261030_v1/full_result.md)。下一仅提案[model.16完整图/布局与收益预算](../outputs/modelopt_m4_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，原精度门槛保持。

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

原16Conv/38层/12真实RF/34Kernel已对齐当前s2d及旧425映射；12RF分为4Half布局、4DQ、4Q，4NoOp不当复制节省。为保留输入生产者及输出卷积/跳接两消费者，候选前固定原19Conv与原Resize/Concat侧路，节点/权重/尺度抽取byteexact，无新增QDQ。没有局部19Conv Engine或其数值资格，不混称已有完整Inspector匹配为新局部通过。 源30Q/30DQ包含权重及已融合边界；残差不同尺度/Half舍入不能直接删除。当前没有候选/新val/AP/逐类或精度变化，原门槛保持。 [完整范围、排序、资源与唯一认证入口](../outputs/modelopt_m4_20261030_v1/preparation.md)。本次仅3份原生38指标/SASS，复用原425map/调用器/输入/输出；不新建Engine/val/容量/Profile。C1主、640/原精度及四路720p15/60检测/72容量和E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer开放。下方model.4待方案确认是历史。

## P3参数复用预算完成：停止该分支（2026-10-30）

用户确认的先预算已完成。参数约83%的读sector不等于83%的执行成本：对应load仅占约2.62%的动态warp指令，标量LDS替换保留这些指令，还增加shared工作、装载/写入与寄存器/同步风险。当前证据不足以支持原完整10Conv≥5%/四配对线，按约定不实现、不编译、不启动GPU；这不是新候选实测失败或不可能性证明。 未改图、权重、尺度、舍入或敏感FP16，没有新val/AP/逐类结果；不因性能预算停止而更改精度判断或原精度线。 详见[请求、shared/REG、发射预算与停止理由](../outputs/modelopt_p3_param_20261030_v1/budget.md)。C1主、640、原精度与四路720p15/60检测/72容量及E2E零丢帧1h24h目标保持；85/921/兼容/Sanitizer仍开放。下方参数研究待确认/待实施均为历史。

下一仅提案[model.4完整16Conv图与布局研究](../outputs/modelopt_p3_param_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，优先减少较大范围的实际指令/计算或转换，复用现有425映射；未创建新候选或启动GPU，先按新大步协作要求确认。

## P3 DW＋SiLU本轮结束：不采用，保留s2d（2026-10-30）

原完整10Conv的8轮C1/2Profile及失败候选2硬件报告全部结束；121local/136hardware raw各自板端、自动取回主机、独立主机summary逐字节一致，无活动GPU或待补采/认证。原数值通过，正式四配对均更慢，未过原≥5%/四配对线；不采用、不晋级完整YOLO Engine/548val，s2d_l5/28c610继续作为C1研究参照。正式时间/尾部及同轮温功频率/RSS/HWM见[局部结果](../outputs/modelopt_p3_dw_20261030_v1/local_result.md)，新插桩证据不覆盖正式结论。下方运行中/待认证/硬件待补均为历史。

原生全Half位型、生成/极值/真实目标及完整10Conv三出口仍逐值一致；14次重放仅1正式批/次且输出SHA全部保持。未做候选完整548val/AP/逐类或全模型MAC份额验收，性能失败不当精度失败，也不把局部逐值当完整质量通过。原量化/精度线保持。 **ISA修正：**此前把CUDA表达式概括为scalar IMAD不准确，实际SASS包含16处DP4A与IMAD/拆包，不能归因“完全失去DP4A”；原冻结报告保留，[新硬件报告](../outputs/modelopt_p3_dw_20261030_v1/candidate_hardware_result.md)记录修正、完整资源与证据限制。

下一仅提案一次[参数复用单因素研究](../outputs/modelopt_p3_dw_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)：先核算新增256B shared、LDS和寄存器预算，支持时最多做一候选，原数学/tile/grid/barrier保持；尚无新实现/GPU。必须相对原生完整10Conv过原≥5%及四配对线，才完整Builder5/548val/C1主评估，不能只快于旧慢Plugin。按协作要求等待确认。四路720p H264各15FPS/60检测/72容量及E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer仍开放。

## P3融合局部负结果已审计，保留s2d参照（2026-10-30）

8轮完整10Conv C1及2份独立Profile全部退出0，121raw与板端/自动取回主机/独立主机三份summary一致。数值资格仍通过，但四配对均更慢，未通过原≥5%及四配对门槛；不采用、不晋级完整Engine/548val。完整同轮时间与温功频率、RSS/HWM和独立Profile资源见[正式局部结果](../outputs/modelopt_p3_dw_20261030_v1/local_result.md)。原9Conv实际Tactic/格式保持，Reformat仍3→3，NoOp4→3不当复制节省。下方运行中/待原局部采集均为历史。

全部Half位型、生成/极值/真实目标和完整10Conv三出口逐值资格通过，原生量化权重、尺度、Half舍入和敏感FP16保持；性能失败与精度分开。没有候选全模型AP/逐类结果，不以局部bitwise替代548val，也不改原AP/AP50/逐类门槛。 [诊断作用域、参数理由与唯一认证入口](../outputs/modelopt_p3_dw_20261030_v1/counter_candidate_v1/preparation.md)。C1主评估、原精度和四路720p H264各15FPS/60检测/72容量及E2E/零丢帧/1h24h目标保持；85/921、兼容与Sanitizer缺项保持开放。

## 当前P3局部测速入口修复（2026-10-30）

主机启动前置错误引用ncu_plan.json，采集尚未启动。已改为独立run_local_repaired.sh，从measurement_identity读取并核准实际库配置；真实主机前置检查、8项TTY桩/失败回归和原110项板端检查通过。原1154资格、Engine、数值、已有结果与27core保持；仍只8轮完整10Conv C1/2Profile，当前无性能收益或采用结论。[新入口、漏检原因与验证范围](../outputs/modelopt_p3_dw_20261030_v1/local_fusion_v1/launcher_repair_v1/repair.md)。下方旧run_local.sh为历史失败入口，不再运行。

## P3原生证据闭合，唯一融合候选完整10Conv已资格（2026-10-30）

425映射/三份原生指标与SASS/238raw/39重放已三方审计；DW实际DP4A，SiLU的HMMA族非零须结合常量HFMA2.MMA解释，不能当有用矩阵MAC。[原生硬件方法、资源与预算](../outputs/modelopt_p3_dw_20261030_v1/hardware_result.md)。单一共享halo DW+SiLU CUDA/V3已实现，全部65kHalf位型及生成/极值/真实DW rawHalf和SiLU全bitwise一致；生产656条128bit编码与原型相同、40REG/3488Bshared/零spill。原生权重Q导出消除了37处Half除法歧义，原权重/尺度与精度线保持。

原完整10Conv参照已校准当前28c610全部Tactic/shape/format；候选9原Conv及其他融合算术保持，生成/真实cls/reg/neck全byteexact。16项检查/110项真实资产预检通过，下一仅8轮C1/2Profile；实际sudo需密码。[完整资格、原门槛和执行入口](../outputs/modelopt_p3_dw_20261030_v1/fusion_preparation.md)。当前无正式性能、新完整AP/FPS或采用结论，不宣称候选动态硬件高效率；五主文档/双报告继续维护，四路720p15/60/72目标及原开放项保持。下方原生补采待运行/待确认均历史。

## P3映射已成功，目标绑定修复待补指标（2026-10-30）

实际425-Kernel映射揭示：原生DW一层启动helper+main，SiLU的TensorRT NVTX组合名与Myelin域别名分别存在。初始一层一Kernel/Inspector同名假设被守卫拦截，原30份映射raw独立审计通过并保留；两份指标未启动。新独立入口只补DW主核、helper和SiLU三报告，复用全部成功映射/Profile/Engine/数值；10项修复回归与180项真实资产预检通过，原103资格/27core保持，实际sudo仍需密码。[原因、身份、作用域与唯一补采入口](../outputs/modelopt_p3_dw_20261030_v1/counter_resume_v1/repair.md)。当前无候选/新AP/FPS或硬件高效率结论，原完整10Conv与原精度/C1主门槛保持。下方首次入口待运行状态为历史。

## P3 本轮仅完成新调用器资格（2026-10-30）

当前Engine28c610保持。两组真实B4输出和预热后限定单批输出均逐字节复现原RAW Runtime当前smoke；这验证新取证调用器，没有新候选或重复548val。DQ/Conv/Sigmoid/Mul图上Half并不证明每个融合中间值Half舍入；原生DW与SiLU实际顺序待SASS/数值oracle取证，不能直接替换为float SiLU公式。原精度门槛与敏感FP16保持，后续完整10Conv/原548val分开判定。[本轮证据与预算](../outputs/modelopt_p3_dw_20261030_v1/preparation.md)。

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

[原生邻域、成本账本与取证准备](../outputs/modelopt_conv1_20261029_v1/preparation.md)；[结构化资格](results/modelopt-conv1-preparation-2026-10-29.json)。下方旧“下一model1仅提案”均为历史。

**数据保留规则（2026-10-29）：已按用户明确要求清理本机历史张量与缓存约63.85 GiB。实验过程、代码、命令、参数、日志、指标、结论及模型/当前工作资产保留，新实验精度与性能门槛不变。旧FROZEN/READY记录是清理前的历史状态，不再作为全量原始数据仍在盘的证明；已删除路径见[实验索引与清理回执](reports/experiment-records-and-retention-2026-10-29.md)。**

## model.3地址预计算收尾：停止此分支（2026-10-29）

**本轮已全部完成：地址预计算候选不采用、不晋级完整模型，停止本空间staging/预计算分支，保留copy4_l5，C1主评估。** 三版原生数值相等，但新候选相对原生四配对全部更慢，原≥5%均值及四配对门槛失败。12C1/2独立Profile/2新硬件全16子采集退出0，165local/112hardware raw三方summary逐字节一致；新36映射/14单批replay/38指标/4472行SASS闭合。旧原生/慢Plugin硬件为历史匹配机制证据，未重采、不与当前formal拼时间/资源。

当前没有新完整Engine、548val/逐类AP、全模型MAC份额、完整FPS或C2结果；原数值与性能分判，原权重/尺度/敏感FP16/640和原精度/RAW线不放宽。旧286资格、1544上一轮、7334父及27core保持，所有本批入口禁止重启，无待GPU/认证/补采。四路720p15/60检测/72容量和原E2E零丢帧1h24h仍未验收，sanitizer/85/921/兼容OPEN。下方待认证/运行中是历史。

[本轮数值和停止决定](../outputs/modelopt_conv3_address_20261029_v1/local_result.md)。生成/真实S32/I8与三版18Conv逐值相等，性能资格失败，故不做无必要完整val、不移用父AP。原量化误差/敏感度预算不变，实际目标矩阵MAC一致；sanitizer历史不可用与量化精度问题分开。


## model.3地址预计算：账本与原生资格通过（2026-10-29）

**本轮按确认已完成成本账本和唯一预计算候选的原生资格，C1主评估；正式三版同轮对照待终端sudo。** 新study `outputs/modelopt_conv3_address_20261029_v1`。生成/真实S32/I8及三版完整18Conv输出逐值一致，17原Conv实际实现保持；旧1148cache值不变、新增0key。仅空间metadata/地址循环外预计算，cache/tile/stage/barrier/MMA/quant保持。实际229reg、local0、同81280B shared/API2CTA；已识别metadata LDS移出重复MMA循环，不作为动态效率结论。

27项工具检查、18caller闭包、两个真实入口各89资产预检通过，无measurement；实际sudo-n需密码。唯一新run_local.sh采三版各四轮C1（共12）、原生/新候选2Profile、新候选map+38指标/SASS共2报告；旧硬件按身份作历史证据复用，不重采、不拼当前formal。原≥5%及四配对必须相对原生参考，才完整Builder5/548val原逐类/C1主RAW资源尾延迟/C2容量；仅快于旧慢Plugin不通过。尚无新性能/完整AP/采用。旧copy4保持，原640/量化/四路720p15/60检测/72容量和原E2E零丢帧1h24h、85/921/兼容/sanitizer缺项保持。下方“下一未确认”是历史。

[本轮原生数值资格](../outputs/modelopt_conv3_address_20261029_v1/preparation.md)。复用原ONNX权重Q和精确S32 oracle；生成/真实各9830400整数和I8匹配，三版完整18Conv各19660800B相等。没有新完整AP/逐类val或全模型MAC份额，原精度门槛不降低；sanitizer历史不可用不当新通过。


## model.3空间复用完整收尾：候选不晋级（2026-10-29）

**本轮空间复用候选不采用、不晋级完整模型，继续保留copy4_l5，C1主评估。** 原生INT32/INT8及完整18Conv生成/真实数值通过，其余17Conv实际实现保持，但完整邻域四组配对全部更慢，原≥5%门槛失败。8C1/2独立Profile/4硬件报告全部完成，121local/213hardware raw三方逐字节审计一致，72映射Kernel/28次单批重放/76实际指标与完整SASS通过。原482资格/1准备JSON/6新源码、旧7334/779及27core保持；所有本批入口禁止重启。

本次没有新完整Engine、548val、逐类AP、完整模型FPS或C2结果，不把原父AP移给候选；权重/尺度/敏感FP16/额外矩阵MAC保持。sanitizer实际不可用不是通过，85/921/兼容仍OPEN；四路720p H264各15、60检测/72容量及原E2E零丢帧1h24h目标未验收。下方待认证/正在采集条目均为历史。

[本轮数值与性能分判](../outputs/modelopt_conv3_reuse_20261029_v1/local_result.md)。目标两类夹具各9830400个S32与独立oracle相等，debug/production I8与原生相等，18Conv各19660800B相等。原敏感度/ModelOpt预算不变，实际IMMA矩阵工作相同；没有完整候选精度退化结论或新AP。sanitizer能力缺项与精度问题分别保留。


## model.3空间重用候选原生资格通过（2026-10-29）

**本轮已获确认并完成独立原生资格，C1主评估；正式性能和新NCU待终端sudo认证。** 新study `outputs/modelopt_conv3_reuse_20261029_v1`，父copy4_l5保持。唯一空间去重staging候选已实际实现CUDA/V3：完整原18Conv生成/真实逐字节一致，其余17Conv实际Tactic/格式/融合保持，1145旧cache不改/新增3key；不是重跑旧最近Tactic或全局参数搜索。26项协议检查及两真实入口各89资产预检通过。

仅在原完整邻域≥5%均值且四配对都快后才完整Builder5/548val原逐类线与C1主RAW/资源/尾延迟、C2对照。当前没有新完整Engine/AP/FPS/采纳；旧已完成入口禁止重启。实际sudo-n需密码，唯一新入口本study的run_local.sh，8C1/2Profile/两目标38指标和SASS，日志自动取回。原四路720p H264各15FPS、60/72容量及原E2E零丢帧1h24h、85/921/兼容OPEN保持。下方“下一model3未确认”均为历史。

生成/真实各9830400个INT32累加值匹配独立精确oracle，debug和生产INT8均匹配原生；完整18Conv各19660800B相等。权重Q来自原ONNX量化器，scales/bias不改，原AP/AP50/逐类线不降低。尚无候选完整val/AP；历史真实局部激活不能冒称新父完整Engine的精确中间捕获。sanitizer因GPU debugging disabled不可用，不计通过，详见[质量与能力边界](../outputs/modelopt_conv3_reuse_20261029_v1/preparation.md)。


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


本轮无完整候选质量数据：全部half位型B1..4由与生产库机器码一致的独立CUDA检查器通过，实际B4完整15Conv生成/真实逐字节一致；独立B1 TensorRT格式协商失败保留。性能局部晋级未过而停止完整构建/548val，不把旧P3 AP移给候选，不降低0.5/1/2pp或RAW0.01ms门槛。INT8/FP16有效MAC占比、权重尺度、敏感节点及量化误差预算保持；NCU错层是采集身份故障。四处新提案若确认仍需独立图/完整数值/性能和条件全val。


**10-29当前FP16布局copy已全部结束，候选不晋级，保留P3；C1主评估/C2容量对照。** 完整15Conv四对快但均值未过原5%线；局部数值通过与性能资格分开，没有新完整Engine/548val/AP。8轮/2Profile和正确硬件两目标35×2指标、66映射/28重放、121+214 raw三方审计一致；原105误采失败保留，修复后所有数据闭合，无待sudo/待续采。下一仅提案四处同形状copy统一图改写，需要确认，尚未启动。结果与完整资源见[报告](performance-optimization.md#fp16布局copy完整结论2026-10-29)。下方待认证/运行中均历史，本批入口禁止重启。


数值与性能分开：B4生成/真实完整15Conv各39,321,600B一致，全部half位型B1..4是独立机器码检查器资格，不是四份TRT Engine通过。局部性能未晋级，无新完整Engine/AP，不把原P3 AP填给候选。没有改变量化权重/尺度/敏感FP16、原0.5/1/2pp与RAW0.01ms门槛或有效INT8/FP16计算占比。此次NCU错误层是采集身份问题，不是量化精度问题。


**10-29当前FP16布局copy：局部数据已审计，未通过原晋级门槛，保留P3。** 完整15Conv四配对均快但均值未达原5%线；8轮/2Profile和121 raw已三方审计一致，不继续完整Engine/548val。硬件首目标因NVTX正则取到另一处同名copy而被身份检查拦截；原失败保留，独立修复17回归/板端107资产预检通过，只待补3份报告。原run_local/native不重启，唯一补采为本study的run_counter_repaired.sh，需交互sudo，助手自行取回读取。完整结果与资源见[报告](performance-optimization.md#fp16布局copy局部结果与硬件补采2026-10-29)。下方待首次采集/无formal均历史。


本轮只有copy原生资格：独立机器码一致的CUDA测试覆盖B1..4全部half位型，实际生产TensorRT路径只验B4完整15Conv生成/真实输出。独立单节点B1 Engine格式协商失败不得改写成已通过；输出一致也不代替完整548val/逐类AP。未改ModelOpt量化参数、敏感FP16或INT8计算份额，性能与精度继续分开判定，原P3质量资格保持。


**10-29当前FP16布局copy已确认并完成原生资格，待正式采集终端认证。** 生成/真实完整15Conv逐字节一致、全部原Conv与native kgen保持；全部half位型B1..4使用与生产库机器码相同的独立检查器通过，独立B1 TensorRT oracle格式限制保留。唯一16B直接copy候选，22项检查/18caller、两个真实入口各91资产通过。原P3保留、C1主评估，尚无正式性能/NCU或新AP。见[机制、证据与唯一入口](performance-optimization.md#fp16-chw32hwc8布局copy准备2026-10-29)。



本轮数值资格：目标/完整18Conv、生成/真实四对输出各4,915,200B逐字节一致，图/权重/尺度/敏感FP16原样。性能资格失败，故不触发完整548val/逐类AP，不把原P3 AP移给候选。没有精度问题证据，但局部等值也不证明全模型验收；原0.5/1/2pp门槛保持。下一格式copy若确认，应纯bitwise保存half位型，保留原生SiLU/Add/Q及原尺度。


**10-29当前：model.5单因素实验全部收尾，不晋级候选，保留P3，C1主评估/C2容量对照。** 原生四组bitidentity通过，正式完整邻域四配对均慢；8轮/2Profile/4硬件报告、121+213 raw和72映射/28重放/76指标两端独立审计一致，14逻辑采集退出0。本批所有入口禁止重启。权重重取减少没有转化为整体收益，完整同轮结果/温功频率及原因见[报告](performance-optimization.md#model5复用取舍完整结论2026-10-29)。没有新全模型AP/FPS或视频验收。下一大步仅建议m2剩余FP16格式copy，需确认；下方待认证/运行中均为历史。



**10-28当前model.5原生资格与采集准备完成，待交互sudo。** 四组目标/完整18Conv输出byteexact；37实际层只改目标Tactic两字段、1704cache一key。唯一权重/输入复用交换候选，26工具检查/18caller和两个真实入口各102资产通过，尚无正式性能/新NCU/完整AP。原P3保留，C1主评估。详见[本轮选择与入口](performance-optimization.md#model5权重复用候选原生资格完成2026-10-28)。下方“正在cache/尚未选候选”为历史。


**10-28当前：model.5已获确认，C1主评估、C2容量对照。** 精确18Conv邻域与计算/流量账本通过，旧同函数14指标仅作有身份限制的历史证据；正在提取必要夹具与原生缓存，尚未选候选。原P3保留，旧model3全部结束封存，不重启。见[准备与执行范围](results/modelopt-conv5-preparation-2026-10-28.json)。


本轮仅原生局部目标和18Conv生成/真实四组逐字节输出通过；性能门槛失败后未触发完整548val/逐类AP或C1C2整模型测量，不为候选填入旧P3 AP。原P3完整质量资格保持。切换C1主评估不降低任何质量/RAW门槛；原MAC比例与敏感FP16边界不因本轮Tactic改写，实际Tensor指令计算量另有硬件账本。


**10-28当前：model.3完整单因素实验已结束，不晋级候选，保留P3。** 原生四组byteexact；完整18Conv邻域四配对都快但未达原5%线。8轮/2Profile/4硬件报告、121+213 raw、72映射/28重放/76指标全部两端独立审计，14逻辑采集退出0，无活动GPU，所有本批入口勿重启。用户最新要求已落实：后续C1主评估，C2容量对照；本轮原本即C1，无重测。详见[完整结果、硬件归因与C1温功频率](performance-optimization.md#model3完整结论与c1主评估修订2026-10-28)。下一仅建议model5证据研究，尚未启动；下方待认证/正在运行均为历史。



**10-28当前model.3单因素研究：原生资格和采集准备已完成，待交互sudo。** 目标及完整18Conv邻域的生成/真实四组输出逐字节一致，全部18Conv匹配原P3实际格式；39个运行层只改目标Tactic两字段，1145cache只改1key。26项工具检查、18caller依赖闭包、两个真实板端入口各102资产预检通过，无活动GPU任务、无正式measurement目录。唯一待运行入口为本批run_local.sh：8轮完整邻域/2独立Profile/两版各单批映射和38指标及完整CSV SASS，日志自动取回。原P3与精度线保持，尚无新完整AP/FPS或采用结论；≥5%均值且四对快后才条件完整Builder5/548val/C1C2。见[准备与身份](results/modelopt-conv3-preparation-2026-10-28.json)。下方“model.3待确认/正在原生资格”为历史。


**10-28当前model.2 cv2实验全部结束，不采用备选Tactic，保留原P3完整模型参照。** 原生生成/真实四组byteexact通过；完整17Conv邻域原筛选失败，故无新完整Engine/548val/AP/C1C2。8轮/2Profile及4硬件报告、70映射action/28重放/76指标已两端独立审计。真实grid/IMMA排除额外padding计算，更多读取与shared服务量没有换来驻留收益，不能由occupancy或单个stall改善推断加速。五主文档和双报告已维护；全部本批入口禁止重启，当前无GPU任务。见[最终结果与完整资源](performance-optimization.md#model2-cv2完整结论与下一步2026-10-28)。下一新大步仅建议model.3 3×3/stride2研究，待确认；四路60/72仍未验收。

**10-28当前model.2 cv2局部筛选已失败，保留原P3完整模型参照。** 8轮/2Profile和121项原始文件两端审计一致，四组候选均慢，不触发完整Engine/548val/C1C2。参考两份硬件报告已成功采到；源码校验因CLI长函数名自动换行误判，已用同report CPU CSV导出恢复，原严格解析器不改，参考38指标/13重放/资源全过。只剩候选2份报告，需运行独立续采入口；旧run_local勿重启。详见[本轮局部结果与续采](performance-optimization.md#model2-cv2局部负结果与硬件续采2026-10-28)。没有新完整AP或FPS、没有精度放宽、没有视频验收。

**10-28当前model.2 cv2候选只通过局部原生数值资格。** 生成/真实完整17Conv邻域各9,830,400B、生成/真实单目标各39,321,600B，四对输出均byteexact；真实41层仅目标TacticName/Value变化。另加正式单批profiler边界的诊断检查器已在两版真实输入上保持输出SHA。没有完整候选Engine或新548val/AP，不能迁移原P3 AP，也不能把局部等值称为完整质量通过。原权重/尺度/敏感FP16与0.5/1/2pp线保持；只有完整邻域原≥5%/四配对性能门槛通过，才触发独立完整Builder5/548val/逐类与C1/C2验收。详见[本轮准备](results/modelopt-conv2-local-preparation-2026-10-28.json)及[整模型记录](performance-optimization.md#model2-cv2-tensor-core研究准备2026-10-28)。质量、性能、硬件效率三类结论分别判定。

**10-28当前终态：P3完整实验已结束，保留P3候选为后续Batch4/Context2模型优化参照。** 原548val/全部原精度线、16轮B4C1/C2和2Profile、273项正式原始清单已两端独立审计，18进程退出0。所有本批入口勿重启，无剩余GPU/采集任务；完整数据及温功频率见[正式结果](performance-optimization.md#p3整模型正式结果与取舍2026-10-28)和[JSON](results/modelopt-p3-performance-2026-10-28.json)。下一大步仅建议model.2 cv2 Tensor Core效率研究，待确认；四路60/72与视频验收仍未完成。

InputPacking16B本轮性能筛选失败，未开展完整Engine/548val，不能把局部逐值资格称为全模型精度通过，也没有新AP失败。生成/真实量化、全部padding、两组完整首层和Batch1/2/3/4原生资格保持；24个实际硬件重放输出与冻结原生输出一致。原m.1及全部AP/AP50/逐类0.5/1/2pp门槛保持，精度与性能分别判定。见[本轮结论与资源](performance-optimization.md#16b映射正式结果拒绝候选保留原输入packing)。

m.1独立完整548val AP28.070673%/AP50=48.074342%，对当前m.0 AP−0.050206pp、对FP16b4 AP−0.464030pp/最差bus−1.209735pp，全部原0.5/1/2损失线通过；有效INT8/FP16 MAC保持。原控制548复现冻结输出，两版各8图输入/C1C2检查通过。质量和性能分别判断：保留m.1为后续Batch4/Context2模型优化参照；未放宽精度线，块外11Tactic变化不唯一归因Plugin。 见[本轮正式结论](performance-optimization.md#m1整模型正式结果与取舍2026-10-28)。

此前m.0 Concat候选548张val已独立计分：AP28.120879%/AP50=48.089781%，相对FP16b4损失0.413825/0.343099pp，十类及全部原精度线通过；相对当前输入packing控制的AP变化仅−0.000901pp。两版8图C1/C2 raw和输入一致，控制548 raw/metadata复现父Engine。有效INT8/FP16 MAC保持，未靠更多高精度计算换取结果。完整同轮性能与资源也已通过，候选保留为后续Batch4/Context2模型优化参照；质量与性能仍分别判定，见[完整逐类与精度证据](results/modelopt-concat-native-quality-2026-10-28.json)及[正式结果](performance-optimization.md#10-28完整模型正式结果与采用决定)。

局部有限half oracle、生成与真实完整邻域逐值一致不替代全val；本轮二者已分别完成。块外12处Tactic变化保留，不能把微小AP变化唯一归因Plugin；历史工具/执行位失败未改变精度参照或门槛。本段为m.0完成时的历史建议；m.1已另行完成独立oracle与完整质量，现结论见顶部。

输入量化/packing候选完整548张val AP28.121780%/AP50=48.088977%，相对FP16 b4 AP损失0.412923pp，各类及全部原损失线通过；两版各自8图输入/C1C2 raw一致，控制548 raw/metadata与原参照逐字节一致。新全模型独立计分，性能已完成同轮审计，决定限定Batch4/Context2保留为后续模型优化参照，Context1收益未确立；质量通过与性能采用分别保留。原生Cast/Q行为匹配不等于严格ONNX中间FP16舍入等价。见[完整逐类](results/modelopt-input-pack-native-quality-2026-10-27.json)与[正式结果](results/modelopt-input-pack-performance-2026-10-27.json)。

固定寻址候选`modelopt_address_20261027_v1`已通过局部原生逐值参考及独立Builder5完整548张val，AP28.121780%，全部原门槛保持；整模型正式性能已结束，决定不采用为Engine优化基线，不改变质量通过状态。两类证据分别记录，未把旧融合AP迁给新Engine。见[完整质量](results/modelopt-address-native-quality-2026-10-27.json)和[本轮正式结果](results/modelopt-address-performance-2026-10-27.json)。

本文件集中保存输入/检测一致性、官方评测方法、ONNX/FP32/FP16 质量结果及复现。速度、内存和功耗统一见[性能优化全过程](performance-optimization.md)；资产身份、11 类与 head 契约见[模型分析](model-analysis.md)。

**2026-10-26仅修订系统负载：四路各15 FPS、总≥60 FPS、优秀容量≥72 FPS。** [当前标准](results/four-stream-targets-2026-10-26.json)保留原分辨率、模型输入、延迟、零丢帧和1小时/24小时要求。ModelOpt候选相对既定FP16参照的AP损失≤0.5pp、AP50损失≤1pp、各类AP损失≤2pp等原质量线不变，既有FP16等价性线也不放宽；不因帧率下调自动接受新模型或更低精度。精度是否通过与系统性能是否达标分别判定，MAC计算代价继续独立记账。原24 FPS素材若需制备15 FPS输入，须保存离线选帧映射并检测冻结输入的全部帧；不由帧数减少推断AP提高，也不将现有DET质量结果当作视频质量已验收。

## 验证分层与当前结论

固定寻址完整Engine已独立通过548张val：AP28.121780%/AP50=48.088977%；相对FP16 b1的AP/AP50损失0.397374/0.330391pp，相对b4为0.412923/0.343903pp；十类均过原2pp损失线，最大损失motor0.878448pp。两版各自8图C1/C2输入/raw一致，控制全val与旧参照逐字节一致。新Builder发生块外Tactic变化，不能用局部逐值一致替代全模型计分；本次已实际完成后者。逐类/原生MAC/身份见[完整资格JSON](results/modelopt-address-native-quality-2026-10-27.json)，性能已完成同轮审计，采用决定与资源见[本轮结果](results/modelopt-address-performance-2026-10-27.json)。

新批次`modelopt_fusion_20261027_v1`已完成原生构建及548张val，候选AP28.120879%/AP5048.089781%；相对FP16 b1/b4 AP损失0.398275/0.413825pp，AP50损失0.329586/0.343099pp，各类AP损失均≤2pp，全部原门槛通过。两版各自8图C1/C2输入/raw检查通过，控制548张raw/metadata与原参照逐字节一致。修正版局部Plugin与实际TensorRT参考4,915,200个有效元素逐值一致；首版3557处差1已封存并以原生舍入证据修正，不放宽容差。小型子图逐值一致与完整val为两项独立证据；同轮性能现已完成，整Engine无容量收益，因此当前实现不采用，质量通过状态保留。相对控制AP增加0.047317pp，但motor/car/pedestrian/bicycle分别下降0.186824/0.086909/0.084262/0.046381pp；全部十类及对FP16 b1/b4比较见[实测JSON](results/modelopt-residual-fusion-performance-2026-10-27.json)。块外12处Tactic变化也可能影响完整模型输出，未证明AP变化由局部Plugin唯一造成。Plugin SHA/版本/预加载环境进入质量和计时身份，控制/候选加载同一库，原Runtime二进制保持。

10-27本轮已授权单个`model.2.m.0`补零图优化，精度与性能仍分别验收。父图原权重/原通道尺度和敏感边界保持，但原生tactic/归约仍可能改变结果，所以新Engine必须通过548张val、相对FP16 batch1/batch4的AP≤0.5pp/AP50≤1pp/各类≤2pp损失线及原输入/context检查。当前ONNX合法、5项结构保护及FP64局部算术参考通过；8图主机CUDA的块输入逐值一致、块输出和全输出不逐值一致，未据此宣布精度通过或修改数值容差。548张原生val现已计分：控制AP28.073562%/AP5048.073620%，候选AP28.011383%/AP5048.047954%；候选相对FP16 b1/b4 AP分别损失0.507770/0.523320pp，均超过0.5pp门槛，AP50与逐类AP仍过线。两版smoke输入及各自C1/C2 raw逐字节一致，控制548张输出与原参照逐字节一致；这些不能推翻候选总体AP失败。候选不得采用；本轮性能明确标记诊断，不降低门槛。完整状态见[本轮分析](results/modelopt-deep-graph-analysis-2026-10-27.json)和[性能主文档](performance-optimization.md#全图审计与首个局部图优化2026-10-27)。

本轮原Engine SHA `3554358b27cb1b7130d2a2d59cad639e17d5e5c5e77f71e611539620c20f3343`，候选`8dab4a227ec93c7ae49c5326c9d60a2bf368ad4a1be2fb4c5316c04f806ce575`。候选相对控制AP下降0.062179pp，其中tricycle−0.441798pp、bicycle−0.175655pp、pedestrian−0.169259pp，bus+0.579003pp、truck+0.273424pp；完整十类在[本轮质量/性能JSON](results/modelopt-deep-performance-2026-10-27.json)。FP64局部嵌入参考一致而原生输出变化，且块外14处Tactic也变化，支持数值路径已改变，但未隔离到某一Conv的独立AP因果。16轮诊断RAW审计通过只证明本轮计时数据合格，不能覆盖总体AP失败。原质量保护拒绝及显式诊断切换保留在`outputs/modelopt_deep_20261027_v1/quality_failed_transition/`，原阈值、失败记录和历史85/921状态均不变。

| 层级 | 目的 | 目前状态 |
|---|---|---|
| 像素/几何 | 检查 resize、letterbox、RGB/CHW、坐标还原 | 63 个合成用例和四图回归已通过，板端 CPU/CUDA 已验证 |
| 四图检测 | 检查输入、raw、框/分数/类别和 NMS | 固定参照数量 99 / 95 / 12 / 0，修复后通过 |
| 每划分 8 图 | 验证真实尺寸覆盖、raw/input 和导出计分工作流 | FP32/FP16 两划分均通过 |
| 全量 DET | 比较 548 张 val 与 1610 张 test-dev | ONNX、TRT FP32、mixed FP16 完成对照 |
| 原始 PyTorch 全量 | 用 best.pt 直接作为完整精度参照 | 待完成；不能用四图代替 |
| 官方 MATLAB 执行对照 | 独立验证 Python 移植的运行时等价性 | 待完成，matlab_parity_verified=false |

小样本完成不等于全量 AP；进程结束、raw 导出、计分、比较与质量验收也不是同一个状态。

## 输入一致性问题如何定位

### CUDA 插值差异

`wide_odd` 中 CUDA 与 CPU 输入只差一个灰度级，却使检测从 95 变为 96，原验收停止。检查实际输入与坐标计算后，CUDA 对齐 OpenCV INTER_LINEAR 的 11-bit 定点权重、阶段截断、边缘复制和取整，避免 FMA 改变权重量化；63 个合成用例、四图模型回归和实际板端 CPU/CUDA 检查通过。

没有修改模型、参照、阈值或数量要求。原像素数学主机回归只验证 CPU 模拟和 ONNX，真实 CUDA 另外在 Jetson 验收，两者分别记录。

### Python/OpenCV 输入差异

2026-10-19 首次 Python 四图出现 99/96/13/0。两次 GPU raw 重复，CPU 对照和 GPU raw 的 CPU NMS 同样出现差异；捕获输入发现 `wide_odd`、`tall_odd` 分别有 265180、246580 个通道与参照相差一个 uint8 灰度级。

主机保持相同 ONNX、阈值和后处理，仅回放板端输入，即复现数量和框差异，证明输入改变足以触发该失败。原诊断目录 `outputs/python_diagnosis_20261019_v1/`，回放证据为 `outputs/python_resize_root_cause_20261019/host_onnx_board_input_replay.json`；隔离候选结果另见[OpenCV 验收 JSON](results/jetson-python-opencv-2026-10-19.json)。不能仅凭 GPU 架构警告把问题归因于 CUDA。

先隔离验证 opencv-python 4.11.0.86，再正式替换原 5.0.0.93 并重新验收，其他受跟踪包版本不变。四图 uint8 差异均为 0、GPU 检测恢复 99/95/12/0、框通过原容差；不把兼容性修复写成单独的性能提升。

部署比较保留原检查：检测数量/类别一致，输入允许一个灰度级、框 1 原图像素、confidence 0.01、IoU≥0.98。候选 OpenCV 的 uint8 检查采用更严格的逐值相同；这些是不同检查环节的范围，不互相替代。

## 官方 DET 计分方法

当前主协议为 `visdrone-det-toolkit-0054457-python-port`，固定 [VisDrone DET Toolkit commit](https://github.com/VisDrone/VisDrone2018-DET-toolkit/tree/005445782213e20cb91bc50a597db3dd949e749a)，保留官方源文件，按其行为移植 Python。原 `visdrone-det-python-macro-v1` 仅作历史诊断及预测来源，不作为当前主成绩。

| 官方逻辑 | Python 对应与保留行为 |
|---|---|
| dropObjectsInIgr/createIntImg | 联合像素 mask、MATLAB 半数远离零取整、1-based 积分查询；覆盖率≥0.5 剔除 GT/DT |
| saveAnnoRes | 保留原 GT score 反转和行序 |
| compOas/evalRes | 普通 GT 优先、ignore 用 IoD 多次吸收、同分稳定、同 IoU 选择最后 GT |
| VOCap/calcAccuracy | VOC 积分、原行序 1/10/100/500 框预算、原类别权重和召回分母 |

保留重复 evalClass 的图片出现次数权重，不改成十类等权；保留 score=0 个体 GT 的召回分母。others 占检测预算但不计官方十类指标。IoU 阈值保持 MATLAB colon 0.5:0.05:0.95 的双端生成及浮点边界；百分数矩阵按重复类别索引和列主序平均后转为 JSON fraction。

主机通过边界用例、独立逐行 Python 参考、随机多图 AP/AR 和匹配、五张真实图忽略区及完整指标对照；容差 1e-12。参考文件不导入生产评测模块，但它仍是 Python 参考，不是实际 MATLAB 执行真值。不能称为官方平台认证或已完成 MATLAB 数值等价验证。

## ONNX FP32 与 FP16 全量结果

以下均为同一固定协议，val 548 张、test-dev 1610 张，raw One-to-Many、640 输入、全部 11 类、conf=.001、class-aware NMS IoU=.7、候选保存上限 8400；图片、GT、模型源和后处理匹配。板端 CUDA 预处理/TRT raw 输出，主机共享 NMS 和计分。测速使用 C++ `.25/.7/300`，不与此质量范围混淆。

| 划分 | ONNX AP50–95 % | TRT FP32 AP50–95 % | mixed FP16 AP50–95 % | FP16−FP32 百分点 |
|---|---:|---:|---:|---:|
| val | 28.511637 | 28.511697 | 28.507261 | −0.004436 |
| test-dev | 26.101467 | 26.101465 | 26.096381 | −0.005084 |

| 划分/指标 | TRT FP32 % | mixed FP16 % | 差值（百分点） |
|---|---:|---:|---:|
| val AP50 | 48.420947 | 48.426119 | +0.005171 |
| val AP75 | 28.244806 | 28.227173 | −0.017632 |
| test-dev AP50 | 43.765081 | 43.763391 | −0.001690 |
| test-dev AP75 | 26.963711 | 26.962782 | −0.000929 |

ONNX 原基线还记录 AR500：val 38.419%、test-dev 35.683%。完整七项指标、各类别 AP/AR 及差值保留在 JSON 和本地计分输出；当前尚未完成原生 best.pt 的完整 Precision/Recall 与小目标/密集目标专项对照，不用单个 AP 汇总代替这些待办。

FP32 相对 ONNX 的 AP50–95 差为 +0.000060/−0.000001 个百分点；FP16 相对 FP32 为 −0.004436/−0.005084。两种对照均通过项目明确选择的**绝对 AP50–95 差≤0.1 个百分点**工程检查线，非 VisDrone 官方要求。这不表示每类、每个指标或检测框逐位不变。

FP32 每划分 8 图实际输入最大误差为 0；两划分 8400 候选均未截断。官方 500 框预算饱和图片 val/test-dev 为 14/42 张，保留预算规则。少量非正宽高候选按 C++/主机共同规则在 NMS 前剔除并计数；非有限值和非法分数仍失败。

证据：[官方源码 ONNX 结果](results/official-quality-2026-10-18.json)、[TRT FP32 结果](results/tensorrt-fp32-quality-2026-10-19.json)、[FP16 结果与逐类差值](results/tensorrt-fp16-quality-2026-10-19.json)。旧 FP16 JSON 中 performance_pending 是当时状态；其后已完成的测速以[四阶段独立结果](results/optimization-four-stage-2026-10-19.json)为准，保持旧数据原样。

## 导出计分与完成标记

质量工具冻结图片顺序、原图/GT、ONNX/head、源码、设备和 Engine 身份。两划分各 8 图先覆盖全部 3/6 种尺寸，再分散补图；匹配的小样本 gate 通过后才允许全量。

| 标记 | 证明什么 |
|---|---|
| JOB_READY.txt | 主机准备 job 完成，不代表模型运行通过 |
| SMOKE_EXPORT_COMPLETE.txt | 板端小样本 raw 导出完成 |
| SMOKE_COMPLETE.txt / smoke_gate.json | 主机输入数值、计分和小样本检查通过 |
| EXPORT_COMPLETE.txt | 板端完整 raw 导出完成，尚未代表完整 AP 验收 |
| COMPLETE.txt | 对应完整计分完成 |
| COMPARISON_COMPLETE.txt | 比较完成；没有指定容差时不推断已验收 |
| REVIEW_REQUIRED.txt | 指定 AP 检查超限，保存报告并停止继续测速 |
| performance_gate/quality_gate.json | 两划分满足本次容差，并绑定 Engine/runner/设备/源码 |
| PERFORMANCE_COMPLETE.txt | 对应未挂 profiler 的性能测量与审计完成 |

每张 raw 输出 504000 字节，完整两划分约 1.09 GB；smoke 每图还保存约 4.92 MB 输入。原始大输出保留本地，不纳入 Git。

## 复用现有导出重新计分

已有完整 ONNX 预测时，主机重计分不加载模型、不重跑 NMS、不改写或重排原预测：

```bash
(
  set -euo pipefail
  score_dir=$(mktemp -d outputs/official_quality_$(date +%Y%m%d_%H%M%S).XXXXXX)
  for quality_split in val test-dev; do
    .venv/bin/python tools/score_visdrone_official.py       --source-run "outputs/quality_baseline_20261018_K8qrSl/$quality_split"       --output "$score_dir/$quality_split"
  done
)
```

来源必须有完整 run.json、images.jsonl、predictions 和 COMPLETE.txt；原图/GT/预测集合、数量与哈希核对。开始和结束重新检查输入，保证计分期间固定，不能倒推证明旧预测自生成后从未改变。

已有 FP16 全量 raw 在主机 `outputs/trt_fp16_20261019/pulled/`，只需新建计分输出，无需重建 Engine 或重新导出：

```bash
(
  set -euo pipefail
  rescore_dir=$(mktemp -d outputs/fp16_rescore_$(date +%Y%m%d_%H%M%S).XXXXXX)
  for quality_split in val test-dev; do
    .venv/bin/python tools/score_trt_quality.py       --export "outputs/trt_fp16_20261019/pulled/${quality_split}_full"       --output "$rescore_dir/scores/${quality_split}_full"
  done
  .venv/bin/python tools/precision_benchmark.py prepare     --fp32-scores outputs/trt_quality_20261019_v2/scores     --fp16-scores "$rescore_dir/scores"     --max-ap-delta-pp 0.1     --output "$rescore_dir/performance_gate"
)
```

正确时看到 val 548 张、test-dev 1610 张完整计分和两份明确的 acceptance=pass，随后生成 quality_gate.json。通用文字 `No accuracy acceptance is inferred when no tolerance was requested` 不是本次失败的依据；检查实际传入容差与 summary 的 within_requested_ap_tolerance/acceptance。

全新机器没有预测时才运行 `tools/evaluate_visdrone.py --split val|test-dev --output NEW_DIRECTORY` 建立新 ONNX 完整导出，默认使用同一官方源码协议；limit=8 只能作为 smoke。完整 job/build/smoke/full 以及断连续跑的分步操作保留在[原 TensorRT 工作流](archive/2026-10-21/docs/tensorrt-quality.md)与[原 FP16 工作流](archive/2026-10-21/docs/tensorrt-fp16.md)，当前已完成批次不要从头重复运行。

## ModelOpt 首版 INT8 精度对照（2026-10-23）

本机 RTX 2070 SUPER 已完成 ModelOpt 0.47.0 的 256 图 CUDA 校准与显式 INT8 Q/DQ 导出，Jetson Orin 原生 TensorRT Engine 已构建并实际推理。使用同一 FP32 I/O、raw O2M、外部 class-aware NMS 和冻结的 27 个源码文件；质量参数仍为 .001/.7/8400。四个冻结输入及 val 8 图 smoke 的输入 max_abs 均为 0，完整 val 的 548 个图片/标注哈希、类别顺序和计分协议与 FP16 一致。完整日志、raw、预测和比较在 `outputs/modelopt_int8_board_20261023_v1/`，精选身份、参数与结果在[本轮 JSON](results/modelopt-int8-first-comparison-2026-10-23.json)。

| val，548 图 | mixed FP16 % | ModelOpt INT8 % | INT8−FP16 百分点 |
|---|---:|---:|---:|
| AP50–95 | 28.507261 | 21.320954 | −7.186307 |
| AP50 | 48.426119 | 41.356418 | −7.069701 |
| AP75 | 28.227173 | 20.192918 | −8.034255 |
| AR500 | 38.405175 | 33.362517 | −5.042658 |

**首版精度未通过，不能作为可部署替代版。** 相对 FP16 的预定项目检查线为 AP 下降≤0.5、AP50≤1.0、逐类 AP≤2.0 个百分点；这不是官方阈值。十个评分类别均超出逐类 AP 下降线：pedestrian −9.493562、people −6.224861、bicycle −2.934720、car −12.242668、van −5.761449、truck −6.443462、tricycle −4.702022、awning-tricycle −3.320334、bus −8.317907、motor −8.301067 个百分点。性能另测，不能用加速抵消精度不合格。当前不运行 test-dev 最终对照，避免在 val 未解决时用最终评价集反复指导调整。

只读诊断还发现：在 FP16 最大类别分数≥.25 的 140466 个原始 anchor 上，两版类别 argmax 一致率为 97.832928%；同位置 xywh 绝对误差的均值/P95 为 0.878356/2.609375 个 640 输入像素，最大 189.78125。质量预测文件中分数≥.25 的行数从 34172 增至 52790；这是 max_det=8400 的质量输出，不能当作 max_det=300 的部署检测数量。分数与定位均发生变化，尚不能据此断言某层、Entropy 或样本数就是原因。raw 中非正宽高候选从 FP16 的 3 个增至 INT8 的 3735 个，其中高于 .001 质量阈值的分别为 0/2735 个；达到官方 500 行评价预算的图片分别为 15/169 张。两版均未达到保存候选的 8400 上限，计分预算及剔除规则保持相同，不能通过改阈值或预算掩盖差异。

场景诊断按 GT 预先定义图片子集，并复用同一计分函数：至少 100 个有效普通 GT 的密集图片 111 张，AP 为 26.178197%→19.578787%，下降 6.599410 个百分点；至少 20 个普通 GT、且其中至少一半投影面积小于 32² 的图片 479 张，AP 为 28.084284%→20.997393%，下降 7.086891 个百分点。两个子集可重叠，评价包含子集内全部目标，**不是官方 AP_small 或新的验收线**。详情在该批次 `val_diagnostics/diagnostics.json`，原始输出和预测哈希均逐项复核。

下一步精度调查应先定位误差开始放大的层和尺度/饱和情况，固定 256 图只改变一个主要因素。可据证据选择单独对比 Max、扩大具有明确覆盖缺口的 train 子集或保留少量敏感计算的 FP16 路径；不预先整段排除 Detect，也不由 FP16 耗时排名推断敏感性。原生 PT 全量 AP 与 MATLAB parity 仍待补，当前结论仅相对已验收 FP16。

## 量化敏感度与误差传播研究（2026-10-23）

用户确认开展敏感度分析，并明确新增[《量化误差传播分析》](reports/quantization-error-propagation-2026-10-23.md)。已经完成17个主机GPU完整val对照、32图/197个激活边界的局部与累计误差，以及2个Jetson原生Engine的完整val；[研究JSON](results/modelopt-sensitivity-2026-10-23.json)保存身份、逐类恢复量、原生输出反事实和范围。

固定首版256图/Entropy尺度，不重新校准，只旁路指定Q/DQ对，保留尺度和权重字节不变。主机回归分支回退使AP恢复4.915083pp，分类分支恢复1.034882pp；前者分数逐元素不变，后者框坐标逐元素不变。细分后，三个回归末端输入激活边界回退恢复4.058868pp，相应末端权重回退仅恢复0.031001pp。该排名依赖首版上下文，组间效果不能相加。

Jetson匹配高精度控制AP为28.366280%，仍比原mixed FP16低0.140981pp，未满足历史0.1pp等价线。原生三边界回退候选AP为25.323985%，相对首版21.320954%恢复4.003031pp，但仍比原FP16低3.183276pp，**未通过首版INT8质量目标，不运行test-dev最终验收，也不替换部署Engine**。两版8图输入max_abs均为0。

原生重建后分数也有变化，不能套用主机分支逐位隔离结论。完整val的post-head反事实计分：候选框+首版分数AP=25.336788%，首版框+候选分数AP=21.223488%，支持该候选主要改善定位。它们是诊断组合，不能部署。中间统计显示三个回归末端激活31%–35%的非零值被量化为零，局部误差能量99.95%–100%来自范围内舍入，不能把掉点笼统归因于饱和或直接认定Max/扩图最优。图示、逐类表和全部边界详见专题报告；原生融合内部仍未逐指令归因。

## 条件敏感度与计算代价后的原生质量（2026-10-23）

用户补充精度恢复应同时比较牺牲的INT8计算。本轮冻结首版256图/Entropy尺度，复用旧17个筛查，新增19个主机CUDA完整val；先改变激活回退位置，细化第19组后再恢复已转FP16计算的24个卷积权重精度，静态MAC代价不增加。保留的初始化参数字节不变，没有重新校准或用test-dev调参。完整选择/逐类指标和身份在[本轮JSON](results/modelopt-conditional-precision-2026-10-23.json)，过程见[传播报告](reports/quantization-error-propagation-2026-10-23.md)。

| Jetson完整val，548图 | AP % | 相对原FP16 AP差pp | AP50差pp | 最差单类AP差pp | 全部质量线 |
|---|---:|---:|---:|---:|---|
| A：第19组回退 | 28.073212 | -0.434049 | -0.434053 | -0.804362 | 通过 |
| B：外层精简+权重精度恢复 | 28.082309 | -0.424952 | -0.341536 | -0.776260 | 通过 |

两版8图输入max_abs均0，完整图片/GT、FP32 I/O、raw O2M、.001/.7/8400及27个质量源码身份与原FP16一致。AP下降≤0.5、总体AP50≤1、每类AP≤2个百分点三项同时满足；逐类AP50不是本项目约定的额外硬门槛。B较首版INT8恢复6.761355pp，保留280对Q/DQ，不是全部FP16。原生Engine A/B SHA256分别为 `c0cb9b34171c97bcd42467798781203fc0bf9db8a7233f0c24e84c2a0ba01642` / `59748a51ffcb9a2186ec93bbe8e98b84d885b1556d32f9b9fb549fa4fcd42477`。

| 类别 | A相对FP16 AP差pp | B相对FP16 AP差pp |
|---|---:|---:|
| pedestrian | -0.576543 | -0.665526 |
| people | -0.555705 | -0.545925 |
| bicycle | -0.434928 | -0.334071 |
| car | -0.592970 | -0.551715 |
| van | -0.227504 | -0.186640 |
| truck | +0.238276 | +0.041518 |
| tricycle | -0.180199 | -0.038579 |
| awning-tricycle | -0.407915 | -0.157002 |
| bus | -0.140897 | -0.776260 |
| motor | -0.804362 | -0.737429 |

较少FP16计算不自动意味着更快；两版同轮纯推理和分离Profile已经通过审计，详细时延与全部温度/功耗/频率在[性能主文档](performance-optimization.md)。截至10-23，本步是相对accepted mixed FP16的val检查通过，完整应用尚未验收；10-24当前原生副本的图片请求短测结果见下一节。原生PT全量参照、MATLAB parity、test-dev最终对照和长期稳定性仍未完成，部署FP16未替换。0.141pp的匹配高精度控制差值仍独立保留，未通过放宽历史0.1pp线处理。

## 当前环境原生副本的精度复验（2026-10-24）

用户确认应用性能验收后，发现旧 FP16/A/B 在当前官方 trtexec 和 C++ 加载中均出现设备兼容性警告。原模型和结果保留；同一 FP32 ONNX/原 FP16 配方建立新对照，同一 A/B Q/DQ ONNX、尺度、保留精度位置和强类型配方建立当前原生副本。三份新副本加载无该警告，分别八图输入 max_abs=0、完整 val=548。下表对应新 Engine，不能将旧 A/B 成绩移用于本次性能。

| 当前原生 Engine | val AP % | 相对旧 FP16 差 pp | 相对新 FP16 差 pp | 质量检查 |
|---|---:|---:|---:|---|
| 新 mixed FP16 | 28.519154 | +0.011893 | +0.000000 | 通过 |
| A：第19组 | 28.075894 | -0.431367 | -0.443260 | 通过 |
| B：精简+权重恢复 | 28.043877 | -0.463384 | -0.475277 | 通过 |

新 FP16 与旧 FP16 的绝对 AP 差 0.011893pp，小于原 0.1pp 等价线；A/B 相对两份 FP16 均满足 AP 下降≤0.5pp、AP50下降≤1pp、每类AP下降≤2pp。B 相对新 FP16 的 AP 门槛余量约0.0247pp，保留完整精度，不以四舍五入改变验收。FP16 14.24%/9.13% 和 INT8 85.48%/90.58% 的原生格式 MAC 比例保持，另0.285071%仍未知/混合。

新旧原生构建的八图输入完全相同，输出和 Inspector 的融合/策略有变化；这说明相同 Q/DQ 也应对实际 Engine 重新验收，不单凭 ONNX 或尺度身份沿用 AP。它不构成某个 primitive 造成掉点的逐层证明。旧 ModelOpt 匹配高精度控制的0.140981pp差值仍独立保留；本次从原 FP32 ONNX 重建的 FP16 等价通过没有解决该另一条精度链路。完整逐类与身份在[本轮JSON](results/modelopt-application-acceptance-2026-10-24.json)。当前同轮纯推理/应用短测与分离Profile已通过数据审计，两版满足短测性能目标；优先B继续验收但其AP余量较小，保留A参照。没有替换部署Engine，PT/MATLAB/test-dev及长时稳定性限制保持。

## 冻结候选的 test-dev 对照（2026-10-24）

用户确认后，对当前新FP16、A、B各完成8图输入逐值检查与1610张test-dev原生导出/共享计分。保持同一Engine、Q/DQ尺度与保留精度位置、raw O2M及.001/.7/8400，不根据test-dev结果重新选尺度或改模型；这是冻结候选的一次确认对照。上游权重的完整训练数据使用范围未知，不能声称该数据对上游训练绝对独立。

| 当前Engine | test-dev AP % | 相对新FP16 AP差 pp | AP50差 pp | 最差逐类AP差 pp | 质量线 |
|---|---:|---:|---:|---:|---|
| fresh_fp16 | 26.093546 | +0.000000 | +0.000000 | +0.000000 | 通过 |
| A | 25.753226 | -0.340320 | -0.293287 | -0.620329 | 通过 |
| B | 25.707712 | -0.385833 | -0.278195 | -0.761557 | 通过 |

新FP16相对旧FP16 AP差-0.002835pp，通过原0.1pp等价线；A/B沿用AP损失≤0.5pp、AP50≤1pp、每类AP≤2pp。B相对新FP16的test-dev AP余量为0.114167pp。AP恢复与计算代价仍分开记账：A/B原生INT8 MAC为85.475166%/90.583635%，FP16为14.239764%/9.131294%，另0.285071%未知/混合，未因本次测试改变。

| 类别 | 新FP16 AP % | A差 pp | B差 pp |
|---|---:|---:|---:|
| pedestrian | 16.206554 | -0.344770 | -0.366472 |
| people | 7.703236 | -0.168369 | -0.221598 |
| bicycle | 5.964601 | -0.014629 | -0.050290 |
| car | 49.368312 | -0.545562 | -0.561947 |
| van | 22.563594 | -0.091655 | +0.012027 |
| truck | 30.953893 | -0.575810 | -0.761557 |
| tricycle | 13.572627 | -0.620329 | -0.224032 |
| awning-tricycle | 10.987445 | -0.468183 | -0.357375 |
| bus | 41.451944 | -0.155355 | -0.606723 |
| motor | 16.831733 | -0.479857 | -0.454810 |

三版全部图片/GT、源码和实际Engine身份已核对。精度通过允许推进B长测；原生PT全量和MATLAB运行时对照仍未完成，不宣称最终部署验收。小型[本轮JSON](results/modelopt-heldout-stability-2026-10-24.json)与原始`outputs/modelopt_acceptance_20261024_v1/`保留全部身份和日志。

本次冻结质量确认和有界持续运行现已分别通过；完整时延、温度/功耗/频率与RSS见[性能文档](performance-optimization.md#b持续运行与历史计时根因调查2026-10-24)。历史85条原因仍未知，不把新记录零失败作为旧计时修复；PT全量、MATLAB与最终视频部署范围保持待办。

## 待完成的精度工作

先固定实际 best.pt 融合推理路径、数据、预处理和外部 NMS，建立原生 PyTorch 全量参照，再与 FP16 比较 mAP50、mAP50–95、Precision/Recall、逐类 AP、框/分数偏差及小目标/密集目标样例。完成前不声称 FP16 已相对原生 PyTorch 无明显损失。

FP16 关键基线与一次逐层 Profile 已于 2026-10-22 [审计通过](performance-optimization.md#fp16-独立测速与逐层结果2026-10-22)，满足首版 INT8 PTQ 对照的前提；本次 val 的 INT8 实测与失败结论见上一节，不必先完成全部 FP16 优化。DET-train 固定代表性校准清单、哈希和随机种子，校准与诊断/最终评价隔离；按当前 Jetson/TRT 实际版本确认支持方式。原生 PT 参照可提前或在此过程中补齐；未完成时首版 INT8 先相对已有 FP16/FP32 比较，不能宣称已相对原始 best.pt 完成最终质量验收。

INT8 实验前单独约定 AP、逐类变化与场景检查线，历史 FP16 的 0.1 个百分点不自动沿用。使用相同输入/head/后处理比较 mAP50、mAP50–95、逐类 AP、框/分数及小目标/密集场景。掉点时先排除输入链路差异，再分析校准代表性、量化尺度和逐层输出误差，必要时让敏感计算保留 FP16；PTQ 仍难达标再研究 QAT。性能按[性能文档](performance-optimization.md#下一步与优化优先级)独立分析：最耗时层与最敏感层未必相同，不预设 INT8 必然更快。

2026-10-23 已选 ModelOpt 为新路线，先以 Entropy 和固定 256 图作为可验证起点；选择理由、代价与调整条件见[参数记录](performance-optimization.md#modelopt-路线与参数选择2026-10-23)。256 不是已证明的最佳数据量，Entropy 也不是本模型已验证的最优方法；覆盖、范围稳定性、逐层误差和 val 表现决定是否扩充校准或单独对比 Max。主机 GPU 执行校准与 Q/DQ 导出，只复用旧训练图片清单，不重用 ORT 的量化尺度；主机当前 OpenCV 5.0.0.93 与板端 4.11.0.86 不同，隔离工具环境应固定预处理版本并核对实际张量，不能直接认定旧 calibration.npy 合格。新批次已用固定 OpenCV 4.11.0.86 重建 256 图张量，四图输入均匹配冻结参照，并检查全部 val/test-dev 图片哈希不与所选 train 图重合；这仅是校准输入准备，不代表量化精度已通过。CPU 与 GPU EP 的数值不假定逐位一致，最终以 Jetson Engine 的输出和完整质量对照验收。ModelOpt/Autotune 的速度选择不代表质量通过，val 用于诊断和候选选择，test-dev 用作最终对照，不用于反复调尺度。

原始记录分别保留在 `outputs/official_quality_20261018_Gh5xmS/`、`outputs/trt_quality_20261019_v2/` 和 `outputs/trt_fp16_20261019/`，对应独立源码快照和质量证据不改写。

## 四路容量阶段的批量质量约束（2026-10-25）

新增batch2/4只调整专用形状常量和IO批维度，A/B权重、量化尺度及精度位置保持；这不代表新原生Engine可以继承batch1的AP。九份ONNX副本已完成静态审计和主机GPU输入/形状检查，主机A/B数值变化单独留证，原生完整val结果见本节下表。

原生验证按不同图片填充批成员，八图CUDA输入与冻结主机预处理逐值核对；context1/2额外对照缓冲与输出，六份新Engine分别完成548张val及共享NMS/官方源码Python移植计分。沿用FP16绝对AP差≤0.1pp、候选AP损失≤0.5pp/AP50≤1pp/每类AP≤2pp，不以吞吐抵消精度失败。新batch没有使用test-dev调参；原生PT全量及MATLAB parity仍待。见[阶段计划](results/four-stream-capacity-plan-2026-10-25.json)。

新增批量计分器已对旧FP16的548张冻结raw做离线回归：全部指标完全一致，548份预测文件逐字节一致。没有重新推理，也不构成新batch精度通过；证据在本批`quality_scorer_regression/review.json`，用于排除计分流程变化。


### 新batch原生val结果（2026-10-25）

18组八图的CUDA输入均与冻结主机预处理逐值一致；九份模型/batch的context1/2 raw逐值一致，同SHA batch1与旧完整导出的八图raw也逐值一致。batch1沿用已验收548图分数；六份batch2/4 Engine本轮均完成548图原生导出和共享计分。

| 模型 | batch1 AP % | batch2 AP % | batch4 AP % | 新批量结论 |
|---|---:|---:|---:|---|
| FP16 | 28.519154 | 28.380308 | 28.534703 | batch2相对batch1下降0.138846pp，超过0.1pp；batch4通过 |
| A | 28.075894 | 28.138917 | 28.114972 | batch2/4全部质量线通过 |
| B | 28.043877 | 28.067218 | 28.116036 | batch2/4全部质量线通过 |

A/B同时对当前batch1 FP16和各自同batch FP16检查AP损失≤0.5pp、AP50≤1pp、每类AP≤2pp，均通过。B batch4相对同batch FP16的AP损失0.418667pp，余量0.081333pp；这份val上B/A batch4 AP差仅0.001065pp，不表示统计显著优劣。新增batch没有做test-dev或原生PT/MATLAB最终对照。

不同batch的raw存在明显差异，而同Engine不同context无差异。主机FP32图派生检查近似等价，原生batch2 FP16仍越过精度线，说明不能把所有新批量变化都归因于ModelOpt量化，具体算子/数值原因仍未定位。FP16 batch2在后续容量矩阵仅作诊断，不能因速度高而进入推荐。精度门槛绑定实际Engine、最终独立测器、源文件和原始清单，见本批`quality_gate.json`与`quality_summary.json`。

本轮36轮容量数据已采集，但921条计时异常使整批计时审计未通过；这不改变以上绑定Engine的精度结论。后续3600条私有计时诊断未复现瞬态，也不提供新的AP或速度验收。没有为速度放宽质量线，新batch的test-dev仍待。见[性能结果与边界](results/four-stream-model-capacity-2026-10-25.json)。


## 图/布局研究的质量结果（2026-10-25）

用户已确认新研究，现有ModelOpt尺度与敏感度结果继续冻结。两份新tiling构建都须完成548张val，相对当前FP16 batch1和batch4同时检查原AP≤0.5pp/AP50≤1pp/每类≤2pp。Graph仅改变同一Engine的提交方式，还要求548张raw与普通提交逐值一致；context1/2另做八图不同批成员回归。所有CUDA输入逐值对照冻结主机预处理。

八组smoke输入与context回归、四组full已审计完成。若全部548张raw、metadata与旧B逐字节一致，可明确记录全量输出身份后复用已有计分；否则使用共享NMS/官方源码Python移植重新计分。test-dev不参与本轮调参，计时根因与质量资格分开。见[新步记录](results/modelopt-layout-preparation-2026-10-25.json)。


| 本轮配置 | val AP % | 相对同批FP16损失 pp | 质量 |
|---|---:|---:|---|
| 旧B普通提交 | 28.116036 | 0.418667 | 通过 |
| 同Engine Graph | 28.116036 | 0.418667 | 548张raw与普通提交逐值一致 |
| 新control_t0 | 28.116036 | 0.418667 | 通过，548张raw与旧B一致 |
| tiling_t1 | 28.055536 | 0.479167 | 全部线通过，AP余量0.020833pp |

全部同时对FP16 batch1/batch4检查，逐类线未放宽。tiling_t1没有改变尺度/回退位置，却因原生执行变化出现AP变化，不能全归于量化覆盖；最紧余量较小，不能只看速度选版。新旧Runtime时钟修正又复验四组完整val和八组smoke，2256份原生raw/metadata与已计分版本逐值一致；重新绑定新binary与source gate后复用匹配AP，没有重复计分或用test-dev调参。完整身份/计算预算见[本步JSON](results/modelopt-layout-preparation-2026-10-25.json)。正式性能现已独立复核，完整计时/资源见[性能文档](performance-optimization.md#图布局调度正式结果2026-10-25)；精度通过与容量达标分别判断。


本轮Graph的完整val raw逐值一致，AP不变；tiling1较B控制下降0.060500pp，但仍通过全部既定线，最紧余量0.020833pp。原生INT8/FP16 MAC均未改善，实测也没有容量收益，因此本步不把tiling1晋升为部署候选。此次只完成val，未将旧batch1的test-dev验收冒充新batch4/新tiling身份；原生PT全量、MATLAB parity和既有匹配高精度控制差值仍独立待办。


## 原生tactic深搜的完整val（2026-10-25）

本步仅将builder level3改为5，保持同一B batch4 ONNX、尺度和回退位置。四组八图CUDA输入max_abs均0，同一Engine的context1/2 raw逐值一致。两版各548张完整val复验：

| 原生版本 | AP % | AP50 % | 相对FP16 batch4 AP损失 pp | 质量结论 |
|---|---:|---:|---:|---|
| 复用level3控制 | 28.116036 | 48.116184 | 0.418667 | 全部线通过，548张raw/metadata与原参照逐值一致 |
| 新level5 | 28.073562 | 48.073620 | 0.461141 | 同时对FP16 batch1/batch4全部线通过，最紧AP余量0.038859pp |

level5相对控制下降0.042474pp，但原生INT8/FP16 MAC仍90.583635%/9.131294%，未知/混合0.285071%。不将这个AP变化归因为增加FP16位置或重做量化；具体内核数值误差未逐层唯一定位。新Engine没有test-dev/PT全量/MATLAB或视频最终验收，正式性能仍待；完整身份、原生预算和范围见[本步JSON](results/modelopt-tactic-preparation-2026-10-25.json)。

10-26因设备totalGlobalMem报告增加4096字节且两版均有加载兼容性警告，额外复验两版各548张完整val：每版raw及metadata均与该版10-25结果逐字节一致，因此原AP/逐类分数和质量线仍适用；不是宣称level3与level5彼此输出一致。四组八图的输入/raw/metadata也完全一致。主机独立核验两组清单共2314项，原始输入/输出和全部日志保留；此次没有重新校准、构建或扩大test-dev/PT/MATLAB验收范围。输出一致不等于兼容警告已解决。

随后正式容量/逐层Profile已通过独立RAW审计，但两份NCU映射因工具截获层初始化失败而没有真实kernel，计数器六项未采；这项工具失败不改变上述完整val分数，也不等于模型出现量化精度失败。当前进程跟踪修复和计数器专用补采均复用同一Engine/测器/输入，原质量与MAC预算继续绑定；普通用户探针已到权限检查，真实14项指标仍待sudo认证。精度余量、保留INT8的代价和实际资源继续分开，见[正式结果](results/modelopt-tactic-performance-2026-10-26.json)。

后续补采已取得两版各512个实际kernel的报告，解析器因CLI CSV格式及富NVTX转义异常而停止。官方报告API离线恢复和六个目标绑定均已验证，原报告、失败状态及89份复核文件冻结保留；该轮六项均超时124，实际报告缺全部14项指标；精度和原生INT8预算不变。新独立单批诊断入口两版各4张raw与旧参照逐字节一致，原始固定输入也逐字节一致；这是采集入口的限定回归，不能作为新Runtime全val资格。正式Runtime/Engine未替换，完整val未重复。后续真实6份payload/84指标现全部通过，54次重放的一批4张raw均与各自旧参照逐字节一致；546项清单及两端summary一致。IMMA/BMMA与HMMA/HFMA2.MMA是聚合warp指令计数，不等于全模型MAC或累加器精度；转换算子的族计数也不更改原Conv/MatMul MAC口径。AP及各类结论仍来自原完整val，兼容警告/历史85与921等开放项不因本次成功而清除。没有重新构建、量化、完整val或更改评价阈值；工具格式问题不能归因为检测精度退化。


## 64KiB候选的独立质量要求（2026-10-26）

新候选已获确认并开始原生构建，精度尚待验收。保留同一ModelOpt B图，复用已验收RAW Runtime；检查context1/2各8图预处理逐值一致与raw一致性，再对新Engine跑548张完整val并按原协议计分，同时对FP16 batch1/batch4的AP/AP50/逐类线，不放宽阈值。默认上限level5控制同轮回归，实际INT8/FP16/未知MAC另记。若精度失败，性能仅可作明确标注的诊断；兼容警告及原生PT/MATLAB/test-dev边界保留。见[准备JSON](results/modelopt-shmem-preparation-2026-10-26.json)。


### 64KiB候选质量与采集准备完成（2026-10-26）

一份新Engine已原生构建，最终退出0；10条Myelin候选策略跳过保留，不能把中间跳过当整体构建失败或无错误。两版context1/2各8图输入max_abs=0且同Engine raw一致；新候选548张val全部既定线通过。默认控制548张raw/metadata与原level5逐字节一致，复用原分数；新候选独立按同协议计分。

| 配置 | AP % | AP50 % | 原生INT8 MAC % | 原生FP16 MAC % |
|---|---:|---:|---:|---:|
| 默认上限level5 | 28.073562 | 48.073620 | 90.583635 | 9.131294 |
| 64KiB上限level5 | 28.094529 | 48.076689 | 90.583635 | 9.131294 |

另有0.285071%未知/混合MAC，不由接口格式推断全部指令/累加器精度。新候选AP提高0.020967pp，未增加FP16计算；对FP16 batch4 AP线余量0.059826pp，逐类最大下降为motor的0.674752pp，仍在原2pp线内。新Engine质量日志无兼容性警告，控制仍有；这不解决旧警告原因或扩展PT/MATLAB/test-dev范围。两版各4图单批诊断raw一致，正式Runtime与独立诊断binary均复用。

89项主机/77项板端身份、27核心/1097旧冻结文件、三项私有隔离导入及控制三个实际kernel绑定预检通过。8项新保护、18项既有保护和54次真实重放CPU离线回归通过；错误raw参照被拒绝。正式同轮8轮C1/C2、2份独立Profile及六个热点已准备，默认映射复用、新候选只采一份映射；所有目标及首份14项指标有效后才继续。仍待交互sudo认证，尚无本轮速度/收益结论。见[准备与质量JSON](results/modelopt-shmem-preparation-2026-10-26.json)。


正式采集第一次启动因顶层配置漏同步，在模型推理前失败；这是工具准备错误，不是量化精度退化。失败记录两端封存。完整依赖/真实入口预检修复后通过，Engine/正式与诊断Runtime身份保持原值，已有548张val、AP28.094529%和原生INT8/FP16预算仍适用，没有为此重做val或放宽阈值。原89/77项不完整预检由93/78项新READY和76项强制输入检查取代；正式性能尚未开始。见[修复记录](results/modelopt-shmem-preparation-2026-10-26.json)。


### 64KiB比较终态：质量通过，性能不采用（2026-10-26）

正式8轮、两份Profile和六份硬件计数器已全部审计；全部54次热点重放的一批4图raw与各自既有精度参照逐字节一致，新Engine映射另1批也一致。没有重构建或重跑完整val，AP仍默认28.073562%、64KiB28.094529%，全部既定AP/AP50/逐类线通过，实际INT8/FP16计算预算不变。选择拒绝64KiB的原因是独立性能/资源对照退化，精度失败与性能失败分开记录。实际指令族证据不扩大完整PT/MATLAB/test-dev或累加器验证范围。

新Engine正式/Profile日志无设备兼容警告，旧默认控制仍有；当前工程同轮对照不清除旧警告根因及85/921历史失败。原始失败和全部审计标记保留，具体结果和全部温度/功耗/频率见[最终JSON](results/modelopt-shmem-performance-2026-10-26.json)。后续若评估小模型，需要相对现有x的绝对AP/逐类要求；仅通过小模型自身的FP16→INT8损失线不足以自动接受架构变化，不放宽既有门槛。


## P3完整质量与性能分别判定（2026-10-28）

候选548val AP28.121780%/AP5048.088977%，相对m.1 AP+0.051107pp，相对FP16b4 AP−0.412923pp，全部原AP/AP50/逐类0.5/1/2pp门槛通过；两版8图C1/C2输入/raw一致，控制548raw/metadata复现冻结m.1。性能决定单独记录：保留P3候选为后续Batch4/Context2模型优化参照。纯布局copy不解释AP恢复因果，完整构建选中与块外Tactic也改变；未降低精度线。详见[完整质量](results/modelopt-p3-native-quality-2026-10-28.json)和[正式性能](performance-optimization.md#p3整模型正式结果与取舍2026-10-28)。
