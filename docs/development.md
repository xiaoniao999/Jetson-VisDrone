**10-31 当前选用模型已确定：按用户明确指示采用 m8_m2unary_l5，先停止优化。** 用户原话“就用这个模型了先不优化了”。当前引擎7b2058c21fa6a10af9615c96c1bad58bfba403149a572deed9965a7c91d64ab3，B4/C1/CUDA Graph，两次正式全部合并60.019570 FPS；AP28.120879%、AP50 48.089781%，原精度门槛通过。用户已知复测及P99情况后选择采用，自动性能门槛未通过的历史记录保持不变，不再以该门槛阻止本次选用。引擎、ONNX和13份运行库已固定归档；不再推进model.14或其他优化、重建或重测，等待用户后续新任务。无活动GPU作业或待认证。当前模型选择以本段及current-selected-reference为准；运行中的部署服务未切换，视频端到端/长稳仍未单独验收。[当前模型索引](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-current-selected-reference.json)；[选用记录](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)；[模型文件](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/model.engine)。下方为保留的历史实验结果，旧“未采用”描述不代表当前选择。

**10-31 同一模型复测完成：本次60.076328 FPS，两次正式合并60.019570 FPS，平均容量到60但严格稳定验收未过。** 使用完全相同的m8_m2unary_l5引擎7b2058c2…、参照引擎及13份运行库，不重建或改精度。上次候选59.962919/参照59.716988 FPS，本次候选60.076328/参照59.868830 FPS；全部16轮、6400批/25600图合并为候选60.019570/参照59.792813 FPS（+0.379237%），未挑选较快轮次。八组配对七组更快，一组略慢；本次GPU P99增加0.351105 ms/B4，全部原始批次重新合并后GPU/RAW P99增加0.015579/0.045056 ms/B4，未满足预设全配对和尾延迟条件，候选仍未采用。模型和精度证据保持不变，原FP16相对精度门槛通过；两轮均三份审计一致、RAW/Event错误0。平均吞吐约60，不等于长期稳定60或视频端到端60。部署未替换，所有复测入口已结束，无待sudo或GPU作业，请勿重跑。[复测摘要](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RESULT_OVERVIEW.json)；[全部复测及合并数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RETEST_RESULT.json)。下方保留上轮历史结果。

**10-31 next60正式验收完成：候选59.962919 FPS，未达60，因P99回退不采用。** model.8四处残差融合＋model.2两处普通残差紧凑映射完成548张全验证及八轮Graph B4 C1正式配对；同轮参照59.716988 FPS，候选快0.411826%，四组配对均快，但GPU/RAW P99分别增加0.301025/0.289344 ms/B4，未满足预设尾延迟条件。候选AP28.120879%、AP50 48.089781%，比当前参照AP高0.047317个百分点；相对原FP16 B4 AP低0.413825个百分点，原整体/逐类门槛全部通过。权重、量化尺度、输入640与精度门槛保持；局部数值一致，整网重建8处Cask变化，548份RAW不逐位相同。3200批/12800图、2独立Profile、板端/本机/独立三份审计一致，RAW/Event错误0。短测60.299885 FPS不替代本次正式结果；不重复测速挑结果。当前研究参照仍为model.19融合Graph引擎6b4a3422…，旧次正式59.594667、本轮同引擎59.716988 FPS。部署未替换，视频端到端和长稳未验收。所有入口已结束、无待sudo或GPU作业，请勿重跑。下一研究优先model.14最近邻上采样及相邻量化/拼接搬运融合：参照独立Profile链约1.099664 ms/B4，仅代表可研究开销而非预期节省；实际编译已将量化前移，不能重复把此图改写当新优化。[本轮结论与下一方向](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FINAL_REVIEW.json)；[完整正式数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FULL_RESULT.json)；[当前状态](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/WORK_STATE.json)。

**10-31 model.6/model.13完整验收完成：采用m613_fused_l5为新C1研究参照。** 按用户条件先通过model.6再做model.13，局部整段耗时分别降低18.980575%/17.154532%，局部完整数值核对一致。八处C192残差融合保持原权重、尺度、640及精度门槛；同轮B4 C1 56.828925→58.022064FPS（+2.099527%）。四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.120879%、AP50 48.089781%，原整体及逐类门槛通过。完整重建有11处目标32Conv之外的Cask实现变化；548份RAW非逐位一致，整网效果不唯一归因插件。16轮/2Profile及三方审计完成，RAW物理/Event错误0；当前C1 58.022064FPS，60 FPS模型容量目标尚未达到。部署未替换，视频与长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部入口已结束，无待认证，不可重跑；下方旧进度段落为历史。

**10-31 model.6 局部验收通过，model.13按条件启动。** 四处C192残差融合保持权重/尺度，16个Conv实际tactic与现用整网一致；103,219,200个oracle INT8输出及9,830,400个完整邻域输出逐字节一致。带监控八轮配对4.289784→3.475558ms/B4（降低18.980575%），四配对全快，P95/P99与RSS改善；三方独立审计一致。仅局部收益，完整548val/整网C1尚待验收，53022参照未变。model.6入口已完成不可重跑；model.13正在独立验证。[model.6报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m6_20261031_v1/result.md)。

**10-31 model.5 稀疏硬件验证完成，未启动微调。** 仅隔离候选按输入C轴施加2:4，原量化器验证1,327,104组全部符合。TensorRT10.16.2.10在原3×3融合、去激活融合、等价打包1×1三种形式均eligible1/Chose0；HasSparseWeights=1不等于稀疏执行。12轮三方短测均值：原始2.986427ms、掩码dense2.984899ms、掩码sparse开关3.012097ms，无收益；两掩码引擎9,830,400个I8值一致仅证明实现一致，不是原模型无损。按“有收益再微调”前提停止，原精度线/权重/53022/C1 56.891761FPS保持。全部任务已结束，无待sudo，禁止重跑；当前组合结论不扩展为硬件或一切自定义内核不支持。[稀疏报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_sparse_20261031_v1/result.md)。

**10-31 model.5 无全局窗口研究已结束，未采用。** 新直接INT8 Tensor Core内核取消上一轮额外44.24MB/B4窗口，两版各9,830,400个S32与最终I8值核对一致。NCU两报告/26重放确认第一版共享读冲突8,628,285、动态指令较原生多76.65%、L1读sectors多37.80%；据此只改共享行映射。最后同轮三方短测：原生2.987490ms、直接版4.104833ms、修正版4.032107ms，仍比原生慢34.97%，不推进邻域/整网。NCU频率不同且无直接DRAM指标，不作极限/同频结论。采集入口两次错误已修复并成功采集，全部入口已结束，无待sudo，禁止重跑。当前53022/C1 56.891761FPS/AP28.073562%保持，原27core及上轮265文件未变。[本轮报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_direct_20261031_v1/result.md)。

**10-31 model.3/model.5 无损新机制实验结束，未采用。** 按用户“仍尽量无损，速度提升多少算多少”，保留原精度线。等价窗口打包＋1×1 INT8已实现，5项CPU检查通过、29,491,200个原生输出逐字节一致；当前tactic绑定后的ABBA探索短测，model.3 2.725580→4.421323ms、model.5 2.987186→3.683942ms，均更慢。独立Profile表明新增pack约1.748480/0.945903ms；model.5卷积本体仅省约0.238880ms。不是正式性能/整网结论，未进18Conv邻域或完整val，未改部署；全部入口已结束，无待sudo，禁止重启。当前53022/C1 56.891761FPS/AP28.073562%保持，60 FPS尚未实现。原始结果：[实验报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv35_pack_20261031_v1/result.md)。

**10-31 model.2完整验收完成：采用m2_fused_l5为新C1研究参照。** 四处C48完整后处理合并；原权重、尺度、640及精度线保持。同轮B4 C1 54.716403→56.891761FPS（+3.975695%），四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.073562%、AP50 48.073620%，原整体及逐类线通过；局部19Conv耗时降低14.373777%，不等同整模型收益。16轮C1/C2及2独立Profile已结束，三方摘要一致，RAW物理/Event错误0；完整14处Cask变化（19Conv内2/外12）单列。部署未替换；当前C1 56.891761FPS，到60还需5.46%吞吐提升，视频/长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部native/local/full入口已结束，无待认证，禁止重启；下方待采项与旧参照均为历史。

# 开发、运行与 Jetson 部署

## 后续热点价值复核：先考虑model.2完整数据流（2026-10-31）

当前m16 C1参照/54.550458FPS及原精度不变。按同一次127次、25W/id1、100ms独立Profile重新比较：model2块内非卷积路径4.989754ms约占全层6.70%，比model19单copy0.422720ms/0.57%更值得优先核查。其次是model20已融合FP16卷积的实际硬件效率取证；model3/5虽更大但既有负实验不重做。卷积融合层占约71%，不是纯primitive时间或可追回份额。

[完整成本、原资源窗口、旧失败约束与修订理由](../outputs/modelopt_m16_20261030_v1/HOTSPOT_PRIORITY_REASSESSMENT_20261031.md)。这些是研究对象，不是已证实收益；model19降为低成本预算备用。原314封存提案不改，无新study/候选/GPU；下一大步仍待用户确认，原640/ModelOpt/精度与四路目标保持。

## model.16整模型验收完成：C1采用新研究参照（2026-10-31）

C1采用m16_linear_l5/55ae2140…，完整原精度/RAW/配对容量及尾延迟门槛通过。同轮B4 C1容量53.402979→54.550458FPS（+2.148719%），RAW Mean/P95/P99由74.885051/75.785440/76.522112→73.309537/74.389440/74.977472ms，四配对全快。

25W/id1、100ms保守正式内段，控制/候选GPU1001–1015MHz、EMC3199MHz；GPU℃min/mean/max 58.375/70.525/75.937与64.406/71.610/75.906，整板W 21.168/21.526/21.956与21.133/21.483/21.995，Runtime RSS 779.859/787.116/792.281与782.012/784.526/789.977MiB。[全部同轮资源、时钟与独立Profile账本](../outputs/modelopt_m16_20261030_v1/full_result.md)。正式275raw三方摘要byteexact，6400批/25600图，RAW物理/Event错误0，578时钟样本/232次NTP成功；历史85/921等原因不因此关闭。

本study全部native、local、val及run_full入口已结束，禁止重启。21私有caller显式覆盖clock/exporter文件子进程，观察器就绪后才GPU、每轮检查存活，原严格审计器和RAW二进制保持；三方正式summary一致，无待补采/认证。full_pull仍是冻结构建质量数据，正式数据分别为formal_pull与full_raw_qualified；当前选定记录SELECTED_RESEARCH_REFERENCE，不改旧Engine/部署。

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

修复批次已完成：21私有caller显式覆盖文件子进程依赖，观察器两样本/NTP就绪后才GPU、每轮监控存活；原严格auditor字节未改。新16正式轮次/275raw、复用2成功独立Profile，以及候选415kernel映射+1个38指标/SASS目标/108raw均三方审计一致。550时钟样本、220次NTP成功，原失败16/2的270raw和全部准备失败日志保留，不补写历史时钟、不混入新成绩。

完整548val/原门槛和新旧C1/C2 smoke保持，C1采用m4_linear_l5为研究参照。详细命令/资产身份、资源范围与分析见[完整正式结果与同轮资源](../outputs/modelopt_m4_20261030_v1/full_result.md)和[CUDA硬件分析](../outputs/modelopt_m4_20261030_v1/candidate_hardware_result.md)。原run_full.sh、run_full_repaired.sh以及本study全部已完成入口禁止重启。当前无待sudo、补采、构建或val；[model.16完整图/布局与收益预算](../outputs/modelopt_m4_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)仅新大步提案，未启动。原85/921、兼容与Sanitizer能力缺项仍开放。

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

原16Conv/38层/12真实RF/34Kernel已对齐当前s2d及旧425映射；12RF分为4Half布局、4DQ、4Q，4NoOp不当复制节省。为保留输入生产者及输出卷积/跳接两消费者，候选前固定原19Conv与原Resize/Concat侧路，节点/权重/尺度抽取byteexact，无新增QDQ。没有局部19Conv Engine或其数值资格，不混称已有完整Inspector匹配为新局部通过。 16项回归、真实host前置/完整TTY桩、21caller、81项最终板端资产与3份无Kernel CLI探针通过。sudo-n明确需密码，无measurement；唯一新run_evidence只补3目标，不重跑旧成功/失败或原生资格。 [完整范围、排序、资源与唯一认证入口](../outputs/modelopt_m4_20261030_v1/preparation.md)。本次仅3份原生38指标/SASS，复用原425map/调用器/输入/输出；不新建Engine/val/容量/Profile。C1主、640/原精度及四路720p15/60检测/72容量和E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer开放。下方model.4待方案确认是历史。

## P3参数复用预算完成：停止该分支（2026-10-30）

用户确认的先预算已完成。参数约83%的读sector不等于83%的执行成本：对应load仅占约2.62%的动态warp指令，标量LDS替换保留这些指令，还增加shared工作、装载/写入与寄存器/同步风险。当前证据不足以支持原完整10Conv≥5%/四配对线，按约定不实现、不编译、不启动GPU；这不是新候选实测失败或不可能性证明。 全程仅CPU读已有证据，无SSH/sudo/推理/用户启动命令。旧全部入口不重跑，当前无待认证。 详见[请求、shared/REG、发射预算与停止理由](../outputs/modelopt_p3_param_20261030_v1/budget.md)。C1主、640、原精度与四路720p15/60检测/72容量及E2E零丢帧1h24h目标保持；85/921/兼容/Sanitizer仍开放。下方参数研究待确认/待实施均为历史。

下一仅提案[model.4完整16Conv图与布局研究](../outputs/modelopt_p3_param_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，优先减少较大范围的实际指令/计算或转换，复用现有425映射；未创建新候选或启动GPU，先按新大步协作要求确认。

## P3 DW＋SiLU本轮结束：不采用，保留s2d（2026-10-30）

原完整10Conv的8轮C1/2Profile及失败候选2硬件报告全部结束；121local/136hardware raw各自板端、自动取回主机、独立主机summary逐字节一致，无活动GPU或待补采/认证。原数值通过，正式四配对均更慢，未过原≥5%/四配对线；不采用、不晋级完整YOLO Engine/548val，s2d_l5/28c610继续作为C1研究参照。正式时间/尾部及同轮温功频率/RSS/HWM见[局部结果](../outputs/modelopt_p3_dw_20261030_v1/local_result.md)，新插桩证据不覆盖正式结论。下方运行中/待认证/硬件待补均为历史。

17Kernel单批map、唯一38指标/656SASS、14次应用重放均退出0；新counter入口不再运行，旧全部入口也禁止重启。136raw、库/Engine/27core、14工具/22caller/86资产与87资格继续保护；当前无sudo步骤。 **ISA修正：**此前把CUDA表达式概括为scalar IMAD不准确，实际SASS包含16处DP4A与IMAD/拆包，不能归因“完全失去DP4A”；原冻结报告保留，[新硬件报告](../outputs/modelopt_p3_dw_20261030_v1/candidate_hardware_result.md)记录修正、完整资源与证据限制。

下一仅提案一次[参数复用单因素研究](../outputs/modelopt_p3_dw_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)：先核算新增256B shared、LDS和寄存器预算，支持时最多做一候选，原数学/tile/grid/barrier保持；尚无新实现/GPU。必须相对原生完整10Conv过原≥5%及四配对线，才完整Builder5/548val/C1主评估，不能只快于旧慢Plugin。按协作要求等待确认。四路720p H264各15FPS/60检测/72容量及E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer仍开放。

## P3融合局部负结果已审计，保留s2d参照（2026-10-30）

8轮完整10Conv C1及2份独立Profile全部退出0，121raw与板端/自动取回主机/独立主机三份summary一致。数值资格仍通过，但四配对均更慢，未通过原≥5%及四配对门槛；不采用、不晋级完整Engine/548val。完整同轮时间与温功频率、RSS/HWM和独立Profile资源见[正式局部结果](../outputs/modelopt_p3_dw_20261030_v1/local_result.md)。原9Conv实际Tactic/格式保持，Reformat仍3→3，NoOp4→3不当复制节省。下方运行中/待原局部采集均为历史。

新独立counter_candidate_v1只诊断失败候选。ncu_plan.json已存在，14项工具/真实host前置与完整TTY桩流、86项真实板端资产预检通过，无measurement；sudo-n仍需密码。旧局部入口和原生构建/补采不得重启。 [诊断作用域、参数理由与唯一认证入口](../outputs/modelopt_p3_dw_20261030_v1/counter_candidate_v1/preparation.md)。C1主评估、原精度和四路720p H264各15FPS/60检测/72容量及E2E/零丢帧/1h24h目标保持；85/921、兼容与Sanitizer缺项保持开放。

## 当前P3局部测速入口修复（2026-10-30）

主机启动前置错误引用ncu_plan.json，采集尚未启动。已改为独立run_local_repaired.sh，从measurement_identity读取并核准实际库配置；真实主机前置检查、8项TTY桩/失败回归和原110项板端检查通过。原1154资格、Engine、数值、已有结果与27core保持；仍只8轮完整10Conv C1/2Profile，当前无性能收益或采用结论。[新入口、漏检原因与验证范围](../outputs/modelopt_p3_dw_20261030_v1/local_fusion_v1/launcher_repair_v1/repair.md)。下方旧run_local.sh为历史失败入口，不再运行。

## P3原生证据闭合，唯一融合候选完整10Conv已资格（2026-10-30）

425映射/三份原生指标与SASS/238raw/39重放已三方审计；DW实际DP4A，SiLU的HMMA族非零须结合常量HFMA2.MMA解释，不能当有用矩阵MAC。[原生硬件方法、资源与预算](../outputs/modelopt_p3_dw_20261030_v1/hardware_result.md)。单一共享halo DW+SiLU CUDA/V3已实现，全部65kHalf位型及生成/极值/真实DW rawHalf和SiLU全bitwise一致；生产656条128bit编码与原型相同、40REG/3488Bshared/零spill。原生权重Q导出消除了37处Half除法歧义，原权重/尺度与精度线保持。

原完整10Conv参照已校准当前28c610全部Tactic/shape/format；候选9原Conv及其他融合算术保持，生成/真实cls/reg/neck全byteexact。16项检查/110项真实资产预检通过，下一仅8轮C1/2Profile；实际sudo需密码。[完整资格、原门槛和执行入口](../outputs/modelopt_p3_dw_20261030_v1/fusion_preparation.md)。当前无正式性能、新完整AP/FPS或采用结论，不宣称候选动态硬件高效率；五主文档/双报告继续维护，四路720p15/60/72目标及原开放项保持。下方原生补采待运行/待确认均历史。

## P3映射已成功，目标绑定修复待补指标（2026-10-30）

实际425-Kernel映射揭示：原生DW一层启动helper+main，SiLU的TensorRT NVTX组合名与Myelin域别名分别存在。初始一层一Kernel/Inspector同名假设被守卫拦截，原30份映射raw独立审计通过并保留；两份指标未启动。新独立入口只补DW主核、helper和SiLU三报告，复用全部成功映射/Profile/Engine/数值；10项修复回归与180项真实资产预检通过，原103资格/27core保持，实际sudo仍需密码。[原因、身份、作用域与唯一补采入口](../outputs/modelopt_p3_dw_20261030_v1/counter_resume_v1/repair.md)。当前无候选/新AP/FPS或硬件高效率结论，原完整10Conv与原精度/C1主门槛保持。下方首次入口待运行状态为历史。

## P3 唯一取证入口已预检（2026-10-30）

新study `modelopt_p3_dw_20261030_v1` 的私有完整Engine调用器已通过两真实B4及限定单批输出核验，15项工具检查、19caller、真实入口119资产通过；实际sudo-n要求密码。运行 `/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_p3_dw_20261030_v1/run_evidence.sh` 只补单批全图映射及DW/SiLU两份38指标/SASS，日志落盘自动取回与独立审计。尚无evidence_measurement；收到“已启动”先只读本批evidence_session.log/progress，禁止重启任何旧入口或本轮原生资格。[本轮证据与预算](../outputs/modelopt_p3_dw_20261030_v1/preparation.md)。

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

```bash
bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv0_20261029_v1/run_evidence.sh
```

仅在交互终端输入Jetson sudo密码；启动后保持运行。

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

```bash
bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv1_20261029_v1/run_evidence.sh
```

仅在交互终端输入Jetson sudo密码；不是再次确认方案。

[原生邻域、成本账本与取证准备](../outputs/modelopt_conv1_20261029_v1/preparation.md)；[结构化资格](results/modelopt-conv1-preparation-2026-10-29.json)。下方旧“下一model1仅提案”均为历史。

**数据保留规则（2026-10-29）：已按用户明确要求清理本机历史张量与缓存约63.85 GiB。实验过程、代码、命令、参数、日志、指标、结论及模型/当前工作资产保留，新实验精度与性能门槛不变。旧FROZEN/READY记录是清理前的历史状态，不再作为全量原始数据仍在盘的证明；已删除路径见[实验索引与清理回执](reports/experiment-records-and-retention-2026-10-29.md)。**

## model.3地址预计算收尾：停止此分支（2026-10-29）

**本轮已全部完成：地址预计算候选不采用、不晋级完整模型，停止本空间staging/预计算分支，保留copy4_l5，C1主评估。** 三版原生数值相等，但新候选相对原生四配对全部更慢，原≥5%均值及四配对门槛失败。12C1/2独立Profile/2新硬件全16子采集退出0，165local/112hardware raw三方summary逐字节一致；新36映射/14单批replay/38指标/4472行SASS闭合。旧原生/慢Plugin硬件为历史匹配机制证据，未重采、不与当前formal拼时间/资源。

当前没有新完整Engine、548val/逐类AP、全模型MAC份额、完整FPS或C2结果；原数值与性能分判，原权重/尺度/敏感FP16/640和原精度/RAW线不放宽。旧286资格、1544上一轮、7334父及27core保持，所有本批入口禁止重启，无待GPU/认证/补采。四路720p15/60检测/72容量和原E2E零丢帧1h24h仍未验收，sanitizer/85/921/兼容OPEN。下方待认证/运行中是历史。

[完整结果与运行作用范围](../outputs/modelopt_conv3_address_20261029_v1/local_result.md)、[硬件/预算](../outputs/modelopt_conv3_address_20261029_v1/hardware_result.md)。COLLECTION_COMPLETION与CURRENT_PHASE为当前状态，STATE/准备JSON保留历史；原生、Plugin、diag、run_local均不可重启。下一model.1尚未新建study/GPU，待新大步确认。


## model.3地址预计算：账本与原生资格通过（2026-10-29）

**本轮按确认已完成成本账本和唯一预计算候选的原生资格，C1主评估；正式三版同轮对照待终端sudo。** 新study `outputs/modelopt_conv3_address_20261029_v1`。生成/真实S32/I8及三版完整18Conv输出逐值一致，17原Conv实际实现保持；旧1148cache值不变、新增0key。仅空间metadata/地址循环外预计算，cache/tile/stage/barrier/MMA/quant保持。实际229reg、local0、同81280B shared/API2CTA；已识别metadata LDS移出重复MMA循环，不作为动态效率结论。

27项工具检查、18caller闭包、两个真实入口各89资产预检通过，无measurement；实际sudo-n需密码。唯一新run_local.sh采三版各四轮C1（共12）、原生/新候选2Profile、新候选map+38指标/SASS共2报告；旧硬件按身份作历史证据复用，不重采、不拼当前formal。原≥5%及四配对必须相对原生参考，才完整Builder5/548val原逐类/C1主RAW资源尾延迟/C2容量；仅快于旧慢Plugin不通过。尚无新性能/完整AP/采用。旧copy4保持，原640/量化/四路720p15/60检测/72容量和原E2E零丢帧1h24h、85/921/兼容/sanitizer缺项保持。下方“下一未确认”是历史。

[本轮真实入口及运行合同](../outputs/modelopt_conv3_address_20261029_v1/preparation.md)。只读observe_board.py跟踪；已结束的编译/数值/原生入口不重启。CURRENT_PHASE是当前状态，STATE保留初始历史。正式真实输入已复制进本批私有目录，旧生成/Oracle只读复用，取回时不复制跨study输入链接。


## model.3空间复用完整收尾：候选不晋级（2026-10-29）

**本轮空间复用候选不采用、不晋级完整模型，继续保留copy4_l5，C1主评估。** 原生INT32/INT8及完整18Conv生成/真实数值通过，其余17Conv实际实现保持，但完整邻域四组配对全部更慢，原≥5%门槛失败。8C1/2独立Profile/4硬件报告全部完成，121local/213hardware raw三方逐字节审计一致，72映射Kernel/28次单批重放/76实际指标与完整SASS通过。原482资格/1准备JSON/6新源码、旧7334/779及27core保持；所有本批入口禁止重启。

本次没有新完整Engine、548val、逐类AP、完整模型FPS或C2结果，不把原父AP移给候选；权重/尺度/敏感FP16/额外矩阵MAC保持。sanitizer实际不可用不是通过，85/921/兼容仍OPEN；四路720p H264各15、60检测/72容量及原E2E零丢帧1h24h目标未验收。下方待认证/正在采集条目均为历史。

[正式结果及作用范围](../outputs/modelopt_conv3_reuse_20261029_v1/local_result.md)、[硬件报告](../outputs/modelopt_conv3_reuse_20261029_v1/hardware_result.md)。CURRENT_PHASE/COLLECTION_COMPLETION为当前状态；STATE与原准备JSON是历史。无活动GPU、无待认证或补采，不重做native/repair/Plugin/诊断/sanitizer或run_local。


## model.3空间重用候选原生资格通过（2026-10-29）

**本轮已获确认并完成独立原生资格，C1主评估；正式性能和新NCU待终端sudo认证。** 新study `outputs/modelopt_conv3_reuse_20261029_v1`，父copy4_l5保持。唯一空间去重staging候选已实际实现CUDA/V3：完整原18Conv生成/真实逐字节一致，其余17Conv实际Tactic/格式/融合保持，1145旧cache不改/新增3key；不是重跑旧最近Tactic或全局参数搜索。26项协议检查及两真实入口各89资产预检通过。

仅在原完整邻域≥5%均值且四配对都快后才完整Builder5/548val原逐类线与C1主RAW/资源/尾延迟、C2对照。当前没有新完整Engine/AP/FPS/采纳；旧已完成入口禁止重启。实际sudo-n需密码，唯一新入口本study的run_local.sh，8C1/2Profile/两目标38指标和SASS，日志自动取回。原四路720p H264各15FPS、60/72容量及原E2E零丢帧1h24h、85/921/兼容OPEN保持。下方“下一model3未确认”均为历史。

原检查器、监控和审计复用；同序六库，私有候选不改27core/RAW runner。所有native/repair/diagnostic已结束，不重复启动。当前CURRENT_PHASE与[唯一入口及资格](../outputs/modelopt_conv3_reuse_20261029_v1/preparation.md)为准；STATE是初始历史。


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


闭合数据在local_raw_qualified、counter_raw_qualified及对应独立review/wrapper host review；hardware复用原33mapping、只新采3report，旧counter_measurement不追加。原933资格/host65/stage54/修复READY15及17回归/板端107真实资产保持，LOCAL_RESULT_FROZEN132文件是中途局部快照，COUNTER_ATTEMPT1_FROZEN105保存错误层原raw。完整终态由RESULT_FROZEN/FINAL_INTEGRITY及COLLECTION_COMPLETION闭合；不得重新运行run_local/run_counter_repaired/native/qualify。下一新大步须确认，不自动创建实验。


**10-29当前FP16布局copy已全部结束，候选不晋级，保留P3；C1主评估/C2容量对照。** 完整15Conv四对快但均值未过原5%线；局部数值通过与性能资格分开，没有新完整Engine/548val/AP。8轮/2Profile和正确硬件两目标35×2指标、66映射/28重放、121+214 raw三方审计一致；原105误采失败保留，修复后所有数据闭合，无待sudo/待续采。下一仅提案四处同形状copy统一图改写，需要确认，尚未启动。结果与完整资源见[报告](performance-optimization.md#fp16布局copy完整结论2026-10-29)。下方待认证/运行中均历史，本批入口禁止重启。


本轮原933资格/1公开准备JSON/5源码、原host65/stage54 READY保持；修复独立15项READY输入，不覆盖旧caller/plan或105失败raw。补采真实入口107资产预检通过；三个新报告写counter_measurement_repaired_v1，复用原map_reference，旧目录不追加。LOCAL_RESULT_FROZEN只闭合local计时/Profile，不代表hardware完成。收到补采“已启动”先只读观察counter_repair_v1/resume_session.log和新目录，禁止重复入口。


**10-29当前FP16布局copy：局部数据已审计，未通过原晋级门槛，保留P3。** 完整15Conv四配对均快但均值未达原5%线；8轮/2Profile和121 raw已三方审计一致，不继续完整Engine/548val。硬件首目标因NVTX正则取到另一处同名copy而被身份检查拦截；原失败保留，独立修复17回归/板端107资产预检通过，只待补3份报告。原run_local/native不重启，唯一补采为本study的run_counter_repaired.sh，需交互sudo，助手自行取回读取。完整结果与资源见[报告](performance-optimization.md#fp16布局copy局部结果与硬件补采2026-10-29)。下方待首次采集/无formal均历史。


LOCAL_READY已绑定主机65/板端54文件，18caller静态闭包和22工具检查、两真实入口各91资产通过，尚无local_measurement/counter_measurement。收到已启动先只读查本批实际标记，不再次运行任何native/launch/qualify入口；旧失败均保留，成功Engine和库未重建。运行期caller/库/输入不得在READY后改变再沿用资格。


**10-29当前FP16布局copy已确认并完成原生资格，待正式采集终端认证。** 生成/真实完整15Conv逐字节一致、全部原Conv与native kgen保持；全部half位型B1..4使用与生产库机器码相同的独立检查器通过，独立B1 TensorRT oracle格式限制保留。唯一16B直接copy候选，22项检查/18caller、两个真实入口各91资产通过。原P3保留、C1主评估，尚无正式性能/NCU或新AP。见[机制、证据与唯一入口](performance-optimization.md#fp16-chw32hwc8布局copy准备2026-10-29)。



本批已闭合：LOCAL_QUALIFICATION_FROZEN473原资格、LOCAL_READY主机76/暂存66绑定保持；新RESULT_FROZEN/FINAL_INTEGRITY封存终态。复审只读local_raw_qualified、counter_raw_qualified及两独立review与wrapper host review，summary应逐字节一致。COLLECTION_COMPLETION保存14退出码和认证限制：10-29SSH过期但本批全部证据已取回，不能据此声称当前板端无GPU活动；本轮收尾无需重连。下一实验尚未确认，不创建新study或改旧Engine。


**10-29当前：model.5单因素实验全部收尾，不晋级候选，保留P3，C1主评估/C2容量对照。** 原生四组bitidentity通过，正式完整邻域四配对均慢；8轮/2Profile/4硬件报告、121+213 raw和72映射/28重放/76指标两端独立审计一致，14逻辑采集退出0。本批所有入口禁止重启。权重重取减少没有转化为整体收益，完整同轮结果/温功频率及原因见[报告](performance-optimization.md#model5复用取舍完整结论2026-10-29)。没有新全模型AP/FPS或视频验收。下一大步仅建议m2剩余FP16格式copy，需确认；下方待认证/运行中均为历史。



**10-28当前model.5原生资格与采集准备完成，待交互sudo。** 四组目标/完整18Conv输出byteexact；37实际层只改目标Tactic两字段、1704cache一key。唯一权重/输入复用交换候选，26工具检查/18caller和两个真实入口各102资产通过，尚无正式性能/新NCU/完整AP。原P3保留，C1主评估。详见[本轮选择与入口](performance-optimization.md#model5权重复用候选原生资格完成2026-10-28)。下方“正在cache/尚未选候选”为历史。


**10-28当前：model.5已获确认，C1主评估、C2容量对照。** 精确18Conv邻域与计算/流量账本通过，旧同函数14指标仅作有身份限制的历史证据；正在提取必要夹具与原生缓存，尚未选候选。原P3保留，旧model3全部结束封存，不重启。见[准备与执行范围](results/modelopt-conv5-preparation-2026-10-28.json)。


本批所有run_local/native_cache/native_candidate/qualify_bounded入口已结束，禁止再次运行。复审读取local_raw_qualified/local_review_independent、counter_raw_qualified/counter_review_independent、host_local_review/host_counter_review，两端summary应逐字节一致。LOCAL_QUALIFICATION_FROZEN373与最终RESULT_FROZEN/FINAL_INTEGRITY负责资格/终态完整性。新大步未确认，不创建新study或启动GPU。


**10-28当前：model.3完整单因素实验已结束，不晋级候选，保留P3。** 原生四组byteexact；完整18Conv邻域四配对都快但未达原5%线。8轮/2Profile/4硬件报告、121+213 raw、72映射/28重放/76指标全部两端独立审计，14逻辑采集退出0，无活动GPU，所有本批入口勿重启。用户最新要求已落实：后续C1主评估，C2容量对照；本轮原本即C1，无重测。详见[完整结果、硬件归因与C1温功频率](performance-optimization.md#model3完整结论与c1主评估修订2026-10-28)。下一仅建议model5证据研究，尚未启动；下方待认证/正在运行均为历史。



**10-28当前model.3单因素研究：原生资格和采集准备已完成，待交互sudo。** 目标及完整18Conv邻域的生成/真实四组输出逐字节一致，全部18Conv匹配原P3实际格式；39个运行层只改目标Tactic两字段，1145cache只改1key。26项工具检查、18caller依赖闭包、两个真实板端入口各102资产预检通过，无活动GPU任务、无正式measurement目录。唯一待运行入口为本批run_local.sh：8轮完整邻域/2独立Profile/两版各单批映射和38指标及完整CSV SASS，日志自动取回。原P3与精度线保持，尚无新完整AP/FPS或采用结论；≥5%均值且四对快后才条件完整Builder5/548val/C1C2。见[准备与身份](results/modelopt-conv3-preparation-2026-10-28.json)。下方“model.3待确认/正在原生资格”为历史。

本轮唯一认证入口（勿启动旧批次）：

```bash
bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_20261028_v1/run_local.sh
```

仅在交互终端输入Jetson sudo密码，预计5–15分钟。收到“已启动”先只读观察本批local_measurement/counter_measurement，禁止再次启动；无sudo认证时勿改用缺少频率的监控。原生native_cache/native_candidate/qualify_bounded已全部结束，禁止重跑。


**10-28当前model.2 cv2实验全部结束，不采用备选Tactic，保留原P3完整模型参照。** 原生生成/真实四组byteexact通过；完整17Conv邻域原筛选失败，故无新完整Engine/548val/AP/C1C2。8轮/2Profile及4硬件报告、70映射action/28重放/76指标已两端独立审计。真实grid/IMMA排除额外padding计算，更多读取与shared服务量没有换来驻留收益，不能由occupancy或单个stall改善推断加速。五主文档和双报告已维护；全部本批入口禁止重启，当前无GPU任务。见[最终结果与完整资源](performance-optimization.md#model2-cv2完整结论与下一步2026-10-28)。下一新大步仅建议model.3 3×3/stride2研究，待确认；四路60/72仍未验收。

**10-28当前model.2 cv2局部筛选已失败，保留原P3完整模型参照。** 8轮/2Profile和121项原始文件两端审计一致，四组候选均慢，不触发完整Engine/548val/C1C2。参考两份硬件报告已成功采到；源码校验因CLI长函数名自动换行误判，已用同report CPU CSV导出恢复，原严格解析器不改，参考38指标/13重放/资源全过。只剩候选2份报告，需运行独立续采入口；旧run_local勿重启。详见[本轮局部结果与续采](performance-optimization.md#model2-cv2局部负结果与硬件续采2026-10-28)。没有新完整AP或FPS、没有精度放宽、没有视频验收。

**10-28当前model.2 cv2局部资格和采集入口已准备完毕，待终端sudo认证。** 原生cache、四份局部Engine、生成/真实目标与完整17Conv邻域、两版正式单批诊断均结束，禁止重启native_cache/native_candidate/native_candidate_resume/qualify_*。初次旧helper接口失败日志已保留，对应版本修复未重采cache。26项工具检查、18份caller依赖、两个板端真实入口各110资产预检通过；无local_measurement/counter_measurement，无活动GPU任务，实际sudo -n返回需要密码。

本轮唯一待执行入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv2_20261028_v1/run_local.sh`。在主机交互终端输入Jetson sudo密码；脚本自动落盘并取回，助手读取，无需贴日志。只8轮完整17Conv邻域/2Profile、2份限定单批映射/两目标各38指标及SASS，预计5–15分钟；首次实际reference payload不合格就停止候选目标。只有原≥5%且四配对更快才继续完整模型阶段。收到“已启动”先只读查真实measurement状态，禁止再次启动。LOCAL_READY绑定后不改caller/库/输入；结果未采集，不宣称新AP或速度收益。详见[准备与证据边界](performance-optimization.md#model2-cv2-tensor-core研究准备2026-10-28)。下方旧批次待确认/无任务状态仅作用于对应历史批次。

**10-28当前终态：P3完整实验已结束，保留P3候选为后续Batch4/Context2模型优化参照。** 原548val/全部原精度线、16轮B4C1/C2和2Profile、273项正式原始清单已两端独立审计，18进程退出0。所有本批入口勿重启，无剩余GPU/采集任务；完整数据及温功频率见[正式结果](performance-optimization.md#p3整模型正式结果与取舍2026-10-28)和[JSON](results/modelopt-p3-performance-2026-10-28.json)。下一大步仅建议model.2 cv2 Tensor Core效率研究，待确认；四路60/72与视频验收仍未完成。

InputPacking16B批次已完整结束：本批run_local.sh勿重复，native_compile/native_build_check/qualify_diagnostics也勿重启。8轮/2Profile及两Kernel映射/26指标共14个采集进程退出0；121+187份原始文件和两端summary逐字节一致，无剩余GPU任务。原局部筛选失败，不触发完整Engine/val/C1C2；读取host_local_review/host_counter_review与新RESULT_FROZEN/FINAL_INTEGRITY复审，不重跑GPU。日志已自动取回，原331资格与旧m.1/27core保留。见[完整结果与资源](performance-optimization.md#16b映射正式结果拒绝候选保留原输入packing)。下方待认证/无measurement为准备历史。

m.1局部8轮/2Profile、独立Builder5/两版548val及正式16轮/2Profile全部结束，273项正式清单和两端summary逐字节一致、18进程退出0，无剩余GPU任务。本批run_local/run_full/native_full均勿重启。保留m.1为后续Batch4/Context2模型优化参照；原RAW7bf4bc…和同顺序三库仍共同绑定，未替换部署。复审full_raw_qualified/full_host_review/full_analysis_review、FINAL_INTEGRITY/RESULT_FROZEN；原失败和原0.01ms保护保持。离线发布器一次简化Detect别名匹配失败已封存，改用唯一实际weight标识与shape核验，不改测器、不重采。 见[本轮正式结论](performance-optimization.md#m1整模型正式结果与取舍2026-10-28)。

此前m.0 Concat批次全部完成：局部8轮/2Profile、5项硬件诊断、独立Builder5/548val及正式16轮/2Profile均已取回并审计，273项正式清单通过、18个进程退出0，无剩余GPU任务。所有本批run_local/run_counter_*、run_full.sh与worker419047均勿重复。新参照是Concat e568f196…的Batch4/Context2，必须同时绑定原RAW Runtime与input-pack/Concat两库、相同顺序LD_PRELOAD；部署未替换。复审读取[正式数据和决定](results/modelopt-concat-performance-2026-10-28.json)，原始数据在本批full_pull/measurement，封闭副本full_raw_qualified，最终资格见RESULT_FROZEN/FINAL_INTEGRITY。

43项输入/19份caller/46项主机绑定及板端70项实际入口预检已完成；原0.01ms RAW保护、直接进程RSS/HWM与原精度线保持。早期Profile资源调用错误、126执行位失败、预检大小写错误及修复均封存，不能抹去。系统打印落盘、自动取回、助手自读。该段为m.0结束时历史要求；m.1现已另行确认并完成。仍不能修改冻结源码后继续沿用旧READY/质量gate。详见[完整结论与下一步](performance-optimization.md#10-28完整模型正式结果与采用决定)。

此前批次`outputs/modelopt_stem_20261027_v1/`局部8轮、独立Builder5/完整val、16轮正式容量及2份Profile均结束，勿重跑`run_local.sh`、`run_full.sh`或native/completion worker。271项正式清单和两端summary逐字节一致，18个正式进程退出0，无剩余采集任务；决定限定Batch4/Context2保留为后续模型优化参照，Context1收益未确立。局部资格237项/局部结果103项/完整质量2991项分别封存，完整结果见`RESULT_FROZEN.json`与`FINAL_INTEGRITY.json`，失败全部保留。原Runtime+version1库共同绑定、两版相同LD_PRELOAD；源码/调用快照/库/READY不能修改后沿用旧资格。日常复审读[正式JSON](results/modelopt-input-pack-performance-2026-10-27.json)，下一新大步先说明并等确认。

此前批次`outputs/modelopt_address_20261027_v1/`已完成局部12轮、独立Builder5构建、548张val、16轮正式容量和2份Profile，勿重跑`run_local.sh`/`run_full.sh`或构建worker。18个正式进程均退出0；271项原始清单及两端summary逐字节一致，正式RSS/HWM有效，无剩余采集任务。决定不采用为Engine优化基线。局部原严格RSS失败、限定复核和CPU根因探针保留。日常复审读[实测JSON](results/modelopt-address-performance-2026-10-27.json)、`host_review/TACTIC_RAW_DATA_AUDITED.txt`与`FINAL_INTEGRITY.json`；`RESULT_FROZEN.json`封存，version3库/原Runtime共同绑定，READY后源不改。下一新大步先说明并等确认。

本文件集中保存可执行操作。模型契约见[模型分析](model-analysis.md)，性能演进见[性能优化全过程](performance-optimization.md)，计分与验收见[精度验证](accuracy-validation.md)。所有命令从项目根目录执行，注明运行位置后再使用。

**当前负载标准（2026-10-26）：四路本地H.264、各1280×720/15 FPS、模型640×640；总检测≥60 FPS，优秀完整流水线容量≥72 FPS。** 延迟、零丢帧及1小时/24小时要求见[当前验收表](../README.md#四路720p实时检测目标2026-10-26修订)，机器可读计划见[当前标准JSON](results/four-stream-targets-2026-10-26.json)。后文10-25的96/115目标及旧入口属于历史实验，不因标准变更重跑。

后续制备视频时，原素材若为24 FPS，须按原时间轴确定性选帧并编码成15 FPS，记录源帧→视频帧/PTS映射及文件哈希；仅修改帧率元数据造成慢放不算转换。正式输入一经冻结，固定每路约66.667ms释放一帧，不能随消费者阻塞放慢、运行中跳帧或重复结果充数。帧ID贯通释放、解码、检测和结果交付，分别核对各路帧计数与队列积压；端到端起点仍是计划释放时刻。本次只维护标准，视频制备与新Runtime尚未执行，下一大步先说明并等确认。

## 目录与现有环境

当前批次`outputs/modelopt_fusion_20261027_v1/`已完整结束：构建、548张val、16轮正式容量和2份独立Profile均已完成，勿重跑`run_fusion.sh`。271项正式原始清单和两端summary逐字节一致，18个推理进程均退出0，无剩余采集任务。原质量线通过，但整Engine未加速，当前Plugin候选不采用。日常复审读取[实测JSON](results/modelopt-residual-fusion-performance-2026-10-27.json)、`host_review/TACTIC_RAW_DATA_AUDITED.txt`及`FINAL_INTEGRITY.json`，本批次`RESULT_FROZEN.json`封存本地证据与两份公开JSON；历史错误保留。Plugin库仍按`runtime_extension.json`绑定，控制/候选相同LD_PRELOAD，库SHA不可省略；原Runtime和27核心保持，不能沿用旧READY来运行修改后的源。下一大步确认前仅复审数据，不继续构建/测速。详细流程见[当前残差融合](performance-optimization.md#原48通道残差布局融合2026-10-27)。

10-27本轮独立批次`outputs/modelopt_deep_20261027_v1/`，用户已授权全图分析后直接实施一次实际模型优化。原生构建、smoke和548张val已完成；候选未过总体AP门槛，原质量保护拒绝记录在`quality_failed_transition/`保留。显式诊断入口已通过41项依赖和板端66项实际资产预检，用户已完成`run_deep.sh`，16轮/2份Profile已自动取回并通过主机/板端独立审计，勿重复启动。原始Engine、正式Runtime、27核心和板端属性已核对一致。新工具仅补[离线图审计](../tools/modelopt_deep_analysis.py)、[补零派生](../tools/modelopt_channel_alignment.py)与[图实验规范](../tools/modelopt_graph_study.py)，质量和RAW采集/计分沿用已有实现。[采集入口](../tools/run_modelopt_graph.sh)使用`--diagnostic-quality-failed`明确限定候选质量失败、控制质量必须通过；READY和真实入口检查该模式一致。已有measurement及`host_review/TACTIC_RAW_DATA_AUDITED.txt`，两端summary逐字节一致；日常复审读[本轮结果](results/modelopt-deep-performance-2026-10-27.json)，不再运行采集入口；全部stdout/stderr落盘并自动取回，助手自己读日志，不要求用户粘贴。 本轮最终身份/证据/主文档快照封存在`outputs/modelopt_deep_20261027_v1/RESULT_FROZEN.json`，完整性结论在`FINAL_INTEGRITY.json`；原始质量拒绝和诊断切换均保留，勿清理旧失败。

| 位置 | 路径/用途 |
|---|---|
| 主机项目 | `/home/zls/workspace/Jetson-VisDrone` |
| 主机 CPU Python | 项目 `.venv/bin/python`，用于模型分析、ONNX、计分和工具检查 |
| 外部资产 | `/home/zls/workspace/visdrone-assets`，也可由支持的工具通过 `--assets` 指定 |
| Jetson SSH | `zhang@192.168.50.2` |
| Jetson 项目 | `/home/zhang/Jetson-VisDrone` |
| Jetson GPU Python | `/home/zhang/.venvs/jetson-visdrone-gpu/bin/python` |

已有环境、ONNX 和 Engine 优先复用。2026-10-21 的本地分析没有连接 Jetson，板端版本表记录的是此前验收环境，不是本次新探测。

历史板端环境为 Ubuntu 24.04.4/aarch64、Python 3.12.3、JetPack 7.2.1/L4T 39.2.1、CUDA Toolkit 13.2.2、TensorRT 10.16.2.10、Orin CC8.7。GPU venv 使用 torch 2.14.0+cu130、torchvision 0.29.0+cu130、Ultralytics 8.4.163、NumPy 2.5.2、opencv-python 4.11.0.86。Python wheel CUDA 与系统 Toolkit 分别记录，不能仅凭版本字符串认定兼容。

## 主机检查与新机器准备

已有项目先盘点和检查，不重复导出模型：

```bash
cd /home/zls/workspace/Jetson-VisDrone
python3 tools/inspect_visdrone_assets.py
bash tools/test_host.sh
```

`test_host.sh` 是 C++/Python 契约、模拟工作流和报告解析检查；其通过不代表本次已跑真实 GPU。当前模型分析还需要现有 CPU Torch、ONNX 和 Matplotlib 环境。

仅在全新主机建立环境：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-host.txt
```

仅在对应输出不存在、确需首次生成时运行 `tools/export_visdrone.py` 和 `tools/prepare_image_validation.py`。导出器验证可信权重 SHA256，固定依赖和 head 语义；已有 ONNX/四图 bundle 不覆盖。

无 CUDA 的独立 CMake 检查：

```bash
cmake -S . -B build-host -DCMAKE_BUILD_TYPE=Release
cmake --build build-host -j2
ctest --test-dir build-host --output-on-failure
```

## Jetson 依赖与连接检查

测速必须显式选中 GPU Python，不能使用缺少 torch 的系统 Python：

```bash
JETSON_PYTHON=/home/zhang/.venvs/jetson-visdrone-gpu/bin/python   bash tools/run_pipeline_benchmark.sh --check zhang@192.168.50.2
```

正常时依次出现 `[1/5]` 至 `[5/5]`，最后为 `PASS: dependencies, clock, model, engine, implementation and workload checked; no inference benchmark started.`。此检查会同步测速调用层和所需输入，尚未运行正式测速。

如果是新板且独立环境不存在，先看 `bash tools/setup_jetson_gpu_python.sh --plan`，再在板端按已审阅方案运行 `--install`；不要覆盖现有环境。需要同步的安装工具、官方 wheel 来源、下载恢复与 GPU 算子验收保留在[安装历史](archive/2026-10-21/docs/jetson-gpu-python.md)。当前已经验收的板子无需重新安装。

SSH 关闭、认证失败或地址变动时先恢复连接；不能把连接失败解释为 Engine 不兼容。交互安装或 sudo 使用独立 TTY，避免把密码输入与通过 stdin 传送的脚本混用。

## 同步与构建

主机增量同步，不删除远端文件：

```bash
bash tools/sync_jetson.sh push zhang@192.168.50.2 --dry-run
bash tools/sync_jetson.sh push zhang@192.168.50.2
```

现有质量 gate 绑定 runner 和核心源码，日常复测先保持相同二进制。下面仅用于新 checkout 或确需编译的独立实验，不是当前继续分析 FP16 的前置动作。在 Jetson 执行：

```bash
cd /home/zhang/Jetson-VisDrone
cmake -S . -B build-probe-quality -DCMAKE_BUILD_TYPE=Release
cmake --build build-probe-quality --target cuda_device_info -j2
jetson_arch=$(build-probe-quality/cuda_device_info | python3 -c 'import json,sys; print(json.load(sys.stdin)["cuda_architecture"])')
cmake -S . -B build-jetson -DCMAKE_BUILD_TYPE=Release   -DJETSON_VISDRONE_REQUIRE_DETECT=ON -DJETSON_VISDRONE_CUDA_PREPROCESS=ON   -DCMAKE_CUDA_ARCHITECTURES:STRING="$jetson_arch"
cmake --build build-jetson --target detect_images cuda_device_info -j2
```

显式使用 `:STRING` 保持架构缓存类型；此前无类型 CMake 参数导致过严格检查失败。编译变化后不能沿用不再匹配的历史质量 gate，应建立新实验并重新验收。

当前已有的 FP16 Engine 为 `outputs/trt_fp16_20261019/engine/model.engine`，身份与推理路径见[模型文档的 FP16 阶段](model-analysis.md#4-tensorrt-混合-fp16-engine)。本阶段不执行 `trtexec --onnx ... --saveEngine ...`。

## 日常分析、测速与验收入口

| 操作 | 入口与正确输出 |
|---|---|
| CPU/CUDA 预处理主机回归 | `bash tools/test_cuda_preprocess_host.sh outputs/image_inputs`；四图输入与检测检查通过 |
| 重新分析模型与已有日志 | [性能文档的本地重算命令](performance-optimization.md#复现分析与性能实验)；结构、800 请求/379 监控样本及图表各自 PASS |
| 重新审计已完成四阶段实验 | `.venv/bin/python tools/pipeline_benchmark.py audit outputs/pipeline_20261019_abcd`；报告和完成标记通过，不重跑推理 |
| 新建正式四阶段实验 | [统一测速命令与条件](performance-optimization.md#复现分析与性能实验)；先质量 gate，再八轮正式测量 |
| 现有 FP16 独立测速与逐层 Profile | [已完成结果及副本复审命令](performance-optimization.md#fp16-独立测速与逐层结果2026-10-22)；当前批次已通过，复审不重跑 GPU |
| 另建 FP16 专项批次 | [采集工具与复现](performance-optimization.md#fp16-独立采集工具与复现)；先查已有证据，缺失才采集，保留旧批次 |
| 复用 raw 导出重新计分 | [精度文档的主机计分](accuracy-validation.md#复用现有导出重新计分)；完整 548/1610 张和对比检查通过 |

`detect_images` 支持 `--preprocess cpu|cuda`、`--warmup`、`--repeat`、`--dump-input` 和 `--benchmark`。raw 质量导出与测速模式互斥。完整 job、smoke、全量导出的底层分步命令保留在[原 FP32 质量工作流](archive/2026-10-21/docs/tensorrt-quality.md)与[原 FP16 工作流](archive/2026-10-21/docs/tensorrt-fp16.md)，按所选 Engine 与冻结源码使用，不重复运行已完成目录。

2026-10-22 用户交互登录后，首次批次 `fp16_profile_20261022_141432` 在导入阶段因私有快照缺依赖失败；[修复后](results/fp16-profile-tools-2026-10-22.json)使用新批次 `fp16_profile_20261022_142237_depsfix` 完成采集、板端和主机审计。后续又在副本上独立审计，重算summary/report/三份层表与原文件逐字节一致；原始测量与旧失败目录均保留，可直接复审，无需重跑。采集实际确认Orin CC8.7、CUDA runtime/driver API 13020、TensorRT 10.16.2.10；JetPack/发行版仍按历史表。之后ModelOpt首版和条件敏感度均已执行，最新两版原生val/纯推理通过与应用待办见下文；原生PT参照继续补齐，全部FP16优化与完整Nsight不是进入INT8的前置要求。

## 故障恢复与结果管理

### ModelOpt 环境与当前入口（2026-10-23）

用户已选择 NVIDIA ModelOpt，部署决策以 Jetson 为目标；2026-10-23 进一步明确 ModelOpt 可以在主机使用。当前分工改为主机隔离工具环境校准和导出 Q/DQ ONNX，Jetson 原生 TensorRT 构建与验收，不要求先在板端装齐 ModelOpt/ORT GPU/CuPy。主机原 `.venv` 是 CPU Torch/ORT 环境，但用户明确主机有 GPU；隔离限制外只读查询已确认 RTX 2070 SUPER（CC7.5、8GB，驱动 595.99.02）。因此采用新的主机 ORT CUDA EP 环境，不把受限会话的驱动访问失败当作无 GPU，也不继续默认 CPU 校准。ModelOpt 0.47.0、ORT GPU 1.24.4、ONNX 1.21.0 及 CUDA 12/cuDNN 9 运行库安装在 `outputs/modelopt_int8_20261023_v1/env/`；通过只读 .pth 复用原 CPU Torch 等依赖，版本不同的包在新环境覆盖，不改原 `.venv`。先运行实际模型、检查 ORT profile 中的 CUDA Conv，再准许全量校准；不要求 Torch CUDA 版，因为此次由 ORT CUDA 执行模型。

框架、执行设备、校准方法、batch、图分区、高精度路径、opset 与 Autotune 的首版选择和理由统一见[ModelOpt 参数记录](performance-optimization.md#modelopt-路线与参数选择2026-10-23)。主机 GPU 校准采集激活分布，不用其耗时预测 Jetson 性能；核对主机张量与板端预处理，记录校准 EP、图变换和误差。Engine 构建、任何布局候选计时和正式验收使用 Jetson；首版先关闭 Autotune 得到可归因的基线，不把主机硬件的搜索结果当作 Orin 最优。

用户返回的板端探测已执行：GPU venv 缺少 ModelOpt、ONNX、ORT、TensorRT Python 和 CuPy；Torch 可发现 Orin，但有 CC8.7 架构警告。这是该 venv 的包/导入证据，不证明系统 TensorRT 缺失，也不推翻历史 GPU 实算通过的记录。用户粘贴报告保存在 `outputs/modelopt_host_split_20261023_v1/user_provided_capabilities.json`，来源明确为用户粘贴，不冒充直接取回的原始日志。

原[只读能力探测入口](../outputs/modelopt_decisions_20261023_v1/probe_jetson.py)已修复：先建新批次目录，非 PTY SSH，板端 `board_session.log` 合并完整 stdout/stderr，`capabilities.json` 单独写文件；成功或失败均尝试 rsync 取回，并保存主机 SSH、传输日志与退出状态。终端仅给目录和简短状态，后续由助手读取文件判断；不再把混有进度的终端输出整体当 JSON。当前无需为主机量化重复执行此探测；断连时保留远端路径及本地部分证据，恢复后先取回旧批次。

后续校准、构建和验证统一采用该日志原则：主机步骤直接落盘，板端步骤在远端落盘后取回，分别记录退出状态、结构化结果与完成标记。助手先读 warning/error、traceback 和阶段结果，再报告结论；退出码为零或出现完成字样都不能单独代替验收。认证密码只在终端输入，不记录到日志或对话。

当前可用入口为 [ModelOpt 准备工具](../tools/modelopt_int8_prepare.py)、[板端构建/四图控制器](../tools/run_modelopt_int8_board.py)、[质量适配器](../tools/modelopt_int8_quality.py)和[同板性能入口](../tools/run_modelopt_int8_performance.sh)。它们使用新批次和私有 caller，原 27 个质量/运行源码保持冻结。主机 `outputs/modelopt_int8_20261023_v1/quantized/` 已有 `QDQ_COMPLETE.txt`；Jetson 批次 `modelopt_int8_board_20261023_v1` 的 Engine 和四图证据已取回 `outputs/modelopt_int8_board_20261023_v1/pulled/`。质量按每划分 smoke → 主机输入检查/计分 → gate → full 导出 → 完整计分 → FP16 对照执行；完整 stdout/stderr 分文件留存。`ENGINE_COMPLETE.txt` 只证明构建阶段完成，不能表示完整质量/性能通过。

本批次 val 精度失败，test-dev 最终对照未运行。性能的16轮已取回，但应用CPU/CUDA区间包含检查失败；完整测量目录没有`PAIRED_MEASUREMENT_COMPLETE.txt`。工具新增 `modelopt_int8_performance.py audit-pure --result RESULT --output NEW_REVIEW_DIRECTORY`，在验证全部原始清单后，将仅纯推理审计写入新目录，不改失败原始文件，不发完整通过标记。本次 `pure_review/` 已通过；新增两项测试确认部分范围不能冒充完整通过、修改应用原始证据仍会拒绝。精选结果见[本轮JSON](results/modelopt-int8-first-comparison-2026-10-23.json)。

用户明确新增的[误差传播专题报告](reports/quantization-error-propagation-2026-10-23.md)对应批次 `outputs/modelopt_sensitivity_20261023_v1/`。新增[冻结尺度干预工具](../tools/modelopt_quantization_analysis.py)、[中间输出分析](../tools/modelopt_error_propagation.py)、[原生干预构建](../tools/modelopt_sensitivity_board.py)和[独立质量适配器](../tools/modelopt_sensitivity_quality.py)。后者解决旧导出只复制固定证据文件、遗漏新增intervention.json的问题；不修改冻结builder或27个原有核心源码。已有完整结果不重新执行，重现实验必须使用新目录。中间扩展输出图仅用于诊断，不用于部署或测速。

该批次的时钟探测只读比较CUDA event/globaltimer与CPU steady/raw时钟，未修改系统时钟、模式或频率；200次未复现历史85条异常，不能据此宣布原应用测速通过。完整证据在 `clock_probe/`。步骤日志控制器已加唯一时间戳；首次适配失败日志覆盖的准确范围记录在批次incident JSON，不能用重建文本冒充原始日志。

最新条件敏感度批次 `outputs/modelopt_conditional_20261023_v1/` 新增19个主机完整val筛查，两版Orin原生val均通过所有质量线；[结果JSON](results/modelopt-conditional-precision-2026-10-23.json)记录高精度保留位置与MAC代价。新增[计算预算工具](../tools/modelopt_precision_budget.py)、[精确重放工具](../tools/replay_modelopt_precision.py)。后者已经将两版ONNX逐字节重现，既不校准也不推理；可在新目录重现精简版：

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  replay_root=$(mktemp -d outputs/modelopt_precision_replay_XXXXXX)
  outputs/modelopt_int8_20261023_v1/env/bin/python tools/replay_modelopt_precision.py \
    --study docs/results/modelopt-conditional-precision-2026-10-23.json \
    --parent outputs/modelopt_int8_20261023_v1/quantized/model.onnx \
    --label noncompute_neck_19_outer_weight_closure --output "$replay_root/candidate"
)
```

正确结果是 `PASS: published ONNX reproduced byte-for-byte`，不代表本次重放又完成GPU/质量验收。[三版纯推理工具](../tools/modelopt_precision_performance.py)和[交互入口](../tools/run_modelopt_precision_performance.sh)使用已通过原生val的两候选及原FP16，12个正式轮次与两份分离Profile已在 `outputs/modelopt_conditional_performance_20261023_v1/` 完成并取回；每版1600次，资源条件统一见[性能文档](performance-optimization.md)。主机重审结果与板端逐字节一致，只有 `PURE_BUDGET_MEASUREMENT_COMPLETE.txt`，不能当作应用/部署通过。已有批次不再运行；以后确需重测必须使用新批次，交互终端仅输入sudo密码，stdout/stderr落盘自动取回。

ModelOpt 0.47.0 会写回其输入 ONNX，所以只传入批次私有可写副本。首次单图调用曾改写主模型，已保存改变文件并从板端原件按 accepted SHA256 恢复，记录在 `outputs/modelopt_int8_20261023_v1/input_recovery/`。另保存 ModelOpt 原始导出，只给最终文件补回原 `names` 元数据，并验证 graph 序列化字节不变。不要通过改变计算或尺度修补契约。

[旧 ORT 准备记录](results/int8-ptq-preparation-2026-10-22.json)仅用于历史追溯，不复用其量化尺度或将旧产物改名。已完成批次不重新运行；工具的输出目录必须新建。后续同板性能使用交互终端入口，sudo 密码只在终端输入，用于采集完整频率等监控；SSH 共享连接过期时仅重建连接，再取回旧批次，不把认证失败判断为模型不兼容。

| 现象 | 处理方法 |
|---|---|
| `No module named torch` | 检查是否使用 GPU venv；新环境安装后须真实 GPU 运算/NMS 验收 |
| 私有 Profile 快照报 `No module named compare_cuda_preprocess` | 已补齐该模块及 `compare_multi_image.py`、`compare_image_detection.py`，同步清单与审计清单保持一致；保留旧失败目录，以新批次运行当前启动脚本，无需安装 Python 包或更换 Engine |
| 检测数 95 变 96 | 先保存真实输入、raw 和框，检查 resize/量化/阈值；不改参照或放宽数量检查；见[正确性案例](accuracy-validation.md#输入一致性问题如何定位) |
| 架构检查失败 | 同时核对运行 GPU、编译架构与 CMake 缓存类型；`STRING=87` 与 `UNINITIALIZED=87` 不能混淆 |
| 远端导出时断连 | 保留目录；`run_trt_quality_full.sh --resume` 只跳过已完整完成且身份匹配的划分，不自动接受半成品 |
| 仅 Nsight 导出失败 | 保留原 profile，用 `tools/export_cuda_preprocess_profile.sh PROFILE_DIR` 重新导出，不重跑正式测速 |
| 监控无法对齐 | 先确认主机/板端时间与时区，再新建实验；测速工具不会自行改时间、功耗模式或频率 |

`run_trt_fp16_smoke.sh --reuse-engine` 仅适用于匹配 Engine 已完成且尚无 smoke exports 的恢复状态；当前已全量完成的批次不符合此入口。

只有 `EXPORT_COMPLETE.txt` 代表 raw 导出完成；计分、比较、性能分别有自己的完成标记，详见[精度验证](accuracy-validation.md#导出计分与完成标记)。失败保留输出，另选未占用目录，不删除证据后从头重跑。

主机取回通用板端输出：`bash tools/sync_jetson.sh pull zhang@192.168.50.2`。脚本放入本地 `outputs/jetson/`；专项测速脚本有自己的取回目录，两者不要混淆。提交 GitHub 时仅包含工具、五份主文档、精选 JSON/SVG，模型和原始大数据继续由忽略规则管理。


## 当前应用验收的私有批次（2026-10-24）

用户已确认执行当前大步。诊断与当前原生质量批次为 `outputs/modelopt_application_20261024_v1/`，正式性能目标目录为 `outputs/modelopt_application_performance_20261024_v1/`。旧主运行源码、校准尺度、Q/DQ图、Engine及历史结果保留；诊断只编译私有源码副本，正式采集继续用原`build-jetson/detect_images`。原始235项旧性能证据已复核，85条失败仍未解决；当前三份原生副本无加载警告、完整val通过，用户终端sudo认证后，正式32轮及2份Profile已取回，板端/主机审计通过。

[新交互入口](../tools/run_modelopt_application_performance.sh)读取当前原生质量门槛，采集四版同轮纯推理/图片请求和分离Profile，完整stdout/stderr在板端落盘，成功或失败均自动取回，随后主机独立审计。[计时诊断](../tools/diagnose_application_timing.py)可只读复算旧失败或在新目录构造私有探针；不会改写旧测量和原0.01ms检查线。[采集审计器](../tools/modelopt_application_performance.py)同时绑定完整设备属性前后快照，覆盖此前未记录的兼容字段。当前批次只有`DATA_AUDIT_COMPLETE.txt`，表示新数据通过原严格计时/资源审计，不消除历史根因与部署限制；已有批次不要重复启动。当前入口及质量/诊断状态见[本轮JSON](results/modelopt-application-acceptance-2026-10-24.json)。

本次控制器两项故障已保留并修正：首次取回缺本地父目录，补建后成功；第一次A/B重建控制器漏传project，在实际Engine构建前拦截，保留失败脚本/日志后以v2补齐参数。未删除或重写原实验结果。`trtexec --version`不受本机版本支持的探测日志也独立保留，实际版本以头文件/软件包/运行banner核对。

## 冻结test-dev与B长测批次（2026-10-24）

用户已确认`outputs/modelopt_acceptance_20261024_v1/`：当前三Engine的test-dev八图与1610张全量计分已通过。原始导出在`pulled/quality/`，计分在`quality/scores/`，机器门槛为`quality/testdev_quality_gate.json`。不重跑已完成质量阶段。

认证入口为`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_acceptance_20261024_v1/run_acceptance.sh`，仅在交互终端输入Jetson sudo密码。脚本先做有界GPU上限诊断并恢复原值，再运行原程序的FP16/B/FP16长测，取回完整日志并独立审计。不要在已存在`frequency_diagnostic`或`stability/measurement`时重复启动；先读取阶段标记和失败日志。

[长测工具](../tools/modelopt_long_run.py)保留原0.01ms检查线；`BOUNDED_STABILITY_COMPLETE.txt`仅表示本次有限时长工程检查通过，`REVIEW_REQUIRED.txt`保留不达标观测，都不能消除历史85条根因或代替最终部署验收。当前冻结质量和缩短后的15/30/15分钟有界持续运行均已完成并审计通过，原GPU策略已恢复；原始日志已取回，不要再次执行认证采集命令。历史根因仍开放，没有生产修复或部署替换。详情见[阶段JSON](results/modelopt-heldout-stability-2026-10-24.json)。

## 四路容量第一阶段（2026-10-25，采集完成、计时待复核）

独立批次`outputs/modelopt_capacity_20261025_v1/`保存STATE、原始工作区指纹、前批控制哈希、图派生记录、构建/质量日志。主机共享SSH已由用户重新认证；密码只在终端输入。

[批维度派生](../tools/modelopt_capacity_graph.py)、[独立C++测器](../tools/capacity_runtime/runner.cpp)、[容量采集](../tools/modelopt_capacity_collect.py)、[审计](../tools/modelopt_capacity.py)和[原生质量计分](../tools/modelopt_capacity_quality.py)为新工具，原27个质量/运行核心保持不变。板端先完成六份新Engine，再编译独立测器及原生smoke/full val，避免编译或质量负载干扰构建。正式测量需要完整频率监控时才使用交互sudo入口，不重复模型构建或已完成量化。容量采集现已完成，四路视频尚未实现/验收。

[交互容量入口](../tools/run_modelopt_capacity.sh)只在新批次已完成原生质量审阅、生成READY_FOR_TERMINAL并核对主机/板端私有源哈希后使用。当前构建、质量审阅和23项板端文件核对已经完成，用户启动的正式容量采集已经结束，勿重复执行。它在SSH终端完成sudo认证，原始运行日志落盘，完成或失败均取回新批次及构建日志/Inspector，排除Engine二进制与ONNX大副本。主机审计与板端summary逐字节比较；没有四路视频验收含义。

本批首次独立测器配置因非交互PATH找不到nvcc失败；失败build/及日志保持，第二次在build_attempt2/显式指定`-DCMAKE_CUDA_COMPILER:FILEPATH=/usr/local/cuda-13.2/bin/nvcc`成功。独立CMake先FindCUDAToolkit再enable CUDA，保留`-DCMAKE_CUDA_ARCHITECTURES:STRING=87`。最终质量gate和READY绑定编译后的实际binary、最终公共C++/CMake与12文件callers；正式测速入口只加载既有Engine。


36轮正式数据、9份独立Profile和2份成功Nsight时间线均已取回；板端/主机审计summary逐字节相同，620项原始清单核验完成（精确数量以结果JSON为准）。921条Event/主机包含区间超差导致审计故意返回非零，保留`REVIEW_REQUIRED.txt`，没有`CAPACITY_DATA_AUDITED.txt`。入口EXIT trap已取回数据，不能因非零返回而重复整个矩阵。使用本批`host_review/summary.json`、`analysis_review/`和日志复审；原`analyze_capacity.py`要求全通过，保持原样，新`analyze_capacity_review.py`显式保留失败并生成临时分析。

私有`clock_diagnostic_v1/`在新目录编译，不修改正式runner、27核心或Engine；新runner记录RAW/ARM计数器、MONOTONIC、同Event重复读数与只读adjtimex，无额外GPU marker。三组各1200批共3600条完成，21项诊断清单通过，未复现，不作为正式速度/精度。准备时首次误读顶层runtime_source路径，尚未写源文件即退出；改读pulled/runtime_source后成功，incident保留。完整频率监控仍需交互sudo，短探针未重新请求sudo，不据此发布新的性能成绩。系统时间、NTP与频率策略未改。见[阶段结果](results/four-stream-model-capacity-2026-10-25.json)。


## 图、布局与配对时钟研究（2026-10-25，已确认执行）

独立批次`outputs/modelopt_layout_20261025_v1/`复用冻结B batch4 ONNX和旧Engine，原27核心与第一阶段源码不改。Jetson原生control_t0/tiling_t1已构建；新[Runtime](../tools/optimization_runtime/runner.cpp)、[审计](../tools/modelopt_optimization.py)、[采集](../tools/modelopt_optimization_collect.py)、[只读时钟观察](../tools/modelopt_clock_observer.py)已准备，14项离线检查通过。新测器编译后已实际运行Graph捕获和四组完整val导出，主机完整质量审阅及RAW修正版全输出一致性复验已完成。

首次准备脚本遗漏板端logs目录，在编译前停止；`prepare_quality.py`、`QUALITY_FAILED.txt`及首次日志保留，`prepare_quality_attempt2.py`补建日志父目录，采用build_attempt2和独立configure/compile日志成功。Engine未重建。后续看QUALITY_EXPORTED/新quality_state和主机质量gate，不把首次失败标记当作最新终态，也不覆盖它。

正式交互采集需质量通过、完整文件身份及测器序列化检查通过后才生成READY。普通工具sudo仍不可用；待准备完成才提供具体终端入口。当前额外400批/模式仅验证CSV/JSON/时钟取证，没有完整资源监控，不作为速度成绩。首次SSH已过期，用户随后重建成功；密码仍只在终端输入。见[参数与当前状态](results/modelopt-layout-preparation-2026-10-25.json)。


### RAW主时钟修正与正式入口

在当前2898批诊断中复现118条MONOTONIC包含超差，RAW内边界/ARM均通过。旧85/921保持开放；只修正新测器的性能时钟，旧数据和原27核心不改。v1 source/、build_attempt2/、quality/及before_RAW_primary/保留；新source_raw_v2/、build_raw_v2/、quality_raw_v2/重新编译/导出，四组完整val/八组smoke全部输出与已计分v1一致，门槛重新绑定。新800批RAW预检通过，14项离线检查通过。

[交互正式入口](../tools/run_modelopt_optimization.sh)及36项板端/60项主机准备文件在启动前已封存核对。用户已完成认证与采集，以下命令保留为历史入口，当前批次不要重复运行：

```bash
bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_layout_20261025_v1/run_optimization.sh
```

正确顺序为身份校验→sudo认证→16轮正式容量→3份独立Profile→2份限定正式段Nsight→自动取回→主机独立审计。`OPTIMIZATION_RAW_DATA_AUDITED.txt`只表示新RAW物理时间及资源数据通过，summary另完整保留secondary_MONOTONIC_observations；不是旧85/921根因关闭或视频通过。失败也自动取回，先看measurement标记/日志再恢复，勿重复启动。尚未获得完整资源的预检不发布速度。


### 本步正式数据复审

16轮容量与3份Profile已自动取回，`pulled/measurement/review/summary.json`与`host_review/summary.json`逐字节相同，308项原始清单核验通过，RAW主口径物理包含失败0；1139条MONOTONIC次级观察完整保留。已有数据复审只需使用本批`callers/modelopt_optimization.py`和一个新的输出目录，不启动GPU，不重新认证或重复采集。历史85/921仍开放。初次两份Nsight在捕获结束后收尾阻塞并被有界终止，原日志/143退出保留；后续独立修复复验不覆盖正式measurement。完整参数、诊断限制和终态见[性能主文档](performance-optimization.md#图布局调度正式结果2026-10-25)与[新结果](results/modelopt-layout-performance-2026-10-25.json)。


Nsight有界复验位于`nsight_retry_flush_false/`与`nsight_retry_primary/`，Graph退出0，enqueue仍有120秒超时；原失败不覆盖。`nsight_payload_export/`仅复制已有报告做CPU离线导出，两份各100批/42200条kernel、Event及RAW/ARM已审阅；enqueue可用payload与收尾失败同时记录。复验未采完整温度/功耗/频率，不发布其FPS。公开采集器在正式冻结之后增加120秒timeout/10秒kill-after、导出90秒上限及仅本批目标清理；`post_formal_collector_maintenance.json`记录新旧哈希。旧READY与正式source_snapshot绑定旧版本，不拿更新后的工具冒充旧采集器。


## 原生tactic深搜与NCU准备（2026-10-25）

用户已确认`outputs/modelopt_tactics_20261025_v1/`。level5已原生构建，两版完整val/输入/context全部通过。复用旧RAW runner SHA 7bf4bc8e2450ffa932b8830d659c005f147ab6cd9f833efaec53f61c04e56f9f，无重编译。准备脚本与原始日志全部在新批次，旧Engine/输出不覆盖。

主机第一次复核误把复用控制的Inspector当作新目录文件，失败脚本/日志/部分score保留；第二次读取冻结控制Inspector并记录provenance，未重跑GPU。NCU旧过滤产生空结果，退出0未当通过；不带过滤的实际探测返回计数器权限错误。完整GPU/EMC监控与NCU采样都需sudo，密码只在交互终端输入。

下面是本批已准备的交互入口，只有没有measurement/host_review时才运行；若用户已经运行，先查看实际标记与日志，勿重复。

```bash
bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_tactics_20261025_v1/run_tactics.sh
```

正确流程：身份复核→sudo→8轮容量→2份独立Profile→两版NCU映射→6个经映射验证的热点case→自动取回→主机独立审计。`TACTIC_RAW_DATA_AUDITED.txt`只表示正式RAW数据审计通过，计数器缺项/质量资格/视频验收另看summary，不把空报告或权限错误当成功。完整stdout/stderr写板端文件，失败也取回。参数、质量与边界见[准备JSON](results/modelopt-tactic-preparation-2026-10-25.json)及性能文档。

10-26隔夜恢复时SSH认证已过期，用户重建后只读预检因totalGlobalMem从7849046016变为7849050112而停止，其他已记录属性一致。五次独立属性查询稳定、25W id1；两版各context1/2八图输入/raw/metadata及各548张完整val的raw/metadata，均与各自原始证据逐字节一致。主机独立核对2314个新回归文件清单项，未重新构建或量化。旧READY/设备属性在两端的`pre_resume_20261026/`保存，新快照保留全部属性相等检查，当前READY为主机63项/板端55项。两版实际加载均有兼容性警告，警告和内存报告变化的精确因果未证实；当前只继续同轮工程对照，不标记兼容性最终通过。正式测量尚未开始，仍需终端sudo认证，入口不变。

### 已完成正式采集；当前只补计数器（2026-10-26）

原8轮/2Profile已取回并独立审计，195项原始清单通过，板端/主机summary逐字节一致；`FORMAL_RAW_FROZEN.json`绑定原证据。原READY保留为当时版本，**当前不要重跑原run_tactics.sh**。两份NCU映射进程退出0但无实际报告，驱动日志明确记录截获层初始化失败；六个热点正确跳过，失败日志已取回。

修复仅将包装脚本的NCU进程跟踪改为all，并精确过滤optimization_runner，避免采集mkdir/mktemp等辅助进程；普通用户有界探针不再出现初始化错误，尝试实际kernel后报权限错误9，硬件计数器能力仍未通过。公开采集器/测试在原数据冻结后维护，旧源文件和13项保护检查记录另存，不改原callers/source_snapshot。原始容量、Profile、完整val和Engine均不重跑。

[计数器专用工具](../tools/modelopt_counter_retry.py)和[交互脚本](../tools/run_modelopt_counter_retry.sh)已经准备；主机37项/板端28项及原195项数据、27核心、当前设备属性预检通过。以下新目录只有没有measurement/host_review时才可启动：

```bash
bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_tactics_20261025_v1/counter_retry_20261026_v1/run_counter_retry.sh
```

终端sudo认证后仅采两版实际映射和六个热点，首次映射失败立即停止剩余GPU诊断，每次240秒/导出90秒上限，预计约5–15分钟，慢case可能更久。日志自动取回，原195项证据首尾核对不变，板端/主机独立复核；`COUNTER_RETRY_REVIEWED.txt`仅表示复核完成，实际六项状态必须看summary。没有报告/指标缺项不能当成功，兼容警告另记。见[本轮结果和资源](results/modelopt-tactic-performance-2026-10-26.json)。

### 历史入口：复用映射的六热点补采（已结束，勿重跑）

`counter_retry_20261026_v1/`现已运行结束：84项原始清单、89份原始/复核文件冻结在`COUNTER_RETRY1_FROZEN.json`，板端/主机summary一致。两版各512个真实kernel已采到，但CLI raw为宽表，raw/details均存在富NVTX JSON转义异常，原长表解析失败，六个热点未执行。不要重复运行上一段入口，也不要按偏移猜测CSV列。

新增[官方报告API离线抽取器](../tools/export_ncu_report.py)，直接读取原二进制报告，保留报告SHA、API模块SHA、action索引、实际函数名、TensorRT域/层范围与指标单位，生成规范CSV。两版各512项已离线恢复，六个目标与筛选表达式已由官方`actions_by_nvtx`再次验证。15项保护测试通过；新工具首尾验证原195项数据和源映射文件不变，当前主机41项/板端28项、27核心、设备/API库与映射复用实测预检均通过。

新目录只补六个热点，GPU映射重采次数为0：

```bash
bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_tactics_20261025_v1/counter_hotspots_20261026_v2/run_hotspots.sh
```

仍需在交互终端输入sudo密码；工具新TTY的`sudo -n true`也已确认需要密码，不能复用用户之前终端的认证。预计约5–15分钟，每case240秒、离线导出90秒上限，完整日志自动取回。原正式数据、两份映射和失败目录保留，当前14项热点指标仍未取得；`COUNTER_RETRY_REVIEWED.txt`不能替代summary中的实际成功计数。


### 已完成入口：单批计数器诊断修复（勿重复启动）

上一个六热点目录均退出124；216项原始清单、两端一致的summary、六份官方API离线抽取和246份冻结证据已取回。每份有1个正确kernel但缺全部14项指标；100批插桩循环每次约58–73秒，应用重放累计超出240秒。不要重复旧入口，也不把工具超时视为模型精度或硬件能力结论。

新独立入口仅将counter诊断循环改为1批，保留原≥50批/2000ms预热、C1、Engine、输入、cudaMalloc、NVTX和application replay strict/grid。两版各4张raw与旧参照逐字节一致，正式计数/时长保护和3项非法参数检查保留；没有覆盖正式Runtime或重建Engine。诊断专用资格在本地`counter_single_batch_20261026_v1/diagnostic_gate.json`，不作为完整val/性能资格。

```bash
bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_tactics_20261025_v1/counter_hotspots_single_20261026_v1/run_hotspots.sh
```

主机46项/板端29项、27核心和6个映射绑定预检通过，18项工具检查通过；第一份payload的全部14指标、函数/NVTX/资源审计成功后才采后五项，失败即止。仍为每项240秒、导出90秒保护，未锁频/清缓存/改功耗策略。用户已完成交互认证与执行，日志已自动取回；6份实际payload/84指标均通过，54次重放raw逐字节一致，546项原始清单及两端summary一致，562份证据冻结于`COUNTER_SINGLE_FROZEN.json`，当前无GPU/watch任务。该入口已有measurement，勿重跑。`COUNTER_RETRY_REVIEWED.txt`只表示审阅结束，实际状态看summary。移动平台不支持application replay结合--kill，未部署的候选已禁用，勿使用`counter_hotspots_20261026_v3_early_stop/`。


### 单批诊断源码与结果复现

[单批补丁](../tools/optimization_runtime/single_batch_counter.patch)应用在原`runner.cpp`私有副本；与本次实际编译源码逐字节一致，原formal源/二进制保持原SHA。补丁只增加counter模式、一次排空及ProfilerStop后raw复制，正式benchmark门槛不变。诊断入口SHA92526377e4e5970b2feb537f49ca4377bd7fd54937194466e360074b6c317f1d，原正式Runtime仍7bf4bc8e2450ffa932b8830d659c005f147ab6cd9f833efaec53f61c04e56f9f。

实际成功状态为`all_selected_counter_payloads_audited`，而不只是`COUNTER_RETRY_REVIEWED.txt`。CLI CSV原件保留，数值来自官方二进制API；54次重放输出也已单独核对。现有报告没有SASS源码，CPU离线导出明确返回缺失，未重采；HMMA/HFMA2.MMA聚合计数不作为FP16 Conv归因。完整原始文件在新目录`pulled/`，分析在`analysis_review/`；原三份冻结记录200/89/246文件仍不变。详见[性能终态](performance-optimization.md#单批补采完成三类热点分别判读2026-10-26)。18项工具检查仍通过，只有文档/复现补丁新增，未重新跑正式GPU测试。


### 64KiB策略上限实验已确认（2026-10-26）

新批次为本地`outputs/modelopt_shmem_20261026_v1/`，板端对应`/home/zhang/Jetson-VisDrone/outputs/modelopt_shmem_20261026_v1/`。SSH恢复后完整属性/现有Engine/正式Runtime/27核心身份通过，无相关GPU任务；保持25W id1。新Engine只原生构建一份，不覆盖旧Engine或共享核心。首次入口缺私有logs目录，在GPU启动前失败；修复attempt2并保留原失败。完整stdout/stderr均落盘取回。

复用已验收RAW Runtime和独立单批counter Runtime，构建工具仅用私有调用快照。8项新参数/矩阵/资格保护和18项既有工具检查通过；另用已有54次真实重放做CPU离线回归，故意换错raw参照会被拒绝，后续先完整val/原生MAC，再准备正式同轮采集入口；当前尚未具备可运行的正式READY，不使用旧入口。见[准备JSON](results/modelopt-shmem-preparation-2026-10-26.json)。


新候选质量及两端预检现已通过：主机89项/板端77项，8项新工具/18项既有检查，三个隔离私有导入与默认控制三个实际目标绑定，27核心与1097份冻结证据不变。复用旧正式/单批Runtime；构建调用快照与正式measurement_callers分别保存。新正式入口为：

```bash
bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_shmem_20261026_v1/run_shmem.sh
```

须在VS Code交互终端输入Jetson sudo密码，当前非交互sudo -n明确要求密码。它采8轮同轮容量、2份独立Profile、新Engine一份实际映射和六个有界单批热点，复用默认控制映射；预计15–25分钟，每case240秒/导出90秒，映射或首份payload失败停止剩余诊断。完整日志自动取回并做主机/板端独立审计，无需粘贴输出。当前measurement尚未创建，未有性能结论；只运行本新入口，旧批次入口勿重跑。工具见[交互入口](../tools/run_modelopt_shmem.sh)、[共享内存实验审计](../tools/modelopt_shmem_study.py)。


### 正式入口漏同步配置的修复（2026-10-26）

用户首次启动在读取顶层`ncu_plan.json`时失败，未创建正式或counter的measurement、未运行正式推理。主机生成了该文件，但同步与READY清单漏项；原89/77项预检只证明列出项的哈希一致，不能证明依赖齐全。失败日志、原READY/私有调用快照两端封存，主机86项/板端46项冻结文件核验通过。

已将顶层plan加入清单，并强制覆盖全部76项运行输入，检查正式/计数器两份plan分离、全部七个单批launcher和模型身份。新增真实入口`--preflight-only`，在sudo认证前执行计划、71项资产、完整设备属性与策略读取；Jetson实际通过，未创建measurement、执行推理或请求sudo。新READY为主机93项/板端78项，13项相关保护和18项既有检查通过，原27核心与1097冻结文件不变。此结果取代原不完整的预检声明。

模型、参数、Runtime及完整val结论未变，没有重新构建、量化、跑val或测速。仍使用本批次`run_shmem.sh`；最新sudo-n明确需要密码，须在VS Code交互终端重新启动完成认证。日志继续自动取回，尚无64KiB性能收益结论。见[修复与准备记录](results/modelopt-shmem-preparation-2026-10-26.json)。


### 64KiB采集已结束，勿重跑（2026-10-26）

用户重新认证后新入口已完成：正式172项、计数器555项原始清单、两组板端/主机summary分别逐字节一致；六报告/84指标、54次热点重放raw及新映射1批raw复核通过。原27核心/1097旧冻结文件与失败86/46份不变。板端71项正式/106项counter实际资产再次核验，设备属性/功耗策略未变、认证错误空、无残留GPU任务。报告细项从现有NVIDIA二进制报告经CPU离线API导出，未重采或重新认证。

本批`run_shmem.sh`已有measurement，勿再执行；完整日志已取回本地`pulled/`，独立结果在`host_review/`、`counters/host_review/`，解释和表格在`analysis_review/`与`counter_analysis_review/`。全局64KiB作为本轮负结果保留，默认Engine也未自动替换部署。13+18项工具检查已通过，文档、公开小型JSON/SVG可整理提交GitHub，原始数据/Engine留本地；未commit/push。见[结果与资源](results/modelopt-shmem-performance-2026-10-26.json)。


本轮最终`RESULT_FROZEN.json`封存并校验3754份本地证据（含完整质量输出、正式/Profile/counter、独立分析与调用快照），另绑定公开结果JSON/SVG的SHA。重新读取与复核无需再启动GPU；旧启动故障和前阶段冻结文件保持。


## P3批次结束与复审入口

本批run_local/run_full/native_full和旧counter入口已结束，禁止重复；复审full_raw_qualified、full_host_review、full_analysis_review、FINAL_INTEGRITY/RESULT_FROZEN及SELECTED_MODEL_REFERENCE。旧原27core、RAW7bf4和所有旧Engine/失败保留，两版同顺序inputpacking/m.0/m.1/P3四库实际身份已检查。新30b8339bEngine是否保留仅依本轮decision；部署未替换。见[正式记录](performance-optimization.md#p3整模型正式结果与取舍2026-10-28)。
