**10-31 当前选用模型已确定：按用户明确指示采用 m8_m2unary_l5，先停止优化。** 用户原话“就用这个模型了先不优化了”。当前引擎7b2058c21fa6a10af9615c96c1bad58bfba403149a572deed9965a7c91d64ab3，B4/C1/CUDA Graph，两次正式全部合并60.019570 FPS；AP28.120879%、AP50 48.089781%，原精度门槛通过。用户已知复测及P99情况后选择采用，自动性能门槛未通过的历史记录保持不变，不再以该门槛阻止本次选用。引擎、ONNX和13份运行库已固定归档；不再推进model.14或其他优化、重建或重测，等待用户后续新任务。无活动GPU作业或待认证。当前模型选择以本段及current-selected-reference为准；运行中的部署服务未切换，视频端到端/长稳仍未单独验收。[当前模型索引](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-current-selected-reference.json)；[选用记录](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)；[模型文件](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/model.engine)。下方为保留的历史实验结果，旧“未采用”描述不代表当前选择。

**10-31 同一模型复测完成：本次60.076328 FPS，两次正式合并60.019570 FPS，平均容量到60但严格稳定验收未过。** 使用完全相同的m8_m2unary_l5引擎7b2058c2…、参照引擎及13份运行库，不重建或改精度。上次候选59.962919/参照59.716988 FPS，本次候选60.076328/参照59.868830 FPS；全部16轮、6400批/25600图合并为候选60.019570/参照59.792813 FPS（+0.379237%），未挑选较快轮次。八组配对七组更快，一组略慢；本次GPU P99增加0.351105 ms/B4，全部原始批次重新合并后GPU/RAW P99增加0.015579/0.045056 ms/B4，未满足预设全配对和尾延迟条件，候选仍未采用。模型和精度证据保持不变，原FP16相对精度门槛通过；两轮均三份审计一致、RAW/Event错误0。平均吞吐约60，不等于长期稳定60或视频端到端60。部署未替换，所有复测入口已结束，无待sudo或GPU作业，请勿重跑。[复测摘要](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RESULT_OVERVIEW.json)；[全部复测及合并数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RETEST_RESULT.json)。下方保留上轮历史结果。

**10-31 next60正式验收完成：候选59.962919 FPS，未达60，因P99回退不采用。** model.8四处残差融合＋model.2两处普通残差紧凑映射完成548张全验证及八轮Graph B4 C1正式配对；同轮参照59.716988 FPS，候选快0.411826%，四组配对均快，但GPU/RAW P99分别增加0.301025/0.289344 ms/B4，未满足预设尾延迟条件。候选AP28.120879%、AP50 48.089781%，比当前参照AP高0.047317个百分点；相对原FP16 B4 AP低0.413825个百分点，原整体/逐类门槛全部通过。权重、量化尺度、输入640与精度门槛保持；局部数值一致，整网重建8处Cask变化，548份RAW不逐位相同。3200批/12800图、2独立Profile、板端/本机/独立三份审计一致，RAW/Event错误0。短测60.299885 FPS不替代本次正式结果；不重复测速挑结果。当前研究参照仍为model.19融合Graph引擎6b4a3422…，旧次正式59.594667、本轮同引擎59.716988 FPS。部署未替换，视频端到端和长稳未验收。所有入口已结束、无待sudo或GPU作业，请勿重跑。下一研究优先model.14最近邻上采样及相邻量化/拼接搬运融合：参照独立Profile链约1.099664 ms/B4，仅代表可研究开销而非预期节省；实际编译已将量化前移，不能重复把此图改写当新优化。[本轮结论与下一方向](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FINAL_REVIEW.json)；[完整正式数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FULL_RESULT.json)；[当前状态](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/WORK_STATE.json)。

**10-31 model.6/model.13完整验收完成：采用m613_fused_l5为新C1研究参照。** 按用户条件先通过model.6再做model.13，局部整段耗时分别降低18.980575%/17.154532%，局部完整数值核对一致。八处C192残差融合保持原权重、尺度、640及精度门槛；同轮B4 C1 56.828925→58.022064FPS（+2.099527%）。四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.120879%、AP50 48.089781%，原整体及逐类门槛通过。完整重建有11处目标32Conv之外的Cask实现变化；548份RAW非逐位一致，整网效果不唯一归因插件。16轮/2Profile及三方审计完成，RAW物理/Event错误0；当前C1 58.022064FPS，60 FPS模型容量目标尚未达到。部署未替换，视频与长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部入口已结束，无待认证，不可重跑；下方旧进度段落为历史。

**10-31 model.6 局部验收通过，model.13按条件启动。** 四处C192残差融合保持权重/尺度，16个Conv实际tactic与现用整网一致；103,219,200个oracle INT8输出及9,830,400个完整邻域输出逐字节一致。带监控八轮配对4.289784→3.475558ms/B4（降低18.980575%），四配对全快，P95/P99与RSS改善；三方独立审计一致。仅局部收益，完整548val/整网C1尚待验收，53022参照未变。model.6入口已完成不可重跑；model.13正在独立验证。[model.6报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m6_20261031_v1/result.md)。

**10-31 model.5 稀疏硬件验证完成，未启动微调。** 仅隔离候选按输入C轴施加2:4，原量化器验证1,327,104组全部符合。TensorRT10.16.2.10在原3×3融合、去激活融合、等价打包1×1三种形式均eligible1/Chose0；HasSparseWeights=1不等于稀疏执行。12轮三方短测均值：原始2.986427ms、掩码dense2.984899ms、掩码sparse开关3.012097ms，无收益；两掩码引擎9,830,400个I8值一致仅证明实现一致，不是原模型无损。按“有收益再微调”前提停止，原精度线/权重/53022/C1 56.891761FPS保持。全部任务已结束，无待sudo，禁止重跑；当前组合结论不扩展为硬件或一切自定义内核不支持。[稀疏报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_sparse_20261031_v1/result.md)。

**10-31 model.5 无全局窗口研究已结束，未采用。** 新直接INT8 Tensor Core内核取消上一轮额外44.24MB/B4窗口，两版各9,830,400个S32与最终I8值核对一致。NCU两报告/26重放确认第一版共享读冲突8,628,285、动态指令较原生多76.65%、L1读sectors多37.80%；据此只改共享行映射。最后同轮三方短测：原生2.987490ms、直接版4.104833ms、修正版4.032107ms，仍比原生慢34.97%，不推进邻域/整网。NCU频率不同且无直接DRAM指标，不作极限/同频结论。采集入口两次错误已修复并成功采集，全部入口已结束，无待sudo，禁止重跑。当前53022/C1 56.891761FPS/AP28.073562%保持，原27core及上轮265文件未变。[本轮报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_direct_20261031_v1/result.md)。

**10-31 model.2完整验收完成：采用m2_fused_l5为新C1研究参照。** 四处C48完整后处理合并；原权重、尺度、640及精度线保持。同轮B4 C1 54.716403→56.891761FPS（+3.975695%），四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.073562%、AP50 48.073620%，原整体及逐类线通过；局部19Conv耗时降低14.373777%，不等同整模型收益。16轮C1/C2及2独立Profile已结束，三方摘要一致，RAW物理/Event错误0；完整14处Cask变化（19Conv内2/外12）单列。部署未替换；当前C1 56.891761FPS，到60还需5.46%吞吐提升，视频/长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部native/local/full入口已结束，无待认证，禁止重启；下方待采项与旧参照均为历史。

# Jetson-VisDrone · VisDrone YOLO on Jetson

新对话按阶段读取：[继续模型优化，到模型验收交付为止](/home/zls/workspace/Jetson-VisDrone/docs/reports/handoff-model-optimization.md)；[模型优化后的四路视频、DeepStream与最终验收](/home/zls/workspace/Jetson-VisDrone/docs/reports/handoff-post-optimization-video.md)。两份交接汇总用户要求与2026-10-31快照，接手时仍核对最新HANDOFF及实际结果；本次仅整理文档，未创建工作区或启动实验。

## 后续热点价值复核：先考虑model.2完整数据流（2026-10-31）

当前m16 C1参照/54.550458FPS及原精度不变。按同一次127次、25W/id1、100ms独立Profile重新比较：model2块内非卷积路径4.989754ms约占全层6.70%，比model19单copy0.422720ms/0.57%更值得优先核查。其次是model20已融合FP16卷积的实际硬件效率取证；model3/5虽更大但既有负实验不重做。卷积融合层占约71%，不是纯primitive时间或可追回份额。

[完整成本、原资源窗口、旧失败约束与修订理由](outputs/modelopt_m16_20261030_v1/HOTSPOT_PRIORITY_REASSESSMENT_20261031.md)。这些是研究对象，不是已证实收益；model19降为低成本预算备用。原314封存提案不改，无新study/候选/GPU；下一大步仍待用户确认，原640/ModelOpt/精度与四路目标保持。

## model.16整模型验收完成：C1采用新研究参照（2026-10-31）

C1采用m16_linear_l5/55ae2140…，完整原精度/RAW/配对容量及尾延迟门槛通过。同轮B4 C1容量53.402979→54.550458FPS（+2.148719%），RAW Mean/P95/P99由74.885051/75.785440/76.522112→73.309537/74.389440/74.977472ms，四配对全快。

25W/id1、100ms保守正式内段，控制/候选GPU1001–1015MHz、EMC3199MHz；GPU℃min/mean/max 58.375/70.525/75.937与64.406/71.610/75.906，整板W 21.168/21.526/21.956与21.133/21.483/21.995，Runtime RSS 779.859/787.116/792.281与782.012/784.526/789.977MiB。[全部同轮资源、时钟与独立Profile账本](outputs/modelopt_m16_20261030_v1/full_result.md)。正式275raw三方摘要byteexact，6400批/25600图，RAW物理/Event错误0，578时钟样本/232次NTP成功；历史85/921等原因不因此关闭。

完整548val全部原AP/AP50/逐类线通过，AP28.120879%；有用INT8/FP16 MAC90.583635%/9.131294%保持。完整Builder的8处Cask和其他布局变化已单列，局部8.62%不外推为整模型收益。C2仅容量对照55.363524FPS，其RAW P95 147.216224ms、RSS均值972.521MiB，C1继续主评估。

314份终态文件与3公开JSON封存并独立回读通过，原父seal及27core保持；本轮全部入口结束，无待认证或补采。当前C1到60仍需约9.99%吞吐提升，到72需31.99%；四路720p H264各15FPS、E2E/零丢帧与1h/24h未验收，部署未替换。下一仅提案[model.19完整图/布局证据与预算](outputs/modelopt_m16_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，未新建study/实现/GPU，等待新大步确认。下方待采集/旧当前参照均为历史。

## model.16完整548val通过，待整模型C1主评估（2026-10-31）

唯一完整Builder5/55ae2140…及548val完成，原FP16 B1/B4 AP/AP50/逐类线全部通过；AP28.120879%、AP50 48.089781%，有用INT8/FP16份额90.583635%/9.131294%保持，未降低门槛。548RAW与当前m4控制不完全相同，元数据全部相同；两版C1/C2 smoke逐值资格通过。

实际全层442→441、RF104→93、NoOp33→42；8个Cask实现变化（原25Conv内2/外6）及model8/Detect等布局变化已另列，不能唯一归因AP或后续完整收益。新完整性能尚未采、不采用，m4_linear仍参照。1973份完整质量/准备文件封存独立回读通过，原父证据与27core保持；25项回归、21caller、主机/板端84资产与2样本NTP探针通过，唯一run_full.sh待终端sudo，只16轮C1/C2及2新Profile、无重复构建/val/NCU。[全部逐类AP、实际变化、资源口径与入口](outputs/modelopt_m16_20261030_v1/full_preparation.md)。四路15/60/72目标保持；下方完整构建/评分进行中是历史。

## model.16完整25Conv C1通过，继续同一候选完整验证（2026-10-31）

原8轮C1和2独立Profile全部结束，121raw三方摘要byteexact；完整25Conv均值17.667770→16.145631ms（降低8.615343%），四配对全快，原≥5%线通过。25W/id1、100ms保守正式内段，控制/候选GPU1004–1014/1003–1013MHz、EMC3199MHz；完整同轮温功频/RSS/P95/P99及各自独立Profile资源见[本轮局部结果](outputs/modelopt_m16_20261030_v1/local_result.md)，不外推整模型FPS。

两份实际Profile仍保持全部25Conv Tactic/格式/融合，目标16项原路径2.122324→4Plugin+2gather的0.638156ms；132份局部结果封存并独立回读。仅继续同一候选独立完整Builder5/548val原整体及逐类线，当前已启动原生构建/导出，未采用，m4_linear保持；没有新CUDA或重复NCU。原640、权重/scale/敏感FP16、C1主/C2容量及四路15/60/72目标不变。下方局部待采/进行中为历史。

## model.16完整25Conv资格通过，待C1配对（2026-10-30）

唯一四处C96后处理候选已完成Jetson原生构建；参考25/25匹配当前完整Engine，候选25Conv Tactic/格式及相邻算术保持，生成/真实三出口逐字节一致。四新尺度原生有限域32份比较/835raw通过；局部Reformat19→7，但新增2个内部gather已纳入完整范围。没有新完整模型FPS/AP或采用结论，m4_linear_l5保持。

1196份资格文件封存并在writer退出后独立回读通过，原父证据和27core保持；31项工具/TTY检查、16caller及真实板端85资产通过；sudo仍需要交互密码，唯一local_v1/run_local.sh只采8C1/2Profile。原参考三Tactic对齐与7项加载阶段时间元数据的守卫记录均保留，未重建成功prefix。详见[完整范围、数值、机器码与唯一入口](outputs/modelopt_m16_20261030_v1/linear_preparation.md)。四路15/60/72和原精度门槛保持；下方待四尺度/待构建为历史。

## model.16已确认：完整25Conv证据与预算完成，进入新四尺度资格（2026-10-30）

原16Conv/34层/12RF与当前415map对齐，完整邻域预先固定为Resize14/Concat15生产者、全部16Conv、P3两头8Conv及m17→Concat18，共25Conv/两输入三输出。当前Engine内四份原生b564完整text与原八份逐字节相同，旧SASS只复用静态证据，动态指标仍属旧时段。copy-only归零条件账本4.0143%不足原5%，因此只选择完整C96后处理一机制，原scale/Half舍入/Concat与原25Conv保持要求不变。

12项检查与真实51输入/12外部/27core预检通过；当前仅新四scale原生Oracle/桥及全部有限Half×I8资格运行中，复用原probe/checker/7库、没有新CUDA/25Conv Engine/val或性能。初共享DQ元数据带入外部m5的预算已在CPU纠正并保留，原25Conv边界未变。详见[图/代码身份、成本与参数理由](outputs/modelopt_m16_20261030_v1/evidence_budget.md)。当前参照仍m4_linear_l5；原数值、完整邻域≥5%四配对及完整原精度/C1 RAW资源尾部门槛保持，四路15/60/72目标不变。下方model.16仅提案是历史。

## model.4完整验收完成：C1保留新参照（2026-10-30）

C1采用本轮四处C96融合的m4_linear_l5（1deeb738…）为新研究参照。严格修复批次16轮、275raw与板端/自动主机/独立主机摘要一致，候选两份硬件108raw/38指标/SASS也三方一致。548val/全部RAW元数据与控制相同，AP28.073562%，原整体/逐类精度线保持；没有替换部署Engine或开始视频。

本轮C1常驻B4容量52.191255→53.346601FPS（+2.213678%），RAW单批P95/P99由77.548896/78.683264→76.232640/77.169536ms，四配对全快。25W/id1、100ms保守正式内段，控制/候选GPU1002–1016/1003–1016MHz、EMC3199MHz；同轮完整温功频/RSS/HWM见[完整正式结果与同轮资源](outputs/modelopt_m4_20261030_v1/full_result.md)，不混Profile或NCU。达到60还需约12.47%吞吐提升，四路720p各15FPS/72容量/E2E零丢帧1h24h未验收。下一仅提案[model.16完整图/布局与收益预算](outputs/modelopt_m4_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，未启动；下方s2d当前/修复待运行均历史。

下方待采集/待修复和旧参照为历史记录。

## model.4完整采集缺时钟观察：原批仅诊断，独立修复已预检（2026-10-30）

16轮Runtime和两份独立Profile均退出0，但私有caller漏同步独立时钟观察脚本，原严格守卫拒绝收尾，候选NCU未启动。原始270文件保持；隔离诊断保留全部RAW/身份/资源检查，不创建正式通过标记、不采用候选。完整548val的AP/逐类与控制仍相同，精度线未变，研究参照仍s2d_l5。

修复只在新formal_recovery_v1补齐21caller及实际子进程依赖/就绪守卫，原严格审阅器字节不变。12保护+7TTY检查、真实板端113正式/73硬件资产及两样本CPU/NTP试运行通过，尚无新GPU采集，sudo仍需终端密码。只重采受影响的16正式轮次；两份成功Profile按原始SHA/进程窗口复用，构建/val/局部/原生NCU不重做，再继续尚未开始的两份候选硬件报告。具体缺项、诊断数据和完整同轮资源见[修复与保留记录](outputs/modelopt_m4_20261030_v1/formal_repair.md)。下方待原run_full或“完整性能尚未采”为历史；唯一新入口run_full_repaired.sh。C1主、640/原精度与四路15FPS/60检测/72容量及E2E零丢帧1h24h目标保持。

## model.4完整548val通过，待C1主评估与单热点核验（2026-10-30）

唯一四处C96融合完整Builder5 Engine已完成548val，RAW/逐图元数据与当前s2d逐字节一致，独立重评分AP28.073562%、AP50 48.073620%，全部原FP16b1/b4整体/逐类门槛通过；有用INT8/FP16格式MAC仍90.583635%/9.131294%。新旧C1/C2 smoke一致，原控制548证据按当前封存源复用。没有放宽精度、改640/权重/尺度或训练，仍保留s2d参照，未采用候选。

原完整19Conv局部8C1/2Profile已过原≥5%且四配对线；完整构建有5处邻域外Cask Tactic变化，完整性能不得唯一归因四Plugin。Inspector476→442包含NoOp57→33，不能当34次复制/启动省；RF116→104、Plugin8→12、kgen105→103。完整C1吞吐/RAW尾部/RSS温功频率尚未采，C2只作容量代价。详见[完整精度、实际变化、硬件账本与唯一入口](outputs/modelopt_m4_20261030_v1/full_preparation.md)。

21项回归、真实host、板端正式81/硬件73资产及2个无Kernel过滤器语法探针通过；探针不证明实际GPU/重放权限，首次空报告失败保留。下一同一次sudo先16轮完整C1/C2＋2独立Profile，再仅候选映射和1个C96热点38指标/SASS。原3原生报告/425map/构建/数值/局部/val不重做；无新FPS/采用或视频验收。四路720p各15FPS/60检测/72容量及E2E、零丢帧、1h24h和85/921/兼容/Sanitizer开放项保持。下方待完整构建/val为历史。

## model.4完整19Conv C1门槛通过，进入完整模型验证（2026-10-30）

本轮8C1/2独立Profile全exit0，121raw三方summary byteexact。四配对均更快，原完整19Conv≥5%均值线通过；同轮温功频率/RSS、全部计数、尾部与独立Profile成本见[正式局部结果](outputs/modelopt_m4_20261030_v1/local_result.md)。正式两份Inspector仍保持全部19Conv原生Tactic/格式/融合。12RF消失但实际增加两片C96 gather，已计入，不按零RF声称零搬运或高硬件效率。

按原条件继续同一四处C96候选的独立完整Builder5、548val/原逐类线和完整Inspector审计；原控制548复用，新旧C1/C2 smoke检查同7库执行。当前尚无完整模型新AP/FPS或采用结论，s2d_l5 C1保持。局部结果不能外推全模型收益；640/原ModelOpt/精度、四路720p各15FPS/60检测/72容量及E2E零丢帧1h24h仍保持待验收。原755资格/128局部结果/135资格/248硬件和27core保持；下方待局部sudo/运行中均历史。

## model.4唯一C96候选完整19Conv已资格，待正式C1配对（2026-10-30）

四尺度全部有限Half×INT8组合、原生舍入/桥接、生产200条机器码，以及完整原19Conv生成/真实双出口逐值核验通过；两版全部19Conv的实际Tactic/格式/融合与当前s2d参照相同。唯一vector4/block256候选保留原权重/尺度，29REG/零spill；12RF消失但新增2个内部Concat gather，完整成本必须实测，不能据层数或静态资源宣称加速/高效率。

17项工具/TTY回归、16caller、真实主机前置和最终板端79资产通过。当前只待完整19Conv的8轮C1＋2独立Profile，真实sudo-n要求密码；不重做3原生硬件报告、构建、数值、val或旧NCU。没有新完整模型AP/FPS、采用或视频验收。原完整邻域≥5%且四配对全快才晋级完整Builder5/548val原逐类线/C1主/C2容量。详见[数学/图/机器码/范围、输入来源与唯一入口](outputs/modelopt_m4_20261030_v1/linear_preparation.md)。四路720p各15FPS/60检测/72容量和原E2E、零丢帧、1h/24h目标保持。下方待原生取证/候选尚未实现均为历史。

## model.4原生硬件闭合，唯一C96融合候选进入数值验证（2026-10-30）

三份报告239raw/114指标/39单批重放已三方审计一致，原425映射、Profile、构建、val和容量未重采。copy与SiLU+Add的L1 sector对应必要payload；末端cv2实际IMMA等价MAC与逻辑1×1一致，低occupancy不作为换Tactic理由。SiLU的HFMA2.MMA是常量构造，最终乘加为FP32 FMA，原Half舍入和尺度必须保持。

本轮只实施一套四处C96线性残差后处理，vector4/block256，减少中间DQ/copy/math/Q读写；不改Conv/权重/尺度，不假设内部视图连续或Concat桥接免费。原生编译29REG/零spill/无barrier仅是资源资格，不是硬件高效率或加速证明。小oracle首次函数身份守卫停止后，已提取实际ELF并逐表达式核准与完整原生SASS的全部打包算术DAG；函数地址实现不称相同，完整19Conv数值门槛保持。当前尚无新19Conv Engine、val或性能结论，参照仍s2d_l5。见[硬件证据、资源和预算](outputs/modelopt_m4_20261030_v1/hardware_result.md)。C1主评估、640/原精度、四路720p各15FPS/60检测/72容量及原E2E/零丢帧/1h24h目标保持。

## model.4已确认：完整图/布局证据完成，待三份原生指标（2026-10-30）

原16Conv/38层/12真实RF/34Kernel已对齐当前s2d及旧425映射；12RF分为4Half布局、4DQ、4Q，4NoOp不当复制节省。为保留输入生产者及输出卷积/跳接两消费者，候选前固定原19Conv与原Resize/Concat侧路，节点/权重/尺度抽取byteexact，无新增QDQ。没有局部19Conv Engine或其数值资格，不混称已有完整Inspector匹配为新局部通过。 同份完整Profile线性预算中，四个copy即使归零也仅约3.84%，故copy-only先筛出；优先研究残差完整路径与末端Conv，当前尚未选候选。全部时间附同次资源，不混正式/NCU，亦不称可达加速上界。 [完整范围、排序、资源与唯一认证入口](outputs/modelopt_m4_20261030_v1/preparation.md)。本次仅3份原生38指标/SASS，复用原425map/调用器/输入/输出；不新建Engine/val/容量/Profile。C1主、640/原精度及四路720p15/60检测/72容量和E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer开放。下方model.4待方案确认是历史。

## P3参数复用预算完成：停止该分支（2026-10-30）

用户确认的先预算已完成。参数约83%的读sector不等于83%的执行成本：对应load仅占约2.62%的动态warp指令，标量LDS替换保留这些指令，还增加shared工作、装载/写入与寄存器/同步风险。当前证据不足以支持原完整10Conv≥5%/四配对线，按约定不实现、不编译、不启动GPU；这不是新候选实测失败或不可能性证明。 当前s2d_l5/28c610保持，没有新Engine、整模型FPS/AP或采用收益；后续应优先减少实际指令/计算和完整布局成本。 详见[请求、shared/REG、发射预算与停止理由](outputs/modelopt_p3_param_20261030_v1/budget.md)。C1主、640、原精度与四路720p15/60检测/72容量及E2E零丢帧1h24h目标保持；85/921/兼容/Sanitizer仍开放。下方参数研究待确认/待实施均为历史。

下一仅提案[model.4完整16Conv图与布局研究](outputs/modelopt_p3_param_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，优先减少较大范围的实际指令/计算或转换，复用现有425映射；未创建新候选或启动GPU，先按新大步协作要求确认。

## P3 DW＋SiLU本轮结束：不采用，保留s2d（2026-10-30）

原完整10Conv的8轮C1/2Profile及失败候选2硬件报告全部结束；121local/136hardware raw各自板端、自动取回主机、独立主机summary逐字节一致，无活动GPU或待补采/认证。原数值通过，正式四配对均更慢，未过原≥5%/四配对线；不采用、不晋级完整YOLO Engine/548val，s2d_l5/28c610继续作为C1研究参照。正式时间/尾部及同轮温功频率/RSS/HWM见[局部结果](outputs/modelopt_p3_dw_20261030_v1/local_result.md)，新插桩证据不覆盖正式结论。下方运行中/待认证/硬件待补均为历史。

硬件计数证明候选新增L1参数请求和整数/重组工作，中间数据减少没有形成完整邻域收益。没有新整模型FPS/AP/C2结果或采用。系统功率、插桩单核时间和较高occupancy均不替代正式性能门槛。 **ISA修正：**此前把CUDA表达式概括为scalar IMAD不准确，实际SASS包含16处DP4A与IMAD/拆包，不能归因“完全失去DP4A”；原冻结报告保留，[新硬件报告](outputs/modelopt_p3_dw_20261030_v1/candidate_hardware_result.md)记录修正、完整资源与证据限制。

下一仅提案一次[参数复用单因素研究](outputs/modelopt_p3_dw_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)：先核算新增256B shared、LDS和寄存器预算，支持时最多做一候选，原数学/tile/grid/barrier保持；尚无新实现/GPU。必须相对原生完整10Conv过原≥5%及四配对线，才完整Builder5/548val/C1主评估，不能只快于旧慢Plugin。按协作要求等待确认。四路720p H264各15FPS/60检测/72容量及E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer仍开放。

## P3融合局部负结果已审计，保留s2d参照（2026-10-30）

8轮完整10Conv C1及2份独立Profile全部退出0，121raw与板端/自动取回主机/独立主机三份summary一致。数值资格仍通过，但四配对均更慢，未通过原≥5%及四配对门槛；不采用、不晋级完整Engine/548val。完整同轮时间与温功频率、RSS/HWM和独立Profile资源见[正式局部结果](outputs/modelopt_p3_dw_20261030_v1/local_result.md)。原9Conv实际Tactic/格式保持，Reformat仍3→3，NoOp4→3不当复制节省。下方运行中/待原局部采集均为历史。

当前完整研究参照仍是s2d_l5/28c610，未新增整模型FPS/AP或采用收益。只补该失败候选的两份单批硬件报告，检查参数读取、整数与调度成本，不改Kernel、不重跑正式轮次。 [诊断作用域、参数理由与唯一认证入口](outputs/modelopt_p3_dw_20261030_v1/counter_candidate_v1/preparation.md)。C1主评估、原精度和四路720p H264各15FPS/60检测/72容量及E2E/零丢帧/1h24h目标保持；85/921、兼容与Sanitizer缺项保持开放。

## 当前P3局部测速入口修复（2026-10-30）

主机启动前置错误引用ncu_plan.json，采集尚未启动。已改为独立run_local_repaired.sh，从measurement_identity读取并核准实际库配置；真实主机前置检查、8项TTY桩/失败回归和原110项板端检查通过。原1154资格、Engine、数值、已有结果与27core保持；仍只8轮完整10Conv C1/2Profile，当前无性能收益或采用结论。[新入口、漏检原因与验证范围](outputs/modelopt_p3_dw_20261030_v1/local_fusion_v1/launcher_repair_v1/repair.md)。下方旧run_local.sh为历史失败入口，不再运行。

## P3原生证据闭合，唯一融合候选完整10Conv已资格（2026-10-30）

425映射/三份原生指标与SASS/238raw/39重放已三方审计；DW实际DP4A，SiLU的HMMA族非零须结合常量HFMA2.MMA解释，不能当有用矩阵MAC。[原生硬件方法、资源与预算](outputs/modelopt_p3_dw_20261030_v1/hardware_result.md)。单一共享halo DW+SiLU CUDA/V3已实现，全部65kHalf位型及生成/极值/真实DW rawHalf和SiLU全bitwise一致；生产656条128bit编码与原型相同、40REG/3488Bshared/零spill。原生权重Q导出消除了37处Half除法歧义，原权重/尺度与精度线保持。

原完整10Conv参照已校准当前28c610全部Tactic/shape/format；候选9原Conv及其他融合算术保持，生成/真实cls/reg/neck全byteexact。16项检查/110项真实资产预检通过，下一仅8轮C1/2Profile；实际sudo需密码。[完整资格、原门槛和执行入口](outputs/modelopt_p3_dw_20261030_v1/fusion_preparation.md)。当前无正式性能、新完整AP/FPS或采用结论，不宣称候选动态硬件高效率；五主文档/双报告继续维护，四路720p15/60/72目标及原开放项保持。下方原生补采待运行/待确认均历史。

## P3映射已成功，目标绑定修复待补指标（2026-10-30）

实际425-Kernel映射揭示：原生DW一层启动helper+main，SiLU的TensorRT NVTX组合名与Myelin域别名分别存在。初始一层一Kernel/Inspector同名假设被守卫拦截，原30份映射raw独立审计通过并保留；两份指标未启动。新独立入口只补DW主核、helper和SiLU三报告，复用全部成功映射/Profile/Engine/数值；10项修复回归与180项真实资产预检通过，原103资格/27core保持，实际sudo仍需密码。[原因、身份、作用域与唯一补采入口](outputs/modelopt_p3_dw_20261030_v1/counter_resume_v1/repair.md)。当前无候选/新AP/FPS或硬件高效率结论，原完整10Conv与原精度/C1主门槛保持。下方首次入口待运行状态为历史。

## Detect P3 已确认，原生证据阶段（2026-10-30）

固定当前s2d_l5，原完整10Conv图已核准与历史P3图逐字节相同。新私有调用器的两组真实B4及限定单批输出均与原RAW留存逐字节一致；15项工具/119项真实资产预检通过。下一只补完整单批映射和DW/SiLU各38指标/SASS三报告，实际sudo需密码，入口与预算见[本轮证据与预算](outputs/modelopt_p3_dw_20261030_v1/preparation.md)。尚无优化候选、新AP/FPS或采用结论。C1主、C2容量及四路720p×15目标保持；下方“P3未确认”条目是历史。

## phase2本轮完成：C1采用新研究参照（2026-10-30）

**采用s2d_l5/Engine28c610…作为后续C1模型研究参照，部署未替换。** 16轮B4/C1C2、2独立Profile和候选2硬件报告全退出0，273formal/107hardware raw分别三方审计逐字节一致；C1聚合吞吐与四配对均改善，RAW/GPU P95/P99均降低，RSS下降，原精度线通过。C2容量收益单列，不覆盖C1选择；短测不称显著性、长期稳定或无节流。

本轮完整同轮FPS、Mean/P95/P99、温功频率min/mean/max与窗口、RSS/HWM、独立Profile和全部Tactic变化见[完整结果](outputs/modelopt_conv0_20261029_v1/full_result.md)。AP相对当前控制略降0.047316529pp，但548val/对原FP16b1/b4的AP/AP50/逐类线全部通过；有用INT8/FP16份额不变，插入零不算有用计算。实际首层IMMA减少60%，REG/shared及输出量保持，[硬件报告](outputs/modelopt_conv0_20261029_v1/hardware_result.md)保留历史参考与当前插桩各自完整资源，不能把矩阵工作比例当整模型加速。

当前C1容量仍低于60，达到60/72还需吞吐提升14.610022%/37.532026%；原四路720p H264各15FPS及E2E/零丢帧1h24h仍未验收。原copy4、全部失败、3077完整质量资格/654原资格、27core保持；所有本批入口禁止重启，无待补采或认证。完整13处计算Tactic变化含11处邻域外，不能唯一归因整体收益或AP差值。85/921/兼容/sanitizer开放项保持。

下一仅提案Detect P3的depthwise→独立FP16 SiLU边界研究；当前NoOp不当复制，先核准原生舍入、实际CUDA与完整预算，再最多一候选。尚未新study/GPU，需按既有大步协作要求确认。[当前前三研究位置、证据与正确结果](outputs/modelopt_conv0_20261029_v1/NEXT_DEEP_OPTIMIZATION.md)。下方本批待认证/运行中均为历史。

## model.0完整val通过，待同轮C1主评估（2026-10-30）

唯一phase2完整Builder5候选与两版548val/C1C2 smoke已完成。候选AP28.073562%、AP50 48.073620%，通过全部原FP16b1/b4与逐类精度线；相对当前copy4控制AP略降，完整逐类差值保留。有用INT8/FP16 MAC占比90.583635%/9.131294%保持，新增dense零MAC不算有用INT8。候选未采用，完整模型新性能尚未采集。

局部121raw与原≥5%/四配对线已通过。完整构建共13计算Tactic变化，含11处原18Conv邻域外变化，不能把整模型AP或性能差异唯一归因首层。硬件启动的旧export错误/失败raw保持，独立修复通过实际shell环境/argv回归及136项板端资产预检；正式16轮B4/C1C2和2独立Profile通过9项协议/43输入/46host及74资产预检。

一个新run_current.sh入口将先补未取得的候选map/38SASS，再采完整正式对照，预计12–20分钟；实际sudo-n需密码。只在C1容量/四配对、RAW/GPU P95/P99、RSS及完整温功频率验收后决定采用，C2单列容量代价。构建、548val、成功局部和旧参考硬件不重做。[完整质量、参数、编译变化与认证入口](outputs/modelopt_conv0_20261029_v1/full_quality.md)。原四路720p×15FPS/60检测/72容量及E2E零丢帧稳定性仍未验收，原copy4与85/921/兼容/sanitizer开放项保持。下方完整构建运行/待run_local均为历史。

## model.0局部通过，完整模型验证中（2026-10-30）

完整18Conv的8轮C1及2独立Profile已结束，121raw板端、终端主机、独立主机审计逐字节一致，原≥5%与四配对门槛通过。完整同轮Mean/P95/P99及温功频率/RSS窗口见[局部结果](outputs/modelopt_conv0_20261029_v1/local_result.md)；不换算整模型或视频FPS。独立Profile中输入准备与首层卷积方向均改善，其余17Conv/kgen实际实现保持。

唯一完整Builder5已按原门槛通过后启动，完整图只是已资格phase2重排，原学习权重值/尺度与外部640保持；548val、原逐类线和C1/C2输入检查自动进行，尚无完整AP/性能/采用结论。候选硬件映射首试因launcher的LD_PRELOAD变量名被占位替换破坏，在shell阶段失败；旧失败保留。独立修复已通过原坏脚本失败/两份新脚本环境与argv的实际CPU shell回归，只补未取得的候选map/38SASS，不重跑成功局部。原copy4_l5、C1主策略及四路720p×15FPS/60检测/72容量和原E2E零丢帧稳定性目标保持。

## model.0等价phase2候选已完成原生资格（2026-10-29）

**唯一候选已实际实现并原生验证，C1主评估；正式性能尚未采集，不采用候选。** 外部640全部像素、原量化尺度/权重值保持；内部DCR相位重排与稀疏2×2/s1精确等价于原首层3×3/s2。生成/真实首层及完整18Conv逐字节一致，B1–4量化/全部padding通过，其余17Conv实际Tactic/格式/融合保持。33项图与协议检查、两个真实入口各130资产预检通过，当前sudo-n明确需密码。

原生参考实际IMMA矩阵工作远高于有用MAC，支持本机制研究；候选实际矩阵工作与性能仍待验证。新增零槽的dense MAC不能冒充有用INT8份额；新Kernel静态27reg/local0不证明动态高效率。唯一run_local.sh只采8C1/2独立Profile/候选map+38SASS，旧参考硬件、Engine与数值工作不重采。原完整邻域≥5%且四配对后才完整Builder5/548val原逐类/C1 RAW尾延迟RSS温功频率/C2容量，数值与性能分别判定。

[本轮机制、参数理由、资格、失败与认证入口](outputs/modelopt_conv0_20261029_v1/s2d_preparation.md)；[机器可读资格](docs/results/modelopt-conv0-s2d-preparation-2026-10-29.json)。原copy4_l5/原精度及四路720p15FPS、60检测/72容量与E2E零丢帧稳定性目标保持，85/921/兼容/sanitizer仍开放。下方model0待参考报告/无候选/原生运行中是历史，本步不再确认方案。

**10-29 model.0真实入口80资产/18工具检查通过，仅待首层缺项报告的sudo认证。** 复用现有完整18Conv/37映射/Profile，只采38指标/SASS一份；无新候选、FPS/AP或采用。[准备与入口](outputs/modelopt_conv0_20261029_v1/preparation.md)。

**10-29已确认推进model.0原生首层卷积研究，C1主评估。** 当前离线准备完成，待SSH恢复和新入口板端预检；复用既有18Conv/37映射/Profile，仅补一个目标报告，尚未选候选。[本轮准备](outputs/modelopt_conv0_20261029_v1/preparation.md)。

**10-29 model.1参考取证完成：未选择优化候选，保留copy4_l5/C1。** 实际尾部矩阵工作规模、同时受限的REG/shared与已融合路径，尚不足以支持原邻域收益门槛；本次没有新FPS/AP或候选采用。[完整结论与资源](outputs/modelopt_conv1_20261029_v1/reference_evidence_result.md)。下一仅建议model0首层卷积的有用/实际工作研究，需确认；旧待认证均历史。

**10-29已确认推进model.1，C1主评估。** 原生完整18Conv资格通过；尚未选择候选，仅待Profile/map/38指标SASS缺项取证。原copy4_l5与全部精度/四路目标保持，旧地址分支已停止。见[当前准备](outputs/modelopt_conv1_20261029_v1/preparation.md)。下方旧待确认条目为历史。

**数据保留规则（2026-10-29）：已按用户明确要求清理本机历史张量与缓存约63.85 GiB。实验过程、代码、命令、参数、日志、指标、结论及模型/当前工作资产保留，新实验精度与性能门槛不变。旧FROZEN/READY记录是清理前的历史状态，不再作为全量原始数据仍在盘的证明；已删除路径见[实验索引与清理回执](docs/reports/experiment-records-and-retention-2026-10-29.md)。**

## model.3地址预计算收尾：停止此分支（2026-10-29）

**本轮已全部完成：地址预计算候选不采用、不晋级完整模型，停止本空间staging/预计算分支，保留copy4_l5，C1主评估。** 三版原生数值相等，但新候选相对原生四配对全部更慢，原≥5%均值及四配对门槛失败。12C1/2独立Profile/2新硬件全16子采集退出0，165local/112hardware raw三方summary逐字节一致；新36映射/14单批replay/38指标/4472行SASS闭合。旧原生/慢Plugin硬件为历史匹配机制证据，未重采、不与当前formal拼时间/资源。

当前没有新完整Engine、548val/逐类AP、全模型MAC份额、完整FPS或C2结果；原数值与性能分判，原权重/尺度/敏感FP16/640和原精度/RAW线不放宽。旧286资格、1544上一轮、7334父及27core保持，所有本批入口禁止重启，无待GPU/认证/补采。四路720p15/60检测/72容量和原E2E零丢帧1h24h仍未验收，sanitizer/85/921/兼容OPEN。下方待认证/运行中是历史。

完整同轮数据及资源见[局部性能](outputs/modelopt_conv3_address_20261029_v1/local_result.md)，地址/shared工作与预算校正见[Kernel分析](outputs/modelopt_conv3_address_20261029_v1/hardware_result.md)。下一仅提案model.1当前原生卷积/布局研究，先核准实际Kernel证据，不继续本Plugin变体。


## model.3地址预计算：账本与原生资格通过（2026-10-29）

**本轮按确认已完成成本账本和唯一预计算候选的原生资格，C1主评估；正式三版同轮对照待终端sudo。** 新study `outputs/modelopt_conv3_address_20261029_v1`。生成/真实S32/I8及三版完整18Conv输出逐值一致，17原Conv实际实现保持；旧1148cache值不变、新增0key。仅空间metadata/地址循环外预计算，cache/tile/stage/barrier/MMA/quant保持。实际229reg、local0、同81280B shared/API2CTA；已识别metadata LDS移出重复MMA循环，不作为动态效率结论。

27项工具检查、18caller闭包、两个真实入口各89资产预检通过，无measurement；实际sudo-n需密码。唯一新run_local.sh采三版各四轮C1（共12）、原生/新候选2Profile、新候选map+38指标/SASS共2报告；旧硬件按身份作历史证据复用，不重采、不拼当前formal。原≥5%及四配对必须相对原生参考，才完整Builder5/548val原逐类/C1主RAW资源尾延迟/C2容量；仅快于旧慢Plugin不通过。尚无新性能/完整AP/采用。旧copy4保持，原640/量化/四路720p15/60检测/72容量和原E2E零丢帧1h24h、85/921/兼容/sanitizer缺项保持。下方“下一未确认”是历史。

[账本、参数与唯一入口](outputs/modelopt_conv3_address_20261029_v1/preparation.md)。


## model.3空间复用完整收尾：候选不晋级（2026-10-29）

**本轮空间复用候选不采用、不晋级完整模型，继续保留copy4_l5，C1主评估。** 原生INT32/INT8及完整18Conv生成/真实数值通过，其余17Conv实际实现保持，但完整邻域四组配对全部更慢，原≥5%门槛失败。8C1/2独立Profile/4硬件报告全部完成，121local/213hardware raw三方逐字节审计一致，72映射Kernel/28次单批重放/76实际指标与完整SASS通过。原482资格/1准备JSON/6新源码、旧7334/779及27core保持；所有本批入口禁止重启。

本次没有新完整Engine、548val、逐类AP、完整模型FPS或C2结果，不把原父AP移给候选；权重/尺度/敏感FP16/额外矩阵MAC保持。sanitizer实际不可用不是通过，85/921/兼容仍OPEN；四路720p H264各15、60检测/72容量及原E2E零丢帧1h24h目标未验收。下方待认证/正在采集条目均为历史。

[正式局部性能与完整资源](outputs/modelopt_conv3_reuse_20261029_v1/local_result.md)、[实际CUDA硬件分析](outputs/modelopt_conv3_reuse_20261029_v1/hardware_result.md)。


## model.3空间重用候选原生资格通过（2026-10-29）

**本轮已获确认并完成独立原生资格，C1主评估；正式性能和新NCU待终端sudo认证。** 新study `outputs/modelopt_conv3_reuse_20261029_v1`，父copy4_l5保持。唯一空间去重staging候选已实际实现CUDA/V3：完整原18Conv生成/真实逐字节一致，其余17Conv实际Tactic/格式/融合保持，1145旧cache不改/新增3key；不是重跑旧最近Tactic或全局参数搜索。26项协议检查及两真实入口各89资产预检通过。

仅在原完整邻域≥5%均值且四配对都快后才完整Builder5/548val原逐类线与C1主RAW/资源/尾延迟、C2对照。当前没有新完整Engine/AP/FPS/采纳；旧已完成入口禁止重启。实际sudo-n需密码，唯一新入口本study的run_local.sh，8C1/2Profile/两目标38指标和SASS，日志自动取回。原四路720p H264各15FPS、60/72容量及原E2E零丢帧1h24h、85/921/兼容OPEN保持。下方“下一model3未确认”均为历史。

数值、参数选择、失败修正、硬件能力缺项与入口见[本轮准备](outputs/modelopt_conv3_reuse_20261029_v1/preparation.md)。


## 四处C48 copy正式收尾：C1采用新研究参照（2026-10-29）

**本轮16轮完整模型B4/C1C2、2独立Profile全部结束，273raw三方审计一致，C1通过原采用线。** 四组吞吐配对均改善，RAW/GPU P95/P99均降低，RSS基本持平；平均板W略高的观察保留。精度548val全过原门槛，有效INT8/FP16比例保持；模型、640、权重尺度和敏感FP16未改。当前选copy4_l5/Engine50a03…作后续C1研究参照，原P3/失败结果保留，无部署替换。

全部同轮FPS、Mean/P95/P99、温功频率min/mean/max/窗口、RSS/HWM和独立Profile账本见[完整结果](outputs/modelopt_fp16_family_20261029_v1/full_result.md)。C2单列容量/内存/尾延迟代价，不覆盖C1选择。完整6处邻域外Tactic及融合/布局变化保留，不能把整体收益唯一归因copy。原始273文件、6400批/25600图、0RAW失败/0Event错误和实际context格式已核验，85/921/兼容仍OPEN，不宣称显著性、高效率/极限/无节流或长期稳定。

当前仍低于60必要模型容量，更不代替四路720p H264各15FPS、72优秀容量及原E2E/零丢帧/1h24h验收。下一仅提案model.3空间重用/流水线研究，先说明产物与正确结果并确认；没有新图/Kernel/GPU。本批所有run_full/native/局部/映射入口禁止重启，以下待认证/运行中为历史。


## 四处C48 copy完整val通过，待正式整模型对照（2026-10-29）

独立Builder5与两版548val/C1C2输入smoke已全部完成，候选通过全部原AP/AP50/逐类线，原P3控制输出复现冻结结果。原96.9864192GMAC与有效INT8/FP16比例保持；候选不是靠增加FP16计算通过。完整构建存在6处邻域外Tactic变化，全部签名保留，不能把完整收益唯一归因四个copy。完整新性能尚未采集、原P3保留；C1主评估、C2容量对照。

9工具检查、43运行闭包、46host绑定与板端73真实资产预检通过；实际sudo-n需密码。唯一入口新study的run_full.sh：16轮B4C1/C2和2独立Profile，无新NCU，不重做局部、构建、val。身份、逐类AP、编译变化与唯一入口见[完整质量报告](outputs/modelopt_fp16_family_20261029_v1/full_quality.md)。下方正在完整构建/待局部认证均为历史，旧入口和本轮native/局部不可重启。


## 四处C48 copy局部通过，完整模型验证进行中（2026-10-29）

**本轮原8C1/2独立Profile全部结束、121raw三方审计一致，原完整15Conv晋级门槛通过。** 四组配对均更快，保留完整范围与原≥5%均值线。数值逐字节、15Conv Tactic/格式、原生融合与其他29实际Kernel签名保持；正式时延和温功频率/RSS/HWM、独立Profile逐点归因见[本轮局部报告](outputs/modelopt_fp16_family_20261029_v1/local_result.md)。不能把局部提升当作完整模型FPS。

完整Builder5已在原局部门槛通过后独立启动，候选完整图只有4bitcopy Plugin/8条输入边改写，原Conv/MatMul节点与权重尺度全部byteexact，外部IO与640保持。原P3保留、两版当前验证均同序预载5库；复用原RAW二进制/27core，548val与C1C2输入smoke结束并按原精度线审计后才准备整模型对照。当前没有新完整AP/FPS或采用结论，所有历史85/921/兼容OPEN。新study`modelopt_fp16_family_20261029_v1`，原单点1467与采集前215资格不变；本批run_local/native/映射不重启。下方等待局部sudo为历史。


## 四处C48布局copy已确认推进（2026-10-29）

**当前是独立四处规则实验，原单点终态保留；已完成原生资格，待交互sudo启动正式采集。** 新study `outputs/modelopt_fp16_family_20261029_v1`。生成/真实完整15Conv各39,321,600B逐字节一致，全部15Conv Tactic/格式与6native kgen保持；旧1713cache值不变、新增3key。RF10→6、Plugin2→6、NoOp6→8，实际33→33Kernel；四处准确Plugin函数/几何与其余29个实际Kernel签名已核准。复用同一原copy库/机器码及旧硬件机制证据，没有四份新NCU或新完整Engine/AP/FPS。

23检查、16caller、45host/36stage SHA与板端真实入口74资产通过。唯一入口为新study的`run_local.sh`；仅8轮完整15Conv C1与2独立Profile，完整日志自动取回，当前实际sudo-n需密码。原≥5%且四配对快后才完整Builder5/548val/原逐类线及C1主RAW尾延迟RSS资源、C2容量对照。保持C48 HWC16/HWC8物理同序但描述不同、数值和性能分别判定。原P3、640、量化/精度/RAW线、四路720p15/60检测/72容量与原E2E稳定性目标保持；85/921/兼容OPEN。

完整采集前身份、图/实际路径与硬件证据边界见[本轮准备](outputs/modelopt_fp16_family_20261029_v1/preparation.md)。下方“下一四处仅提案未启动”以及旧批运行/待认证条目是历史；所有旧单点入口禁止重启。


**10-29当前FP16布局copy已全部结束，候选不晋级，保留P3；C1主评估/C2容量对照。** 完整15Conv四对快但均值未过原5%线；局部数值通过与性能资格分开，没有新完整Engine/548val/AP。8轮/2Profile和正确硬件两目标35×2指标、66映射/28重放、121+214 raw三方审计一致；原105误采失败保留，修复后所有数据闭合，无待sudo/待续采。下一仅提案四处同形状copy统一图改写，需要确认，尚未启动。结果与完整资源见[报告](docs/performance-optimization.md#fp16布局copy完整结论2026-10-29)。下方待认证/运行中均历史，本批入口禁止重启。


**10-29当前FP16布局copy：局部数据已审计，未通过原晋级门槛，保留P3。** 完整15Conv四配对均快但均值未达原5%线；8轮/2Profile和121 raw已三方审计一致，不继续完整Engine/548val。硬件首目标因NVTX正则取到另一处同名copy而被身份检查拦截；原失败保留，独立修复17回归/板端107资产预检通过，只待补3份报告。原run_local/native不重启，唯一补采为本study的run_counter_repaired.sh，需交互sudo，助手自行取回读取。完整结果与资源见[报告](docs/performance-optimization.md#fp16布局copy局部结果与硬件补采2026-10-29)。下方待首次采集/无formal均历史。


**10-29当前FP16布局copy已确认并完成原生资格，待正式采集终端认证。** 生成/真实完整15Conv逐字节一致、全部原Conv与native kgen保持；全部half位型B1..4使用与生产库机器码相同的独立检查器通过，独立B1 TensorRT oracle格式限制保留。唯一16B直接copy候选，22项检查/18caller、两个真实入口各91资产通过。原P3保留、C1主评估，尚无正式性能/NCU或新AP。见[机制、证据与唯一入口](docs/performance-optimization.md#fp16-chw32hwc8布局copy准备2026-10-29)。



**10-29当前：model.5单因素实验全部收尾，不晋级候选，保留P3，C1主评估/C2容量对照。** 原生四组bitidentity通过，正式完整邻域四配对均慢；8轮/2Profile/4硬件报告、121+213 raw和72映射/28重放/76指标两端独立审计一致，14逻辑采集退出0。本批所有入口禁止重启。权重重取减少没有转化为整体收益，完整同轮结果/温功频率及原因见[报告](docs/performance-optimization.md#model5复用取舍完整结论2026-10-29)。没有新全模型AP/FPS或视频验收。下一大步仅建议m2剩余FP16格式copy，需确认；下方待认证/运行中均为历史。



**10-28当前model.5原生资格与采集准备完成，待交互sudo。** 四组目标/完整18Conv输出byteexact；37实际层只改目标Tactic两字段、1704cache一key。唯一权重/输入复用交换候选，26工具检查/18caller和两个真实入口各102资产通过，尚无正式性能/新NCU/完整AP。原P3保留，C1主评估。详见[本轮选择与入口](docs/performance-optimization.md#model5权重复用候选原生资格完成2026-10-28)。下方“正在cache/尚未选候选”为历史。


**10-28当前：model.5已获确认，C1主评估、C2容量对照。** 精确18Conv邻域与计算/流量账本通过，旧同函数14指标仅作有身份限制的历史证据；正在提取必要夹具与原生缓存，尚未选候选。原P3保留，旧model3全部结束封存，不重启。见[准备与执行范围](docs/results/modelopt-conv5-preparation-2026-10-28.json)。


**10-28当前：model.3完整单因素实验已结束，不晋级候选，保留P3。** 原生四组byteexact；完整18Conv邻域四配对都快但未达原5%线。8轮/2Profile/4硬件报告、121+213 raw、72映射/28重放/76指标全部两端独立审计，14逻辑采集退出0，无活动GPU，所有本批入口勿重启。用户最新要求已落实：后续C1主评估，C2容量对照；本轮原本即C1，无重测。详见[完整结果、硬件归因与C1温功频率](docs/performance-optimization.md#model3完整结论与c1主评估修订2026-10-28)。下一仅建议model5证据研究，尚未启动；下方待认证/正在运行均为历史。



**10-28当前model.3单因素研究：原生资格和采集准备已完成，待交互sudo。** 目标及完整18Conv邻域的生成/真实四组输出逐字节一致，全部18Conv匹配原P3实际格式；39个运行层只改目标Tactic两字段，1145cache只改1key。26项工具检查、18caller依赖闭包、两个真实板端入口各102资产预检通过，无活动GPU任务、无正式measurement目录。唯一待运行入口为本批run_local.sh：8轮完整邻域/2独立Profile/两版各单批映射和38指标及完整CSV SASS，日志自动取回。原P3与精度线保持，尚无新完整AP/FPS或采用结论；≥5%均值且四对快后才条件完整Builder5/548val/C1C2。见[准备与身份](docs/results/modelopt-conv3-preparation-2026-10-28.json)。下方“model.3待确认/正在原生资格”为历史。


**10-28当前model.2 cv2实验全部结束，不采用备选Tactic，保留原P3完整模型参照。** 原生生成/真实四组byteexact通过；完整17Conv邻域原筛选失败，故无新完整Engine/548val/AP/C1C2。8轮/2Profile及4硬件报告、70映射action/28重放/76指标已两端独立审计。真实grid/IMMA排除额外padding计算，更多读取与shared服务量没有换来驻留收益，不能由occupancy或单个stall改善推断加速。五主文档和双报告已维护；全部本批入口禁止重启，当前无GPU任务。见[最终结果与完整资源](docs/performance-optimization.md#model2-cv2完整结论与下一步2026-10-28)。下一新大步仅建议model.3 3×3/stride2研究，待确认；四路60/72仍未验收。

**10-28当前model.2 cv2局部筛选已失败，保留原P3完整模型参照。** 8轮/2Profile和121项原始文件两端审计一致，四组候选均慢，不触发完整Engine/548val/C1C2。参考两份硬件报告已成功采到；源码校验因CLI长函数名自动换行误判，已用同report CPU CSV导出恢复，原严格解析器不改，参考38指标/13重放/资源全过。只剩候选2份报告，需运行独立续采入口；旧run_local勿重启。详见[本轮局部结果与续采](docs/performance-optimization.md#model2-cv2局部负结果与硬件续采2026-10-28)。没有新完整AP或FPS、没有精度放宽、没有视频验收。

**10-28当前：model.2 cv2 Tensor Core单因素研究已确认，局部原生资格与真实入口预检完成，待交互sudo。** 原生表33个有效Tactic，只选一个备选；595 key只改1个，运行期41层只改目标Tactic两字段，生成/真实目标及17Conv完整邻域四组输出byteexact。26项工具检查与两入口各110项资产预检通过。接下来8轮邻域/2Profile及两目标实际SASS/38指标，尚无本轮正式性能、完整AP或采用结论；原P3仍为参照。见[本轮依据与状态](docs/performance-optimization.md#model2-cv2-tensor-core研究准备2026-10-28)。四路720p各15FPS、60/72及原延迟/稳定性目标保持；下方P3“待确认下一步”为历史。

**10-28当前终态：P3完整实验已结束，保留P3候选为后续Batch4/Context2模型优化参照。** 原548val/全部原精度线、16轮B4C1/C2和2Profile、273项正式原始清单已两端独立审计，18进程退出0。所有本批入口勿重启，无剩余GPU/采集任务；完整数据及温功频率见[正式结果](docs/performance-optimization.md#p3整模型正式结果与取舍2026-10-28)和[JSON](docs/results/modelopt-p3-performance-2026-10-28.json)。下一大步仅建议model.2 cv2 Tensor Core效率研究，待确认；四路60/72与视频验收仍未完成。

**10-28当前终态：InputPacking16B线程映射实验结束，不采用候选。** 8轮完整首层邻域、2份Profile和4份限定硬件报告全部完成并两端独立审计；写入合并改善被新增warp工作抵消，未通过原局部筛选，因此不构建完整候选Engine/val/C1C2。原m.1 e4ff8c…及v1输入packing继续作为模型参照，全部原精度门槛保持。两份技术报告和五主文档已更新，无剩余GPU任务；下一新大步仅建议Detect P3布局/局部Tactic，待确认。见[完整结果、资源与后续](docs/performance-optimization.md#16b映射正式结果拒绝候选保留原输入packing)，下方准备段为历史。

**10-27上一批：输入量化/CHW32 packing完整实验已结束，限定Batch4/Context2保留为后续模型优化参照，Context1收益未确立。** 局部8轮、完整Builder5/548张val和16轮正式容量/2份独立Profile均已完成，271项正式清单及两端独立审计通过。候选AP28.121780%，全部原质量线与有效INT8/FP16 MAC保持；部署未替换，四路目标未验收。[正式结果与完整温功频率](docs/performance-optimization.md#输入量化与-chw32-packing-融合2026-10-27)及[结果JSON](docs/results/modelopt-input-pack-performance-2026-10-27.json)记录采用依据。

**10-27上一批：固定寻址完整实验已结束，不采用为Engine优化基线。** 新Engine通过548张val全部原质量线，AP28.121780%；16轮同轮容量、2份独立Profile和271项正式清单经两端独立审计。正式RSS/HWM有效，局部原严格RSS失败及限定复核另行保留；原权重/尺度/640及有效INT8/FP16 MAC不变。[完整正式结果及温功频率](docs/performance-optimization.md#固定形状残差寻址2026-10-27)与[实测JSON](docs/results/modelopt-address-performance-2026-10-27.json)记录采用依据。未替换部署，四路目标仍待。

基于 VisDrone2019 与 YOLO26x，在 NVIDIA Jetson 上实现目标检测，记录从 Python 到 C++、CUDA、FP16 的工程过程。分析覆盖检测精度、延迟、内存、利用率、温度与实际功耗。

## 从这五份文档开始

| 文档 | 内容 | 适合什么时候读 |
|---|---|---|
| 本文件 | 项目目标、状态与阅读入口 | 先看全貌 |
| [开发与部署](docs/development.md) | 环境、编译、运行命令、故障恢复 | 准备或运行项目 |
| [模型分析](docs/model-analysis.md) | PT → FP32 ONNX → TRT FP32 → mixed FP16；每步结构、变化、验证与下一步 | 理解转换过程与优化依据 |
| **[性能优化全过程](docs/performance-optimization.md)** | **问题 → 分析 → 措施 → 验证；时间、内存、温度、功耗** | **理解每一步优化以及下一步依据** |
| [精度与正确性验证](docs/accuracy-validation.md) | 输入回归、官方源码评测、ONNX/FP32/FP16 对比 | 判断实现和精度是否可靠 |

日常继续维护以上五份主文档。两份技术总结分别是现有[整模型性能优化报告](docs/performance-optimization.md#两份技术总结与当前研究顺序)与新增[CUDA Kernel性能分析报告](docs/reports/cuda-kernel-performance-analysis.md)：前者记录FPS/AP/延迟/功耗及采用决定，后者记录线程/访存/SASS/寄存器/Warp调度与干预前后硬件证据。用户要求的专题报告放在docs/reports，原始实验与失败保留。

**10-26当前验收标准：四路各15 FPS、总检测吞吐量≥60 FPS，优秀容量≥72 FPS；分辨率、编码、延迟和稳定性要求不变。** [当前标准](docs/results/four-stream-targets-2026-10-26.json)取代原四路24 FPS/96 FPS及115 FPS容量目标；历史实验数据保留原口径。

**10-27上一批：原48通道残差布局融合已完成，不采用当前实现。** 修正版Plugin通过原生逐值参考和548张val全部原质量线，AP28.120879%；16轮同条件容量、2份独立Profile、25600图及271项原始清单均经两端审计。Reformat减少，Plugin自身开销消耗大部分局部收益，整Engine未加速；原Builder5参照保留。权重、尺度、640输入和有效INT8/FP16 MAC保持，无新增零MAC。完整结果与温功频率见[融合实验](docs/performance-optimization.md#原48通道残差布局融合2026-10-27)及[实测JSON](docs/results/modelopt-residual-fusion-performance-2026-10-27.json)。当前无采集任务；下一步先验证固定形状寻址Kernel的局部收益，再决定完整Engine实验，不扩展当前标量Plugin。

**上一轮10-27已完成的补零图实验。** 全图/QDQ/原生层/布局与既有NCU审计和候选排序已完成，已在独立副本实现`model.2.m.0`隐藏通道48→64补零，Jetson原生Builder5构建及548张val已完成；补零候选AP28.011383%，相对FP16 b4损失0.523320pp，未过原门槛。16轮/2份Profile诊断对照、25600图与271项原始清单均经两端独立审计；搬运减少伴随卷积/内存开销增加，整体容量收益很小，候选不采用。外部契约和原精度线保持，填零新增计算另记，不据主机输出或布局条目变化宣称加速。见[完整分析入口](docs/performance-optimization.md#全图审计与首个局部图优化2026-10-27)、[全图JSON](docs/results/modelopt-deep-graph-analysis-2026-10-27.json)及[本轮实测与资源JSON](docs/results/modelopt-deep-performance-2026-10-27.json)。本轮模型优化服务后续四路目标，不开发视频、不换模型、不降分辨率、不训练；未重复旧Graph/tiling/64KiB实验。

64KiB策略候选已完成全部精度/同轮性能/硬件计数器审计，本轮不采用；保留默认level5容量参照，现有结果仍未证明新四路目标达标。[完整结果及温功频率](docs/performance-optimization.md#64kib共享内存上限完整结果与取舍2026-10-26) · [数据](docs/results/modelopt-shmem-performance-2026-10-26.json)。当前无GPU任务，旧入口勿重跑；新的模型/视频工作须先确认。

修改文档后可运行 `.venv/bin/python tools/check_project_docs.py`，检查主文档数量、本地链接与章节、命令语法和历史快照完整性；不会执行文档里的部署或测速命令。

## 当前进度（2026-10-24）

| 阶段 | 状态 |
|---|---|
| 资产与部署契约 | 固定权重、11 类、640×640、raw One-to-Many、FP32 I/O |
| C++ Runtime 与图片推理 | RAII、缓冲复用、CPU/CUDA 预处理及四图回归已实现并验收 |
| 完整质量基线 | ONNX CPU、TensorRT FP32、mixed FP16 的 val/test-dev 对比完成 |
| 四阶段性能比较 | 同一批次 Python → C++/TensorRT → CUDA 预处理 → mixed FP16 实测完成 |
| 模型分析与基线补全 | 实际权重/ONNX/Inspector 分析完成；历史 FP16 利用率和共享 RAM 已补全 |
| FP16 独立基线与逐层分析 | 三轮共 1200 次纯推理、一次独立 Profile、资源和进程 RSS 已采集并通过副本独立审计 |
| 敏感度基础 | [量化误差传播分析](docs/reports/quantization-error-propagation-2026-10-23.md)完成首轮17个主机val对照与2个原生val对照，定位回归激活误差，并继续条件敏感度研究 |
| 最新INT8对照 | 当前原生A/B完整val通过全部精度线，AP28.075894%/28.043877%，明确INT8格式MAC占比85.48%/90.58%。四版同轮纯推理、图片请求和独立Profile已审计，A/B满足当前短测目标；优先B继续验收，保留A作精度余量参照。见[本轮JSON](docs/results/modelopt-application-acceptance-2026-10-24.json)与[完整性能及资源条件](docs/performance-optimization.md) |
| 待完成 | 原始 best.pt 全量 AP、MATLAB 运行时对照、历史85条根因、视频真实负载及最终部署 |
| 后续阶段 | FP16 关键基线与一次逐层 Profile 审计通过后开展首版 INT8 PTQ 对照，再按精度和性能结果选择优化，随后视频与多路部署 |

首版 ModelOpt INT8、敏感度与条件回退研究已完成。2026-10-24 用户确认推进当前 Jetson 应用验收：排查旧计时异常和兼容性警告，同一量化图在当前环境建立独立原生副本；新 FP16、A、B 已通过完整 val，四版同轮纯推理/图片请求和独立Profile已审计。A/B通过当前短测目标，优先B继续验收，保留A精度余量参照。[本轮证据](docs/results/modelopt-application-acceptance-2026-10-24.json)记录状态，历史 85 条计时异常原因仍未定位。性能数字及完整资源条件集中在[性能文档](docs/performance-optimization.md)，精度集中在[精度文档](docs/accuracy-validation.md)。原生 best.pt 全量参照与MATLAB parity继续补齐；冻结test-dev的新结果见下段。

2026-10-23 的路线选择与参数理由见[ModelOpt 与 Jetson 的选择记录](docs/performance-optimization.md#modelopt-路线与参数选择2026-10-23)。已有 ONNX Runtime MinMax/QDQ 主机准备仅作历史证据，本次已使用 ModelOpt 独立量化；不将旧产物改名当作 ModelOpt 结果。

2026-10-24 最新：冻结三版1610张test-dev对照全部通过；B已连续32.88分钟、52,112条请求，前后FP16对照与有界稳定性检查通过。历史85条根因仍未知、没有生产修复，不能称最终部署通过。见[新阶段JSON](docs/results/modelopt-heldout-stability-2026-10-24.json)和[精度逐类对照](docs/accuracy-validation.md#冻结候选的-test-dev-对照2026-10-24)。

## 资产和目录

固定模型来自 [dronefreak/visdrone-yolo26x](https://huggingface.co/dronefreak/visdrone-yolo26x)，revision `2daccb9375d2fce7d176f2555b7bef18ad93eac3`。数据入口为 [VisDrone 官方仓库](https://github.com/VisDrone/VisDrone-Dataset)，配套参考代码为 [VisDrone Toolkit](https://github.com/dronefreak/VisDrone-dataset-python-toolkit)。权重身份、类别和数据角色见[模型文档](docs/model-analysis.md)。

```text
include/jetson_visdrone/  Runtime 公共接口
runtime/                 TensorRT 与缓冲所有权实现
src/                     图片入口、CPU/CUDA 预处理、后处理
tools/                   验证、测速、同步和分析工具
tests/                   主机契约与模拟工作流检查
docs/                    四份主题主文档
docs/results/            小型 JSON 结果和图表
docs/archive/            整理前的文档原样快照与哈希清单
models/、outputs/        本地模型与实验结果（Git 忽略）
../visdrone-assets/      外部数据、权重和参考代码
```

模型、数据、Engine、raw 输出及大日志保留在本地。阶段通过且文档、工具和小型结果核对完成后，再向 GitHub 提交这些可复现内容；不上传大资产。

## 历史与许可

[整理前的文档快照](docs/archive/2026-10-21/README.md)用于追溯过去的操作与当时状态，日常使用上表的主文档。[快照清单](docs/archive/2026-10-21/manifest.json)保存原文件哈希；旧文档中的“下一步”可能已经完成。历史 JSON 保留当时状态，新旧批次分别引用，不覆盖原始证据。

[第三方许可](THIRD_PARTY.md)独立保留。

## 四路720p实时检测目标（2026-10-26修订）

用户将标准改为四路各15 FPS，并确认优秀容量为≥72 FPS（相对60 FPS保留20%余量）。以自研C++ TensorRT Runtime为主线、DeepStream为工程参考和对照。负载为四路本地H.264、各1280×720，模型输入640×640；端到端从固定计划释放帧到检测结果可用，输入源不随处理速度放慢。

| 指标 | 基础验收 | 优秀水平 |
|---|---|---|
| 四路总AI检测吞吐量 | ≥60 FPS | 单独验证≥72 FPS完整流水线容量 |
| 每路AI检测频率 | 15 FPS，所有输入帧均检测 | 稳定15 FPS，无漏帧 |
| 平均端到端延迟 | ≤150ms | ≤100ms |
| P95端到端延迟 | ≤200ms | ≤150ms |
| P99端到端延迟 | ≤300ms | ≤200ms |
| 连续运行 | ≥1小时 | ≥24小时 |
| 丢帧率 | 0% | 0% |

60 FPS实时负载与≥72 FPS饱和容量分开测，后者仍包含解码、预处理、传输、推理、后处理和结果交付。逐路与整体均报告延迟和完整帧计数，排空不能掩盖稳态积压。原素材若为24 FPS，后续先按原时间轴制备并冻结15 FPS文件与选帧映射；零丢帧以该输入的全部帧为分母，运行中不跳帧补吞吐。精度线保持原要求。

当前先保留YOLO26x/ModelOpt B默认level5作为优化起点，按60/72 FPS重新评估计算和视频流水线预算；此前基于96 FPS提出的YOLO26l训练评估暂缓，作为定向优化后仍不足时的备选。新标准及下一步范围见[当前计划](docs/results/four-stream-targets-2026-10-26.json)和[可达性复核](docs/performance-optimization.md#四路15-fps当前标准与可达性复核2026-10-26)。本次只更新要求与路线，未生成视频或启动新实验。

第一阶段历史（10-25，按当时96/115目标）：FP16/A/B的batch1/2/4与context1/2容量及瓶颈分析已执行。现有batch1 Engine复用，六份新批量Engine在独立目录原生构建，输入/完整val复验已完成，A/B新批量与FP16 batch4通过，FP16 batch2仅作诊断；36轮容量、9份Profile和2份Nsight已取回。整批出现921条计时区间异常，状态为待复核；后续3600条短探针未复现，尚未解决历史根因。详见[历史结果与完整资源](docs/results/four-stream-model-capacity-2026-10-25.json)及[原阶段参数与状态](docs/results/four-stream-capacity-plan-2026-10-25.json)。下文为后续实验的过程记录，以顶部最新状态为准；不重复旧采集入口。


用户已确认推进计时取证与图/布局/调度研究。两份tiling控制/候选及同Engine Graph已通过完整val；当前118条跨时钟误报机制已复现，新RAW主时钟版本经过完整输出一致性和800批物理区间预检。旧85/921不能逐条追认。16轮正式容量与3份Profile已完成，板端/主机RAW审计一致，物理包含失败0，1139条MONOTONIC次级观察保留；旧85/921仍开放。Graph只在单Context下小幅改善容量，双Context无收益，tiling1无加速且精度余量更小，当前仍不足四路目标；完整数字与温度/功耗/频率见[性能结果](docs/results/modelopt-layout-performance-2026-10-25.json)和[性能主文档](docs/performance-optimization.md#图布局调度正式结果2026-10-25)。初次Nsight收尾阻塞的失败及后续有界复验另行保留，不改变正式容量。


用户已确认下一步算子级取证与原生builder level3→5对照。新level5已构建并通过完整val，INT8/FP16 MAC预算保持原值；8轮同轮容量、2份Profile与有界NCU映射/热点采样已准备，正式性能仍待sudo认证。普通用户实际计数器探测返回权限错误；工具列表或空报告退出0都不算采样通过。见[本步准备与质量](docs/results/modelopt-tactic-preparation-2026-10-25.json)。

10-26恢复后发现设备报告的totalGlobalMem增加4096字节，其余已记录CUDA/TRT属性相同；两版均出现加载兼容性警告。两版各548张raw/metadata与各自前一日完整val逐字节一致，四组八图输入/输出回归也一致；原质量分数仍适用。保存旧记录后重新绑定当前设备快照，所有属性检查保留；正式采集尚未启动，后续只作当前环境的同轮工程对照，兼容警告及其精确原因仍开放，不代表最终部署验收。

10-26正式8轮容量与2份Profile现已完成，板端/主机RAW审计一致，level5观察到小幅收益，仍明显低于四路目标；原生INT8计算预算不变，精度和资源代价分别记账。首次NCU映射为空，后续跟踪和CSV解析问题分别修复；最新六热点仍超时且无指标，单批诊断修复见下。不能把RAW成功标记当计数器通过。完整结果和温度/功耗/频率见[本轮性能结果](docs/performance-optimization.md#原生builder深搜同轮结果2026-10-26)及[精选JSON](docs/results/modelopt-tactic-performance-2026-10-26.json)。当前原采集目录已有measurement，勿重复启动旧命令。

后续计数器补采已取得两份各512-kernel的二进制映射报告；CLI宽表及富NVTX字段的CSV转义问题使原解析失败，六个热点尚未执行。已通过NVIDIA官方报告接口离线恢复映射并验证全部六个目标和NVTX表达式，原报告/失败记录不改。该目录已结束：六项均退出124，每份正确kernel报告缺14/14指标，216项清单与两端审计通过，失败保留。后续单批补采现全部通过：6份实际报告/84项指标、54次重放raw逐字节一致，546项原始清单、两端独立审计和562份冻结证据通过。model.2资源驻留、model.5计算管线与布局转换依赖等待分别分析，未证明DRAM饱和；精度/原生INT8预算不变。完整资源与限制见[硬件判读](docs/performance-optimization.md#单批补采完成三类热点分别判读2026-10-26)。本大步已完成，所有旧入口勿重跑；下一步64KiB原生策略候选只作建议，等待确认。


10-26用户已确认下一份64KiB策略上限候选，现已在Jetson独立目录原生构建；保留ModelOpt B、builder5/tiling0及其他参数，复用默认上限level5作控制。尚无新Engine精度或性能结论，验收将同时记账AP与实际INT8计算代价。见[本步状态](docs/results/modelopt-shmem-preparation-2026-10-26.json)。上文旧采集入口均已结束，勿重跑。


64KiB候选现已通过原生构建、548张val与实际INT8计算预算复核，AP28.094529%，较默认level5提高0.020967pp，INT8 MAC仍90.583635%；正式性能尚待sudo认证。主机89项/板端77项及旧证据保护通过，当前只运行新批次入口。见[准备与质量](docs/results/modelopt-shmem-preparation-2026-10-26.json)。


首次正式启动因顶层ncu_plan.json漏同步而在推理前停止，原89/77项清单预检不完整。已补齐并强制检查76项运行输入，93/78项新READY及真实入口无推理预检通过，13+18项保护检查通过，原失败封存。Engine/完整val不重跑，仍待交互sudo重新执行同一入口；见[修复记录](docs/results/modelopt-shmem-preparation-2026-10-26.json)。


10-26本轮64KiB比较已全部完成：8轮容量、2份Profile、6份计数器/84指标，两端审计一致，54次热点重放和新映射1批raw一致。**不采用全局64KiB，保留默认level5容量参照**；精度过线、INT8预算相同，但整体容量/尾延迟退化，warp占用提高未带来收益。完整数值与温功频率见[最终结果](docs/performance-optimization.md#64kib共享内存上限完整结果与取舍2026-10-26)、[JSON](docs/results/modelopt-shmem-performance-2026-10-26.json)及[图表](docs/results/modelopt-shmem-capacity-2026-10-26.svg)。旧入口均已结束勿重跑，当前无GPU任务；尚无四路/DeepStream/长稳验收或新模型训练。
