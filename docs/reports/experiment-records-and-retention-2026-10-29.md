# 实验记录索引与数据保留规则（2026-10-29）

## 后续热点价值复核：先考虑model.2完整数据流（2026-10-31）

当前m16 C1参照/54.550458FPS及原精度不变。按同一次127次、25W/id1、100ms独立Profile重新比较：model2块内非卷积路径4.989754ms约占全层6.70%，比model19单copy0.422720ms/0.57%更值得优先核查。其次是model20已融合FP16卷积的实际硬件效率取证；model3/5虽更大但既有负实验不重做。卷积融合层占约71%，不是纯primitive时间或可追回份额。

[完整成本、原资源窗口、旧失败约束与修订理由](../../outputs/modelopt_m16_20261030_v1/HOTSPOT_PRIORITY_REASSESSMENT_20261031.md)。这些是研究对象，不是已证实收益；model19降为低成本预算备用。原314封存提案不改，无新study/候选/GPU；下一大步仍待用户确认，原640/ModelOpt/精度与四路目标保持。

## model.16整模型验收完成：C1采用新研究参照（2026-10-31）

C1采用m16_linear_l5/55ae2140…，完整原精度/RAW/配对容量及尾延迟门槛通过。同轮B4 C1容量53.402979→54.550458FPS（+2.148719%），RAW Mean/P95/P99由74.885051/75.785440/76.522112→73.309537/74.389440/74.977472ms，四配对全快。

25W/id1、100ms保守正式内段，控制/候选GPU1001–1015MHz、EMC3199MHz；GPU℃min/mean/max 58.375/70.525/75.937与64.406/71.610/75.906，整板W 21.168/21.526/21.956与21.133/21.483/21.995，Runtime RSS 779.859/787.116/792.281与782.012/784.526/789.977MiB。[全部同轮资源、时钟与独立Profile账本](../../outputs/modelopt_m16_20261030_v1/full_result.md)。正式275raw三方摘要byteexact，6400批/25600图，RAW物理/Event错误0，578时钟样本/232次NTP成功；历史85/921等原因不因此关闭。

本轮1196资格/132local/15完整构建输入/1973完整质量准备以及275正式raw、独立审计与原父27core全部保留；失败SSH、参考cache过严守卫与元数据纠正不删除。原raw清理回执不扩展，无新增清理。最终结果/选定参照/下一提案随后终态封存独立回读，所有旧入口不可重启。

314份终态文件与3公开JSON封存并独立回读通过，原父seal及27core保持；本轮全部入口结束，无待认证或补采。当前C1到60仍需约9.99%吞吐提升，到72需31.99%；四路720p H264各15FPS、E2E/零丢帧与1h/24h未验收，部署未替换。下一仅提案[model.19完整图/布局证据与预算](../../outputs/modelopt_m16_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，未新建study/实现/GPU，等待新大步确认。下方待采集/旧当前参照均为历史。

## model.16完整548val通过，待整模型C1主评估（2026-10-31）

唯一完整Builder5/55ae2140…及548val完成，原FP16 B1/B4 AP/AP50/逐类线全部通过；AP28.120879%、AP50 48.089781%，有用INT8/FP16份额90.583635%/9.131294%保持，未降低门槛。548RAW与当前m4控制不完全相同，元数据全部相同；两版C1/C2 smoke逐值资格通过。

实际全层442→441、RF104→93、NoOp33→42；8个Cask实现变化（原25Conv内2/外6）及model8/Detect等布局变化已另列，不能唯一归因AP或后续完整收益。新完整性能尚未采、不采用，m4_linear仍参照。1973份完整质量/准备文件封存独立回读通过，原父证据与27core保持；25项回归、21caller、主机/板端84资产与2样本NTP探针通过，唯一run_full.sh待终端sudo，只16轮C1/C2及2新Profile、无重复构建/val/NCU。[全部逐类AP、实际变化、资源口径与入口](../../outputs/modelopt_m16_20261030_v1/full_preparation.md)。四路15/60/72目标保持；下方完整构建/评分进行中是历史。

## model.16完整25Conv C1通过，继续同一候选完整验证（2026-10-31）

原8轮C1和2独立Profile全部结束，121raw三方摘要byteexact；完整25Conv均值17.667770→16.145631ms（降低8.615343%），四配对全快，原≥5%线通过。25W/id1、100ms保守正式内段，控制/候选GPU1004–1014/1003–1013MHz、EMC3199MHz；完整同轮温功频/RSS/P95/P99及各自独立Profile资源见[本轮局部结果](../../outputs/modelopt_m16_20261030_v1/local_result.md)，不外推整模型FPS。

两份实际Profile仍保持全部25Conv Tactic/格式/融合，目标16项原路径2.122324→4Plugin+2gather的0.638156ms；132份局部结果封存并独立回读。仅继续同一候选独立完整Builder5/548val原整体及逐类线，当前已启动原生构建/导出，未采用，m4_linear保持；没有新CUDA或重复NCU。原640、权重/scale/敏感FP16、C1主/C2容量及四路15/60/72目标不变。下方局部待采/进行中为历史。

## model.16完整25Conv资格通过，待C1配对（2026-10-30）

唯一四处C96后处理候选已完成Jetson原生构建；参考25/25匹配当前完整Engine，候选25Conv Tactic/格式及相邻算术保持，生成/真实三出口逐字节一致。四新尺度原生有限域32份比较/835raw通过；局部Reformat19→7，但新增2个内部gather已纳入完整范围。没有新完整模型FPS/AP或采用结论，m4_linear_l5保持。

1196份资格文件封存并在writer退出后独立回读通过，原父证据和27core保持；31项工具/TTY检查、16caller及真实板端85资产通过；sudo仍需要交互密码，唯一local_v1/run_local.sh只采8C1/2Profile。原参考三Tactic对齐与7项加载阶段时间元数据的守卫记录均保留，未重建成功prefix。详见[完整范围、数值、机器码与唯一入口](../../outputs/modelopt_m16_20261030_v1/linear_preparation.md)。四路15/60/72和原精度门槛保持；下方待四尺度/待构建为历史。

## model.16已确认：完整25Conv证据与预算完成，进入新四尺度资格（2026-10-30）

原16Conv/34层/12RF与当前415map对齐，完整邻域预先固定为Resize14/Concat15生产者、全部16Conv、P3两头8Conv及m17→Concat18，共25Conv/两输入三输出。当前Engine内四份原生b564完整text与原八份逐字节相同，旧SASS只复用静态证据，动态指标仍属旧时段。copy-only归零条件账本4.0143%不足原5%，因此只选择完整C96后处理一机制，原scale/Half舍入/Concat与原25Conv保持要求不变。

12项检查与真实51输入/12外部/27core预检通过；当前仅新四scale原生Oracle/桥及全部有限Half×I8资格运行中，复用原probe/checker/7库、没有新CUDA/25Conv Engine/val或性能。初共享DQ元数据带入外部m5的预算已在CPU纠正并保留，原25Conv边界未变。详见[图/代码身份、成本与参数理由](../../outputs/modelopt_m16_20261030_v1/evidence_budget.md)。当前参照仍m4_linear_l5；原数值、完整邻域≥5%四配对及完整原精度/C1 RAW资源尾部门槛保持，四路15/60/72目标不变。下方model.16仅提案是历史。

## model.4完整验收完成：C1保留新参照（2026-10-30）

本轮当前研究参照m4_linear_l5/1deeb738…；完整548精度保持，严格修复16轮/275raw和候选两报告/108raw分别三方摘要一致。原时钟缺项270raw仅诊断、原395修复资格、1934完整质量、755候选资格、128局部、135原资格、248原生硬件和11构建输入继续保留，27core不改；无新增清理。

结果入口[完整正式结果与同轮资源](../../outputs/modelopt_m4_20261030_v1/full_result.md)、[CUDA硬件分析](../../outputs/modelopt_m4_20261030_v1/candidate_hardware_result.md)、FULL_RESULT/SELECTED_RESEARCH_REFERENCE与公开modelopt-model4-full-performance/candidate-hardware/selected-reference-2026-10-30.json。原失败日志、两份旧成功独立Profile/实际资源窗口和新正式/硬件原始数据分开绑定，不混轮次；随后终态封存独立回读。当前全部本study入口已结束禁止重启，无补采/认证。[model.16完整图/布局与收益预算](../../outputs/modelopt_m4_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)只提案尚未新study/实现/GPU，原删除回执与保留规则不扩展。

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

原16Conv/38层/12真实RF/34Kernel已对齐当前s2d及旧425映射；12RF分为4Half布局、4DQ、4Q，4NoOp不当复制节省。为保留输入生产者及输出卷积/跳接两消费者，候选前固定原19Conv与原Resize/Concat侧路，节点/权重/尺度抽取byteexact，无新增QDQ。没有局部19Conv Engine或其数值资格，不混称已有完整Inspector匹配为新局部通过。 新图/完整尺度与格式账本、源绑定、原425映射/原生资格和准备日志继续保留；无新清理，原21参数预算及1989P3终态/27core保持。 [完整范围、排序、资源与唯一认证入口](../../outputs/modelopt_m4_20261030_v1/preparation.md)。本次仅3份原生38指标/SASS，复用原425map/调用器/输入/输出；不新建Engine/val/容量/Profile。C1主、640/原精度及四路720p15/60检测/72容量和E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer开放。下方model.4待方案确认是历史。

## P3参数复用预算完成：停止该分支（2026-10-30）

用户确认的先预算已完成。参数约83%的读sector不等于83%的执行成本：对应load仅占约2.62%的动态warp指令，标量LDS替换保留这些指令，还增加shared工作、装载/写入与寄存器/同步风险。当前证据不足以支持原完整10Conv≥5%/四配对线，按约定不实现、不编译、不启动GPU；这不是新候选实测失败或不可能性证明。 新study只保存预算/脚本/来源；前一1989文件/8公开结果/14源及27core已全量回读保持，没有新清理。 详见[请求、shared/REG、发射预算与停止理由](../../outputs/modelopt_p3_param_20261030_v1/budget.md)。C1主、640、原精度与四路720p15/60检测/72容量及E2E零丢帧1h24h目标保持；85/921/兼容/Sanitizer仍开放。下方参数研究待确认/待实施均为历史。

下一仅提案[model.4完整16Conv图与布局研究](../../outputs/modelopt_p3_param_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)，优先减少较大范围的实际指令/计算或转换，复用现有425映射；未创建新候选或启动GPU，先按新大步协作要求确认。

## P3 DW＋SiLU本轮结束：不采用，保留s2d（2026-10-30）

原完整10Conv的8轮C1/2Profile及失败候选2硬件报告全部结束；121local/136hardware raw各自板端、自动取回主机、独立主机summary逐字节一致，无活动GPU或待补采/认证。原数值通过，正式四配对均更慢，未过原≥5%/四配对线；不采用、不晋级完整YOLO Engine/548val，s2d_l5/28c610继续作为C1研究参照。正式时间/尾部及同轮温功频率/RSS/HWM见[局部结果](../../outputs/modelopt_p3_dw_20261030_v1/local_result.md)，新插桩证据不覆盖正式结论。下方运行中/待认证/硬件待补均为历史。

新136hardware snapshot、121local、三方审计、源码/库/Engine、预测及实测差异、失败与修正均保留；134局部终态/87诊断资格及1154/14repair/103/39/27core保持。没有新增清理；历史清理回执不扩展，旧冻结“待补”状态由新终态接续。 **ISA修正：**此前把CUDA表达式概括为scalar IMAD不准确，实际SASS包含16处DP4A与IMAD/拆包，不能归因“完全失去DP4A”；原冻结报告保留，[新硬件报告](../../outputs/modelopt_p3_dw_20261030_v1/candidate_hardware_result.md)记录修正、完整资源与证据限制。

下一仅提案一次[参数复用单因素研究](../../outputs/modelopt_p3_dw_20261030_v1/NEXT_DEEP_OPTIMIZATION.md)：先核算新增256B shared、LDS和寄存器预算，支持时最多做一候选，原数学/tile/grid/barrier保持；尚无新实现/GPU。必须相对原生完整10Conv过原≥5%及四配对线，才完整Builder5/548val/C1主评估，不能只快于旧慢Plugin。按协作要求等待确认。四路720p H264各15FPS/60检测/72容量及E2E零丢帧1h24h目标保持，85/921/兼容/Sanitizer仍开放。

## P3融合局部负结果已审计，保留s2d参照（2026-10-30）

8轮完整10Conv C1及2份独立Profile全部退出0，121raw与板端/自动取回主机/独立主机三份summary一致。数值资格仍通过，但四配对均更慢，未通过原≥5%及四配对门槛；不采用、不晋级完整Engine/548val。完整同轮时间与温功频率、RSS/HWM和独立Profile资源见[正式局部结果](../../outputs/modelopt_p3_dw_20261030_v1/local_result.md)。原9Conv实际Tactic/格式保持，Reformat仍3→3，NoOp4→3不当复制节省。下方运行中/待原局部采集均为历史。

局部121raw、三份审计、Profile账本、原失败和候选源码/库继续留存；1154原资格、14启动修复、103/39证据资格与27core保持。当前输入不清理，历史清理回执不扩展；只补失败候选两报告后闭合硬件原因。 [诊断作用域、参数理由与唯一认证入口](../../outputs/modelopt_p3_dw_20261030_v1/counter_candidate_v1/preparation.md)。C1主评估、原精度和四路720p H264各15FPS/60检测/72容量及E2E/零丢帧/1h24h目标保持；85/921、兼容与Sanitizer缺项保持开放。

## 当前P3局部测速入口修复（2026-10-30）

主机启动前置错误引用ncu_plan.json，采集尚未启动。已改为独立run_local_repaired.sh，从measurement_identity读取并核准实际库配置；真实主机前置检查、8项TTY桩/失败回归和原110项板端检查通过。原1154资格、Engine、数值、已有结果与27core保持；仍只8轮完整10Conv C1/2Profile，当前无性能收益或采用结论。[新入口、漏检原因与验证范围](../../outputs/modelopt_p3_dw_20261030_v1/local_fusion_v1/launcher_repair_v1/repair.md)。下方旧run_local.sh为历史失败入口，不再运行。

## P3原生证据闭合，唯一融合候选完整10Conv已资格（2026-10-30）

425映射/三份原生指标与SASS/238raw/39重放已三方审计；DW实际DP4A，SiLU的HMMA族非零须结合常量HFMA2.MMA解释，不能当有用矩阵MAC。[原生硬件方法、资源与预算](../../outputs/modelopt_p3_dw_20261030_v1/hardware_result.md)。单一共享halo DW+SiLU CUDA/V3已实现，全部65kHalf位型及生成/极值/真实DW rawHalf和SiLU全bitwise一致；生产656条128bit编码与原型相同、40REG/3488Bshared/零spill。原生权重Q导出消除了37处Half除法歧义，原权重/尺度与精度线保持。

原完整10Conv参照已校准当前28c610全部Tactic/shape/format；候选9原Conv及其他融合算术保持，生成/真实cls/reg/neck全byteexact。16项检查/110项真实资产预检通过，下一仅8轮C1/2Profile；实际sudo需密码。[完整资格、原门槛和执行入口](../../outputs/modelopt_p3_dw_20261030_v1/fusion_preparation.md)。当前无正式性能、新完整AP/FPS或采用结论，不宣称候选动态硬件高效率；五主文档/双报告继续维护，四路720p15/60/72目标及原开放项保持。下方原生补采待运行/待确认均历史。

## P3映射已成功，目标绑定修复待补指标（2026-10-30）

实际425-Kernel映射揭示：原生DW一层启动helper+main，SiLU的TensorRT NVTX组合名与Myelin域别名分别存在。初始一层一Kernel/Inspector同名假设被守卫拦截，原30份映射raw独立审计通过并保留；两份指标未启动。新独立入口只补DW主核、helper和SiLU三报告，复用全部成功映射/Profile/Engine/数值；10项修复回归与180项真实资产预检通过，原103资格/27core保持，实际sudo仍需密码。[原因、身份、作用域与唯一补采入口](../../outputs/modelopt_p3_dw_20261030_v1/counter_resume_v1/repair.md)。当前无候选/新AP/FPS或硬件高效率结论，原完整10Conv与原精度/C1主门槛保持。下方首次入口待运行状态为历史。

## P3 DW 新证据阶段（2026-10-30）

新独立study `modelopt_p3_dw_20261030_v1`：原完整10Conv图、两真实B4 RAW oracle、新私有调用器原生资格、15项检查/119项入口预检、必要流量与完整Profile资源预算均保留；候选未选择。原先历史raw清理收据不改、不要求恢复；当前448终态/3077完整质量及27core保持。三份新报告原始ncu-rep/CSV SASS/replay/资源日志待认证采集，自动取回并独立审计，禁止覆盖原结果。[本轮证据与预算](../../outputs/modelopt_p3_dw_20261030_v1/preparation.md)。

10-30 model.0 phase2本轮已完成并采用C1研究参照：[完整结果](../../outputs/modelopt_conv0_20261029_v1/full_result.md)、[硬件机制](../../outputs/modelopt_conv0_20261029_v1/hardware_result.md)、[研究参照身份](../results/modelopt-conv0-s2d-selected-reference-2026-10-30.json)。当前候选/控制/复用夹具继续保留，本轮没有新清理。历史清理回执范围不扩展。

当前新增model.0研究：[phase2等价图改写、参数与失败记录](../../outputs/modelopt_conv0_20261029_v1/s2d_preparation.md)、[原生资格与采集入口](../results/modelopt-conv0-s2d-preparation-2026-10-29.json)。当前候选、参考输入/输出及旧model1共享资产继续保护；本步无新增清理。

**清理状态：用户已明确要求“删除了吧”，本机清理已完成。删除62,471个文件，按分配块估算释放63.85 GiB；文件系统可用空间增加63.83 GiB。保留文件139,451个未发现缺失或元数据变化，当前model.1、模型/Engine/Plugin和实验记录保留，Jetson未操作。见[清理回执](../results/outputs-cleanup-2026-10-29/COMPLETE.json)。**

**当前规则：保留实验知识和可继续工作的资产，不为保留历史证据长期保存所有原始张量。用户明确不需要历史原始数据证据；这覆盖此前交接中“全部旧原始文件必须永远保留”的要求。**

## 保留什么

- 方法：源码与当时源码快照、命令、构建/量化参数、环境版本、数据集划分/样本清单/种子、预处理规则。
- 结论：做了什么、为什么这样选、精度与性能结果、失败原因、是否采用、下一步；保留AP/逐类AP、timing/功耗/频率CSV和JSON。
- 可继续工作的资产：模型权重、ONNX、Engine、Plugin及必要输入；当前model.1目录、其引用的原始输入，以及共享夹具不动。
- 技术分析：Inspector、Profile、NCU/NSYS报告、SASS及硬件指标。它们不是要清理的图片张量，有后续分析价值。

## 哪些大数据可以不用

历史 `raw.bin`、逐帧 `input.bin`、生成/真实/参考/候选正确性输出、NCU每次重放的 `out.bin`、host_scores下逐图raw NPY、可由已记录样本清单重建的calibration.npy，均不必仅为证据而保留。报告插图和原始数据集保留。

| 清理候选 | 文件数 | 分配空间 GiB |
| --- | ---: | ---: |
| `python_bytecode` | 551 | 0.01 |
| `historical_tensor_bin` | 41,900 | 50.01 |
| `historical_tensor_npy` | 19,797 | 11.86 |
| `download_cache` | 223 | 1.97 |

当前具体清单共 62,471 个文件，约 63.85 GiB；这是删除历史中间数据的范围，和上次按内容去重的52.42 GiB不是同一方案，不能相加。保留 4,993 个当前/共享/已链接数据文件，约 1.51 GiB。

此处为当时批准并已执行的清理清单；实际删除逐条见[回执日志](../results/outputs-cleanup-2026-10-29/deleted.jsonl)。机器清单：[文件路径与执行前身份](../results/outputs-disposable-data-plan-2026-10-29.tsv)、[保留规则与统计](../results/outputs-records-retention-2026-10-29.json)。

## 清理后怎么理解旧记录

旧FROZEN/READY/完整性检查代表当时验收，不再要求删除后的原始张量还存在。清理时应另外记录删除回执，不改写旧验收成功或失败，不把主动清理误报成实验数据损坏。旧的逐文件全量哈希检查、逐值复验或重新计分若需要这些数据，应先再生成；普通回顾实验过程无需恢复。新实验仍执行原有数值、精度和性能门槛。

## 以后问“当时怎么做的”从哪里读

先定位下表对应实验，再读结果报告和配置/命令。主线入口仍为五份主文档；整模型性能报告位于[性能优化主文档](../performance-optimization.md)，Kernel方法与指标位于[CUDA Kernel分析报告](cuda-kernel-performance-analysis.md)，量化与精度位于[误差传播报告](quantization-error-propagation-2026-10-23.md)。这些记录均在保留范围。

| 实验目录 | 优先读取的记录 | 状态记录 |
| --- | --- | --- |
| [modelopt_acceptance_20261024_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_acceptance_20261024_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_acceptance_20261024_v1/STATE.json) |
| [modelopt_address_20261027_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_address_20261027_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_address_20261027_v1/STATE.json) · [engine_manifest.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_address_20261027_v1/engine_manifest.json) |
| [modelopt_application_20261024_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_application_20261024_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_application_20261024_v1/STATE.json) |
| [modelopt_capacity_20261025_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_capacity_20261025_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_capacity_20261025_v1/STATE.json) · [engine_manifest.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_capacity_20261025_v1/engine_manifest.json) |
| [modelopt_concat_20261027_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_concat_20261027_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_concat_20261027_v1/STATE.json) · [RESULT_FROZEN.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_concat_20261027_v1/RESULT_FROZEN.json) |
| [modelopt_concat_m1_20261028_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_concat_m1_20261028_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_concat_m1_20261028_v1/STATE.json) · [RESULT_FROZEN.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_concat_m1_20261028_v1/RESULT_FROZEN.json) |
| [modelopt_conv1_20261029_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv1_20261029_v1) | [reference_evidence_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv1_20261029_v1/reference_evidence_result.md) · [preparation.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv1_20261029_v1/preparation.md) | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv1_20261029_v1/STATE.json) · [selected_parent.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv1_20261029_v1/selected_parent.json) |
| [modelopt_conv2_20261028_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv2_20261028_v1) | [local_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv2_20261028_v1/local_result.md) | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv2_20261028_v1/STATE.json) · [selected_parent.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv2_20261028_v1/selected_parent.json) |
| [modelopt_conv3_20261028_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_20261028_v1) | [local_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_20261028_v1/local_result.md) · [hardware_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_20261028_v1/hardware_result.md) | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_20261028_v1/STATE.json) · [selected_parent.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_20261028_v1/selected_parent.json) |
| [modelopt_conv3_address_20261029_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_address_20261029_v1) | [local_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_address_20261029_v1/local_result.md) · [hardware_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_address_20261029_v1/hardware_result.md) · [preparation.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_address_20261029_v1/preparation.md) | [ENGINEERING_DECISION.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_address_20261029_v1/ENGINEERING_DECISION.json) · [CURRENT_PHASE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_address_20261029_v1/CURRENT_PHASE.json) |
| [modelopt_conv3_reuse_20261029_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_reuse_20261029_v1) | [local_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_reuse_20261029_v1/local_result.md) · [hardware_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_reuse_20261029_v1/hardware_result.md) · [preparation.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_reuse_20261029_v1/preparation.md) | [ENGINEERING_DECISION.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_reuse_20261029_v1/ENGINEERING_DECISION.json) · [CURRENT_PHASE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_reuse_20261029_v1/CURRENT_PHASE.json) |
| [modelopt_conv5_20261028_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_20261028_v1) | [local_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_20261028_v1/local_result.md) · [hardware_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_20261028_v1/hardware_result.md) | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_20261028_v1/STATE.json) · [selected_parent.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_20261028_v1/selected_parent.json) |
| [modelopt_deep_20261027_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_deep_20261027_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_deep_20261027_v1/STATE.json) · [engine_manifest.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_deep_20261027_v1/engine_manifest.json) |
| [modelopt_fp16_family_20261029_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_family_20261029_v1) | [full_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_family_20261029_v1/full_result.md) · [local_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_family_20261029_v1/local_result.md) · [preparation.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_family_20261029_v1/preparation.md) | [ENGINEERING_DECISION.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_family_20261029_v1/ENGINEERING_DECISION.json) · [CURRENT_PHASE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_family_20261029_v1/CURRENT_PHASE.json) |
| [modelopt_fp16_layout_20261029_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_layout_20261029_v1) | [local_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_layout_20261029_v1/local_result.md) · [hardware_result.md](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_layout_20261029_v1/hardware_result.md) | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_layout_20261029_v1/STATE.json) · [selected_parent.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_layout_20261029_v1/selected_parent.json) |
| [modelopt_fusion_20261027_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fusion_20261027_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fusion_20261027_v1/STATE.json) · [engine_manifest.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fusion_20261027_v1/engine_manifest.json) |
| [modelopt_input_mapping_20261028_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_input_mapping_20261028_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_input_mapping_20261028_v1/STATE.json) · [selected_parent.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_input_mapping_20261028_v1/selected_parent.json) |
| [modelopt_layout_20261025_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_layout_20261025_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_layout_20261025_v1/STATE.json) |
| [modelopt_p3_20261028_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_p3_20261028_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_p3_20261028_v1/STATE.json) · [selected_parent.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_p3_20261028_v1/selected_parent.json) |
| [modelopt_shmem_20261026_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_shmem_20261026_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_shmem_20261026_v1/STATE.json) · [engine_manifest.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_shmem_20261026_v1/engine_manifest.json) |
| [modelopt_stem_20261027_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_stem_20261027_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_stem_20261027_v1/STATE.json) · [engine_manifest.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_stem_20261027_v1/engine_manifest.json) |
| [modelopt_tactics_20261025_v1](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_tactics_20261025_v1) | 目录内配置、命令、日志 | [STATE.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_tactics_20261025_v1/STATE.json) · [engine_manifest.json](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_tactics_20261025_v1/engine_manifest.json) |

表中准备记录不是最终采用结论；存在ENGINEERING_DECISION/full_result时优先读最终决定。当前研究参照仍为copy4_l5、C1主评估，最终四路720p各15FPS目标不变。
