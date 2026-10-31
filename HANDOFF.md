**10-31 当前选用模型已确定：按用户明确指示采用 m8_m2unary_l5，先停止优化。** 用户原话“就用这个模型了先不优化了”。当前引擎7b2058c21fa6a10af9615c96c1bad58bfba403149a572deed9965a7c91d64ab3，B4/C1/CUDA Graph，两次正式全部合并60.019570 FPS；AP28.120879%、AP50 48.089781%，原精度门槛通过。用户已知复测及P99情况后选择采用，自动性能门槛未通过的历史记录保持不变，不再以该门槛阻止本次选用。引擎、ONNX和13份运行库已固定归档；不再推进model.14或其他优化、重建或重测，等待用户后续新任务。无活动GPU作业或待认证。当前模型选择以本段及current-selected-reference为准；运行中的部署服务未切换，视频端到端/长稳仍未单独验收。[当前模型索引](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-current-selected-reference.json)；[选用记录](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)；[模型文件](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_adopt_20261031_v1/model.engine)。下方为保留的历史实验结果，旧“未采用”描述不代表当前选择。

**10-31 同一模型复测完成：本次60.076328 FPS，两次正式合并60.019570 FPS，平均容量到60但严格稳定验收未过。** 使用完全相同的m8_m2unary_l5引擎7b2058c2…、参照引擎及13份运行库，不重建或改精度。上次候选59.962919/参照59.716988 FPS，本次候选60.076328/参照59.868830 FPS；全部16轮、6400批/25600图合并为候选60.019570/参照59.792813 FPS（+0.379237%），未挑选较快轮次。八组配对七组更快，一组略慢；本次GPU P99增加0.351105 ms/B4，全部原始批次重新合并后GPU/RAW P99增加0.015579/0.045056 ms/B4，未满足预设全配对和尾延迟条件，候选仍未采用。模型和精度证据保持不变，原FP16相对精度门槛通过；两轮均三份审计一致、RAW/Event错误0。平均吞吐约60，不等于长期稳定60或视频端到端60。部署未替换，所有复测入口已结束，无待sudo或GPU作业，请勿重跑。[复测摘要](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RESULT_OVERVIEW.json)；[全部复测及合并数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_retest_20261031_v1/RETEST_RESULT.json)。下方保留上轮历史结果。

**10-31 next60正式验收完成：候选59.962919 FPS，未达60，因P99回退不采用。** model.8四处残差融合＋model.2两处普通残差紧凑映射完成548张全验证及八轮Graph B4 C1正式配对；同轮参照59.716988 FPS，候选快0.411826%，四组配对均快，但GPU/RAW P99分别增加0.301025/0.289344 ms/B4，未满足预设尾延迟条件。候选AP28.120879%、AP50 48.089781%，比当前参照AP高0.047317个百分点；相对原FP16 B4 AP低0.413825个百分点，原整体/逐类门槛全部通过。权重、量化尺度、输入640与精度门槛保持；局部数值一致，整网重建8处Cask变化，548份RAW不逐位相同。3200批/12800图、2独立Profile、板端/本机/独立三份审计一致，RAW/Event错误0。短测60.299885 FPS不替代本次正式结果；不重复测速挑结果。当前研究参照仍为model.19融合Graph引擎6b4a3422…，旧次正式59.594667、本轮同引擎59.716988 FPS。部署未替换，视频端到端和长稳未验收。所有入口已结束、无待sudo或GPU作业，请勿重跑。下一研究优先model.14最近邻上采样及相邻量化/拼接搬运融合：参照独立Profile链约1.099664 ms/B4，仅代表可研究开销而非预期节省；实际编译已将量化前移，不能重复把此图改写当新优化。[本轮结论与下一方向](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FINAL_REVIEW.json)；[完整正式数据](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/FULL_RESULT.json)；[当前状态](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/WORK_STATE.json)。

**10-31 model.6/model.13完整验收完成：采用m613_fused_l5为新C1研究参照。** 按用户条件先通过model.6再做model.13，局部整段耗时分别降低18.980575%/17.154532%，局部完整数值核对一致。八处C192残差融合保持原权重、尺度、640及精度门槛；同轮B4 C1 56.828925→58.022064FPS（+2.099527%）。四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.120879%、AP50 48.089781%，原整体及逐类门槛通过。完整重建有11处目标32Conv之外的Cask实现变化；548份RAW非逐位一致，整网效果不唯一归因插件。16轮/2Profile及三方审计完成，RAW物理/Event错误0；当前C1 58.022064FPS，60 FPS模型容量目标尚未达到。部署未替换，视频与长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m613_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部入口已结束，无待认证，不可重跑；下方旧进度段落为历史。

**10-31 model.6 局部验收通过，model.13按条件启动。** 四处C192残差融合保持权重/尺度，16个Conv实际tactic与现用整网一致；103,219,200个oracle INT8输出及9,830,400个完整邻域输出逐字节一致。带监控八轮配对4.289784→3.475558ms/B4（降低18.980575%），四配对全快，P95/P99与RSS改善；三方独立审计一致。仅局部收益，完整548val/整网C1尚待验收，53022参照未变。model.6入口已完成不可重跑；model.13正在独立验证。[model.6报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m6_20261031_v1/result.md)。

**10-31 model.5 稀疏硬件验证完成，未启动微调。** 仅隔离候选按输入C轴施加2:4，原量化器验证1,327,104组全部符合。TensorRT10.16.2.10在原3×3融合、去激活融合、等价打包1×1三种形式均eligible1/Chose0；HasSparseWeights=1不等于稀疏执行。12轮三方短测均值：原始2.986427ms、掩码dense2.984899ms、掩码sparse开关3.012097ms，无收益；两掩码引擎9,830,400个I8值一致仅证明实现一致，不是原模型无损。按“有收益再微调”前提停止，原精度线/权重/53022/C1 56.891761FPS保持。全部任务已结束，无待sudo，禁止重跑；当前组合结论不扩展为硬件或一切自定义内核不支持。[稀疏报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_sparse_20261031_v1/result.md)。

**10-31 model.5 无全局窗口研究已结束，未采用。** 新直接INT8 Tensor Core内核取消上一轮额外44.24MB/B4窗口，两版各9,830,400个S32与最终I8值核对一致。NCU两报告/26重放确认第一版共享读冲突8,628,285、动态指令较原生多76.65%、L1读sectors多37.80%；据此只改共享行映射。最后同轮三方短测：原生2.987490ms、直接版4.104833ms、修正版4.032107ms，仍比原生慢34.97%，不推进邻域/整网。NCU频率不同且无直接DRAM指标，不作极限/同频结论。采集入口两次错误已修复并成功采集，全部入口已结束，无待sudo，禁止重跑。当前53022/C1 56.891761FPS/AP28.073562%保持，原27core及上轮265文件未变。[本轮报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_direct_20261031_v1/result.md)。

**10-31 model.3/model.5 无损新机制实验结束，未采用。** 按用户“仍尽量无损，速度提升多少算多少”，保留原精度线。等价窗口打包＋1×1 INT8已实现，5项CPU检查通过、29,491,200个原生输出逐字节一致；当前tactic绑定后的ABBA探索短测，model.3 2.725580→4.421323ms、model.5 2.987186→3.683942ms，均更慢。独立Profile表明新增pack约1.748480/0.945903ms；model.5卷积本体仅省约0.238880ms。不是正式性能/整网结论，未进18Conv邻域或完整val，未改部署；全部入口已结束，无待sudo，禁止重启。当前53022/C1 56.891761FPS/AP28.073562%保持，60 FPS尚未实现。原始结果：[实验报告](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv35_pack_20261031_v1/result.md)。

**10-31后续热点只读复核完成，尚未启动新候选。** 用户希望争取60 FPS并可合理降精度；当前53022/C1 56.891761/AP28.073562保持。优先model.19三个外层量化边界及六个FP16消费者（4.602437ms），model.19 RF另1.564245ms；旧主机相关配方AP差-0.308146pp只作筛选线索，不能移用为当前Jetson精度/速度。次选m6/m13完整C192后处理。用户正在询问AP指标来源，额外0.5pp仅建议未应用；完整预算NEXT_PRECISION_PRIORITY_REVIEW_20261031.json，原终态seal不改。

**10-31 model.2完整验收完成：采用m2_fused_l5为新C1研究参照。** 四处C48完整后处理合并；原权重、尺度、640及精度线保持。同轮B4 C1 54.716403→56.891761FPS（+3.975695%），四配对全快=True，RAW/GPU尾延迟不退化=True。候选548val AP28.073562%、AP50 48.073620%，原整体及逐类线通过；局部19Conv耗时降低14.373777%，不等同整模型收益。16轮C1/C2及2独立Profile已结束，三方摘要一致，RAW物理/Event错误0；完整14处Cask变化（19Conv内2/外12）单列。部署未替换；当前C1 56.891761FPS，到60还需5.46%吞吐提升，视频/长稳未验收。[完整结果](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/full_result.md)、[参照身份](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m2_20261031_v1/SELECTED_RESEARCH_REFERENCE.json)。本轮全部native/local/full入口已结束，无待认证，禁止重启；下方待采项与旧参照均为历史。

**10-31新增按模型优化结束分界的新对话交接，仅文档整理。** 用户最新更正：第一份覆盖到模型优化验收交付，第二份覆盖优化后的四路视频系统，不是以量化结束为界。入口：[模型优化交接](/home/zls/workspace/Jetson-VisDrone/docs/reports/handoff-model-optimization.md)、[优化后四路视频交接](/home/zls/workspace/Jetson-VisDrone/docs/reports/handoff-post-optimization-video.md)。包含原要求、55ae/m16 C1 54.550458快照、原精度线、负实验、硬件分析方法、最新热点建议及60/72与E2E/零丢帧/1h24h验收；未来接手先核对最新状态。原五份主文档与双技术报告继续维护；本次只新增交接及入口，未创建工作区、新对话、候选或视频/GPU任务，314封存不改，下一研究范围仍待确认。

**10-31用户追问热点研究价值，已只读复核并修订后续优先级；仍无新大步授权。** HOTSPOT_PRIORITY_REASSESSMENT_20261031.md/json及公开hotspot-priority为最新建议，原314封存NEXT提案不改。按同一选定127次C1 Profile，model2非卷积链4.989754ms/6.70%比model19单copy0.422720ms/0.57%更值得优先机制预算；其次model20FP16融合Conv1.819543ms的真实Kernel效率证据，model3/5已有负实验有新机制才动。model19降为低成本预算备用；71%为卷积融合层非纯primitive/可回收份额。旧m2单点scalar/固定寻址不重做，不能把全部Plugin成本当可消除。当前55ae/C1 54.550458/314终态不变，八文档已同步价值复核；未新study/候选/GPU，须用户确认下一范围。下方model19“下一优先”是原提案历史。

**10-31 model16终态封存writer退出后独立全量回读通过：314文件/3公开JSON，RESULT_FROZEN/FINAL_INTEGRITY/RESULT_POST_EXIT_CHECK全pass。** 1973完整质量/1196资格/132local/15构建输入及原m4父427/七seal/27core保持。当前C1采用m16_linear_l5/55ae2140…，原图8a035384…，SELECTED_RESEARCH_REFERENCE是下一步身份入口；275正式raw三方一致，所有GPU/native/local/val/正式均结束，无待sudo/补采，所有当前study入口禁止重启。下一model19完整图/布局证据预算仅提案，NEXT_STEP_PROPOSAL/NEXT_DEEP_OPTIMIZATION须等用户确认；未新study/实现/GPU。下方随后封存/当前待采均历史。

**10-31 model16完整正式结束且三方审计一致，C1采用m16_linear_l5/55ae2140…，本study所有入口禁止重启。** 16B4 C1/C2轮+2新独立Profile、275raw/6400批/25600图，原RAW0.01ms物理失败0/Event0/次级MONOTONIC0，578clock/232NTP成功、observer exit0；结束无活动GPU，无待认证/补采。同轮C1 53.402979→54.550458FPS(+2.148719%)，RAW Mean/P95/P99 74.885051/75.785440/76.522112→73.309537/74.389440/74.977472ms，四配对全快且RSS均值787.116→784.526MiB；全部25W/id1/100ms与完整温功频RSS窗口见full_result/FULL_RESULT，不拼旧formal/Profile/NCU。C2仅容量55.363524FPS及其双倍尾部/RSS另列。完整548原线pass/AP28.120879，实际I8/F16 MAC份额保持；全局8Cask/其他布局变化不唯一归因AP或吞吐。四目标完整Profile2.121345→0.629105ms含两gather，全层76.251866→74.490180，原25Conv本身+0.050947/其他−0.320393；无新NCU/fullCUDAmap或高效率/极限结论。SELECTED_RESEARCH_REFERENCE及public selected-reference为当前，原m4父/1973/1196/132/15/27core保持；终态随后封存独立回读，部署不改。NEXT_POSITION_EVIDENCE/NEXT_STEP_PROPOSAL/NEXT_DEEP_OPTIMIZATION仅model19完整图/布局证据预算提案，当前16Conv组17RF/1.635ms、最大cv1Halfcopy0.422720ms；先固定完整生产者全部消费者、原数学/尺度有限域及成本，支持时才一机制，原>=5%四配对/full548原线/C1RAW资源尾部。未新study/实现/GPU，须新大步确认；m2旧单点scalar/寻址负实验不重做，m20需当前实际Kernel证据。四路15/60/72及E2E零丢帧1h24h未验收，历史85/921/兼容/Sanitizer仍开放。下方采集中/待sudo均历史。

**10-31用户已启动model16完整正式采集，禁止重启run_full或任何旧入口。** full_model/measurement与formal_session已存在，collector1045457，首轮RAW runner1045490实际B4 C1运行；21caller内observer已启动，原16轮C1/C2与2独立Profile待结束。只读full_model/formal_session/measurement，结束自动formal_pull/full_host_review后独立full_raw_qualified/full_review_independent三审计；1973完整质量/1196原资格/132local/15构建输入与27core不改。尚无整模型新正式结果或采用，m4_linear/1deeb保持，55ae候选完整精度已通过。无新构建/val/NCU，下方待sudo均历史。

**10-31 model16完整质量/正式准备封存并在writer退出后独立回读通过：1973文件/3公开JSON/5公开源。** FULL_QUALITY_FROZEN/INTEGRITY/POST_EXIT_CHECK全pass；1196资格/132local/15完整构建输入及原427父终态/七seal/27core保持。封存后真实host及板端84资产再次通过，无measurement/活动GPU，实际sudo-n仍要求密码。唯一待 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m16_20261030_v1/run_full.sh 交互sudo，只16B4 C1/C2与2独立Profile（10–15分钟），无新NCU/构建/val；方案已授权不再确认。收到已启动只读full_model/formal_session.log/measurement，自动formal_pull/full_host_review后独立第三审计；禁止重启所有native/local/qual/旧full入口。AP28.120879与原精度线通过但整体性能未采/未采用，m4_linear/1deeb仍参照；8Cask变化及RF格式变化不可唯一归因。下方随后封存/构建在跑是历史。

**10-31 model16唯一完整Builder5/548val/两版C1C2 smoke与主机评分完成，原质量线全通过，原生全部入口禁止重启。** 候选m16_linear_l5/55ae2140…，图8a035384…；AP28.120879/AP50 48.089781，实际有用I8/F16份额90.583635/9.131294保持；548RAW对m4控制0逐字节相同/元数据548同，完整8Cask变化2内6外及model8/Detect/RF格式变化保留，不唯一归因精度/性能，当前参照仍m4_linear/1deeb。FULL_PREPARATION_ANALYSIS/FULL_LAYOUT_DIFF与full_preparation为准。25协议时钟TTY/21caller/54必需输入/真实84资产、两CPU样本NTP均pass；严格RAW/observer/sampler与父版本byteexact，private collector只加入已验收就绪/存活守卫，fresh2Profile，无NCU。当前唯一待run_full.sh交互sudo：16B4 C1/C2+2独立Profile（10–15分钟），C1主，测前原门槛保持；无measurement/新正式性能/采用。1196资格/132local/原父27core保持，完整质量/准备随后封存独立回读。收到已启动只读full_model/formal_session/measurement，自动formal_pull不覆盖已完成full_pull质量。下方build/val在运行为历史。

**10-31 model16局部完整25Conv原门槛通过，唯一完整Builder5/val worker1031878已启动，禁止重启native_full。** 8C1/2Profile全结束，121raw三方摘要byteexact，均值-8.615343%/四配对全快，实际Profile25Conv保持；原生成/真实三口与1196资格不变。LOCAL_ANALYSIS/local_result及公开10-31local-performance含同轮25W100ms温功频RSS/尾部；局部132封存独立回读通过，不当整模型FPS。full_model13输入/27core真实无GPU预检通过，同原Builder参数/7库/RAW，only4m16边界；新fullnative只建m16_linear_l5、两版C1/C2 smoke及候选548，旧m4控制548复用，再单批诊断。当前只读native_session/state/engines日志，完成取回独立评分/原线及格式MAC审计，再准备正式C1主C2对照，原参照m4_linear保持。下方local进行中/待sudo为历史。

**10-31用户已启动model16唯一local采集，禁止重启入口。** local_v1/local_measurement存在，collector1031588，初见已到04_reference；原8完整25Conv B4 C1/2独立Profile尚未闭合。只读local_session/local_measurement，结束后自动pulled/host_local_review加独立第三审计，完整原>=5%四配对线才完整Builder5/548val/C1整模型。1196资格、原27core与m4_linear参照保持，无新整模型APFPS或采用。下方待sudo/未启动均历史。

**10-31 model16 SSH已恢复，实际板端确认采集未启动。** local_measurement与local_session均不存在，/proc无GPU或本collector；恢复后真实85资产入口预检再次通过，无推理无sudo。实际sudo-n仍需要密码，唯一待原local_v1/run_local.sh交互sudo：8完整25Conv B4 C1/2Profile、约3–5分钟，原>=5%四配对才完整模型。connection_recovery_20261031_v1保留认证失败/本地1196回读/恢复后板端状态与预检。已确认可重用同一入口；收到已启动只读local_session/local_measurement与自动pulled，不重复旧native/prefix/构建/数值/val/NCU。下方SSH待恢复/板端状态未知为历史。

**10-31 model16用户启动local_v1/run_local.sh遇SSH认证失败，禁止直接重试。** 实际工具只读SSH也exit255/Permission denied，自动rsync失败日志保留；已发共享SSH恢复命令，等待“连接已建”。connection_recovery_20261031_v1/failure_observation与manifest_recheck记录：1196资格/2公开JSON/5源/427父终态/七父seal/27core完整回读保持。当前板端是否存在local_measurement尚无法读取，不能仅凭主机空pulled断言板端未启动。恢复后先只读local_session/local_measurement及GPU/proc状态，再真实85资产入口预检/实际sudo检查；不重做任何native/prefix/构建/数值/val/NCU，不把SSH失败当模型或测速失败。当前m4_linear参照/原门槛保持，方案已授权，只缺认证。下方唯一待sudo/板端未启动是10-30历史检查。

**10-30 model16资格封存与writer退出后的独立全量回读通过：1196文件/2公开JSON/5公开源，原427父终态、七父seal和27core保持。** CANDIDATE_QUALIFICATION_FROZEN/QUALIFICATION_INTEGRITY/QUALIFICATION_POST_EXIT_CHECK pass；封存后真host与板端85资产再次通过，无local_measurement，实际sudo-n仍需要密码。唯一待local_v1/run_local.sh交互sudo（8完整25Conv C1/2独立Profile，约3–5分钟）；收到已启动只读local_session.log/local_measurement/自动pulled，不重启任何numeric/reference/prefix/candidate/旧入口。原31工具、16caller、所有三输出数值资格保持，无新性能/完整val/采用，m4_linear仍参照。下方随后封存/运行中为历史。

**10-30 model16唯一25Conv候选原生资格已完成，禁止重复全部numeric/reference/prefix/candidate入口。** neighborhood_qualified/NATIVE_REVIEW/NUMERIC_REVIEW通过：参考25/25当前完整实现、候选25Conv与其他算术保持，生成/真实三出口逐字节一致；四尺度32比较/835raw/28有限块。参考三key对齐及7项加载前时间元数据原守卫失败保留，1506实际key，before/after整个cache一致，成功Engine/prefix未重建。唯一local_v1/run_local.sh待交互sudo：8完整25Conv B4 C1/2独立Profile，无新NCU/构建/val；31工具TTY/16caller/host/板端85资产通过，无local_measurement。RF19→7但2新gather计入，原>=5%四配对后fullBuilder5/548val原逐类/C1 RAW资源尾部，C2容量。当前m4_linear参照/原27core/427父证据保持，无新整模型APFPS/采用/视频。linear_preparation及公开local-preparation为准；随后资格封存独立回读。下方运行中均历史。

**10-30 model16参考25/25当前完整实现核准通过，唯一候选构建与三输出生成/真实资格已启动，禁止重启任何旧入口。** 当前native_m16_candidate.py/CANDIDATE_READY真实14输入/24外部/27core预检通过，reference234f1cb9…的Engine/cache及QUALIFIED显式绑定；candidate_worker/candidate_session/aligned_neighborhood_v1只读跟踪。原严格cache守卫曾把7个加载阶段1–4ULP时间元数据变化误当额外key修改，原失败保留；REFERENCE_CACHE_REVIEW用实际old/before/after证明1506key同集合，仅3Tactic改变，构建前后整个cache完全一致；qualify_aligned_reference只继续未开始的真实调用，无重建/prefix重复，25/25形状类型format/Tactic及其他Conv属性全同。原415映射/text/四scale835数字资格保持。候选仅4model16边界、同原7库/原binary，无新CUDA/NCU/性能/val/采用。完成先独立主机复核所有25Conv、其他P3算术、三个输出与IO后才准备8C1/2Profile，原>=5%四配对后fullBuilder5/548val/C1主。当前m4_linear参照/427父证据/27core与四路目标保持。下方参考对齐运行/1462key误写均历史，以实际1506/REFERENCE_CACHE_REVIEW为准。

**10-30 model16原25Conv reference和当前prefix都已构建/真实生成调用结束；22/25实现匹配，只有P3两个DW和末端分类Conv的Tactic不同，候选严格未构建。** 原neighborhood_build与host neighborhood_initial_snapshot完整保留。已从本次真实参考日志为3个目标各找到唯一有效key/原完整Engine目标Tactic及实测cost，REFERENCE_CACHE_AVAILABLE/REFERENCE_PATCHES/reference_alignment.tsv绑定。新native_aligned_neighborhood.py/ALIGNED_READY真实14输入/20外部/27core预检通过；aligned_reference_worker已启动，只三key参考对齐，ERROR_ON_TIMING_CACHE_MISS、1462key集合/仅3修改守卫，复用已成功prefix/生成夹具，不再构建prefix。只读aligned_reference.stdout/stderr与aligned_neighborhood_v1/REFERENCE_REVIEW/QUALIFIED/FAILURE，禁止重复旧native_neighborhood/native_numeric。通过25/25后才同原refcache构建一候选和生成/真实三输出；没有新性能、fullval或采用。12+6原图/数值检查及7原local协议检查通过，local_v1入口尚未正式准备/认证，不给未预检命令。m4_linear参照与原门槛/四路目标保持。下方原prefix在建为历史。

**10-30 model16新四尺度原生资格已完成，唯一25Conv原生参考/当前prefix构建已启动，禁止重复入口。** study modelopt_m16_20261030_v1，reference_worker/reference_session/neighborhood_build只读；numeric全部结束835文件/32三口比较（28有限块）主机独立SHA与逐位核验通过，四尺度Half sum/skip/I8输出及256码bridge全exact。host图改写仅4model16边界，parent412a→fullcandidate8a035384…，原25Conv/所有权重与其他原节点保持；复用同7库，没有新CUDA/NCU/性能/val。18检查、真实13输入/15外部/27core预检通过。先参考当前完整Engine25Conv的实际Tactic/格式/融合精确匹配，若不符停止候选并只做参考cache对齐，不把不同参考当候选收益；通过后才构建一候选及同prefix生成/真实三输出。C1原完整邻域>=5%四配对后fullBuilder5/原548val与RAW资源尾部标准保持，方案已授权不再确认。原m4_linear参照/427终态/27core及四路目标开放项不变。下方numeric运行中均历史。

**10-30 model.16原生四尺度资格已启动，禁止重启native_numeric。** study outputs/modelopt_m16_20261030_v1，numeric_worker949673；只读numeric_session/NUMERIC_STARTED/COMPLETE/FAILURE。离线原16Conv/34层/12RF，固定Resize14+Concat15生产者、完整P3两头8Conv和m17→Concat18另消费支路，共25Conv/两输入三输出。12检查、实际51输入/12外部/27core预检通过；预算支持本步唯一完整C96后处理候选，复用原probe/checker/7库，不编CUDA/不做容量或NCU。当前4份b564完整text与旧8份逐字节相同；旧动态指标不迁为m16实测。初次共享DQ元数据误带外部m5已在CPU纠正并保留，原25Conv边界未变；copy-only归零4.0143%<5，全路径需<=1.37604ms为条件Profile预算，不是速度预测。四新原尺度/原生有限Half×I8先通过，才图改写/独立25Conv/Tactic格式与三输出生成真实数值资格，原>=5%四配对后fullBuilder5/548val/C1主。方案已授权不再确认；当前m4_linear参照/原精度/640/四路15-60-72和开放项保持，尚无新收益或采用。下方model16仅离线/待确认均历史。

**10-30用户已确认model.16完整C96路径先证据与预算；本步已授权，不再确认方案。** 新study outputs/modelopt_m16_20261030_v1，当前m4_linear_l5/1deeb738…和原640/ModelOpt/Builder5保持，C1主/C2容量。先核对原完整图/所有消费路径、实际415map与原生代码/尺度/有限域/布局账本，预算支持时最多一个候选；原完整邻域>=5%且四配对线后fullBuilder5/548val原线/C1整模型RAW资源尾部。当前仅离线进行中、无新GPU，SSH正常/空闲，sudo需密码。model.4全部旧入口禁重启，427/3已全量回读保持，SOURCE_BINDING绑定当前父源/27core。下方model16仅提案等待确认是历史。

**10-30 model.4终态封存独立回读通过：427文件/3公开JSON，RESULT_FROZEN、FINAL_INTEGRITY、RESULT_POST_EXIT_CHECK全pass。** writer退出后独立回读全部427/3、七父seal、原27core与10完整资格公开源；原1934/755/128/135/248/11/395保持。本轮全部GPU/入口结束，无待sudo/补采。C1采用m4_linear_l5/1deeb738…，完整正式与硬件三方摘要一致；旧270缺observer仅诊断。下一model.16仅提案等待新大步确认，尚未新study/实现/GPU。下方随后封存为历史。

**10-30 model.4完整正式/硬件全部结束并审计，C1采用m4_linear_l5/1deeb738…为新研究参照，禁止重启本study全部入口。** 新16平衡轮6400Batch/25600图、275raw，板端/自动主机/独立主机summary byteexact；严格原RAW0.01ms/Event/次级MONOTONIC观察均0，clock550样本/220次NTP成功/exit0。原缺observer270raw仍仅诊断，不拼入新成绩。2独立Profile仅按原成功字节/命令/原进程资源复用，未重采。候选415kernel映射+一个38指标/200SASS、108raw/14应用重放也三方summary byteexact，无待补采/认证/构建/val。

完整548RAW/元数据与s2d控制相同，AP28.073562/AP50 48.073620、10类Δ0，原FP16b1/b4整体/逐类线全部通过；有用I8/F16 MAC90.583635/9.131294%保持、phase2插零不计有用，640/权重/尺度不改。完整476→442含NoOp57→33不算copy省，RF116→104；5处原19Conv外Cask Tactic变化保留，不唯一归因完整收益。

full_result.md/FULL_RESULT和公开modelopt-model4-full-performance/selected-reference-2026-10-30.json是当前，candidate_hardware_result.md/CANDIDATE_HARDWARE_ANALYSIS及公开candidate-hardware是单核证据。所有正式时间必须连同本轮25W/id1/100ms保守内段温功频/RSS引用，Profile/NCU各自整进程资源分开，不与旧时段混算。原1934/755/128/135/248/11、395修复/六父seal与27core保持，终态随后封存独立回读。原85/921/兼容/Sanitizer仍OPEN，不由短轮次关闭或称极限/稳定。

下一仅提案NEXT_DEEP_OPTIMIZATION/NEXT_STEP_PROPOSAL：model.16 C96完整生产者—全部消费者图/布局/原生数学/有限域和收益预算。先复用身份匹配证据，固定原范围，缺项才补采；最多预算支持一机制，不能因同形状直接假定可移植；原生成/真实数值、完整邻域>=5%且四配对全快后fullBuilder5/548val原线/C1 RAW资源尾部。尚未新study/实现/GPU，按新大步协作要求等待确认。model.2 C48/opaque接口与model.20已融合敏感FP16保留后续，不并行展开。最终四路720p15/60检测/72容量/E2E零丢帧1h24h未验收。下方待修复/采集中/s2d当前参照均历史。

**10-30用户已启动修复批次，正式观察器已有21样本且首轮RAW runner939556实际运行，禁止重复任何入口。** 只读formal_recovery_v1/formal_session.log/measurement和candidate_counters_v1/counter_session.log/evidence_measurement；新16正式轮次/复用2旧成功独立Profile完成严格审计后才2候选硬件。当前未闭合、未采用、s2d保留。395修复/1934质量等父证据保持；原formal_pull270仅诊断不可混入新成绩。下方待sudo均历史。

**10-30修复封存最终独立回读通过：395文件/1公开JSON/2测试源码；原六父seal、1934质量/755资格/128局部/135资格/248原生硬件/11构建输入及27core保持。** FORMAL_REPAIR_FROZEN与FORMAL_REPAIR_POST_EXIT_CHECK pass。当前唯一待新run_full_repaired.sh交互sudo；原16/2缺observer仅诊断，尚无新measurement或候选NCU、未采用。收到已启动只读新formal_recovery_v1与candidate_counters_v1，不重启任何旧入口。下方随后封存为历史。

**10-30 model.4原16正式/2Profile已结束，但缺独立clock observer，原批只能诊断；唯一修复入口已预检，待交互sudo。** 原private18caller只追踪import，漏modelopt_clock_observer.py，收尾exit2被严格守卫停止，后续候选NCU从未启动。原formal_pull270raw/全部成功Runtime与Profile保持，不创建TACTIC正式通过/不采用；隔离诊断RAW0.01ms/Event/身份资源均核验，当前s2d研究参照保持。完整548val/AP/逐类与控制仍相同，原门槛不变。formal_repair.md及公开modelopt-model4-formal-repair-2026-10-30.json为准，不把诊断FPS当采用成绩。

新formal_recovery_v1仅私有21caller/READY，原auditor SHA完全相同，补所有.with_name文件子进程依赖与真实CPU观察器资格，正式观察器两样本/NTP就绪后才GPU且每轮检查存活。12保护+7TTY检查通过，真host/板端正式113资产、候选硬件73资产通过，CPU两样本NTPMessage/Frequency exit0；新measurement和候选evidence_measurement均不存在，sudo-n仍要求密码。准备中一次profiles变量引用顺序错误由无GPU板端预检拦截、一次TTY桩目录误判也由测试拦截，原失败留存，未新启动GPU。

唯一命令 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m4_20261030_v1/run_full_repaired.sh。只重采受原clock缺项影响的16完整B4 C1/C2轮次；两份成功独立Profile绑定原SHA/命令/实际进程窗口复用，不假称新采，不与新正式资源混用；严格新正式审计后继续候选原单批map+38SASS两报告。旧构建/548val/局部/原生3报告/425map不重做。约10–15分钟自动取回与分别审计，方案已授权不再确认，只需实际交互sudo。收到已启动只读formal_recovery_v1/formal_session.log/measurement和candidate_counters_v1/counter_session.log/evidence_measurement，禁止重启所有旧入口。新formal_pull目录在formal_recovery_v1/pulled，原formal_pull270保留；full_pull仍冻结构建/质量不可覆盖。原1934/755/128/135/248与27core保持；修复随后独立封存回读。四路目标/85/921/兼容/Sanitizer开放项保持。下方原formal正在运行/尚未失败/待原run_full均历史。

**10-30用户已启动model.4完整16轮C1/C2正式采集，禁止重复任何入口。** full_model/formal_session.log与measurement已创建，首轮01_s2d_l5_c1已启动；candidate_counters_v1尚未开始，按脚本在正式16轮/2Profile闭合审计后继续同一候选map/38SASS。只读新formal_session/measurement和候选counter_session/evidence_measurement，结束分别三方审计，不覆盖已冻结full_pull构建/质量。观察长名optimization_runner须读/proc/cmdline（comm截断为15字符不能判断无GPU）。1934完整质量/准备和原755/128/135/248/27core保持；当前无新正式结果或采用结论，保留s2d。下方待sudo/未启动均历史。

**10-30 model.4完整质量/正式准备已封存独立回读通过：1934文件/10公开源/1公开JSON。** FULL_QUALITY_FROZEN与FULL_QUALITY_POST_EXIT_CHECK pass；原755候选/128局部/135原资格/248原生硬件/11完整构建输入和27core保持。封存同步后真host前置、正式81资产/硬件73资产再次通过，sudo-n仍要求密码，无full_model/measurement或candidate_counters_v1/evidence_measurement。当前唯一待run_full.sh交互sudo，21回归/2无Kernel过滤语法通过；收到已启动只读新formal_session/measurement和候选counter_session/evidence_measurement，禁止重跑旧数据。自动formal取回到formal_pull；full_pull是已封存的构建/质量数据，不要用测速取回覆盖。候选完整548精度通过，AP/逐类与控制一致，但未测整模型性能/未采用，保留s2d。下方随后封存为历史。

**10-30 model.4完整val通过，唯一待run_full.sh交互sudo；方案已授权，不再确认。** 新完整Engine1deeb738…候选m4_linear_l5，原s2d28c610保持研究参照，未采用。原19Conv8C1/2Profile121raw三方byteexact，四配对全快且过5%线；128局部冻结/755候选资格/135原资格/248原生硬件/27core保持。完整Builder5单次CLI构建1188秒exit0，候选548RAW+逐图元数据全部与控制相同，原decoder/toolkit独立重评分AP28.073562%、AP50 48.073620%，10类AP相对控制全0，原FP16b1/b4 AP/AP50/逐类线全部通过；有用INT8/FP16格式MAC90.583635%/9.131294%保持。新旧C1/C2 smoke各8输入逐值及输出一致；控制548按原FULL_QUALITY_FROZEN3077关键源复用，没有重复完整控制val/评分。CONTROL_REUSE_BINDING绑定原native run/manifest和score/gate/budget六元数据；主机目录/compact-view审计修复日志保留，无GPU重复。

实际完整Inspector476→442：NoOp57→33不当copy省，RF116→104、Plugin8→12、kgen105→103；Cask159/可唯一归属153保持，5处TacticName/Value变化均在原19Conv外（m10两DW/m13cv1/m22DW/DetectP5 DW），不能将后续整模型差异唯一归因4Plugin。完整质量和新旧预算在full_model/quality_gate及quality_summary，完整原始在full_pull，来源/方法见full_preparation.md与FULL_PREPARATION。

唯一待命令 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m4_20261030_v1/run_full.sh。同次sudo先16轮完整B4 C1/C2平衡对照＋2独立Profile，C1主/C2容量；成功正式独立审计后，再candidate_counters_v1单批完整映射＋第一个C96 kernel38/SASS两报告，原425/原3原生复用，不查询新指标、不变候选。预计15–20分钟，日志自动取回；硬件中断也保留/审计已成功formal，不重跑。21回归=14协议/绑定＋7TTY桩，真host、正式81资产/硬件73资产通过，16C1C2/2Profile准备，无measurement/evidence_measurement。2无Kernel过滤语法探针通过，不推重放/GPU权限；首次完整app-replay/bintrue无Kernel报告失败保留，正式命令未改，PREPARATION_REPAIRS解释限制。

新候选有界caller复用原check_p3_dw2d6c…：50批/3.89727RAW秒WU后仅1正式2016000B，实际完整Inspector与candidate RAW smoke first4一致，out a906…；input固定real0/c964…。生产200条128bit机器码、29REG/零spill/无shared保持。CANDIDATE_ADDRESS_LEDGER预测B4/19200warp的LD38400/ST19200、L1读230400/写76800sector；待实际NCU核准，不冒充DRAM。HFMA2.MMA1条构造F32 .5，预计HMMA族19200不是有效矩阵MAC；不以200条/4输出对240条/8输出直接比较效率。

收到已启动只读full_model/formal_session.log和measurement及candidate_counters_v1/counter_session/evidence_measurement，严禁重启本批其他入口。结束取回formal与hardware分别三方审计，按原C1吞吐/四配对/RAW尾部/RSS温功频率决定研究参照；目前无完整新FPS或采用。四路720p15/60检测/72容量及E2E零丢帧1h24h未验收，85/921/兼容/Sanitizer保持OPEN。完整质量与准备随后封存；下方构建/val中与待旧局部sudo均历史。

**10-30 model.4局部8C1/2Profile已全部通过并结束，独立完整Builder5候选正在原生构建，禁止重复入口。** 121raw板端/包装主机/独立主机summary byteexact；四配对全快且均值改善过原≥5%线，正式两Inspector的全部19Conv Tactic/shape/type/format/融合仍保持。原755/135/248/27core保持，无活动旧正式GPU；full_model/native_full.py通过11输入/27core/原RAW实际预检后已单次启动独立m4_linear_l5。固定原Builder5/640/ModelOpt及7库，无全局搜索；只候选新548val及新旧C1/C2 smoke，原s2d完整548复用并检查新smoke输出，原精度/AP/AP50/逐类线保持。只读full_model/state.json/native_session/engines build.log，结束取回独立评分与实际完整Inspector；无新整模型FPS/AP/采用结论。原局部/三硬件/数值/构建入口全部不可重启；局部正式资源与Profile分开记录，不从局部改善外推全模型。下方运行局部/待sudo均历史。

**10-30用户已启动model.4完整19Conv C1正式采集，禁止重复任何入口。** local_linear_v1/local_measurement已创建，01_reference/02_packed退出0，03_packed/trtexec918473运行中；8C1/2独立Profile尚未闭合，无正式收益或采用结论。只读本local_linear_v1/local_session.log/measurement，结束取回三方审计。755候选资格/135原资格/248硬件/27core保持，不重跑构建/数值/原3硬件/旧实验。下方待sudo和未启动均历史。

**10-30 model.4候选采集前封存独立回读完成：755文件/12新源/2公开JSON全部pass，原135资格、248原生硬件证据和27core保持。** CANDIDATE_QUALIFICATION_FROZEN与CANDIDATE_POST_EXIT_CHECK为准，唯一待local_linear_v1/run_local.sh交互sudo；17回归/16caller/最终板端79资产通过，无local_measurement。收到已启动只读此新局部会话/measurement，禁止重跑原3报告/构建/数值/旧实验。当前候选尚未测速/采用，无完整模型新val或FPS。下方随后封存为历史。

**10-30 model.4唯一四处C96线性残差候选完整19Conv资格通过，待C1正式sudo；方案已授权，不再确认。** 当前CURRENT_PHASE，linear_preparation.md、local_linear_v1/PREPARATION。三原生239raw/114指标/39replay闭合，HARDWARE_FROZEN248；135资格/27core保持。一个vector4/block256候选，FP32gate/FMA、Half skip/sum及原四尺度保持；4×63488×256不同组合/28实际块＋4smoke的I8/Half sum/Half skip全bitwise。初oracle函数hash445≠当前b564守卫失败保留，成功原生调用复用；直接ELF/SASS四输出算术DAG exact但地址不称相同，完整19参考实际恢复原b564。四Conv有限域bound<65504，未放宽精度。

独立图保留m2cv2+m3+m4全部16Conv+m5及原m13→Resize14→Concat15双消费者/双出口。原19Conv全部TacticName/Value、Shape、Type、Format、activation、weight/bias和几何与当前完整Engine一致，无Tactic补丁。生成/真实边界两出口byteexact；真实a由当前prefix/real0，b来自旧model13真特征且图像来源独立，不当联合图像AP。历史phase2 m2cv2输出与所需m2Concat同形状的错误假设已CPU拦下，INPUT_LINEAGE_CORRECTION保存，实际重生正确a，未执行错张量。

生产设备object与numeric probe共享，全部200条128bit编码一致，29REG/零spill/零shared/barrier，非动态高效率结论。完整邻域参考42层（19Conv/12RF/8kgen/2NoOp/Resize）→候选30（19Conv/4Plugin/6kgen/Resize）；新增两个内部Concat gather必须计时，NoOp不算copy省。还没有局部性能/完整YOLO Engine/548val/新FPS/AP或采用，s2d_l5/28c610 C1参照保持。

17回归（11实际SASS/图/数值＋6TTY网络桩）、16caller、真实host及板端最终79资产通过，sudo-n明确需要密码，无local_measurement/活动GPU。唯一待入口 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m4_20261030_v1/local_linear_v1/run_local.sh，只8完整19Conv C1＋2独立Profile，3–5分钟，自动取回与三方审计；已完成原3硬件、构建、数值和旧实验全禁止重跑。收到已启动只读新local_linear_v1/local_session.log与local_measurement，不重启任何其他入口。原≥5%四配对后才完整Builder5/548val原逐类线和整模型C1 RAW尾部/RSS温功频率、C2容量；四路720p15/60检测/72容量/E2E零丢帧1h24h及85/921/兼容/Sanitizer开放项保持。资格随后封存；下方尚未实现/待原三硬件均历史。

**10-30 model.4三报告已闭合，已在本轮授权内选择唯一C96线性残差后处理假设，先原生数值，不再确认方案。** 三报告全部exit0，239raw/114指标/39单批replay三方summary byteexact，无活动GPU；evidence_raw_qualified/HARDWARE_COMPLETE保存，135资格保持。cv2 IMMA3686400×4096=15099494400MAC恰等逻辑Conv；SiLUAdd的19200 HMMA族来自两条RZ/立即数HFMA2.MMA常量构造，不当有效矩阵MAC；copy和math有效payload合并访存已核准，但非高效率/饱和结论。

当前linear_candidate_v1唯一方案：C96无padding，contiguous CHW32 rawHalf/skipI8/outI8，vector4/block256不扫参；源SASS确认最终乘加FFMA，保留原FP16 skipDQ、FP32gate+FMA、Half Sum及原Q尺度，不能直接复制旧expf分步式。先四尺度原生oracle/数学资格，成功才19Conv参考与候选；lastAdd→Concat需要证明原尺度Q/DQ桥identity和额外物化成本，不删必要边界/不改Concat。没有新局部19Engine/全模型val/性能结论，当前s2d_l5保持；原map/Profile/构建/val/容量不重跑。后续普通用户构建/数值必须等GPU空闲（当前三报告已结束），正式资源监控仍须真实sudo认证。下方采集中/待原生认证均历史。

**10-30用户已启动model.4三个原生目标报告，禁止重复任何入口。** 实际native_copy96 ncu891839/check_p3_dw891869运行中，SiLUAdd96/cv2随后按首payload守卫继续；当前未闭合，不称已有新指标或候选。只读本study evidence_session.log/evidence_measurement，结束取回三方raw/replay/SASS/资源审计。135资格/21参数预算/1989P3和27core保持，新局部19Conv仍未构建/数值资格，不重跑原425map/Profile/Engine/val/容量。下方待认证为历史。

**10-30 model.4原生取证采集前封存最终回读通过：135文件/1公开JSON/2新源，EVIDENCE_QUALIFICATION_FROZEN与QUALIFICATION_POST_EXIT_CHECK pass。** writer内全量核对旧21/1989，writer退出后独立回读新135/1/2、8关键父源和27core。当前唯一待modelopt_m4_20261030_v1/run_evidence.sh交互sudo；16检查/21caller/81真实资产/3无Kernel CLI通过，无evidence_measurement。只补copy96/SiLUAdd96/cv2三个38SASS，原425map和原生资格/Profile/Engine/val/容量不重做。新局部19Conv仍未构建/数值资格，无候选；收到已启动只读本study会话/measurement，不重启旧入口。下方随后封存为历史。

**10-30新增优化过程全景图，仅记录整理，无新GPU或优化实验。** 入口docs/reports/optimization-process-map-2026-10-30.md，含34步五阶段的SVG/PNG、可缩放拖动点击查看出处的viewer与data.json。基于现有五主文档/Kernel报告和各study结果，标明采用/否决/预算停止/当前待补证据、历史C2与当前C1；不拼接不同轮次FPS。当前快照s2d_l5为C1参照，model4仍缺3目标报告，后续以实际CURRENT_PHASE为准。没有重启或修改任何实验入口。

**10-30用户已确认model.4证据与预算，离线分析与取证入口资格完成，待交互sudo，不再确认方案。** 新study outputs/modelopt_m4_20261030_v1。原16Conv/38层/12RF(4HalfCopy/4DQ/4Q)/4NoOp0/34Kernel与当前28c610两完整Inspector及425map对齐。固定范围19Conv(m2cv2+m3+m4全部16+m5)且保留原m13Half→Resize14→Concat15Q；双输入a/b、双输出down/neck。m4Q/Concat15Q相同原scale.09802246，Inspector视图命名不能当真实指针/stride证明。原图节点/初始化byteexact、无新增QDQ；新局部19Conv尚未构建/数值/Tactic资格，不要混称现有完整Inspector一致性为新局部通过。

copy-only在同份完整Profile已计层集合的零copy理想账本只有3.8447%，先筛出，不降低5%/四配对线。源30Q/30DQ含16组权重已融合，不等于30运行期转换；无直接重复同input/scale/zero的QDQ或直接DQ→Q。4残差不同scale/Half舍入保持，原16Conv原生I8输入/权重格式不等于实际TC利用率。C96连续CHW32/无padding提供一体后处理假设，但可能新增Concat物化/stride成本、native数学未核准，当前不选候选、不直接移植旧C48/Concat/失败Tactic。

唯一入口 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_m4_20261030_v1/run_evidence.sh，预计3–8分钟，仅copy96/action44、SiLUAdd96/action45、cv2/action71各38指标/完整CSV SASS，复用425map/原生调用器/真实B4/输出hash，不重采map/Profile/Engine/val/容量/原生资格。现有caller每次>=50批/>=2RAW秒预热后1正式2016000B out；精确NVTX/函数，Myelin域别名明确，copy过滤避免斜线层级歧义，3filter在425map各唯一，3实际/bin/true CLI无Kernel接受。首真实payload/输出/资源不合格停余下，不强制IMMA非零。Ncu资源为独立整进程100ms含warm/replay，wrapperRSS不是Runtime，无直接DRAM/高效率声称。

16工具检查(真实host/TTY网络桩/图19节点权重恢复/错层函数域/单批命令)/21caller/81最终真实资产通过。来源字段语义澄清后最终资产再查，未重复CLI/GPU。sudo-n=1明确需要密码，无evidence_measurement。收到已启动只读本study evidence_session.log/evidence_measurement，不得启动任何旧study/原生/修复入口。日志自动取回与三方审计；数据足够才最多一个独立候选，原19Conv>=5%且四配对全快后fullBuilder5/548val原逐类/C1 RAW尾延迟RSS温功频率/C2容量。

preparation/ANALYSIS/OPPORTUNITY_LEDGER/SOURCE_MAP_AUDIT/公开modelopt-model4-evidence-preparation、五主/双报告/传播/索引维护；原21参数预算/1989P3/27core保持，资格随后封存。原s2d C1、640/ModelOpt/精度及四路720p15/60检测/72容量/E2E零丢帧1h24h未验收，85/921/兼容/sanitizerOPEN。下方待model.4确认均历史。

**10-30参数预算终态封存最终回读通过：21文件/1公开JSON，RESULT_FROZEN、FINAL_INTEGRITY与RESULT_POST_EXIT_CHECK pass。** writer内全量核对原1989/8公开/14源，writer退出后独立回读新21/1、12关键父源、下一提案来源与27core；参数shared装入分支停止，不新实现/编译/GPU，保留s2d_l5 C1。无待认证/采集，本批全部旧入口仍不可重跑。下一model.4原16Conv/38实际层/12RF/既有425map中34相关Kernel的图布局研究仅提案，尚未启动新study/候选/GPU，等待新大步确认。下方随后封存为历史。

**10-30参数预算本轮已停止实施，下一仅提案当前s2d model.4完整16Conv图/布局/指令研究。** outputs/modelopt_p3_param_20261030_v1/NEXT_POSITION_EVIDENCE/NEXT_STEP_PROPOSAL/NEXT_DEEP_OPTIMIZATION绑定原图c350与当前完整Inspector/Profile及425map；先原范围/格式/QDQ/融合和必要工作账本，缺指标才补采，最多有依据一机制，不套旧C48/Concat/失败Tactic。当前尚未下一study/新候选/GPU，按新大步要求等待确认。原16Conv不是module_group显示15：cv1因引用model3 DQ元数据归到跨模块组，已按原图/Inspector补回，38实际条目/16Conv/12RF；首次CPU断言15的脚本与失败已保留，无GPU。五主/双报告/传播/索引链接维护；当前参数预算结论不变，终态随后封存。

**10-30用户确认的参数复用预算已完成：停止该分支，不实现/编译/启动GPU。** 新study outputs/modelopt_p3_param_20261030_v1；budget.md/BUDGET/DECISION为当前。前一1989/8公开/14源与27core全量SHA保持，旧全部入口不重跑。参数请求预算98.44%减少成立，但load仅占2.617% warp指令，标量LDS替换保留614400 load并至少新增19200 staging指令，理想shared读wavefront增加43.23%。新增256Bshared不是主要限制；REG allocated40→48的情景可使6→5CTA，实际新资源未知因为没编译。

仅旧候选同一NCU上下文issue模型，无新增测试：scalar/wide/free-deletion场景假设剩余工作满issue且忽略新依赖；独立Profile约需目标降33.64%才过完整10Conv5%是另一测量上下文，不能相减/混绝对时间或称数学证明不可能，stall分母也不是walltime。缺足够保守晋级余量证据触发用户同意的stop条件，不伪造新性能失败/精度变化。无SSH/sudo/Engine/val/Profile/NCU/新Kernel源码，当前保留s2d_l5 C1，四路720p15/60检测/72容量和E2E零丢帧1h24h及原精度/640/ModelOpt不变，85/921/兼容/sanitizerOPEN。

五主/双报告/传播/保留索引与公开parameter-budget JSON维护；新终态随后封存回读。下一应转回较大成本范围的实际指令/图布局机制，不继续这个慢Plugin的参数微调。新大步先说明范围产物正确结果等确认；尚未启动新GPU。下方参数待确认或应继续实现为历史。

**10-30 P3融合本轮终态封存最终回读通过：1989文件/8公开JSON/14公开源，RESULT_FROZEN、FINAL_INTEGRITY、RESULT_POST_EXIT_CHECK全部pass。** writer退出后独立全量SHA回读，1154/14repair/103/39/134local终态/87诊断资格/121local和136hardware、27core均保持；板端终态87资产通过且无活动GPU。候选不采用，s2d_l5 C1保留；无待认证/补采，本批所有入口禁止重启。下一参数复用仅提案，尚无新源码/库/Engine/GPU，先预算并按新大步要求等确认。下方随后封存为历史。

**10-30 P3 DW＋SiLU本轮全部结束，负结果不采用；所有本批入口禁止重启。** 原8C1/2Profile与新候选map/38SASS全12子采集退出0，121local/136hardware raw分别三方summary byteexact；新17Kernel、14单批重放、38指标、656SASS闭合，板端无活动GPU，无待认证/补采。原生数值通过但正式四配对全慢，原≥5%线失败，不完整YOLO构建/548val，保留s2d_l5/28c610。LOCAL_RESULT_FROZEN134/诊断QUALIFICATION87和1154/14repair/103/39/30map/238target/27core保持；RESULT_CLOSED及candidate_hardware_result.md为当前，旧冻结硬件pending是历史不改写。

实际L1读652320request/2961792sector与SASS/逐warp地址预测全相等；参数占614400request/78643200sectorB（94.19%请求/82.98%读sector）。L2流量下降与L1/整数工作增加同时成立，非直接DRAM或饱和证明。实际40REG/local0/staticshared3488+driver1024、6CTA、activewarp97.16%，math25.03/barrier12.56等分母不能当时间比例。重要ISA修正：候选实际16静态IDP.4A.S8.S8，另IMAD/PRMT/SHF；旧scalarIMAD简写不准确，不以全失DP4A归因。动态warp23.48M/intthread341.29M，历史原生不同完整Engine/夹具仅机制工作比较，不拼同轮NCU时间/唯一stall原因。全部时间与25W/id1/100ms整进程资源及wrapperRSS作用域在新报告/public融合硬件JSON，正式资源在local_result。

下一仅提案参数复用单因素，NEXT_POSITION_EVIDENCE/NEXT_STEP_PROPOSAL/NEXT_DEEP_OPTIMIZATION：保持数学/原生Half/权重尺度/tile8x8C32/grid4800/block256/cache/barrier，先预算新增256Bshared和LDS/REG，支持才一项scale/bias每CTA一次共享装入。没有新源码/库/Engine/GPU；不自动继续，按新大步要求先说明产物正确结果等确认。原生完整10Conv≥5%且四配对全快后才fullBuilder5/548val原逐类/C1 RAW尾延迟RSS温功频率/C2容量；只比慢Plugin快不算通过，预算或净收益失败停分支不扫参数。条件Profile预算约需目标降三分之一，并非实测预测；资源附NEXT_POSITION_EVIDENCE。

五主/双报告/传播/保留索引已维护。原ModelOpt/640/精度和四路720p15/60检测/72容量及E2E零丢帧1h24h仍未验收；85/921/兼容/sanitizerOPEN。终态随后封存回读；下方运行中/待认证/硬件待补均历史。

**10-30用户已启动失败融合候选硬件两报告，禁止重复任何入口。** counter_candidate_v1/measurement/map_candidate已退出0并通过payload，candidate_hardware实际ncu876993/check_p3 877071运行中，原完整10Conv8轮/2Profile不重跑。只读本子study counter_session.log/measurement，结束后取回三方审计与地址/指令/资源分析。87诊断资格/134局部结果及原1154/14/103/39/27core保持；无候选采用/全模型构建val。下方待认证为历史。

**10-30局部负结果与失败候选诊断资格终态回读通过。** LOCAL_RESULT_FROZEN/POST_EXIT_CHECK：134文件/1公开结果；counter_candidate_v1 COUNTERS_QUALIFICATION_FROZEN/POST_EXIT_CHECK：87文件/1公开结果/2新源。writer退出后独立全量SHA回读pass，原1154/14repair/103/39/30map/238target/121local和27core保持。当前只待已准备的counter_candidate_v1/run_counters.sh交互sudo，86实际资产/14工具/22caller通过，无measurement。只失败候选map+38SASS，不重跑任何原入口；收到已启动先只读新counter_session/measurement。下方随后封存为历史。

**10-30 P3 DW+SiLU融合局部正式负结果已闭合；保留s2d_l5，禁止重跑旧入口。** 原8C1/2独立Profile全退出0，121raw三方summary byteexact；原数值通过，四配对全慢，原≥5%线失败，不采用、不构建完整YOLO/548val。local_result.md和公开local-performance包含全部同轮时间/温功频率/RSS/HWM及独立Profile作用域；其余9Conv实际实现保持，RF3→3/NoOp4→3不当复制。原1154资格、14repair、103/39和27core保持。下方用户已启动/待局部采集均历史。

当前仅待失败候选硬件原因两报告认证：counter_candidate_v1/run_counters.sh。唯一候选Kernel不改，不扩参数，不重采原生参考/8轮/Profile/构建/数值。真实单批caller已通过（原完整10Conv，>=50批/>=2RAW秒预热，仅1正式，三出口8140800B同SHA），新ncu_plan.json真实存在；14工具/22caller/86真实资产通过，sudo-n=1要求密码，无measurement。只补候选bounded map(<64)+精确融合目标38/SASS(import on)，首payload/输出/资源失败停止，日志自动取回。SASS/CPU地址预测发现16处scale/bias标量读取潜在额外L1工作，STATIC_COST_LEDGER明确不是动态证明。历史原生NCU完整Engine/夹具不同，不拼同轮速度。准备preparation.md及public candidate-counter-preparation；五主/双报告/传播/保留索引维护。

收到已启动先只读本子study counter_session.log/measurement，不启动原run_local/repaired/native/旧NCU。只两报告成功后取回三方独立审计并完成原因；不自动新变体/完整模型。C1主、原精度/640/ModelOpt及四路720p15/60/72和E2E零丢帧1h24h保持，85/921/兼容/sanitizerOPEN。正式结果及新诊断资格随后分别封存，CURRENT_PHASE为当前。

**10-30用户已启动修复后的P3融合局部正式采集，禁止重复任何入口。** 实际01_reference/02_packed退出0，正在03_packed/trtexec868014；本轮8C1/2独立Profile尚未闭合。只读local_fusion_v1/local_session.log/local_measurement，结束后取回并三方审计。1154资格/14修复文件/原103和39与27core保持；当前无正式收益或采用结论，下方待启动为历史。

**10-30主机launcher修复终态回读通过：14修复文件/2追加源/1公开JSON，REPAIR_FROZEN与POST_EXIT_CHECK pass。** 原1154资格、27core保持；8总回归=2真实host检查+6TTY桩用例（修复seal的TTY_stub_tests旧字段8为总suite标签，以POST_EXIT_CHECK作用域细分为准），真实板端110通过。当前唯一待run_local_repaired.sh交互sudo，原失败run_local不得运行；无GPU采集/无local_measurement。收到已启动先只读local_session/measurement，不重启native/NCU/原生构建。

**10-30 P3局部测速host launcher引用错误已修复，待新入口交互sudo；原采集尚未启动。** 用户两次原run_local在主机prelude读ncu_plan.json失败，发生在SSH前；板端实测无local_measurement/local_session/活动GPU。先前110板端预检未执行host prelude，是本次漏检来源。原run_local及1154资格/原2JSON/4源/27core全部回读保持，不覆盖旧冻结文件。

唯一新入口 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_p3_dw_20261030_v1/local_fusion_v1/run_local_repaired.sh。新读measurement_identity并交叉local_plan.identity/七库及8+2协议，原LOCAL_READY及追加LAUNCHER_REPAIR_READY SHA检查，真实--preflight-only无SSH/sudo/采集已通过。8修复回归含原错误真实复现、真实host前置、完整TTY桩启动→取回→审计、错输入/SSH/取回/审计失败与未知参数；桩非真实GPU网络。真实板端110检查另通过，sudo-n仍需密码；只尚未启动8完整原10Conv C1/2独立Profile，不重做Engine/数值/val/旧NCU。收到已启动只读local_fusion_v1/local_session.log/local_measurement，不能重启任何原失败/native入口。原5%四配对/原精度及四路目标不变，无新性能结论。

修复记录local_fusion_v1/launcher_repair_v1/repair.md和public modelopt-p3-dw-local-launcher-repair-2026-10-30.json，五主/双报告/传播/记录索引已维护。修复资格随后封存回读，下方要求旧run_local为历史。

**10-30用户已恢复共享SSH，真实只读核对确认local_fusion_v1尚无local_measurement/local_session，也无活动GPU。** 恢复后的实际入口预检110资产再次通过，无推理/无新构建/val/NCU，原资格保持；工具sudo-n明确要求密码。当前唯一待既有local_fusion_v1/run_local.sh交互sudo；只8完整原10Conv C1/2独立Profile，原门槛不变。收到已启动先只读本子study状态，旧全部入口禁止重启。下方待SSH为历史。

**10-30用户继续推进；最新实际SSH探测认证失败，先待恢复连接再只读核对板端状态，禁止盲重启测速。** logs/continue_local_probe.stderr返回Permission denied，尚不能断言板端local_measurement是否存在；本地未取回新local结果。1154局部资格/2JSON/4源及27core已独立回读保持。已请求原共享socket重新建立，收到连接已建先读local_fusion_v1/local_session.log、local_measurement和进程；有结果直接审计，有活动采集只观察。若仍未启动才检查本次sudo并安排既有run_local认证，无新方案确认/构建/val/NCU。下方待局部sudo为连接失效前历史。

**10-30 P3单一融合候选局部正式采集前封存最终回读通过：1154文件/2公开JSON/4新源，LOCAL_QUALIFICATION_FROZEN与LOCAL_QUALIFICATION_POST_EXIT_CHECK pass。** writer退出后独立全量回读，原103/39资格、30map/238target及27core保持。当前唯一待local_fusion_v1/run_local.sh交互sudo；16工具/110实际资产通过，无local_measurement。只8完整10Conv C1/2独立Profile，无新NCU/完整模型/val。所有native/原补采/构建入口禁止重启，收到已启动只读本子study local_session.log/local_measurement。下方随后封存为历史。

**10-30 P3原生证据已闭合；唯一DW+SiLU融合候选原生/完整10Conv资格通过，待局部C1正式sudo，不再确认方案。** 原425映射30raw及新3目标238raw/114指标/39replay三方summary byteexact，主/helper/SiLU退出0。主核DP4A、IMMA/HMMA0；SiLU HMMA族76800对应两条零寄存器/立即数HFMA2.MMA常量构造，不当有效矩阵MAC。全部独立时间与25W/id1/100ms整进程温功频率min mean max/wrapper RSS scope在hardware_result.md/public硬件JSON，不能拼Profile/formal时间或声称DRAM饱和/高效率。host包装漏logs目录已补，仅取回/补审计，无GPU重做。

唯一fusion_candidate_v1：shared8x8×32/halo10x10/block256、每thread8out，输入I8 HWC16、输出Half HWC8，保留原DW Half round与实际FP32分段SiLU。实际原生weightsQ导出84cbd1…，主机Half除法与Fp32有37分歧，未猜值；全部65kHalf位型/9830400元素含非有限位型全bitwise，生成/极值/历史prefix图像来源rawHalf+SiLU各9830400元素全bitwise。新生产库054086…和数值原型完整656条128bit SASS编码相同，40REG/3488Bshared/零spill，context常量设备6528B；原生产rawptrnull不写debug中间值。源码tools/p3_dw/fused_dw_silu.cu/fused_plugin.cu；原27core/六库/Engine28c610不改。尚无候选动态NCU，静态资源不当高效率。

生产原生资格已完成，所有native_oracles/check_candidate/native_plugin/resume_native_plugin入口禁止重启。plugin_qualified/COMPLETE passed：原完整10Conv参考用已有实测两key修正校准当前full model17/回归末Conv，不是优化收益；参考10Conv Tactic/shape/format全匹配当前，候选除目标外9Conv/其他kgen保持。生成/真实cls11/reg4/neck三出口byteexact，429cache原值保持/新增6key，原图只3节点→1Plugin，全部初始化值及其他节点byteexact。完整YOLO Engine/val未做，无新APFPS或采用。真实夹具历史同模型prefix+当前真实输入，不承诺当前完整Engine内部位型。CPU raw出口/空白cuobjdump解析失败完整保留，修复后仅继续未做工作，无旧GPU重采。

local_fusion_v1新正式scope：16测试/16caller/110真实资产入口通过，logs目录可写已查，sudo-n明确需密码，无local_measurement。唯一 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_p3_dw_20261030_v1/local_fusion_v1/run_local.sh，预计3–5分钟，仅原完整10Conv C1八轮/两独立Profile，无新NCU/完整模型构建/val。收到已启动只读本子study local_session.log/local_measurement，结束取回三方RAW审计；所有原entry/counter/native禁止重启。完整原邻域均值≥5%四配对全快后才fullBuilder5/548val原逐类/C1 RAW尾延迟RSS温功频率/C2容量，不缩范围降线。当前52级参照仍在，四路720p H264各15/60检测/72容量及E2E零丢帧1h24h、85/921/兼容/sanitizer开放保持。

hardware_analysis/hardware_result/fusion_preparation及public modelopt-p3-dw-hardware、fusion-preparation-2026-10-30.json，五主/双报告/传播/记录索引已维护。原103/39/30/238与core保持，完整局部资格随后封存回读。下方运行中/待原生补采为历史。

**10-30用户已启动P3修复唯一补采，禁止重复任何入口。** 实际ncu846460/check_p3_dw846729正在native_depthwise_main；helper和SiLU随后依首payload守卫采集。只读counter_resume_v1/evidence_session.log及evidence_measurement，结束后取回独立审计，原425map/103资格/39修复资格保持。无新候选或采用结论，下方待交互认证为历史。

**10-30 P3修复补采入口封存最终回读通过：39文件/1公开JSON/2新源，RESUME_QUALIFICATION_FROZEN及QUALIFICATION_POST_EXIT_CHECK pass。** writer退出后独立回读，原103资格/30映射raw/27core保持。当前唯一待counter_resume_v1/run_evidence.sh交互sudo，180真实资产/10修复回归通过，无新measurement。只补DW main/helper/SiLU三份38SASS，复用425映射；原入口/原生/所有旧采集禁止重启。下方随后封存为历史。

**10-30 P3初始入口已结束：425单批实际映射成功，严格目标绑定失败，两份硬件目标未启动；禁止重启原入口。** 实际DW一层有helper/main两Kernel(action286/287)，SiLU actualPWN(Sigmoid,Mul)位于TensorRT域，而myl312_0位于myelin-exec域(action288)，原一层一Kernel/同名假设错误。原30raw独立manifest/报告/命令/重放/资源/25W/资产策略审计通过，evidence_failed_qualified和原板端evidence_measurement保持，旧103资格未改。

独立counter_resume_v1只补DW main/helper/SiLU三份38指标SASS，不重采425map/Profile/Engine/val/容量。精确层+函数+SiLU额外Myelin域校验，先主核实际payload通过才继续；Silu使用实际myelin-exec@精确range/，实际CLI接受，动态匹配仍需实际报告。10项修复回归/20caller/180真实资产预检通过，sudo-n=1明确需要密码，暂无新measurement。唯一 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_p3_dw_20261030_v1/counter_resume_v1/run_evidence.sh；预计3–8分钟，日志自动取回。收到已启动只读本子study evidence_session.log/evidence_measurement，不重启原run_evidence/native/所有旧入口。修复源为tools/modelopt_p3_dw_resume.py，原冻结工具不改。

新公开modelopt-p3-dw-mapping-2026-10-30.json/repair.md/五主文档/双报告/传播/记录索引维护；当前仍无候选、动态38SASS、新APFPS/采用/高效率结论，C1主、原完整10Conv≥5%四配对/548val原逐类与四路720p15/60/72/E2E目标不变。修复资格随后封存回读，下方原入口运行中为历史。

**10-30用户已启动P3原生证据唯一入口，禁止重启run_evidence/native/所有旧入口。** 实际ncu839996/check_p3_dw840004正在map_reference；本轮三报告未闭合，DW/SiLU指标随后顺序采集。只读study evidence_session.log/evidence_measurement，结束后取回并独立raw/replay/SASS/资源审计。103资格/119资产和原27core保持；尚无候选或新性能结论，下方待认证为历史。

**10-30 P3原生取证采集前封存最终回读通过：103文件/1公开JSON/4新源，EVIDENCE_QUALIFICATION_FROZEN及QUALIFICATION_POST_EXIT_CHECK pass。** writer退出后独立全量回读，当前父448终态/3077完整质量和27core保持。当前唯一待本轮run_evidence.sh交互sudo；无evidence_measurement/新NCU，原生资格禁止重启。收到已启动只读本study evidence_session.log/evidence_measurement；只补全图单批map及DW/SiLU各38SASS，原Profile/Engine/val/容量不重做。下方“随后封存”为历史。

**10-30用户已确认Detect P3 DW/独立FP16 SiLU研究，本轮已推进至原生取证入口资格完成，待交互sudo；不再确认方案。** study outputs/modelopt_p3_dw_20261030_v1，当前参照s2d_l5/28c610，C1主C2容量，旧全部入口禁止重启。原完整10Conv提取图与旧P3布局图byteexact cd5533…；保留model16生产者/P3两支/model17另一消费者到原model18ConcatQ，不缩范围。原I8 HWC16→group384 DW Half HWC16→NoOp HWC2→独立SiLU→NoOp HWC8→原生Half PW；两NoOp不当copy节省。流量预算39,321,600B/B4非实测DRAM，ONNX Half不证明融合每primitive Half舍入，DW是否IMMA/访存主导未知。

新私有full checker 2d6c10…，外部FP32 images[4,3,640,640]/output0[4,15,8400]，两真实B4和>=50批/>=2RAW秒预热后单批输出均与当前原RAW smoke留存byteexact。原27core/RAW7bf4/当前6库不改，无新Engine/548val/容量/Profile。完整Profile仅作层集合预算，所有时间和完整25W id1/100ms/温功频率RSS作用域在preparation.md/WORK_LEDGER，禁止拿预算当收益。

15工具/19caller/真实119资产预检通过，actual_entry_probe sudo=1明确需要密码，当前无evidence_measurement/新NCU。唯一入口 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_p3_dw_20261030_v1/run_evidence.sh，预计3–8分钟，只补全图限定单批map和原生DW/SiLU各38指标/SASS三报告；map上限1024到上限拒绝，精确层+实际函数，首payload不合格停第二。复用实际inventory/现有监控API重放工具，SASS允许无IMMA且已真实copy回归，三launcher实际CPU环境argv回归通过。日志自动取回，收到已启动只读本study evidence_session.log/evidence_measurement状态，禁止重启native_reference/run_evidence或任何旧实验。准备初次CPU context键名假设失败保留，已修复且未启动NCU。

后续证据/预算支持才最多一新机制；原生数值/相邻实现保持、完整原10Conv>=5%且四配对全快后才完整Builder5/548val原逐类/C1 RAW尾延迟RSS温功频率/C2容量；证据不足保留负结果，不缩范围降线。无候选/新APFPS/采用/高效率结论，四路720p H264各15FPS/60检测/72容量及E2E零丢帧1h24h、85/921/兼容/sanitizer开放保持。五主文档/双报告/传播/记录索引及公开modelopt-p3-dw-preparation-2026-10-30.json已维护。下一资格封存回读；下方P3仅提案未确认均历史。

**10-30 phase2本轮终态封存最终回读通过：448文件/6公开JSON/8新源码，RESULT_FROZEN、FINAL_INTEGRITY、RESULT_POST_EXIT_CHECK pass。** writer退出后独立完整回读，3077完整质量/654原资格/121local及273formal/107hardware三方审计、27core保持，板端最终180资产通过且无活动GPU。当前C1参照s2d_l5/28c610，SELECTED_REFERENCE为新step入口；原selected_parent.json仍是本study初始copy4控制50a03历史，不得覆盖。无待认证/续采，本批全部入口禁止重启。下一Detect P3仅提案，未新study/GPU，先说明产物正确结果等用户确认。下方“随后封存”为历史。

**10-30 phase2本轮全部结束，C1采用s2d_l5新研究参照；所有本批入口禁止重启。** study outputs/modelopt_conv0_20261029_v1。原16轮B4/C1C2/2独立Profile+新候选map/38SASS共20子采集全部exit0；273formal/107hardware raw各板端/wrapper/独立主机三方summary byteexact，6400批/25600图，RAW物理失败0/Event错误0/次MONOTONIC观察0。3077/3JSON/8源完整质量资格、654原资格/121local、原27core保持。无待GPU/认证/补采，run_current/run_local/native/val/参考取证与所有修复入口不可重启。

选定新Engine28c61090fec243982b9f056ad8b6ed00a5da473b9695d83d9472fd6fed5ec787，图c3503318…，SELECTED_REFERENCE.json及public modelopt-conv0-s2d-selected-reference-2026-10-30.json；当前同序六库/RAW7bf4不改，旧copy4_l5/50a03图f3b57保留，部署未替换。C1原采用线通过（聚合容量/四配对、RAW GPU P95P99不退化、精度和完整资源），C2也通过但只容量对照。全部FPS/Mean/P95P99及CPU/GPU温度/板W min mean max/频率/RSS/HWM/25W id1 100ms正式保守内部窗口在full_result.md/public modelopt-conv0-s2d-performance-2026-10-30.json，不能单摘拼接不同formal/Profile/NCU。原85/921、兼容警告、Sanitizer不可用仍开放，不宣称高效率/极限/显著性/长期稳定或无节流。

548val候选AP28.0735620138%、AP5048.0736200131%，对原FP16b1/b4全部0.5/1/2pp线通过；对当前copy4 AP下降0.047316529pp明确为精度代价。原有用96.9864192GMAC、INT8/FP16 90.583635%/9.131294%及未知.285071%保持，新增dense零206438400MAC/image扣除。完整13计算Tactic变化(目标1/邻域内另1/外11)保留，实际context Profile/完整RF和所有模块成本在full_analysis_review；不是全Tactic锁定，不能唯一归因整体收益或AP差值。

硬件actualIMMA4096000→1638400，矩阵MAC16777216000→6710886400/B4、减少60%；REG240/动态shared65536+driver1024/静态0、2CTA、grid3200/block128/local0保持。新6984/旧6664 SASS、静态IMMA都64而dynamic改变；新37map/14replay/38指标闭合。L1/L2读取工作下降，输出39321600B保持；历史参考非同轮formal，每份NCU时间带各自整进程资源，wrapper RSS不是Runtime，不能把矩阵减少当60%速度或直接DRAM减少。full firstConv Tactic函数名/shape匹配局部，但没有完整Engine CUDA mapping；新packing无动态NCU。硬件public与hardware_result.md已闭合，原shell失败等全部保留。

最终四路720p H264各15FPS/60检测/72优秀容量与E2E零丢帧1h24h未验收；当前C1到60/72还需提升14.610022%/37.532026%。五主文档、整模型/Kernel双报告、传播报告与记录索引均维护。RESULT_FROZEN/FINAL_INTEGRITY随后封存回读，当前结果已闭合。

下一仅提案Detect P3首个depthwise(group384,3x3,s1)→独立FP16 SiLU→原生FP16 PW，NEXT_POSITION_EVIDENCE/NEXT_STEP_PROPOSAL/NEXT_DEEP_OPTIMIZATION.md已按当前28c610实际context+ONNX与同次Profile资源绑定。中间两“重排”是NoOp零计账，不当可删copy；原生DW未带SWISH而SiLU独立的具体实现原因/FP16舍入/实际CUDA ISA尚缺，先完整成本与数值预算，再最多一个有依据机制。保持YOLO26x/640/B4/原ModelOpt权重尺度敏感FP16/Builder5、C1主C2容量、预先固定完整生产者消费者原范围>=5%四配对后才全val/fullC1；预算不足就停，不缩范围或降线。不能假定DW是Tensor Core或bandwidth bound，不移植旧C48残差Plugin，不重复旧m3/m5/64KiB/Concat。尚无下一study/源码候选/Engine/GPU，按新大步先说明产物正确结果并等用户确认。下方运行中/待认证均历史。

**10-30用户已启动唯一run_current，候选硬件两报告已闭合，完整正式对照正在运行；禁止重复任何入口。** 新counter_retry_20261030_v1/s2d_counter_measurement全退出0，107raw/37映射/1目标/14单批重放/38指标/6984SASS，板端与主机独立summary逐字节一致；wrapper第三方待整个入口结束后自动补。实际IMMA4096000→1638400、HMMA0，矩阵MAC16777216000→6710886400、减少60%；原有用1061683200/B4保持。REG240/alloc240、动态shared65536+driver1024/静态0、2CTA限制、grid3200/block128保持，local0。静态IMMA两版64条而dynamic次数改变，不能拿SASS条数代执行量；新SASS6984 vs旧6664。L1读216023168→101417088、L2读169666496→66771712，输出写39321600B保持；无直接DRAM/perPC/packing动态NCU/高效率结论。hardware_analysis.json/hardware_result.md独立时间各带整进程资源，旧参考非同轮formal，不能拼时延。

实际完整formal已到11_copy4_l5_c2（01–10退出0），原16轮+2Profile尚未闭合；observer只用observe_current_board.py。3077/3JSON/8源/27core回读保持，原3077snapshots不改。只读观察counter_retry/session.log和full_model/combined_formal_session.log/measurement，结束后取回full_raw_qualified、三方审计、analyze_full_formal.py，再决定C1采用/C2容量；目前无采用或正式收益结论。新full分析器已按原完整18Conv边界适配，等待数据不可提前运行；矩阵60%不当整层/整模型60%速度。copy4仍保留，四路720p15/60/72及原E2E零丢帧1h24h、85/921/兼容/sanitizer开放项保持。下方待run_current是历史。

**10-30完整质量/执行入口终态封存回读通过：3077文件/3公开JSON/8新源码，FULL_QUALITY_FROZEN、FULL_QUALITY_INTEGRITY及FULL_QUALITY_POST_EXIT_CHECK pass。** 封存writer退出后独立全量回读，654原资格/121local/27core保持，74正式/136修复真实资产通过。当前唯一待run_current.sh交互sudo，未启动任何完整formal或新retry；下方“随后封存”为历史。收到“已启动”使用新observe_current_board.py只读检查counter_retry_20261030_v1/session.log、其s2d_counter_measurement和full_model/combined_formal_session.log/measurement；旧observe_s2d_board只会看到已结束局部/失败旧counter，不能用它判断新入口。禁止重启run_current或任何旧native/local/val/参考取证入口。

**10-30 phase2完整Builder5/两版548val/C1C2 smoke与主机评分全部完成，原精度线通过；只待新run_current终端sudo，禁止任何已完成入口重启。** study outputs/modelopt_conv0_20261029_v1。新Engine28c61090fec243982b9f056ad8b6ed00a5da473b9695d83d9472fd6fed5ec787，图c3503318…；控制50a03/图f3b57、RAW7bf4/27core保持，同序六库。候选AP28.0735620138%、AP5048.0736200131%，相对copy4 AP-0.047316529pp，但对原FP16b1/b4全部0.5/1/2pp线通过；原控制当前548raw/metadata复现留存SHA，候选不完全一致。原有用96.9864192GMAC和INT8/FP16份额90.583635%/9.131294%保持，未知.285071%；新增206438400dense零MAC/image扣除，不算有用份额。旧清理raw不要求存在，只验FULL_QUALITY_FROZEN选定run/manifest/metrics三记录。

完整build3段日志与旧copy4成功构建一致，同一命令；native_full worker814460和全部6质量导出已结束，禁止重复launch_full/native/val。完整build Inspector RF117→116、CaskConv158→159/NoOp56→57/kgen104→105/Plugin8不变，13Tactic改变(目标1、18Conv内另1、块外11)，3既有MatMul歧义；buildHalf不当physical，待两完整Profile。不能唯一归因AP或整体性能。评分ORT telemetry持久化警告保留，不改环境。

原121local三方审计/654资格/公开准备/6源与27core保持。旧s2d_counter_measurement map因生成器替换PRELOAD误改LD_PRELOAD变量名，在目标CUDA进程前失败；原坏脚本及raw保持。新counter_retry_20261030_v1已独立实际shell回归3例+计划/3变异，136项板端真实入口预检通过。正式完整modelopt_conv0_s2d_study/9保护测试/43输入/46host/74真实资产通过；无完整measurement和新retry measurement，实际sudo-n仍需密码。

唯一下一入口bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv0_20261029_v1/run_current.sh，预计12–20分钟，单次交互sudo：先补候选map/38SASS2报告，失败停；后原copy4/phase2 B4C1C2共16轮/2Profile。不重做构建/548val/原8C1/2Profile/旧参考硬件/query。日志自动取回full_pull及counter_retry_20261030_v1/pulled，host各独立审计。收到已启动只读新retry/session.log和full_model/combined_formal_session.log/measurement，禁止重启run_local/run_evidence/fullnative和本新入口。C1主容量四配对/RAW GPU P95P99 RSS温功频率，C2容量单列，原RAW.01ms与资源/精度线保持。无新完整性能/采用，copy4保留。

full_quality.md及新public modelopt-conv0-s2d-native-quality-2026-10-30.json完整记录；五主文档/双报告/传播已维护。full publication初次收尾误对mutable CURRENT_PHASE使用只写新文件守卫，已保留source/error，immutable JSON/report正确，独立只补progress，不重复评分/GPU。FULL_QUALITY_FROZEN随后封存回读，当前不向用户再次确认方案，只需实际sudo认证。原四路720p15/60/72、E2E零丢帧1h24h、85/921/兼容/sanitizer开放项保持。下方构建/val运行中为历史。

**10-30用户已启动phase2，本轮原8C1/2Profile局部全部通过并独立审计；唯一完整构建正在运行，禁止重启所有入口。** study outputs/modelopt_conv0_20261029_v1。121local raw三方summary byteexact、原≥5%及四配对线通过，local_result.md/public modelopt-conv0-s2d-local-performance-2026-10-30.json/LOCAL_RESULT_FROZEN已闭合，654原资格/公开准备/6源/27core保持。任何正式/Profile数值只连同本轮温功频率/RSS窗口引用。

full_model worker814460，实际build11输入预检通过，唯一trtexec814465按原Builder5开始；只读observe_full_board.py，完成自动两版548val及C1C2smoke。新完整图c3503318…精确复现局部phase2，父50a03/f3b57/RAW7bf4保持，不改旧Engine；新dense零MAC不算有用INT8，native_budget用原semantic表。暂无新完整AP/FPS/采用，copy4_l5仍保留。

原s2d_counter_measurement首map在shell export即退出1，未启动GPU：prepare_s2d_plans.py的.replace('PRELOAD',value)同时破坏LD_PRELOAD变量名。原bad launchers/654资格不改，counter_attempt1_raw完整留存。新counter_retry_20261030_v1独立plan/两launcher/collector只改shell export；实际CPU mock执行原坏脚本拒绝+两份新脚本环境/argv通过，计划及3保护变异通过；尚待完整GPU结束后实际无推理预检与sudo认证。原8计时/2Profile、参考硬件、native/diag不重采。未向用户再次确认方案或提供未预检入口，后续尽量一次认证串行补两硬件报告与已过完整质量时的正式16轮C1主C2容量/2Profile。

full review_full_quality.py已适配原阈值/六库/原有用MAC，旧full548 run/manifest及score只按原FULL_QUALITY_FROZEN选定条目验证，不读已清理raw。full完整Engine/val尚未结束时不可运行review。失败网络首次8:33无GPU日志保留；当前SSH正常。五主文档/局部结果已维护，双报告随后补状态。原85/921/兼容/sanitizer与四路/E2E目标保持。下方待首次run_local或原生仍运行是历史。

**10-29 phase2采集前封存已最终回读通过：654文件/1公开JSON/6新源码，LOCAL_QUALIFICATION_FROZEN与S2D_QUALIFICATION_POST_EXIT_CHECK pass。** 封存writer退出后独立完整回读；原105参考资格、27core及20caller/两入口各130资产保持。实际最终板端无GPU进程、无local_measurement/s2d_counter_measurement，当前唯一待run_local.sh交互sudo。收到“已启动”只读本批s2d_local_session.log/s2d_counter_session.log和两个measurement，不重启旧run_evidence/native/diag或本新入口。下方“随后另行封存”为历史；本步无正式收益/完整AP/采用。

**10-29 model.0唯一phase2候选原生资格/真实采集入口全部通过，待run_local交互sudo；不再确认本步。** study outputs/modelopt_conv0_20261029_v1。参考run_evidence已经全部完成并独立审计83raw/38指标/6664SASS/13replay，禁止重启；s2d_candidate_v1/native_candidate和两个诊断资格均已结束，禁止重启。host native_review独立通过，Engine5a7af3…/lib95d38c…；B1–4量化/padding、生成真实首层/完整18Conv39321600B逐字节一致，其余17Conv/kgen保持。新static27REG/localstackshared0，不称动态效率。

新tools/modelopt_conv0_s2d_local.py与s2d_counters复用原监控/RAW资源/NCU严格API/SASS框架，33工具检查、20caller闭包、70board/79host/32external与两个真实入口各130资产预检通过。原18Conv参考17600d…和新候选同六库，真实FP32输入含packing+model0+model1+完整model2。唯一新入口bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv0_20261029_v1/run_local.sh，仅8C1/2独立Profile/候选一map和一38SASS，约5–10分钟；旧参考报告/37map/query不重采。实际sudo-n明确需密码，交互终端认证；日志自动取回s2d_pulled，wrapper两份独立审计。收到已启动只读s2d_local_session.log/s2d_counter_session.log及两measurement，禁止重复启动。

原105参考采集资格及公开JSON/2源保持；新LOCAL_QUALIFICATION_FROZEN另行封存。单批资格初次误把文件输出当目录，成功参考输出/stdout和失败保留；独立resume只继续未运行候选，新增实际文件/stdout/launcher回归。尚无正式收益/新完整Engine/548val/AP/采用，copy4_l5/C1保持。原18Conv均值>=5%且四配对快后才完整Builder5/548val原逐类/有用MAC扣零/C1 RAW尾延迟RSS温功频率/C2容量。phase2保持外640全部像素、公式尺度和原权重值，不是降采样；新增零MAC不算有用份额，候选实际IMMA仍未测，60%只是条件预测。报告s2d_preparation.md与新public modelopt-conv0-s2d-preparation-2026-10-29.json，五主文档/双报告/传播已维护。清理回执/当前资产保护、四路720p15/60/72与E2E零丢帧1h24h、85/921/兼容/sanitizer开放项保持。下方“native运行中/待参考报告/无候选”为历史。

**10-29 model.0已完成唯一参考报告并选定一个等价phase2候选，正在原生编译/数值验证，不再确认本步。** study outputs/modelopt_conv0_20261029_v1；新s2d_candidate_v1/native_candidate.py后台worker（见native_launch.stdout/native_worker.json），只读进度，禁止重启。参考83raw/一报告38指标6664SASS/13单批replay三方summary byteexact，IMMA4096000→16777216000矩阵MAC，对原有用1061683200约15.80倍，匹配M409600/N128/K320但不是唯一逐PC填零归因。基于真实工作选择phase2重排+稀疏2x2s1等价首层，保持外部640全部像素、尺度/原始权重值/偏置。

新tools/modelopt_conv0_s2d.py和input_pack/input_quantize_s2d.cu：DCR phase-major(00RGB,01RGB,10RGB,11RGB)，中间C12H320W320；原3x3s2pad1映射2x2s1pads[1,1,0,0]，原2592权重逐位重排+2016零槽，其余QDQ/权重/bias保持。原语义MAC不变；新ONNX dense MAC含插入零，不许当有用INT8份额或真实硬件MAC。实际候选IMMA未测；仅有N128K128的预测，不能写收益。量化helper字节相同、block256/gridcap4096规则不改；新PluginName/namespace独立防覆盖旧库。

两组完整39321600 S32数学输出相等（CPU FP64作精确整数GEMM，原生TRT parity仍须后续）；9图/坐标/外部元数据闭包检查通过。初构建预检漏同步study/reused_tools.json，GPU/编译前拦截，两端失败保留；已补三跨目录元数据和builder/checker SHA绑定，真实入口22inputs/32external/27core通过。原105资格及其public准备JSON/2源不可改；新候选独立文件不在旧snapshot内。

Native脚本先编译与SASS/resource(local/stack/shared零)，B1-4 signed/tie量化+DCR+全部padding，再新首层/完整18Conv生成真实，要求其余17Conv实际Tactic/格式保持与原生输出。参考当前model1 Engine/producer/output/input/cache复用不重建；尚无候选Engine/性能/完整AP采用。后续原18Conv C1>=5%四配对后才完整Builder5/548val原逐类/C1 RAW资源尾部/C2容量。历史清理规则遵守，当前/共享研究资产保留；四路目标与85/921/兼容/sanitizer开放项保持。下方仅待参考sudo为历史，参考已全部结束。

**10-29 model.0采集前封存回读通过：105文件/1公开JSON/2源及10个复用引用文件，EVIDENCE_QUALIFICATION_FROZEN/QUALIFICATION_POST_EXIT_CHECK pass。** writer退出后完整回读，18工具/19caller/80真实板端资产与27core保持，无measurement/新GPU；只待新run_evidence.sh交互sudo，一份38指标/SASS，不重采Engine/map/Profile/query。收到已启动先只读本study进程/evidence_session.log/evidence_measurement，禁止重复启动。下方“随后封存”与SSH待恢复均为历史。

**10-29 model.0共享SSH已恢复，缺项取证真实入口80资产通过，当前只待交互sudo，不再确认方案。** study outputs/modelopt_conv0_20261029_v1。18工具检查/19caller/29study42host/launcher及wrapper语法通过，无evidence_measurement/新GPU。初次真实预检因准备器assets字典别名带入launcher而使嵌套参考与文件不一致；原守卫在GPU前拦截，失败两端保留。改独立字典并补真实文件一致性回归，采集器未改。旧742当前model1和原18Conv Engine17600d…/五库/50a03完整参照/37map/Profile/输入复用。

唯一待入口bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv0_20261029_v1/run_evidence.sh，预计2–4分钟，仅一份首层38指标/SASS，不重建/映射/Profile/query或旧实验。实际sudo-n明确需密码，用户终端认证；日志自动取回。收到已启动先只读本study evidence_session.log/evidence_measurement/进程，禁止重复入口；结束后独立审计再判断真实工作与最多一个机制。当前无候选/新速度/AP/采用；采集前封存随后闭合，CURRENT_PHASE当前，STATE初始。原数值/548val逐类/RAW/完整18Conv>=5%四配对与C1主C2容量、四路720p15/60检测/72容量/E2E零丢帧1h24h、85/921/兼容/sanitizer保持。历史清理回执遵守，不回读已声明清理旧张量；当前资产保留。五主文档与双报告/传播已维护。下方SSH待恢复/17检查为历史。

**10-29用户“继续”已确认model.0原生首层卷积研究，C1主评估；当前离线准备完成、待SSH连接认证，不再问方案。** study outputs/modelopt_conv0_20261029_v1。原model1当前742/2JSON/3源及27core完整回读（该目录明确受保留保护）；原18Conv Engine17600d…/五库/50a03完整参照/真实生成输入/37Kernel map/Profile复用，不重建、不重采map/Profile/query。首层3x3s2、逻辑C3→C96/640→320；物理CHW32补零与实际计算关系仅假说，缺本目标IMMA/标量/流量/SASS。

新工具modelopt_conv0_evidence.py仅一报告38指标，layer+exact function双绑定原map、>=50批/2RAW秒预热+1正式批，原监控/API/CSV SASS/逐重放输出核验；17工具检查、19caller、29study/42host绑定/两个Bash语法通过。实际SSH Permission denied(publickey,password)，已向用户请求重建/tmp/jetson-visdrone-modelopt.sock；当前尚未板端stage/实际预检或sudo能力结论，不提供未预检GPU入口。连接恢复后继续暂存和真实入口预检，按实际sudo结果决定直接执行或终端认证。当前无新GPU/候选，CURRENT_PHASE为当前状态。

原始清理62471回执及声明遵守：不重新全量回读旧父RESULT_FROZEN并误报已清理张量，当前model1与新model0必要资产保留。原数值/548val逐类/RAW资源门槛、完整18Conv>=5%及四配对线保持；据实最多一候选，过线才完整Builder5/val/C1尾延迟RSS温功频率/C2容量。四路720p15/60检测/72容量/E2E零丢帧1h24h和85/921/兼容/sanitizer开放项保持。五主文档/双报告/传播已维护。下方model0仅提案/待确认均历史。

**10-29 model.1原生取证终态封存回读通过：742文件/2公开JSON/3源，RESULT_FROZEN/FINAL_INTEGRITY/RESULT_POST_EXIT_CHECK pass。** writer退出后全量回读，273原资格/124raw、85板端资产/原RAW二进制/27core保持；当前无GPU、补采或待认证，本批入口禁止重启。没有候选或新旧优化性能实验；copy4_l5 C1保留。下一model0原生首层Conv仅提案待确认，不重采本轮Profile/37映射、不重复InputPacking。历史原始张量保留按新规则，旧manifest是当时记录。下方“随后闭合”是历史。

**10-29用户已明确要求“删除了吧”，批准清单的本机清理已完成，先前“暂不删除”已被本次指令取代。** 精确按docs/results/outputs-disposable-data-plan-2026-10-29.tsv删除62471个历史bin/npy/缓存，估算释放63.85GiB，实际文件系统可用增加63.83GiB；无跳过/删除错误。139451保留文件无缺失/元数据变化，当前model.1目录完整排除、原模型/Engine/Plugin、数据集、源码/参数/命令/日志/指标/报告/NCU/SASS均保留，未访问或清理Jetson。回执docs/results/outputs-cleanup-2026-10-29/COMPLETE.json及deleted.jsonl；受影响study新增DATA_RETENTION_NOTICE.json。

**后续完整性规则：** 旧FROZEN/READY与旧成功/失败记录不改写，但主动清理的原始数据不再要求存在。不要重新全量回读旧RESULT_FROZEN并把已声明删除报成未知损坏，也不能冒称旧原始逐值重放或重新计分仍可直接完成。只对本次回执精确列出的路径承认历史数据已清理；其他未声明缺失仍报错。新研究先验证当前资产/参考Engine/图/库/源码与留存实验记录，按需再生成输入，原数值/逐类精度/RAW/资源与性能门槛保持。本清单已执行完毕，不自动扩展删除；新清理需新的明确指令。model.1用户已启动的GPU取证按其当前状态只读跟踪，不重启、不改其资格文件。实验记忆入口docs/reports/experiment-records-and-retention-2026-10-29.md。下方未删除/待确认/旧全量数据必须保持等为历史。

**10-29 model.1当前原生取证全部完成：没有支持的单因素候选，未进行优化候选实验，copy4_l5/C1保持。** study outputs/modelopt_conv1_20261029_v1。独立18Conv Profile/37Kernel map/38指标6784SASS共三子采集全退出0，14单批replay，124raw板端/wrapper/独立主机summary byteexact；当前无活动GPU/待认证/补采，本批所有入口禁止重启。273资格/1准备JSON/3源保持，RESULT_FROZEN/FINAL_INTEGRITY随后闭合。

实际MMA4300800/HMMA0=17616076800矩阵MAC，对逻辑16986931200多3.703704%，计数等效K896而非逻辑864；不是逐PC完整padding归因，IDP/FP32等另记。插桩邻域线性尾部预算约0.380290%，目标若其余不变需约46.96%降时才够5%邻域线；这是条件预算非严格时间上界。REG254/allocated256、shared81920/含driver82944、双2CTA限制，local0。L1读335586432/写19660800、L2读296072064；STG64/LDG64/128/LDGSTS128存在，sector/request读15.30写8，不称全读最优或DRAM饱和。Tensor55.73、MIO16.39/wait26.11均不同分母，缺perPC归因，不能相加为可追回时间/断言高效率或极限。原生QDQ/SiLU已融合、无边界RF或整零通道；22原生Tactic表不支持盲切换，不移植失败m3Plugin。

reference_evidence_result.md/reference_analysis及公开modelopt-conv1-reference-evidence-2026-10-29.json保留所有Profile/NCU时间与同次整进程温功频率/RSS和局限；无正式容量/P95P99差值、候选完整Engine/548val/AP/份额或采用。五主文档、双报告/传播与记录索引已维护；原ModelOpt/640/精度RAW和四路720p15/60检测/72容量/E2E零丢帧1h24h、85/921/兼容/sanitizer不可用保持。当前/共享输入继续保留；历史张量按新保留规则，旧全量manifest代表当时验收，不永久要求清理后存在。

**下一仅提案model0首层原生Conv的有用/实际计算、RGB通道与流水线研究，尚未创建study/启动GPU。** 复用本轮18Conv参考、37映射、Profile与生成真实输入、全部身份，缺失目标38/SASS时仅补该项，不重采map/Profile/构建/val。当前同次Profile中m0高于m1而逻辑MAC仅1061683200/B4；不能直接推实际padding/效率。先真实工作与资源账本，再最多一个有依据机制，原数值/完整邻域>=5%四配对后才完整Builder5/548val原逐类/C1 RAW资源尾部/C2容量。不是重新优化InputPacking或16B映射，不做全局搜索；按新大步先说明并等确认。下方待sudo/采集中为历史。

**10-29清理决定：用户选择“暂不删除，保留清单”，不得自动执行清理。** outputs原始数据本次未删除；docs/results/outputs-disposable-data-plan-2026-10-29.tsv及outputs-records-retention-2026-10-29.json、docs/reports/experiment-records-and-retention-2026-10-29.md继续保留。实验记录优先的保留规则仍有效，但删除授权当前为false；须用户新的明确清理指令，届时先重新核对清单和当前工作依赖。下方待确认清理均为历史。

**10-29 model.1采集前资格封存最终回读通过：273文件/1公开JSON/3新源码，EVIDENCE_QUALIFICATION_FROZEN/QUALIFICATION_POST_EXIT_CHECK pass。** writer退出后全量核验，旧地址1116/2/6、父7334/5/5及27core保持；85板端资产/18工具/19caller通过。当前只待新run_evidence.sh交互sudo，采1Profile+map+38SASS，不选候选/不做容量。收到已启动只读本study evidence_session.log/evidence_measurement/进程，禁止重启任何已完成native/restore/diag和旧实验。下方“随后封存”为历史。

**10-29用户已确认model.1原生卷积/布局研究，当前参考资格通过、待缺项取证，C1主评估；不再确认方案。** study outputs/modelopt_conv1_20261029_v1。完整FP32输入准备+m0+m1+完整m2=18Conv/7Plugin，原图/权重/QDQ保持。初17Conv CPU断言失败保留并修正，非GPU失败；原生默认generic与copy4当前t1r3s3不同，恢复1/1782key后18Conv实际Tactic/格式/融合及生成真实目标/完整输出四组逐字节一致。新参考Engine17600d8d…，父50a03/27core/5库保持。native_baseline/restore/诊断均完成禁止重启。

18工具检查/19caller/44board及48host绑定、板端真实入口85资产/launcher语法通过。单批111批/2秒RAW预热+1正式输出保持；无evidence_measurement。实际sudo-n需密码，唯一新run_evidence.sh，预计2–5分钟，仅1独立完整邻域Profile+1单批map+38指标/SASS。layer+精确function、输出/资源/API/SASS全核准，错层/缺项停，不重采旧数据，不做容量或全val。用户已启动后只读本study evidence_session.log/measurement与进程，禁止重复入口，结束自动取回独立审计。当前没有候选/新速度/AP/份额/采用；后续只据证据最多一项，原18Conv>=5%/四对后才完整Builder5/548val原逐类/C1 RAW尾部资源/C2容量。原四路720p15/60检测/72容量/E2E零丢帧1h24h及85/921/兼容/sanitizer不可用保持。CURRENT_PHASE是当前，STATE为初始；采集前封存随后闭合。下方地址结果/下一model1仅提案均历史。

**数据保留规则更新（2026-10-29）：用户要求保留实验过程、参数、命令、日志、指标与结论，不必长期保存历史图片张量和逐值校验输出。当前模型/Engine/Plugin、当前研究输入与源码继续保留；新实验验收门槛不变。清理清单尚未执行，旧封存记录不改写。详见[实验记录索引与保留规则](docs/reports/experiment-records-and-retention-2026-10-29.md)。**

**10-29地址预计算终态封存最终回读通过：1116文件/2公开JSON/6新源码，RESULT_FROZEN/FINAL_INTEGRITY/RESULT_POST_EXIT_CHECK pass。** writer退出后全量核验；286资格、165local/112hardware raw、旧1544/2/6和父7334/5/5、27core保持，91项板端最终资产通过且无活动GPU。候选未过原生完整18Conv门槛，不采用、不晋级完整模型，停止空间staging/预计算分支；copy4_l5 C1保持。无待sudo/补采，本批入口禁止重启。下一model.1原生卷积/布局仅提案，先说明并等确认；下方“随后闭合”为历史。

**10-29地址预计算本轮全部收尾：不采用、不晋级完整Engine/548val，停止空间staging/预计算分支，copy4_l5 C1保持。** study outputs/modelopt_conv3_address_20261029_v1。12C1/2Profile/新map+38SASS共16子采集全退出0，165local/112hardware raw板端/wrapper/独立主机三方summary byteexact；新36映射/14单批replay/38指标/4472SASS闭合。当前无活动GPU、待sudo或补采，所有本批入口禁止重启。286资格/1准备JSON/6源、旧1544/2/6、父7334/5/5与27core保持，终态RESULT_FROZEN/FINAL_INTEGRITY随后闭合。

三版同轮新候选较旧慢Plugin均值有改善，但对原生四配对都慢，原≥5%/四配对线失败。所有正式均值/P95/P99必须同轮25W/id1/100ms保守内部温功频率min/mean/max/RSS/HWM，见local_result.md及公开modelopt-conv3-address-performance-2026-10-29.json；不转全模型FPS或将Profile/历史NCU时间拼入formal。当前2Profile层与各自native byteexact，17原Conv保持；原生39/候选42层、RF12/12、Kernel36/36。无新全模型AP/逐类、比例、FPS/C2/采用；原数量/精度/RAW门槛不放宽。

新当前硬件229reg/alloc232/local0/shared81280/CTA软件上限2/barrier16，IMMA8294400/HMMA0/33973862400MAC/600CTA128thread保持。当前warp67954572/整数thread1560030900/shared读9015732，Tensor elapsed-active32.91、short18.91/wait42.18。旧原生/旧慢数据仅历史匹配机制，不冒称同轮硬件因果。metadata共享工作减少，但动态工作/执行依赖仍高于历史原生，L1字节与历史旧相同/L2近同，无有效低层流量收益。PC预算偏乐观：19条子段混入保留tap/cg/pix/lane/XOR/地址计算且新增select编译成谓词move/branch/解码，实际229高于粗算212；原预算不改，BUDGET_RECONCILIATION.json记录校正。动态warp减少13947288与PC-visit模型非同口径，不当精确每PC/周期归因。详见hardware_result/hardware_analysis，sanitizer不可用/85/921/兼容OPEN。

五主文档、整模型/Kernel双报告与传播、公开结果已维护。原parent50a03/RAW7bf4/640/ModelOpt和四路720p H264各15/60检测/72容量/原E2E零丢帧1h24h仍未验收。NEXT_POSITION_EVIDENCE绑定当前父model.1实际Inspector/Tactic/同次Profile及资源，逻辑16986931200MAC/B4；缺当前匹配Kernel/硬件与生产者消费者成本，不从Tactic名推padding。NEXT_STEP_PROPOSAL仅提案model.1当前原生卷积/布局研究，最多有依据1候选，禁止继续本Plugin变体或盲扫；尚未新study/GPU，按新大步先说明并等确认。下方正在采集/待认证为历史。

**10-29用户已启动地址预计算三版C1正式采集，禁止重复run_local/native/Plugin/diag。** 实际collector716316，01_reference退出0，正在02_slow trtexec716363；本轮12C1/2Profile未全部结束，只有新候选map/38SASS随后自动采。只读本study observe_board.py/local_session.log/counter_session.log，完成后取回三方独立审计。286资格/1JSON/6源完整回读保持。原copy4 C1研究参照不变，尚无采用/正式结果；下方待认证为历史，当前不再要求认证。

**10-29地址预计算采集前封存最终回读通过：286文件/1公开JSON/6新源码，LOCAL_QUALIFICATION_FROZEN/QUALIFICATION_POST_EXIT_CHECK pass。** writer退出后全量核验；旧1544/2/6与父7334/5/5、27core保持，27工具检查/18caller/48stage/60host/两真实入口各89资产通过。无measurement或活动GPU，仅待本study run_local.sh的交互sudo。收到已启动只读observe_board.py，禁止重启所有已完成native/Plugin/diag。三版12C1/2Profile、新候选2硬件报告；原生≥5%且四对线不变，非只比旧慢Plugin。下方“随后封存”为历史。

**10-29用户已确认地址/shared依赖成本账本与有依据单因素，本轮唯一预计算候选已通过完整原生资格，C1主评估；待交互sudo，不再问方案。** study outputs/modelopt_conv3_address_20261029_v1。三版（原生e3d997、旧慢31b61、新85241e…）生成/真实完整18Conv各19660800B byteexact，原17Conv Tactic/格式/融合保持；1148cache不改/新增0。新库323f9c…、coreobject797d3c…，新spatial3addr/CAPI/V3独立避免符号覆盖；同序七库，parent copy4_l5/50a03、RAW及27core不改。旧1544/2JSON/6源及父7334/5/5核验保持。

先离线200tile/268160复制片/921600片段地址与padding等值；PC-visit范围估计只为工作预算，不是时间预测。唯一CopyPlan11 offset、FragmentPlan12 encoded base/leftmask，将几何在每次Kernel内预计算；cache cg/tile128x128/grid3x200/block128/stages4/A48/doublebuffer/81280shared/barrier/MMA/quant全部固定，13helper函数字节体一致。粗算212reg实际229偏差保留，local0/API2CTA；静态SASS4472，已识别113metadata LDS不在两个重复MMA循环中。无当前动态效率结论。原生生成/真实各9830400S32/I8相等，生产完整18Conv三版相等。新单批Profiler入口通过，原生/旧慢历史硬件不重做，sanitizer此前同环境debugdisabled不可用不重测也不算通过。

27项工具检查、18caller闭包、48stage/60host，两真实CLI各89资产通过。实际sudo-n明确需密码，无local_measurement/counter_measurement。唯一入口 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_address_20261029_v1/run_local.sh：三版各四C1（共12）、原生/新候选2独立Profile，仅新候选map+38指标/SASS共2报告。旧counter只历史机制，不能拼同轮formal；首映射/payload失败即停。用户已启动后只读本study observe_board.py/会话日志，禁止重启已结束native/Plugin/diag或旧study。正式真实输入新私有copy防跨study写，旧Oracle/生成夹具只读复用并绑定SHA，取回排除这些跨study链接。

晋级仍相对原生完整18Conv≥5%均值且四配对都快，仅快于慢Plugin不合格；过线才独立完整Builder5/548val原逐类/C1主RAW尾延迟RSS温功频率/C2容量。预算或净收益不足停此分支考虑model1，不扩大参数扫描。新Engine仅邻域，无完整模型AP/FPS/采用，parent50a03及四路720pH264各15/60检测/72容量与原E2E零丢帧1h24h保持未验收，85/921/兼容OPEN。五主文档、双报告、传播/公开modelopt-conv3-address-preparation-2026-10-29.json已维护。CURRENT_PHASE为当前，STATE初始历史；采集前封存随后闭合。下方“下一未确认”为历史。

**10-29 model3空间复用终态封存最终回读通过：1544文件/2公开JSON/6新源码，RESULT_FROZEN/FINAL_INTEGRITY/RESULT_POST_EXIT_CHECK pass。** 封存writer退出后全量核验；482资格/121local/213hardware、原7334/779/27core、三方summary与板端91最终资产保持。负结果不采用，copy4_l5 C1保持，无待GPU/认证/补采；所有本批入口禁止重启。下一地址/shared依赖可追回成本仅提案，按新大步先确认，尚未启动。下方“随后封存”为历史。

**10-29 model3空间复用本轮全部结束：候选不采用，不晋级完整Engine/548val，copy4_l5 C1保持。** study outputs/modelopt_conv3_reuse_20261029_v1。8C1/2独立Profile/4硬件子采集全14退出0，121local/213hardware raw板端、wrapper、独立主机三方summary byteexact；72映射/28单批replay/76实际指标和完整SASS6984/3880闭合。BOARD_COLLECTION_EXIT无活动GPU；无待sudo/补采，所有本批入口禁止重启。482资格/1准备JSON/6新源、旧7334/779/27core保持。RESULT_FROZEN/FINAL_INTEGRITY随后封存。

完整18Conv四对全慢，原≥5%及四配对门槛失败；所有正式均值/P95/P99必须带同轮25W/id1/100ms保守内部温功频率min/mean/max与RSS/HWM，完整local_result.md及公开modelopt-conv3-reuse-performance-2026-10-29.json。不得转整模型FPS或将Profile/NCU差值拼formal。目标原生/Profile与Plugin方向一致，其余17Conv实现保持，RF12→12、实际Kernel36→36；原生数值通过与性能失败分开，无新完整AP/逐类、全模型比例或C2结果。

硬件：相同IMMA8294400/HMMA0/33973862400MAC、600CTA/128线程；L1read -5.94%但L2read +6.10%，动态warp指令3.04倍、整数thread3.59倍、shared读wavefront +75.76%，Tensor elapsed-active84.75→30.08、short-scoreboard0.81→23.19%。REG240→186/alloc192/local0/shared65536→81280，但软件CTA上限2且active Warp近同，barrier1→16不支持驻留减半，barrier stall未增。CPU无冲突只限定ldmatrix模型；实际整体load冲突增/store降，不能归因全部bank。统一cg/BYPASS相对原生混合路径可能影响cache，尚未隔离；wait不是cp.async专属，缺per-PC producer/stall因果。详见hardware_result.md/hardware_analysis.json。sanitizer GPU debugging disabled不可用仍非通过；85/921/兼容OPEN。

五主文档、整模型/Kernel双报告、传播和新公开JSON已维护。原parent50a03、RAW7bf4、ModelOpt/敏感FP16/640及四路720p H264各15/60检测/72优秀容量/E2E零丢帧1h24h保持未验收。下一NEXT_STEP_PROPOSAL仅提案“地址生成/shared依赖可追回成本→有依据才一项循环外预计算”；不可只比慢Plugin而换原native线，证据不足则停止分支考虑model1，不做盲扫。尚未确认/新建下一实验/GPU，按新大步先说明并等确认。下方正在采集/待认证条目为历史。

**10-29用户已启动空间重用正式local/硬件采集，禁止重复run_local或任何原生/repair/诊断入口。** 实际collector694766/02_packed trtexec694813，首参考轮退出0；本轮8C1/2Profile尚未全部结束，NCU随后自动顺序启动。只读 outputs/modelopt_conv3_reuse_20261029_v1/observe_board.py/local_session.log/counter_session.log，等待真实退出后取回独立审计。482资格/1JSON/6源回读保持，原copy4研究参照不变。下方待终端认证是历史，当前无再认证请求。

**10-29 model3空间重用采集前封存最终回读通过：482文件/1公开JSON/6新源码，LOCAL_QUALIFICATION_FROZEN及QUALIFICATION_POST_EXIT_CHECK pass。** 封存writer退出后全量核验，旧copy4 7334/旧m3 779/27core保持，真实两入口各89资产/26工具检查通过，无measurement/活动GPU。当前只待已授权run_local.sh的交互sudo；收到已启动先只读本study observe_board.py，禁止重启所有原生、repair、Plugin、诊断与sanitizer入口。初始STATE和下方“随后封存”为历史。C1主评估/原完整18Conv≥5%四配对及原逐类精度线不变；尚无新性能/NCU/完整AP。

**10-29用户确认的model.3空间重用/流水线已推进到原生资格通过，C1主评估，正式local/NCU待交互sudo；不再确认方案。** study outputs/modelopt_conv3_reuse_20261029_v1，父copy4_l5/50a03保持，候选18Conv31b61…、V3库d8aa9…；生成/真实完整18Conv各19660800B byteexact，17原Conv实际Tactic/格式/融合保持、1145cache未改/新增3key。独立S32及debug0/1原生I8全相等，实际186reg/local0/occupancy API2CTA/81280B shared；同设备object链接SASS保持。唯一空间去重机制，非旧最近Tactic/64KiB/tile交换。旧7334/779和27core保持。

原255reg/32Bspill阻止推理；一次按需tap寻址活跃区间修正保留原tile/stages/公式。初检查器default memset与nonblocking流race修复，仅hostprobe变、设备库未变，所有失败保存。sanitizer初CLI拒绝后修正，但实际GPU debugging disabled不可用，不算通过，race/sync未启动。旧硬件只作身份匹配历史指标，不称新NCU/高效率/极限。历史真实夹具不是新父完整Engine精确中间激活，完整val若晋级再验证。

26项工具检查、18caller依赖闭包、50stage/62host、两真实入口各89资产预检通过；实际sudo-n需密码，无local_measurement/counter_measurement/活动GPU。唯一新入口 bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_reuse_20261029_v1/run_local.sh，8完整18Conv C1/2独立Profile/两份单批map及两目标各38指标完整CSV SASS。首实际payload不合格停第二目标。日志自动取回；收到已启动先只读观察，不重启任何native/repair/plugin/diagnostic/sanitizer入口。原≥5%完整邻域及四配对后才独立完整Builder5/548val原逐类/C1主RAW尾延迟RSS温功频率/C2容量；否则保留负例。无新完整Engine/AP/FPS/采纳或视频。CURRENT_PHASE是当前状态，STATE及原待确认段是历史；preparation.md和公开modelopt-conv3-reuse-preparation-2026-10-29.json、五主文档/双报告/传播已维护。原四路720p15/60检测/72容量/E2E零丢帧1h24h和85/921/兼容OPEN保持。采集前封存随后闭合，下方“下一model3未确认”不再是当前状态。

**10-29四处C48 copy终态封存最终回读通过：7334文件/5公开JSON/5新源码，RESULT_FROZEN/FINAL_INTEGRITY/RESULT_POST_EXIT_CHECK pass。** 封存writer退出后全量核验，215局部资格/121local/3043完整资格/273formal、46host/43stage/73真实资产、单点1467/P3 8872/27core均保持。C1采用copy4新研究参照，无部署替换、无待GPU/认证/续采。所有本批入口禁止重启。下一model3新机制仅提案，先说明确认，未开始。下方随后封存为历史。

**10-29四处C48 copy本轮全部完成，C1通过原采用门槛，新Engine作为后续模型研究参照；无待GPU/续采/认证，全部本批入口禁止重启。** study outputs/modelopt_fp16_family_20261029_v1。16B4C1C2/2独立Profile全18子采集退出0，273raw板端/wrapper主机/独立主机summary byteexact，6400批/25600图，RAW物理失败0/Event0/次MONOTONIC0。full_raw_qualified/full_review_independent/full_host_review及COLLECTION_COMPLETION闭合；RESULT_FROZEN/FINAL_INTEGRITY随后封存。原215资格/121local/3043完整质量和5源、P3 8872/单点1467/27core保持，原失败完整留存。

已采用新SELECTED_MODEL_REFERENCE.json及公开modelopt-fp16-family-selected-reference-2026-10-29.json供下一study复制，不改旧selected_parent.json/P3历史C2记录或部署。新完整Engine50a03cfb3cdc1645e518dbdf2317524b8d8e42c1a513f8e649f1b332bd54d986，图f3b57f…，默认B4 C1；C2仅容量对照（自身也过门槛）。原RAW7bf4/27core不变，两版实际同序5库。完整548val原0.5/1/2pp对FP16b1/b4全部通过，候选AP28.1208785427%、AP50 48.0897812713%；有效INT8/FP16 MAC90.583635%/9.131294%、未知0.285071%保持，额外矩阵MAC0。

C1四吞吐配对全改善、RAW/GPU P95/P99均降低、RSS基本持平，平均板W略高观察保留，原全部线未放宽。所有正式吞吐/延迟必须带同轮温功频率min/mean/max、25W/id1/100ms和保守内部窗口，不能单摘/拼接Profile或历史数字；完整数值与作用范围见full_result.md/公开modelopt-fp16-family-performance-2026-10-29.json。C1/C2权衡在ENGINEERING_DECISION.json：C2容量略多但尾延迟/RSS/板W代价更大，不能套用旧C2主采用逻辑。当前仍未达60必要纯模型容量，四路720pH264各15/60检测/72优秀容量及原E2E/零丢帧/1h24h仍未验收。

实际完整context Inspector四处CHW32→HWC8核验，完整RF120→117/Plugin4→8/kgen105→104/NoOp40→56；4目标和15Conv内Tactic保持，块外6Conv Tactic/合约变化。名字级11RF移除/8新增含位置/别名，不能当11数据搬运消失；3原MatMul歧义保持，full_analysis_review/runtime_inspector_comparison.json和runtime_accounts.json留全层账本。新局部四copy同函数/几何、其余29Kernel签名保持/33launch，只对应局部，不移成全Engine；无新NCU，历史同库SASS/35指标只作机制，不是当前四目标硬件效率/极限证明。静态REG12与实际16原因OPEN。原CPU误用buildHalf来源失败完整保存并修正，构建Half仅dtype、物理格式以实际Profile为准。

**下一新大步仅提案model.3空间staging/重用可行性，尚未确认/启动。** NEXT_PRIORITY_EVIDENCE按新参照同次独立Profile及旧身份匹配硬件给出前三：model3、model5、model2cv2；不按数量或低Occupancy盲推，旧专用最近Tactic/输入权重tile交换/64KiB负例不重跑。NEXT_STEP_PROPOSAL先当前图→融合层→Kernel/完整18Conv范围、MAC/必要字节/重用/warp/SASS/寄存器shared流水线账本，再最多一项有证据新机制候选，不预设tile/Plugin。原生生成真实及完整邻域≥5%/四配对后才完整Builder5/548val/原逐类线/C1主RAW资源尾延迟/C2对照；无可行性保留负结果。按“新大步先说明并确认”继续，当前没有新图/Kernel/GPU。

五主文档、整模型/Kernel双报告和误差传播已维护。新CURRENT_PHASE为当前状态，旧STATE/准备JSON和“待认证/运行中”均历史不可修改破坏资格。85/921/兼容警告仍OPEN，不宣称显著性、无节流、高效率/极限或长期稳定。模型/640/量化/原精度RAW及最终四路目标保持。

**10-29用户已启动四处C48 copy正式完整模型对照，禁止重复run_full或任何原生/局部/映射入口。** 实际04:44UTC collector679089/RAW679122，正在01_p3_l5_c1；本轮16B4C1C2/2独立Profile未结束。只读board_formal_status_probe.py/full_model/formal_session.log/measurement，结束后自动取回并三方独立RAW审计。3043完整资格/3公开JSON/5源、215原资格与121局部封存回读保持。C1主评估/C2容量对照；原P3保留，尚未采用候选。以下待sudo为历史。

**10-29完整质量/正式准备封存最终回读通过：3043文件/3公开JSON/5新源码，FULL_QUALITY_FROZEN与FULL_QUALITY_POST_EXIT_CHECK pass。** 封存writer退出后全量回读；实际板端无活动GPU/collector且无full_model/measurement。全model2四个native kgen Tactic Name/Value同时保持，原build Half来源误用的CPU失败留存。46host/43stage/73真实资产、旧215资格/121local、单点1467/P3 8872/27core全部保持。当前唯一待交互sudo的新run_full.sh；收到已启动只读board_formal_status_probe.py/本批full_model日志，不重启任何已结束入口。C1主评估/C2容量对照，禁止套用旧C2主采用结论。

**10-29四处C48 copy完整Builder5/两版548val/C1C2 smoke已全部结束并通过原精度线，待正式整模型sudo认证；禁止重复native/局部/映射。** study outputs/modelopt_fp16_family_20261029_v1。新完整Engine50a03cfb3cdc1645e518dbdf2317524b8d8e42c1a513f8e649f1b332bd54d986，图f3b57f…；控制P3 30b833/图a96f7f/RAW7bf4/27core不变，两版当前同顺序5库。完整548候选实际评分AP28.1208785427%、AP50 48.0897812713%，原0.5/1/2pp对FP16b1/b4全过；P3当前548raw/metadata与原封存相同，候选raw非逐位相同。有效INT8/FP16 MAC90.583635%/9.131294%保持，未知0.285071%。完整无性能/FPS/采用结论。

完整build Inspector RF120→117/Plugin4→8/kgen105→104/NoOp40→56，4目标及完整15Conv内Tactic保持，但块外6Conv Tactic/合约改变（model1和Detect）；名字级11RF移除/8新增含位置/别名变化，不当11次搬运消失。构建Half只dtype，physical用原context Profile核准，候选实际完整Profile待正式阶段；3原MatMul歧义保留。CPU误用buildHalf的失败已保留并修正，不重做GPU。所有全局编译spillover明确，不能唯一归因copy。

原局部8C1/2Profile/121raw三方审计通过，215资格与LOCAL_RESULT_FROZEN保持。完整formal 9保护检查、43运行闭包/46host及板端73真实入口资产通过，无measurement或活动GPU；实际sudo-n仍需密码。唯一下一入口 `bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_family_20261029_v1/run_full.sh`，16轮B4C1/C2和2独立Profile、预计10–15分钟，不重做构建/548val/局部/旧NCU；自动取回。收到已启动先只读board_formal_status_probe.py/full_model/formal_session.log/measurement，禁止重启。C1主吞吐/RAW尾延迟RSS温功频率和四配对，C2单列容量代价；原RAW0.01ms/资源和精度线保持。完整FULL_QUALITY_FROZEN随后闭合。

CURRENT_PHASE.json为当前状态；STATE.json和原准备JSON为215封存时历史，禁止更新破坏资格。五主文档/整模型与Kernel双报告/误差传播已更新，完整身份/逐类和限制在full_quality.md及公开modelopt-fp16-family-native-quality-2026-10-29.json。原P3、640/量化及最终四路720pH264各15/60检测/72容量/原E2E零丢帧1h24h保持，85/921/兼容OPEN。下方构建运行/局部待认证为历史。

**10-29完整阶段补充：** Builder5仍为worker662697/trtexec662730，禁止重启。full_source/11输入固定，非测量阶段，无sudo待认证。一次CPU完整格式预检误用pre-context构建Inspector的Half，失败源码/日志保存在failures/cpu_precontext_format_assumption；已改用P3 full_raw_qualified/profile_p3_l5/layers.json通过四处真实CHW32→HWC8核验，不重做GPU。完整Inspector分析器用控制自比172compute/4target/15邻域，0Tactic/contract变化，3个既有MatMul歧义显式保留；构建Half仅dtype，完整候选物理格式等实际Profile核验。后续probe_formal_board.py/board_formal_status_probe.py已准备，等待完整val和READY后运行。

**10-29四处C48 copy局部已闭合并通过原晋级线，完整Builder5/质量导出已按授权启动，禁止重启任何已运行入口。** study outputs/modelopt_fp16_family_20261029_v1。原8C1/2Profile均退出0、121raw板端/wrapper/独立主机summary byteexact；local_raw_qualified、local_review_independent、LOCAL_RESULT_FROZEN和公开modelopt-fp16-family-local-performance-2026-10-29.json保持，完整温功频率/RSS窗口见local_result.md，不单摘/拼接不同formal/Profile数值。原215资格/1JSON/3源未改。

full_model工作worker662697，04:08UTC启动唯一trtexec完整Builder5，11输入真实预检通过；只读observe_full_board.py或full_model/native_session.log/state.json，禁止重复launch_full_board/native_full/run_local/单批映射。独立完整图f3b57f…由已资格四处同规则精确复现，原Conv/MatMul/权重/尺度/IO byteexact；与原P3完整build参数逐项保持，两版当前验证同序五库，原RAW7bf4/27core不改。构建完自动导出P3与copy4各548val及C1/C2 8图smoke。当前无新完整AP/FPS/采用。完整质量导出结束后取回独立host scoring/逐类原门槛、Inspector全图spillover/有效MAC；完整性能C1主/C2对照仍需真实入口预检及sudo认证，不重复局部或旧NCU。

完整新适配器tools/modelopt_fp16_family_study.py与9项全模型协议检查已通过；脚本review_full_quality.py/compare_full_inspectors.py/prepare_full_performance.py已准备，但尚未运行（等完整导出）。原5%/四配对、精度0.5/1/2pp、RAW0.01ms保持。五主文档/整模型与Kernel双报告/误差传播已更新到局部通过。原P3、C1主策略、四路720pH264各15/60检测/72容量与原E2E/零丢帧/1h24h保持未验收，85/921/兼容OPEN。下方正在局部或待首次sudo是历史。

**10-29用户已启动四处C48 copy正式采集，禁止重复run_local/native/映射。** 实际04:04UTC collector661760，前三轮退出0、正在04_reference；本轮原8C1/2独立Profile尚未全部结束。只读observe_collection.py/local_session.log，完成后自动取回并独立审计。215采集前资格/1公开JSON/3新源码全量回读保持，原P3保留。下方待交互sudo为历史。

**10-29四处C48 copy采集前封存最终回读通过：215文件/1公开JSON/3新源码，LOCAL_QUALIFICATION_FROZEN及QUALIFICATION_POST_EXIT_CHECK pass。** 封存writer退出后全量回读，实际板端无GPU/collector且无local_measurement。45host/36stage/74真实资产和旧单点1467/P3 8872/27core保持。当前唯一待用户终端认证run_local.sh，收到已启动只读观察，不重启任何native/映射或旧实验。

**10-29当前用户已确认继续四处C48纯copy统一规则，本轮原生资格/真实采集入口全部通过，待交互sudo；不再问方案。** 新study outputs/modelopt_fp16_family_20261029_v1。native_candidate/qualify_single_mapping均已结束，禁止重复launch/native/映射。旧单点RESULT_FROZEN1467/4JSON/5源码和P3 8872/5JSON/9源、27core已全量回读保持。旧所有入口不重启，单点不晋级结论保持。以下“四处仅提案未开始”是历史。

独立完整与局部候选ONNX checker通过，4Plugin/8原输入边，原110节点完整15Conv范围未改；复用同一16B库6c972e…和checker236158…、原参考Engine25678f…，新局部Enginea8b9d135746658753487863ff1cbb99ac539524a9dcc0a1da0edee1801eeeb71。生成/真实当前两版各39321600B和原参考byteexact；15Conv实际Tactic/格式/权重/激活与6kgen融合合约保持。1713cache原值不变，只新增3key。RF10→6/Plugin2→6/NoOp6→8，限定单批实际仍33→33Kernel，四个Plugin准确函数/几何与其他29Kernel签名保持。参考映射复用，仅新采候选一次NSYS，无新NCU；旧单点硬件仅作同库机制证据。

23工具检查、16caller、45host/36stage SHA及板端真实入口74资产/真实检查器启动通过。CURRENT_KERNEL_BINDINGS/native_review/measurement_identity/LOCAL_READY等闭合，LOCAL_QUALIFICATION_FROZEN随后封存。工具实际sudo-n明确需密码，无local_measurement。唯一终端入口 `bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_family_20261029_v1/run_local.sh`，预计3–5分钟，仅8轮完整15Conv C1/2独立Profile，不重做构建/数值/旧NCU；日志自动取回。收到“已启动”先只读查本批local_session.log和local_measurement状态，禁止重启，结束后板端/wrapper/独立三方summary审计。

原≥5%均值且四配对快后才独立完整Builder5、548val/原AP0.5pp/AP501pp/逐类2pp、完整C1主RAW尾延迟RSS温功频率/C2容量；否则保留负例，不缩范围/降低线。当前无正式收益/全模型AP/FPS/采用。局部refHWC16/candHWC8 C48同物理顺序但描述不同，fullP3 HWC8显式保留。原机器码half B1..4检查不是四份新TRT Engine；静态REG12与实际16原因仍未解释，不推断高效率/极限/无节流。量化/敏感度/有效INT8FP16 MAC及原P3/RAW/同序四库保持，最终四路720pH264各15/60检测/72容量与原E2E零丢帧1h24h、85/921/兼容OPEN不变。五主文档、整模型/Kernel双报告和传播报告已维护，详细preparation.md及公开docs/results/modelopt-fp16-family-preparation-2026-10-29.json。

**10-29 FP16布局copy终态封存回读通过：1467文件/4公开JSON/5源码，FINAL_INTEGRITY pass。** 原933资格、132local快照、105失败、121local/214hardware、27core、P3 8872及m5 877和READY保持，封存进程退出后再次全量核验通过。当前无待GPU/认证/续采，本批任何入口禁止重启。下一仅为四处C48 copy统一规则提案，未创建新实验，仍需用户确认。下方“随后闭合”是封存前历史。

**10-29当前FP16布局copy实验全部闭合：候选不晋级，原P3保留，C1主评估/C2容量对照。** outputs/modelopt_fp16_layout_20261029_v1。8轮完整15Conv C1+2Profile、4份正确硬件报告全部结束，实际02:54UTC无本批GPU/collector。121local/214hardware raw经板端/主机独立/wrapper三方summary byteexact；66mapping/2target/28replay/70metric、完整SASS720/64通过。15实际子采集退出0（14合格逻辑+1被拒绝错层报告），首collector身份失败仍保留，不称原入口成功。RESULT_FROZEN/FINAL_INTEGRITY随后闭合；无待sudo/续采，所有run_local/run_counter_repaired/native/qualify禁止重启。

完整15Conv四对均快但原≥5%均值线失败，不继续完整Builder5/548val/AP/C1C2；没有新完整FPS/AP。数值：B4生成/真实各39321600B一致，B1..4全部half位型为独立机器码一致检查器，不是四个TRT Engine通过；独立B1格式失败保留。15Conv/6nativekgen Tactic保持、Profile39/38与各自native byteexact；RF10→9/Plugin2→3/NoOp6→5，实际仍33/33Kernel。局部refHWC16/candHWC8 C48物理同序，fullP3 HWC8，不能称所有格式相同。

硬件：正确m2.m1.m0.cv2、原global读写requests各51200→19200而L1读写字节各9830400保持，候选16sector/request吻合16B×32lane模型。L2读仅小幅降、写不变，无DRAM减少证明。动态warp指令12832512→602112、整数thread207667200→11264000，sharedwavefront/barrier消失；REG实际40→16、alloc40→16、local0。静态REG12与NSYS16/NCU16来源分开，差异原因未解释。CTA6400x128→3200x192，资源最小CTA12→8但理论均48warp；active/eligible/issued降、longscoreboard升，不能单看Occupancy或SM throughput判优。完整温功频率与作用窗口见local_result/hardware_result及公开modelopt-fp16-layout-performance-2026-10-29.json；不单摘/拼接Profile/NCU与formal，不宣称高效率/极限/节流或长期稳定。

初次错误m2.m0.m1同函数copy因宽泛NVTX regex跨长名重复匹配，严格层身份拦截；COUNTER_ATTEMPT1_FROZEN105保持、错层指标不参与对照。独立counter_repair_v1修复锚定前缀和遗留IMMA copy检查，17回归/107真实资产/READY15输入通过，原caller/plan/933资格/Engine/库/CUDA源码不改。复用原参考33mapping/query，只新采正确参考35/SASS和候选map/35/SASS3报告，新root counter_measurement_repaired_v1已封闭。旧raw不追加；LOCAL_RESULT_FROZEN132是中途快照其中pending历史保留。

**下一新大步仅提案四处同形状C48纯copy统一图改写，未开始，先说明等确认。** NEXT_STEP_PROPOSAL/next_family_evidence用当前完整reference Profile/实际33mapping/Inspector核准m2.m0.m0、m0.m1、m1.m0、m1.m1四cv2输出，同函数/几何/shape。一个统一规则复用本16B库，不新kernel/tile搜索，原P3对照及原完整15Conv保留，不把单点收益乘4。产物独立图/四处producer-consumer/实现隔离/生成真实逐字节/8C1+2Profile+资源；原≥5%且四对后才完整Builder5/548val原逐类/完整C1 RAW尾延迟RSS资源/C2容量。不能因本轮局部改善降门槛；当前negative晋级决定不改。若确认后才新study，尚无下一图/Engine/GPU任务。第二m3真实空间staging新机制，第三m5越阈值/减工作新机制，不重做旧失败tactic/64KiB/Concat。

原P3身份/RAW/同序四库/27core、原精度0.5/1/2pp/RAW0.01ms不变，85/921/兼容OPEN，四路720pH264各15/60检测/72容量与E2E零丢帧1h24h仍未验收。五主文档、整模型与Kernel双报告及误差传播均维护。下方所有正在采集/待sudo/修复运行中是历史，不要重跑。

**10-29用户已启动FP16布局copy补采，禁止重复run_counter_repaired或任何原入口。** 实际02:51UTC collector655046正在正确reference_copy_schedule35指标，旧33mapping复用，新root counter_measurement_repaired_v1。只读观察observe_repair.py及counter_repair_v1/resume_session.log，等待退出/审计/自动取回；先前待认证为历史。933原资格、P3 8872、m5 877、27core、闭合local132、原失败105、修复READY15和host65/stage54已完整回读保持。局部原晋级失败不构建完整Engine/val，当前仍需完成硬件解释。

**10-29当前FP16布局copy局部关闭、硬件修复待交互sudo，禁止重复run_local/native。** 8轮完整15Conv C1+2Profile全部退出0，121raw经板端/主机独立/wrapper三方summary byteexact；四对快但原≥5%均值线失败，不晋级完整Engine/548val/AP/C1C2，原P3保持。LOCAL_RESULT_FROZEN和公开docs/results/modelopt-fp16-layout-local-performance-2026-10-29.json闭合局部；全部正式数字带温功频率/RSS窗口在local_result.md，不能单摘或当完整FPS。

硬件第一次mapping33正确，首35指标报告却是m2.m0.m1.cv2同函数copy，严格身份拦截；两个NCU进程退出0不代表目标资格通过。旧regex在长层名重复中跨顺序匹配，105原始失败已COUNTER_ATTEMPT1_FROZEN，错误层指标禁止迁移为目标。独立counter_repair_v1：锚定TensorRT target前缀，并修复卷积遗留IMMA校验为copy LDG/STG/无Tensor，保留精确函数/层/CSV完整PC/payload/35/replay/output/资源门槛。原933资格/公开prep/5源码和Engine/.so/CUDA源码不变，不修改旧caller或ncu_plan。

17实际数据回归、真实补采入口107资产/noInference/noSudo通过，独立READY15输入；工具实际sudo-n需密码，已向用户提供唯一入口 `bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_layout_20261029_v1/run_counter_repaired.sh`，等待“已启动”。只补正确参考35/SASS、候选mapping和候选35/SASS共3report，复用原33mapping/query；首正确参考全面通过才继续候选。新root counter_measurement_repaired_v1；收到已启动先只读查counter_repair_v1/resume_session.log/实际进程/退出码，严禁重启native/run_local或成功local/Profile/构建/数值。失败旧root不追加；wrapper自动取回pulled并独立host_counter_repair_review，之后需单独counter_raw_qualified与独立review三方cmp。

实际Profile39/38层与原生各自byteexact，15Conv/6kgen保持；RF10→9/Plugin2→3/NoOp6→5；当前资格两版33Kernel，NoOp变化不是launch减少。局部reference HWC16、candidate HWC8 C48物理一致，fullP3 HWC8，禁止称所有格式相同。REG静态12/NSYS16待真实NCU，不以旧错误层代替；原生库SASS720和候选静态copy支持设计，不证明动态高效率/极限。原5%/四对/精度/RAW线保持，所有85/921/兼容OPEN、4路720p15FPS/60检测/72优秀及E2E稳定性未验收。五主文档/整模型与Kernel报告/传播报告均维护。

以下当前正在collector/等待首次sudo是历史。当前无新优化大步，未形成完整硬件终态RESULT_FROZEN；后续先完成本修复硬件归因再提出下一项并确认。

**10-29用户已启动FP16布局copy采集，禁止重复任何入口。** 02:38UTC实际8轮完整15Conv C1及2Profile均退出0、LOCAL_RAW_AUDITED存在，初步screen=False；硬件collector651804正在参考copy实际指标，首mapping已退出0。只读跟踪，先取回已关闭local_measurement独立审计，待硬件结束解释原因；未晋级完整Engine/val，原P3保持。下方待sudo为准备历史。

**10-29当前FP16布局copy资格封存回读通过：933文件/1公开准备JSON/5源码，22工具检查、65hostREADY/54stage与两个真实入口各91资产。** 所有原生阶段已结束，当前只有本批run_local.sh待交互sudo；工具实际sudo -n需密码。收到已启动先查local_measurement/counter_measurement，不重复native/launch/run_local。资格绑定源/库/输入禁止修改后继续沿用。以下“随后闭合”是封存前记录。

**10-29当前FP16布局copy原生资格与采集准备全部完成，待交互sudo；已按C1主评估确认，无需再确认方案。** outputs/modelopt_fp16_layout_20261029_v1。原生reference/candidate/resumeV2及两当前diagnostic全部结束，无须重跑任何native/launch入口；目前无local_measurement/counter_measurement。准备JSON docs/results/modelopt-fp16-layout-preparation-2026-10-29.json。

目标m2.m1.m0.cv2 FP16 CHW32物理C64→HWC8物理C48，C48/HW160x160。实际cuTENSORcopy/SASS SM87先取证，再唯一16B直接gather/scatter，block192/grid800x1xN，无shared/barrier/FP算术，warp0..3首C32、warp4..5有效后C16。源码/SASS静态REG12，NSYS字段16不混为一谈，待实际NCU资源。15Conv/nativekgen保持，RF10→9/Plugin2→3/NoOp6→5，当前两版33实际Kernel；1705→1713cache新增8key，原key值不变。

生成/真实B4完整15Conv各39321600B逐字节一致；独立全部65536half位型B1..4通过，检查器设备PC/opcode/编码与生产库逐行相同，原生产Engine/库未重建。独立B1单节点Engine格式枚举失败仍保留，不能称B1..4四份TRT Engine验收；完整邻域实际dtypeHALF format5→2通过。直接host符号未导出失败、旧CPU别名/regex修正/路径大小写失败全部保留，无重采成功GPU阶段。旧格式失败标记是历史，NATIVE_CANDIDATE_COMPLETE和host native_review是本轮成功资格。

唯一待终端入口 `bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_fp16_layout_20261029_v1/run_local.sh`，预计5–15分钟。22工具检查、18caller、主机65/暂存54身份与两真实入口各91资产通过，实际sudo -n仍需密码。仅8轮完整15Conv C1、2独立Profile、两限定映射及两copy各35metrics/SASS；首payload/层/函数/重放/资源失败停止第二目标。日志自动取回助手自读。收到已启动先读实际状态，禁止重复启动任何入口。LOCAL_QUALIFICATION_FROZEN随后闭合，READY后不改源/库/输入。

原≥5%均值/四配对快门槛保持，单copy历史占比有限，不为过线缩小完整范围或放宽线。通过后才完整Builder5/548val/原逐类线/整模型C1主RAW尾延迟RSS资源与C2容量对照；当前无正式收益、NCU、新完整Engine/AP或采用。原P3身份/RAW/同序四库与第五新库只用于本独立对照，27core不改；最终4路720p15FPS/60检测/72优秀容量与原E2E零丢帧稳定性保持，85/921/兼容OPEN。以下“原生仍运行/失败待修复/model5新步待确认”均历史，勿重跑。

**10-29当前已确认FP16布局copy研究，按C1主评估推进。** 新study outputs/modelopt_fp16_layout_20261029_v1。原model5 877/3/4与P3 8872/5/9和27core已核。SSH恢复、初始无活动GPU；原生参考worker 639218已启动native_reference.py，禁止重复launch_reference/native_reference。21项实际输入/27core/4库预检通过。先复验现有完整15Conv参考输出、独立FP16位型nativecopy oracle、两限定单批nsys追踪与复用1704key的15Conv cache；不是正式计时/新NCU/完整模型。候选尚未选，先读实际copy/SASS再最多一版。

图110节点/15Conv与旧m1邻域逐字节相同，复用生成/真实输入，不重跑prefix。旧local残差消费描述HWC16而fullP3 HWC8，C48物理顺序相同但描述不同，显式保留；不冒充完整native逐层一致，后续候选需在同轮参照隔离及完整模型复验。目标FP16 CHW32物理C64→HWC8物理C48，只copybit不改SiLU/DQ/Add/Q。原生全65536half位型含NaNpayload/padding检查、完整邻域≥5%及四对快后才完整Builder5/548val/原逐类线/C1主RAW尾延迟RSS资源/C2对照。

只读检查NATIVE_REFERENCE_COMPLETE/FAILED、reference_session与logs；不重启旧实验。原P3/640/原精度与RAW线/最终四路720p15FPS60检测72容量及原E2E零丢帧稳定性保持。以下model5下一步待确认均历史，本新大步已确认。

**10-29终态封存回读通过：** model.5 RESULT_FROZEN 877文件/3公开JSON/4源码，FINAL_INTEGRITY pass；原473资格、model3 779/P3 8872及27core/76hostREADY/66stage均保持。当前无本批待采工作，下一新大步尚未确认。以下“随后闭合/需最终回读”是封存前记录。

**10-29当前model.5完整收尾：候选拒绝晋级，保留原P3；C1主评估/C2容量对照。** outputs/modelopt_conv5_20261028_v1。原8轮/2Profile+4硬件报告全部结束、14逻辑采集退出0，121local/213hardware经板端/主机独立/wrapper审计summary byteexact，72映射/2target/28replay/76metric。没有待续采、待sudo或需重做的本批GPU任务，所有run_local/native_cache/native_candidate/qualify入口禁止重启。10-29实时SSH已过期，当前板端活动未核，全部本批退出码/结束日志/审计已自动取回；无需为本轮收尾重连。RESULT_FROZEN/FINAL_INTEGRITY随后闭合。

原生目标及完整18Conv生成/真实四对byteexact；37实际层只改m5目标TacticName/Value，1704cache一key，其余Conv/RF/格式/融合保持。四组正式邻域候选均慢，原≥5%/四对快门槛失败，不构建完整候选/548val/AP/C1C2，不采用。正式时延与独立Profile/NCU不得拼接归因；完整温功频率与资源窗口在local_result、hardware_result和公开modelopt-conv5-performance-2026-10-28.json。

硬件闭合：128x256→256x128、grid3x50→6x25，总150CTA/block256/stage4/8warp保持，IMMA8294400=33.9738624GMAC均同、无extraTensorpadding。REG244/allocated248→240/240但userShared96KiB/含driver97KiB保持，REG/shared均1CTA限制、local0。权重CTA请求减半同时输入翻倍；实际L1read仅少0.5546%、L2read反增、两版L1比各模型多1228800B。动态warp/整数指令增加、Tensor活跃降低、MIO等待增加；完整SASS6496/6608连续PC。支持该取舍无收益，不是唯一原因或高效率/极限证明。全部旧失败与资格不改。

**下一新大步仅建议m2.m1.m0.cv2输出FP16 CHW32→HWC8单项copy，尚未启动，按新大步先说明确认。** NEXT_STEP_PROPOSAL/next_position_evidence绑定原P3真实producer/nativeSiLUAddconsumer及旧Profile资源。与旧残差Plugin不同，只研究bitwise布局copy，不把SiLU/DQ/Add/Q改为自定义算术。先核原生SASS/warp地址/格式，再最多一个有依据候选；完整原m2邻域/全部消费者与Conv Tactic保持，原native/≥5%/四对快后才完整Builder5/548val/原逐类线/C1主RAW尾延迟RSS资源/C2对照。第二m3空间staging，第三m5新资源机制；不重复旧tile交换/64KiB/generic切换/16B输入/Concat。

原P3 Engine30b833/图a96f7f/RAW7bf4/同序四库/27core保持，C1策略独立，原0.5/1/2pp精度及RAW0.01ms不放宽；85/921原因与兼容警告OPEN。最终四路720p本地H264各15FPS/60检测/72优秀容量和原E2E零丢帧1h24h仍未验收。本轮无视频/训练/换模型/降640/全局搜索/部署/commit/push。五主文档和整模型/Kernel双报告及传播报告已维护。

旧model3 779/3JSON/4源、P3 8872/5/9与本473原资格/76hostREADY/66stage需最终回读。下方所有model5运行中/待sudo、旧m3待确认均为历史，勿重启。

**10-28当前用户已启动model.5采集，禁止重复run_local或任何原生入口。** 实际13:53UTC：C1 collector559287，01_reference已结束、正在02_packed；本轮尚未完成，不提前采用。只读跟踪本批local_session.log/counter_session.log及measurement完成标记，结束自动取回并独立审计。473份资格封存及原model3/P3/27core保持。下方待交互sudo是启动前历史，认证已完成。

**10-28当前model.5原生资格与正式采集准备全部完成，待交互sudo；用户已确认按C1主评估推进，不再问方案。** outputs/modelopt_conv5_20261028_v1。native_cache/native_candidate/qualify_bounded全部结束，无活动GPU，禁止重复这些或旧model3入口。所有完整val/正式性能/新NCU尚未触发，原P3保持。

缺失m4ConcatQ夹具15Conv和1Conv producer输出SHA验证通过，复用已有m3激活无全prefix。完整18Conv=m4cv2+m5+完整m6；22实际Tactic原版第一。唯一候选第三名0xafad4a…，128x256→256x128、stage4/8warps，96KiB预算保持。权重CTA请求减半同时输入增加，整体模型量近似不变，只验证L2局部性/warp布局取舍，不能称总流量减半或预知收益；不重复generic专用切换/64KiB/盲目小tile。

生成/真实目标+完整邻域四组byteexact，37实际层仅目标TacticName/Value改变、1704cache仅key0x267c…变化。原18Conv实际格式匹配P3，原raw/四库/27core保持。同一旧检查器两版≥50批/2秒RAW预热后正式一批输出SHA通过；26工具检查、18caller闭包、主机76/暂存66身份和两个真实入口各102资产通过。旧14指标及同函数LaunchStats CPU导出206字段只作历史，旧Engine/激活不是当前P3、无SASS不冒充本轮新测。

唯一待入口 `bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv5_20261028_v1/run_local.sh`，预计5–15分钟。实际sudo -n返回需要密码，无local_measurement/counter_measurement。用户终端认证后8轮C1完整邻域/2独立Profile、两限定映射/两个目标各38指标和完整CSV SASS；首实际reference payload/函数/层/资源/重放不合格停止第二目标。日志自动取回助手自读，收到已启动先查真实状态，禁止重复。LOCAL_READY绑定后不得改caller/库/输入再沿用资格，LOCAL_QUALIFICATION_FROZEN随后闭合。

原生和完整邻域≥5%且四配对快后才完整Builder5/548val/原逐类线；C1主整模型吞吐/RAW P95P99/RSS温功频率，C2容量对照。全部性能数值必须附同轮温功频率与窗口。原P3 Engine30b833/图a96f7f/RAW7bf4同顺序四库、原0.5/1/2pp/RAW0.01ms/85及921与兼容问题OPEN保持。四路720pH264各15/60检测/72容量和原E2E零丢帧1h24h未验收，未启动视频/训练/换模型/降640/全局搜索/部署/commit/push。

旧model3 779/3JSON/4源、P3 8872/5/9及27core必须保持。五主文档、整模型/Kernel与传播报告已维护。下方model5正在原生/未选候选/model3待确认等均历史。

**10-28当前model.5已获确认“按C1主评估推进”，正在执行，不再问方案。** 新study outputs/modelopt_conv5_20261028_v1，worker555373执行native_cache.py：先缺失15Conv m4ConcatQ夹具、1Conv producer输出SHA核旧，再18Conv m4cv2+m5+完整m6原生cache，复用1145key。实际20输入/27core/4库/两真实工具无推理预检通过。只读查NATIVE_CACHE_COMPLETE/FAILED、FIXTURE_QUALIFIED与native_cache_session.log，禁止重复或并发GPU。

m5已是t1r3s3 128x256x64 stage4/2x4warps，CHW32[4,768,80,80]→[4,768,40,40]，DQ/weightQDQ/bias/SiLU/Q融合。旧Builder5同函数、native签名相同，14指标/资源历史复用但旧Engine/激活不是当前P3，无SASS不冒充新实测。当前无候选/新formal/NCU/全val。目标18Conv输入m4ConcatQ和输出m6cv2Q均原图，不任意新Q。最多一份有实际工作/流量或资源反证候选，不默认最近Tactic，不重做m3专用/64KiB/已完成旧实验。原生和完整邻域≥5%/四对快后才完整Builder5/548val/原逐类线；C1主吞吐/RAW P95P99/RSS资源，C2容量对照。

旧model3 RESULT_FROZEN779/3JSON/4源及P3 8872/5/9、27core已回读保持，不得修改旧r/STATE/资格或源码。C1新策略独立继承，不改旧Engine历史C2采用记录。最终4路720pH264各15/60检测/72容量及原延迟零丢帧稳定性，原AP0.5/1/2pp/RAW0.01ms保持；85/921/兼容原因OPEN。无视频/训练/换模型/降640/全局搜索/部署/commit/push。下方model5待确认/model3待认证均历史。

**10-28当前model.3全部结束，候选未晋级，原P3保留；后续按用户要求C1主评估、C2容量对照。** 新策略docs/results/runtime-context-policy-2026-10-28.json，原P3历史C2采用记录与C1收益未建立不改。当前local/Profile/NCU本来即C1，无需重测。本轮所有run_local/native_cache/native_candidate/qualify_bounded入口禁止重启；原8轮/2Profile+4硬件报告已两端独立审计，14逻辑采集退出0，无活动GPU/续采/待认证。最终RESULT_FROZEN/FINAL_INTEGRITY随后闭合。

outputs/modelopt_conv3_20261028_v1：18Conv=m2cv2+m3+完整m4。生成/真实target+邻域四组byteexact，实际39层只变m3TacticName/Value，1145cache仅一key；原权重/尺度/敏感FP16/640保持。原5%筛选未过，四配对虽都快、正式邻域小幅差别，独立Profile目标与总和反而略慢，不能唯一归因目标加速。不构建完整候选Engine/548val/AP/C1C2。全部正式数字须附同轮CPU/GPU温度、板W min/mean/max及CPU/GPU/EMC范围、25W/id1/100ms和正式保守内部/诊断整进程窗口。

121local/213hardware raw，72映射/2target/28replay/76metric，local_review_independent与host_local_review、counter_review_independent与host_counter_review均和板端summary byteexact。完整SASS6984/6664连续PC含uniform/PT，当前无GPU采集故障/重采。grid3x200/600CTA/block128，IMMA8294400=33.9738624GMAC两版同，REG240/allocated240、userShared64KiB/含driver65KiB、两限制均2CTA/local0保持。动态整数少但L1读531091968B/写9830400B相同，Tensor活跃无提高，不能由指令减少、math stall或bank改善称高效率/极限/加速；详细hardware_analysis/结果JSON/双报告有整进程资源。真实空间去重账本是算法机会，不是免费图消除或DRAM指标。

当前P3 Engine30b833/图a96f7f/RAW7bf4/同序四库/27core与85/921/兼容问题开放状态保持，SELECTED_MODEL_REFERENCE原身份byteexact复制，RUNTIME_EVALUATION_POLICY另记录C1主策略。原AP0.5pp/AP501pp/逐类2pp/RAW0.01ms及局部≥5%/四对要求保持。C1尚未达60模型处理，72为最终完整容量，四路720pH264各15/原延迟零丢帧1h24h未验收，无视频/训练/换模型/降640/新量化/全局参数/部署/commit/push。

**下一新大步仅建议model.5 3x3stride2生产者—消费者布局/复用研究，尚未开始，按协作要求先说明并等确认。** NEXT_STEP_PROPOSAL已明确C1主要评估，先复用并核对旧graph/Inspector/Profile/NCU身份、实际完整邻域/工作与流量账本/有效格式cache，缺数据才定向补；最多一个可减少实际工作/流量或具备资源反证的候选，不默认最近Tactic、不预设Plugin/tile、不重复旧负例。原生和完整邻域≥5%/四配对后才完整Builder5/548val/逐类线/C1主与C2对照。三个后续位置：m5、m2剩余RF新机制、m3不同于本轮的staging复用。

五主文档、整模型/Kernel双报告与传播报告已维护；373原资格、旧1089cv2/3JSON/4源和8872P3/5JSON/9源要逐项保持。下方“正在运行/待sudo/主要C2/model3待确认”都是历史，勿重启。

**10-28当前用户已启动model.3采集，禁止重复run_local或任何原生入口。** 实际13:12UTC：collector553096，01_reference完成、正在02_packed；尚未完成、未采用。只读跟踪本批local_session.log/counter_session.log与local_measurement/counter_measurement完成标记，结束自动取回并独立两端审计。373份资格封存、原P3/cv2冻结与27core保持。下方“待交互sudo”为启动前历史，认证已完成。

**10-28当前model.3原生与全部采集准备完成，待交互sudo；本新大步已获“按此单因素推进”授权，不再确认方案。** outputs/modelopt_conv3_20261028_v1，原生cache/candidate/qualify_bounded均结束、无活动GPU，禁止重启任何这些入口或旧cv2/P3入口。18Conv=m2cv2生产者+m3目标+完整m4消费者；m4输出768不是384，原Q通过Split/Concat共享，不能任意切边。目标22有效Tactic表/原595key复用、补全1145key，原目标key保持。唯一同128x128x64/stage4/2x2warps的t1r3s3专用候选，旧Builder排第二，无已知收益预期。

目标/完整邻域四组生成真实byteexact，target reference与旧m3 SHA一致；实际context18Conv原Tactic/格式匹配，39运行层仅目标TacticName/TacticValue变化，1145cache一key。两版同检查器原SHA7c7328…、≥50批/2秒RAW预热后正式一批，完整CSV SASS含uniform/PT谓词解析已用原6040行及保护测试验证。没有新正式计时/NCU/完整548val/AP/采用。三份CPU准备失败已保留：m4通道假设被前置assert拦住、pre-context generic dtype不能当布局、cache hash leading0用十六进制整数精确比较；成功GPU任务未重做。

唯一待入口 `bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_20261028_v1/run_local.sh`，预计5–15分钟。26工具检查、18caller闭包、主机76/暂存66绑定与两真实入口各102资产预检通过，无local_measurement/counter_measurement，实际sudo -n仍需密码。先用户终端认证，再8轮完整邻域/2独立Profile/4限定报告（两映射/两个目标各38metrics及CSV SASS）。首实际reference payload/函数/层/输出/资源失败则停止第二目标。日志自动取回助手自读；收到已启动先查本批状态，不重复启动。LOCAL_READY绑定源/库/输入后不得修改再复用资格，LOCAL_QUALIFICATION_FROZEN随后闭合。

完整邻域原≥5%且四配对快后才条件继续完整Builder5/548val/原逐类线/B4C1C2原RAW/资源/尾延迟；无收益负结果停。不把旧cv2指标迁移给m3，不把Occupancy/单stall改善当高效率或加速证据。原P3 30b833/图a96f7f/RAW7bf4/同顺序四库、27core及原85/921/兼容开放状态保持，原AP0.5pp/AP501pp/逐类2pp/RAW0.01ms不放宽。最终四路720p H264各15/60检测/72容量及原延迟/零丢帧/1h24h；当前只模型，不视频/训练/换模型/降640/全局搜索/部署/commit/push。五主文档、整模型/Kernel双报告和传播报告已维护。下方“待确认model3/正在原生/旧cv2待认证”均是历史。

**10-28当前model2 cv2全部实验结束，不采用候选，保留P3完整模型参照。** 原8轮/2Profile及4硬件报告全采完，14逻辑采集进程退出0，无活动GPU/resume。121local/213hardware原始文件、70mapping/2target/28replay/76metric两端独立审计，local与hardware summary均byteexact。所有本批run_local/run_counter_resume/native/qualify入口禁止重启；以下待认证/待续采/running均为历史。最终docs/results/modelopt-conv2-performance-2026-10-28.json与STATE为终态，RESULT_FROZEN/FINAL_INTEGRITY随后闭合。

数值资格四组byteexact通过，实际41层只改目标Tactic两字段/595cache只一key，原局部≥5%且四配对快门槛失败，四对均慢；不触发完整Engine/548val/AP/B4C1C2，不替换部署。吞吐/时延必须附同条件温功频率，完整邻域只中间输入compute，不当完整FPS。原P3 Engine30b8339b…/图a96f7f…/原RAW7bf4…/四库同序与27core保持，SELECTED_MODEL_REFERENCE复制父原身份。

硬件已完整闭合：两35Kernel映射，原/候选grid3x800→6x400，总2400CTA/block128，IMMA均3686400=15.0994944GMAC/B4，排除多padding计算。256是空间、64是输出通道tile；模型输入重复3→6、权重重复800→400，CTAoperand预算+25%，实际L1read245.76→304.7424MB(+24%)，差额58.9824MB完全吻合，但没有逐buffer/逐PC唯一归因；非DRAM。shared user64→80KiB、REG244→246/allocated248保持、寄存器与shared均2CTA限制，写回39.3216MB保持，mio/shared写服务上升，不能用更高activewarp/更低longscoreboard判成功。没有高效率/极限/唯一瓶颈或C2硬件结论。

原SASS长名换行误判已同report CPU --csv恢复，原采集器/严格parser未改，参考两GPU报告/query未重复；115故障恢复和256local闭合/332原资格保留。另CPU分析增加uniform/PT谓词支持：原“完整6025”应为6040PC行，候选6104；旧部分统计/解析失败保留，不是GPU重采。counter_measurement_complete_v1规范view保留original_wrapped_sass；原失败artifactmanifest不改。主机真实硬件审计counter_review_independent/host_counter_resume_review均过，无需任何续采认证。

五主文档、整模型/Kernel双报告及传播报告已更新；旧8872P3/5JSON/9源、332资格/115失败/256局部和27core必须回读保持。原85/921/兼容原因OPEN、原RAW0.01ms/0.5ppAP/1ppAP50/2pp逐类不放宽。最终仍四路720p/H264各15、总60/优秀72、原延迟/零丢帧/1h24h，未开发视频/训练/换模型/降640/新量化/部署/commit/push。

**下一新大步仅建议model.3 3x3 stride2卷积效率与完整邻域布局研究，尚未执行，先说明并等确认。** 当前P3实测单Conv排序model3第一、model5第二，第三m2内部高RF边界（不重跑旧48残差/地址/16B/Concat）。NEXT_STEP_PROPOSAL.json写明产物：精确图→融合→Kernel/重叠复用MAC字节账本、真实局部format/cache、SASS/资源/计数器、最多一个有依据候选；原生生成/真实资格及完整邻域≥5%/四配对后才完整Builder5/548val/原逐类线/B4C1C2 RAW资源尾部，无收益负结果停。不可把本轮cv2指标迁移给model3/5，不做全局参数/无界tile搜索或预设Plugin。

**10-28当前用户已启动model2 cv2候选硬件续采，禁止重复。** 实际12:26UTC：map_packed退出0，正在packed_tensor_schedule，resume544908；原两参考报告复用，原8轮/2Profile不重做。只读跟踪counter_resume_v1/resume_session.log及counter_measurement_complete_v1/review，结束自动取回后独立审计。下方待认证为历史，已认证；本轮局部负结果仍不采用，不触发全模型。

**10-28当前model2 cv2已完成局部负结果，参考硬件CPU恢复通过，待只补候选2报告的sudo认证。** 原8轮/2Profile/121 raw两端独立审计byteexact，四配对都慢，原≥5%筛选失败，不触发完整Builder5/548val/C1C2，无新全模型AP/FPS，原P3参照保持。local_result与docs/results/modelopt-conv2-local-result-2026-10-28.json记录全资源，不能单摘时延。

原counter已停且无活动GPU：35-Kernel参考mapping、参考38指标/13重放实际成功。我的严格SASS检查要求完整Kernel名连续出现，CLI表格换行导致误判，原文本与报告都在；同report CPU导出仅加--csv，原严格parse_sass未改，SASS/38metrics/NVTX/函数/输出/资源均已恢复过审，参考不重采。115失败/恢复记录在COUNTER_FAILURE_FROZEN。旧332资格和原collector/callers保持，勿修改后沿用READY；新的counter_resume_v1独立8检查、实际入口110资产和参考完整CPU复核通过。

唯一下一入口`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv2_20261028_v1/run_counter_resume.sh`，预计2–5分钟，仅候选map+38指标/SASS。复用本轮实际query、参考两报告、local8/Profile2/数值/构建/val全部不重做。实际sudo -n仍需要密码，需用户终端启动；收到已启动先只读查counter_measurement/map_packed及packed_tensor_schedule，禁止重复任何入口。续采向旧counter目录新增尚不存在的两个case，不改旧文件；独立counter_measurement_complete_v1规范view保留original_wrapped_sass，原审计器两端summary必须byteexact。原失败artifactmanifest不重写。最终若续采失败先读文件并只修失败项，勿重采成功case。

正式负结果已决定不采用；候选硬件只为完整机制解释，不会放宽原局部门槛、质量、RAW或触发全模型。参考SASS完整6025静态行/原白名单识别4593，IMMA64静态/3686400动态，REG244/allocated248、userShared64KiB/含driver65KiB、双限制2CTA；write sector正好39.3216MB，未证明高效率/极限/唯一瓶颈。候选padding/reuse预测仍未实测，不能提前归因。两技术报告/五主文档/传播报告已维护。原60/72与4路720p15FPS及延迟/零丢帧/1h24h保持，历史85/921/兼容原因仍OPEN。以下等待sudo/正在running均是早期过程，不重启旧run_local/native。

**10-28当前用户已启动model2 cv2采集，禁止重复run_local或任何native入口。** 实际12:03UTC观察前三轮退出0、正在04_reference，collector541358；counter_measurement尚未创建。只读跟踪local_session.log/counter_session.log、执行标记及自动取回pulled。下面待sudo为启动前历史，认证已完成；等完整原始审计后再判断局部门槛，不提前采用。旧332资格/8872P3/27core保持。

**10-28当前model2 cv2局部原生资格与采集准备全部完成，待交互sudo。** 用户已确认“按此单因素推进”，本轮不用再确认方案。outputs/modelopt_conv2_20261028_v1，原生cache/四Engine/四组目标及完整17Conv生成真实byteexact/两版正式单批诊断全部结束，所有native_cache/native_candidate/native_candidate_resume/qualify入口禁止重启。worker516498/520694均结束，无GPU任务；下面running/未选候选均为历史。

真实表CHW32→CHW32的33有效Tactic，唯一备选128×128×64 stage4/2×2→256×64×64 stage4/4×1，Builder原版第一、备选第二，无已知加速预期。先恢复生产者m0cv1原P3 Tactic的contiguous/long-strided两key，再候选只变目标key0x46b9baa2f6b105ea62f9b5a1a486d1f2：595 cache只改1key，实际41层仅目标TacticName/Value，其他16Conv和非Conv/格式/融合完全保持。邻域Engine5bbbf054…/568ea41c…，两版同四库/原RAW/27core保持；详细identity/native_review/准备JSON可读。初次误用旧helperTSV接口在构建前失败，failures/tool_interface_attempt1封存；对应8ed8…版本修复后成功，未重跑cache。首个审批超时重试已恢复。

原≥50批/2sRAW预热+正式1批诊断checker仅增加cudaProfilerStart/Stop边界，独立build_diagnostic/check_cv2；两版真实输出SHA保持。profile-from-start off，实际层NVTX+精确函数双绑定，防止同函数其他Conv或预热误采；目标import-sass on，旧import-off实际无SASS负例已核验。没有当前SASS/38指标，历史14指标不迁移。不因occupancy低或tile名称断言瓶颈/收益；完整硬件方法在Kernel报告。

唯一下一入口`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv2_20261028_v1/run_local.sh`，8轮完整17Conv邻域/2独立Profile、2限定单批mapping/两目标各38指标和SASS，预计5–15分钟。26工具检查、18caller闭包/74板端输入/84host绑定、两个实际入口各110资产预检通过，无local_measurement/counter_measurement。实际sudo -n需密码，需用户交互终端认证，日志自动取回助手读；不是新方案确认。收到“已启动”先只读查measurement，禁止重复启动。reference实际payload/层函数/SASS/重放输出/资源全部过后才candidate；失败保存不重采已成计时。

局部平均改善≥5%且四配对均快后才独立完整Builder5/548val/原逐类门槛/B4C1C2 RAW资源尾延迟；当前没有新完整Engine/AP/正式性能/NCU或采用。原P3仍B4C2参照，60/72、四路720p各15与延迟/零丢帧/1h24h、原精度/RAW0.01ms保持。温功频率和正式内部/独立Profile及NCU整进程分开，RSS/HWM非独立GPU峰值；原85/921/兼容原因OPEN。五主文档/整模型/Kernel与传播报告已维护，LOCAL_QUALIFICATION_FROZEN随后闭合本次准备；不改旧冻结8872/5JSON/9源，不开视频/训练/新模型/全局搜索/部署/commit/push。

**下方是本大步采集前的历史过程，当前以顶部状态和STATE/LOCAL_READY为准。**

**10-28新大步已获用户明确确认：model.2 cv2 Tensor Core效率单因素研究。** 新批次outputs/modelopt_conv2_20261028_v1，P3旧8872文件/5JSON/9源码与27core已逐项核对保持，旧入口全部禁止重跑。离线精确图/计算访存账本通过，目标INT8 1×1 Conv+SiLU+Q，CHW32[4,384,160,160]；完整邻域含原model2生产路径和model3消费者17Conv。复用冻结m.1真实/生成输入与ConcatQ输出，原15Conv生产图nodes/initializers/IO逐字节匹配当前P3，不重做prefix。当前准备同一原生helper的17Conv实际cache/table；尚未选候选/新NCU/新formal/全Engine。最多一个有依据局部Tactic候选，原≥5%/四配对和全质量/RAW/C1C2门槛不变；无视频/训练/换模型/降640/全局搜索。

**10-28当前终态：P3全部实验结束，保留P3候选为后续Batch4/Context2模型优化参照。** 用户run_full已完成，16轮/6400批/25600图+2Profile、18进程退出0，273项清单和两端summary字节一致，RAW物理/Event错误0、MONOTONIC次级0、认证错误0，无活动GPU/collector。禁止重启本批run_local/run_full/native_full/counter与任何旧入口。RESULT_FROZEN/FINAL_INTEGRITY和docs/results/modelopt-p3-performance-2026-10-28.json为终态；下方待认证/运行worker均是历史。

控制m.1 e4ff8c/图77d96，候选30b8339b6c938743ef0484b2a94a96089e47327daf3d1a1c9d6f64784d8dda3f/图a96f7f，原RAW7bf4及同顺序四库共同绑定。548val AP28.121780%/AP5048.088977%、全部原0.5/1/2pp线通过；有效INT8/FP16 MAC90.583635%/9.131294%、未知混合0.285071%、零MAC0保持。SELECTED_MODEL_REFERENCE记录后续B4C2优化参照，部署未换。所有性能数字必须同时给CPU/GPU温度和板W min/mean/max、CPU/GPU/EMC范围、25W/id1/100ms与窗口；正式保守内部与独立Profile/NCU整进程分开。原85/921/兼容原因开放，原RAW0.01ms不变。

局部10Conv Tactic锁定与全模型区别：完整构建所选2/块外7Tactic、18签名变化，三MatMul不唯一映射，RF122→120/Plugin3→4，全部数据保留。full_analysis_review含实际运行期Inspector、全RF排序/上下游/shape/type/format和P3区间、生产者/块外分账，不当C2关键路径。原701/367/3016资格和旧7713/1609保持；局部4报告/60指标已闭合，无需重采。shared零冲突预测未获实测支持，不能称高效率或极限。

五主文档与整模型/Kernel双报告更新。下一新大步仅建议model.2 cv2 Tensor Core效率研究，NEXT_STEP_PROPOSAL已有产物/成功线；尚未开始，需要说明并确认。先当前精确图/实际函数/算术与复用/局部cache真实key/有效Tactic和硬件证据，再最多一份局部候选，原≥5%/四配对邻域门槛后才完整Builder5/548val/C1C2。不得重跑16B负结果、无限Concat或全局Builder/Graph/tiling/64KiB。最终仍四路720p各15/60检测/72完整容量及原延迟/零丢帧/1h24h，无视频/训练/换模型/降640/部署/commit/push。

**10-28当前P3正式采集已由用户启动，禁止重复run_full。** 实际08:20UTC观察measurement已创建，01_m1_l5_c1退出0，正在02_p3_l5_c1；未完成，暂无采用结论。只读跟踪formal_session.log、measurement/*/execution.json和review/TACTIC_RAW_DATA_AUDITED.txt；结束自动取回full_pull，full_host_review必须与板端summary字节一致。原3016完整资格/701局部资格/367局部结果、旧m.1/16B均保持，勿重做构建/val/local/NCU。下方待认证为历史。

**10-28当前P3完整构建/548val已结束并通过原精度线，待正式终端认证。** 新Engine30b8339b6c938743ef0484b2a94a96089e47327daf3d1a1c9d6f64784d8dda3f，AP28.121780%。控制m.1 e4ff8c、图77d96、原RAW7bf4不变；候选图a96f7f，只有P3纯布局改写。局部8轮/2Profile/4NCU及完整构建/两版548val/C1C2八图均结束，勿重跑。原RAW与同顺序四库共享；原生MAC和所有精度线保持，编译器块外变化保留。唯一下一入口bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_p3_20261028_v1/run_full.sh，16轮B4C1/C2+2Profile，预计10–15分钟（不含认证传输），无新NCU。实际预检72资产、9工具保护、43闭包通过。收到已启动先只读查measurement，禁止重复。主机/板端summary须byteexact；正式结果前无采用/FPS/四路达标结论。下方running是历史。

**10-28当前P3局部与硬件全部采完并两端审计一致，原局部门槛通过，已条件继续独立完整模型。** local121/counter235原始文件、4报告/38映射action/2目标/24重放/60指标全部审计，14采集进程退出0；四配对均快、均值改善6.5265%。不得重启run_local或任何旧映射/oracle。新worker494169执行full_model/native_full.py，真实入口11输入/27core/原RAW预检通过，单一新Builder5+两版548val/8图C1C2；只读跟踪full_model/state.json、QUALITY_EXPORTED.txt/NATIVE_FAILED.txt与native_session.log，完成前不启动其他GPU任务。没有新完整AP/容量/采用结论。下方awaiting/local-running是历史。

**10-28当前P3已由用户启动，禁止重复入口。** 实际只读观察07:36UTC：8轮完整邻域和2Profile退出0，LOCAL_RAW_AUDITED且screen=True；reference映射/30指标已完成，正在packed映射。待所有硬件记录及主机独立审计后确认局部门槛与条件完整模型验证。认证已完成，下方待认证是历史；没有新完整Engine/AP/采用结论。

**10-28当前P3原生资格已全部完成，待正式终端认证。** 无活动native/GPUworker，勿重启native_cache/native_candidate/native_correctness_resume、旧prefix/oracle或旧16B实验。两版生成/真实完整10Conv邻域cls/reg/neck六组输出、B1/2/3/4及真实布局CPUoracle全部byteexact；运行期10Conv TacticName/TacticValue/输入输出格式保持，Reformat4→3/Plugin0→1。候选仅纯INT8C32→HWC16共享转置，原量化/Conv/SiLU不变。首次compileinclude与旧scalargetter失败、离线foreignNode前缀解析和传输未完成时的准备失败均保留，未重建成功Engine或重跑已过oracle。NATIVE_CANDIDATE_ATTEMPT1_FROZEN闭合，native_layout_pull是后续成功原生记录。

唯一下一入口`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_p3_20261028_v1/run_local.sh`，用户需交互sudo，实际sudo -n仍需密码。本大步已获“继续”授权，不再问方案。26工具保护、59板端输入/71主机绑定/20caller、两个真实入口各94assets通过，无推理/无sudo/无measurement。正式local_measurement/counter_measurement均无；收到“已启动”先查真实状态，禁重复。只8轮完整邻域/2Profile、2份限定单批映射/两个copyKernel各30指标，首份实际payload/重放/资源失败即停止后续目标；预计5–15分钟(不含认证传输)。30名字旧query可见不等于本轮counter可用，仍需当前特权query/actualpayload。无需新NCU全模型或旧NCU重采。

P3静态REG20/shared5120/零LOCAL/STACK、LDG128/STS128/LDS128/STG128+BAR及bank模型不证明高效率；新增4shared conflict/wavefront指标验证。映射实际函数与ONNX/融合层分开，三输出各SHA逐次重放绑定。API在板端实际提取，主机按原reportSHA/records/重放/资源复审，不伪称host二进制重导。Profiler/NCU整进程资源与正式保守内部资源分开，原25W/id1/100ms温功频率/RSS/HWM/RAW0.01ms保护均保持。原≥5%且四配对快才完整Builder5/548val/原类线及C1C2，不把局部正确性称完整AP通过。

当前Engine身份/库/参数和完整资格在docs/results/modelopt-p3-local-preparation-2026-10-28.json与measurement_identity.json；原m.1e4ff8c/图77d96/RAW7bf4/原三库仍为模型参照，部署未替换。当前候选4库同时预加载两版。五主文档/整模型报告/Kernel报告已更新，LOCAL_QUALIFICATION_FROZEN是资格闭包。后续只跟踪/审阅本次采集；未允许新大步或无界参数搜索。原四路720p各15/60检测/72完整容量、原精度线和85/921/兼容问题开放状态保持。下方运行worker/准备cache为历史。

**10-28最新P3进度：原生cache和唯一纯INT8布局搬运候选已构建。** 两版10Conv的TacticName/TacticValue已恢复并匹配原m1；独立B1/2/3/4 HWC16字节oracle通过。共享5120B/REG20，实际SASS LDG128/STS128/LDS128/STG128及单BAR；不是硬件效率结论。原生表确认C32输入INT8DW无validtactic、原RF备选慢，故只用共享转置替换首个RF，不改量化/Conv/SiLU。旧cacheworker和native_candidate均结束，勿重启。首个generated邻域导出误沿用旧checker的标量getter逻辑失败，NATIVE_LAYOUT_FAILED.txt和candidate_native_pull已封存NATIVE_CANDIDATE_ATTEMPT1_FROZEN；Engine/oracle不重做。新worker 481960 在native_correctness_resume.py中复用项目合格storageBytes，仅扩HWC16，检查器独立build_checker_scalarfix；先generated三输出byteexact后才prefix真实激活构建(2100秒上限)/real导出。只读跟踪NATIVE_LAYOUT_COMPLETE.json或NATIVE_LAYOUT_SCALARFIX_FAILED.txt及native_scalar_resume_session.log，首次NATIVE_LAYOUT_FAILED是历史不是当前状态。当前无正式测速/新全模型AP。

**10-28当前已确认执行Detect P3布局/局部Tactic。** 用户“继续”授权本大步，含原局部筛选通过后条件继续完整Builder5/548val/原逐类线/C1C2，不再问方案。新批次outputs/modelopt_p3_20261028_v1，旧16B/M1所有入口禁重跑。offline_analysis、graph/derivation与docs/results/modelopt-p3-preparation-2026-10-28.json记录范围：保留model16生产者/P3两头/model17及model18Concat-Q，10Conv，两输入INT8C32[4,768,80,80]/FP16C32[4,768,40,40]，输出原cls/reg/neck。原图节点/weights/scales保持，无新增QDQ。

已核对板端10.16真实EDITABLE_TIMING_CACHE/queryKeys/query/update；旧仅CMakecache无TRTcache，trtexec无editable开关。新独立辅助C++工具暴露key/tactics，原RAW不编译。首次g++缺CUDAinclude在编译期停止、无GPU，failures/compile_cuda_include封存；attempt2仅补include/独立工具目录。当前board worker 478752 运行native_cache_attempt2.py，限定本邻域EditableCache采集，cache_capture单build900秒。只读查NATIVE_CACHE_COMPLETE.json/NATIVE_CACHE_ATTEMPT2_FAILED.txt/native_session_attempt2.log，禁止重复启动。首次NATIVE_CACHE_FAILED.txt是保留历史，不当作attempt2状态。

缓存采集后取回到独立native_cache_pull，检查真实完整Tactic表/format、10Conv与原m1执行差异、key绑定及候选可用性，再选一个干预。先取证不是无依据多参数搜索；cachekey可能随布局/局部图改变，不能假设可直接用于完整Engine，也不能从序列化Engine恢复cache。没有P3新NCU/本轮性能/AP，不迁移别Kernel计数器。8项工具检查通过，旧1609/7713文件和27core保持。必要交互sudo仅在原生资格/正式入口准备就绪后给具体命令，日志落盘自动取回。五主文档/双报告维护；原60/72、精度线、历史85/921/兼容开放问题保持。

**10-28当前终态：InputPacking16B线程映射实验全部结束，不采用候选。** 用户run_local.sh已完成：8轮完整FP32准备+全部padding+消费Conv邻域、2份独立Profile、2mapping+2份26指标；14个采集进程退出0，无剩余GPU/worker。121局部/187硬件原始文件、4action/24实际重放/52指标主机板端独立审计，两个summary byteexact，无当前采集失败/重跑。原331资格、旧m.1的7713文件/4JSON/6源码及原27core保持。当前RESULT_FROZEN与FINAL_INTEGRITY为终态；所有本批run_local/native入口禁止重启，下方待认证/正在采集均为历史。

原≥5%完整邻域改善且四配对都快门槛失败，故不继续完整Builder5/548val/C1C2，无新完整Engine/AP/FPS；不把局部逐值一致称为完整质量通过。候选图e334…/库786404fc…/version2保留为负结果；继续m.1 e4ff8c…/图77d96…/原v1库2c46…及原RAW7bf4…三库身份，SELECTED_MODEL_REFERENCE不替换部署。全部精度线、RAW0.01ms、MAC90.583635%/9.131294%/unknown0.285071%、历史85/921/兼容原因开放状态保持。完整时延与温功频率只从新公开JSON和双报告一起引用，不单摘性能。

本轮硬件证明store sector减半但load request翻倍、输入sector不变、动态warp指令接近翻倍、平均active threads/inst降低；L2写仅少约1.38%，不能称DRAM减半。REG18/allocated24、零local spill、消费Conv Tactic保持，occupancy/eligible/issued提高不能证明高效率。源码/SASS、实际hardware、插桩Profile、未插桩邻域分别记账。NCU API在板端实际提取，主机按原始报告SHA/全部重放/资源复审，未伪称主机重导二进制。

五主文档及整模型/Kernel报告已更新，公开docs/results/modelopt-input-mapping-performance-2026-10-28.json。下一大步仅建议Detect P3布局/局部Tactic，具体产物与正确结果在NEXT_STEP_PROPOSAL.json和性能报告；需要按既有协作要求说明并等用户确认后再执行。当前没有P3新构建/采集/插件或更多InputPacking/Concat试参。最终仍四路720p各15FPS/60FPS检测/72FPS完整容量及原延迟/零丢帧/1h24h；无视频开发/训练/换模型/降640/精度放宽/部署/commit/push。

**10-28当前正在采集：用户已启动InputPacking16B run_local.sh。** 本批8轮完整邻域和2份独立Profile均退出0，LOCAL_RAW_AUDITED已生成；首份reference映射已通过，正在reference计数器阶段。只读跟踪，不重复启动，待两份硬件报告及主机独立审计后判断局部筛选。下方“待交互sudo/无measurement”为准备历史。

# Jetson-VisDrone 新对话交接

**10-28最新活动：InputPacking16B线程映射已获用户明确确认，原生资格与采集准备全部通过，待交互sudo。** 新批次outputs/modelopt_input_mapping_20261028_v1；m.1 RESULT_FROZEN的7713文件/4公开JSON/6源码和原27core已核验保持。当前无活动GPU/nativeworker，无local_measurement/counter_measurement；旧m.1/旧stem所有入口禁止重跑。本轮不用再问方案，局部通过后已授权条件继续完整Builder5/548val/原逐类线/C1C2，必要认证仍需用户终端。

原始完整参照m.1 e4ff8c…/图77d96…，本轮候选图e334da34207b8d5c869b0511ad4e50a88a77e937a9eb5df59c2866cfb0cf2fe7，只改images_QuantizePackPlugin version1→2。原1191节点/weights/scales/IO/ConvMatMul/MAC保持，零MAC0；源48d9c4ae…、独立库786404fc…、Plugin名VisDroneInputQuantizePack version2/namespaceJetsonVisDrone、C++visdrone_input_pack_piece。quantize与enqueue几何源逐字节保持：每线程16B片，偶片原FP32量化RGB+13零、奇片16零；block256/原像素数推导gridcap4096。实际SASS汇合后公共STG.E.128一条vs旧两条，3LDG与REG18/LOCAL/SHARED/STACK0保持，静态记录232vs224含helper，不作动态/效率证明。

独立原生生成/真实各4915200有效量化值与全部padding、两组完整首层各39321600输出byteexact；Batch1/2/3原生和CPU oracle也通过，参考复现旧冻结v1输出；消费Conv Tactic保持且与当前m.1相同。两份单批诊断实跑≥50批/2秒预热、1formalbatch/raw一致通过。旧量化checker无执行位被预先发现，只复制到新checker/check_quantize置0755，旧文件不改；通用checker859eee…保持。参考局部/量化图与旧v1 graphbyteexact，复用旧Engine，不重复建参考。native_qualified_pull与diagnostic_qualified封闭，native任务全结束，勿重跑native_compile/native_build_check/qualify_diagnostics。

唯一下一认证入口`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_input_mapping_20261028_v1/run_local.sh`。23项保护（8图+15协议/硬件范围）、57运行输入/64主机绑定/18caller，板端两个真实采集入口各93assets通过，无推理/no sudo/measurement=false。实际sudo -n需要密码；这是已确认实验的认证，非再问方案。脚本只8轮完整FP32准备+所有padding+Conv/SiLU/Q局部、2独立Profile，再2单Kernel映射+2份26指标，预计5–15分钟（不含认证传输），自动取回到pulled/、host_local_review与host_counter_review均须和板端summary byteexact。不进行完整Engine/val或旧NCU；收到已启动先核对真实标记，禁止重复启动。

硬件复用原20项并加6项warp/thread/integer/globalinstruction。当前26名字仅旧实际设备query可见，本轮仍须sudo当前query/actualpayload全通过；第一份reference实际mapping/26指标/重放/资源失败停止第二目标。沿用限定check_concat_attempt2二进制及历史ConcatDiagnostic NVTX范围名，实际函数/Engine/input另绑定；NVTX名不是Concat额外工作。SASS已支持地址假设但未证明L1sector减半/DRAM减少/必然加速，整体thread/inst比不是每条memory活跃lane，integer指令不全是地址。无直接DRAM。硬件用于解释局部正负，只有完整邻域≥5%且四配对都快才继续完整Builder5/548val/原门槛/C1C2。最终仍C2四配对及RAW/GPU P95/P99原采用规则，精度与性能分开。

五主文档与两技术报告已更新，公开docs/results/modelopt-input-mapping-preparation-2026-10-28.json记录身份/原生/静态/参数/预测/预检。原60/72、640、模型、0.5/1/2pp质量线、RAW0.01ms与85/921/兼容问题开放状态保持。无视频/训练/部署/commit/push。以下m.1等是完成历史记录。

**10-28最新终态：m.1完整实验已结束，保留m.1为后续Batch4/Context2模型优化参照。** 用户已运行run_full.sh，正式16轮/6400批/25600图及2独立Profile全部完成，18进程退出0；273项原始清单通过，两端summary byteexact，RAW物理/Event错误0、MONOTONIC次级观察0、监控认证错误0，无活动GPU/worker。原0.01ms、原失败、旧85/921/兼容问题开放状态不变。禁止重启本批run_local/run_full/native_full或重做构建/val/旧NCU。RESULT_FROZEN/FINAL_INTEGRITY及docs/results/modelopt-concat-m1-performance-2026-10-28.json是最终证据，后面的“进行中/待认证”全为历史。

控制m.0 e568f196…/图c9c1…，候选m.1 e4ff8ce9c3ef6f003b6f1e3e3d59778c9ca04492b4597a5a117b8f1673bc4739/图77d96…，原RAW7bf4bc…及同顺序inputpacking/m.0/m.1三库绑定。SELECTED_MODEL_REFERENCE记录选择，部署未替换。候选548val AP28.070673%、对m.0−0.050206pp，对FP16b4−0.464030pp，十类及全部原精度线通过；有效INT8/FP16 MAC90.583635%/9.131294%、未知0.285071%保持、零MAC0。性能与精度分别判定，C2四配对全改善及RAW/GPU P95/P99不退化为原采用规则，C1独立报告。每次引用FPS/时延必须同时引用完整温功频率min/mean/max/范围，25W/id1/100ms与实际窗口，不单摘速度。

同轮运行期Inspector、全Reformat/上下游/格式、m.1七Conv执行段、父m.0.cv3与块外分账在full_analysis_review/。RF125→122/kgen105→104，所选7Conv Tactic保持，块外11Tactic/20签名改变及三处MatMul多映射显式保留；不唯一归因。新m.1无动态NCU，REG10/零spill不证明高效率，旧m.0/InputPacking硬件指标不迁移为前后对照。

五主文档与整模型/独立CUDA报告均更新。**下一大步仅建议InputPacking线程映射/访存，尚未执行、先具体化并确认。** 一个版本：每线程16B输出片替代每线程32B像素，偶片原FP32量化RGB并补零、奇片16零；固定block256/gridcap4096、原尺度/全部物理padding/编译/消费Conv。先逐warp地址→实际SASS公共store/REG/spill→原生量化/padding/完整首层逐值→同轮完整准备+Conv/定向NCU；≥5%且四配对更快才Builder5/548val/原线/C1C2。半warp读取/循环/地址代价可能抵消L1 store sector减少，L2原已近物理字节，不预称DRAM减半或必然加速。详细产物/正确结果在NEXT_STEP_PROPOSAL.json与性能/Kernel报告。之后再Detect P3布局/局部Tactic和model.2/model.5 TensorCore，不无限Concat或重跑负Builder参数。

最终仍四路720p各15FPS/60FPS检测/72FPS完整容量、原延迟/零丢帧/1h24h标准；无视频/训练/换模型/降640/部署/commit/push。以下全部是保留的准备与历史记录。

**10-28正在采集：用户已启动本批run_full.sh，正式measurement已创建。** 首轮01_concat0_l5_c1退出0，正在后续轮次；以full_model/formal_session.log、measurement/*/execution.json及review/TACTIC_RAW_DATA_AUDITED.txt为准，只读跟踪、不重复启动。前段“待终端认证”为历史，当前认证步骤已由用户完成。日志自动取回、主机审计和最终分析尚待结束；未作采用决定。

**10-28最新：m.1完整Builder5与全部质量导出/主机计分结束，原精度线通过；待正式全模型终端认证。** worker448236已结束，无活动GPU进程，禁止重启run_local/native_full或重做构建/val/旧NCU。候选Engine e4ff8ce9c3ef6f003b6f1e3e3d59778c9ca04492b4597a5a117b8f1673bc4739，图77d96…；控制是m.0 e568…/图c9c1…，labels concat0_l5/concat1_l5，不用旧inputpack控制。两版同原RAW binary与同顺序inputpacking/m.0/m.1三库，新增库60249d…，不重编译Runtime/原27core。

两版各548full和各8图C1/C2全成功；控制548 raw/metadata复现冻结m.0，候选独立计分AP28.0706727069%/AP5048.0743421436%，对m.0 AP−0.0502058357pp、对FP16b4 AP−0.4640303788pp，十类与所有原0.5/1/2损失线通过，最差类bus−1.209735pp。有效INT8/FP16 MAC90.583635%/9.131294%保持、未知0.285071%、零MAC0。完整Inspector RF125→122/kgen105→104/Plugin2→3，所选7Conv Tactic保持，块外11Tactic/20签名改变，3MatMul多映射保留。不能把AP或后续性能唯一归因Plugin。完整质量JSON docs/results/modelopt-concat-m1-native-quality-2026-10-28.json；原局部/资格JSON冻结不修改。

唯一认证入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_concat_m1_20261028_v1/run_full.sh`。full_model/READY_FOR_TERMINAL绑定43运行输入/46主机文件/19caller，9协议guard与板端真实入口71assets预检通过（measurement/inference/sudo均false）。工具实际sudo -n需要密码，终端认证是已授权实验所需，不再问方案。只做16轮B4C1/C2各4轮及2独立Profile，预计10–15分钟，自动取回full_model到full_pull，主机full_host_review与板端summary须byteexact；不覆盖主机full_model、不重做局部/构建/val/旧NCU。收到已启动先查真实标记、不重复启动。原RAW0.01ms/直接RuntimeRSS和温功频率/资源窗口要求保持。

正式完后运行analyze_full_formal.py及运行期Inspector比较，C2四配对容量均提高且RAW/GPU P95/P99不退化、原质量RAW资源均通过才保留；否则留负结果。局部8.8559%不能当Engine收益，当前无整Engine吞吐或采用结论。双报告和五主文档已更新。m.1后具体化InputPacking线程映射/访存新大步并等确认，不无限Concat。最终仍四路720p各15FPS/60FPS检测/72FPS完整容量，85/921/旧兼容问题保持开放；无部署/视频/训练/commit/push。

以下构建中、局部准备与更早记录均为历史，以本段和当前真实标记为准。

**10-28最新活动：m.1局部已结束并通过原筛选，独立完整Builder5正在构建。** 本批`outputs/modelopt_concat_m1_20261028_v1/`的run_local.sh禁止重复，8轮/2Profile十进程退出0，121raw两端summary一致、原5%/四配对门槛通过；完整温功频率/资源及口径在docs/results/modelopt-concat-m1-local-2026-10-28.json和性能文档，不单摘速度。局部数值/源码205文件资格保持，local_raw_qualified闭合，未重跑旧NCU。当前无新全模型AP或性能采用。

用户已授权本轮局部通过后继续全模型，不再问方案。当前板端worker448236运行`full_model/native_full.py`，native_session.log/state.json/engines/concat1_l5/build.log与NATIVE_FAILED.txt/QUALITY_EXPORTED.txt决定实际状态；单build2100秒上限，随后两版各548full与各8图C1/C2。只读轮询，不重启nohup/构建/val，不并跑GPU任务。full_model/BUILD_READY绑定11输入、原27core/RAW binary及同三库预加载，真实无build预检通过。候选完整图77d96d892aa035559cc80911cd9114cf96ef4da1812a0f2e337dc9102c2252bf，只改m.1 Concat/Q；控制是m.0 e568f196…/图c9c1…，labels concat0_l5/concat1_l5，不能套旧inputpack控制。所有原initializer/ConvMatMul/IO保持，Builder5/stronglyTyped/noTF32/tiling0/workspace2048M/avgTiming8/aux0不变。

构建/导出结束后rsync板端full_model/到本批full_pull/，不得覆盖本地主机full_model后续工具。用原ModelOpt环境Python和现有score/native_budget复核：控制548须复现m.0冻结输出方可复用指标，候选独立评分、原FP16b1/b4/逐类门槛及smoke输入/C1C2逐值保持。需运行期Inspector、块外Tactic、MAC与新完整Engine身份。正式B4C1C2各4轮/2Profile入口须质量完成后准备与真实预检，若sudo仍需终端认证再给具体入口，这是同一步认证非再问方案。全模型C2四配对均提高且RAW/GPU P95/P99不退化才采用；否则留负结果。

新增双报告已完成：整模型报告沿用docs/performance-optimization.md，独立docs/reports/cuda-kernel-performance-analysis.md持续维护，五主文档也继续。m.1后按用户顺序InputPacking线程/访存→Detect P3布局/局部Tactic→model.2/model.5 Tensor Core；不无限Concat，后续新大步再具体化确认。原60/72、640、质量门槛及85/921/旧兼容问题开放状态保持，无视频/训练/部署/commit/push。

以下为本批准备/资格与更早历史记录，当前活动以上述worker与真实标记为准。

**10-28当前已确认执行：m.1 Concat，独立原生资格已过、局部采集待交互sudo。** 新批次`outputs/modelopt_concat_m1_20261028_v1/`，父Engine为m.0 e568f196…/图c9c1…。旧8464文件/5公开结果/10源码和27core已验证，所有旧入口和worker禁止重跑；无活动GPU任务。新source/库/私有callers/READY将由LOCAL_QUALIFICATION_FROZEN封存，不能改后沿用；旧根8464也不得修改。用户已确认本轮方案，不再问方案，必要认证仍需交互。

新增维护要求：第一份整模型总结沿用docs/performance-optimization.md，新增第二份持续的docs/reports/cuda-kernel-performance-analysis.md；五份主文档仍须维护。后续优先级采纳用户m.1→InputPacking线程映射与访存→Detect P3布局/局部Tactic→model.2/model.5 Tensor Core卷积。当前只执行m.1，不假定有相同收益；本轮后转深入CUDA硬件研究，不无限延续Concat。后续新大步仍具体化产物/正确结果后确认，不自动同时开展。

m.1实际ONNX cv3输出FP16，没有m.0式末端Q；其量化来自外层Concat，完整Engine已融合。因此局部保留整个model.2至外层Concat/Q，输入INT8C192[4,192,160,160]、输出INT8C384[4,384,160,160]、15Conv（m.1七个），共同m.0工作也计入，避免丢消费融合或免费外部输入。第一次主机误套输出名被KeyError拦截，无板端工作，原源码/日志在failures/host_output_name_assumption/FROZEN.json保留。新图只改m.1 Concat/Q，原initializer/其余node/IO/ConvMatMul/残差及尺度不变，额外零MAC0。m.1新尺度0.085205078125、实际half倒数11.734375，不共享m.0尺度；两支路各63488有限half，A匹配half乘舍入/FP32有8674差，B匹配FP32/half有8672差。

独立oracle9830400、生成和真实完整邻域各39321600输出全部byteexact；15Conv Tactic保持，cv2 SiLU/Q和cv3外层Q融合保持，RF13→10/kgen7→6/Plugin1→2。参考另在同三库环境两批复验一致。新库VisDroneConcatQuantizePackM1独立命名空间，实际静态REG10/LOCAL/SHARED/STACK0，不迁移旧动态NCU或称高效率。原生native_reference PID440184/candidate PID441393已结束，勿重跑。无完整m.1Engine/AP/性能。

唯一下一认证入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_concat_m1_20261028_v1/run_local.sh`。11图保护+9协议/旧真实raw CPU回归通过，41运行输入/16caller/46主机绑定，板端真实入口74assets通过（无推理/无sudo/measurement=false）。仅8轮完整保留邻域配对与2独立Profile，原2000ms/至少400次且10秒/5%与四配对筛选、RSS/HWM/温功频率保持，无新NCU或完整Engine；预计3–5分钟，需终端sudo，工具实际sudo -n要求密码。脚本自动取回到pulled/，host_local_review与板端summary必须byteexact。收到已启动先查真实标记，不重复启动、不推断完成；局部通过后已授权继续独立Builder5/548val/逐类原线/B4C1C2，全模型C2四配对改善且P95/P99不退化才保留。原60/72、640、模型/精度门槛不变，无视频/训练/部署/commit/push，85/921/旧兼容警告原因仍开放。

以下m.0终态与更早交接为历史记录，本轮状态以上述m.1实际标记为准。

**10-28最新终态：本轮Concat已全部完成并封存，不再启动旧入口。** 用户已运行run_full.sh；正式16轮、6400批/25600图及2份独立Profile完成，18进程退出0，273项原始清单通过，两端summary逐字节一致，RAW物理/Event失败0、MONOTONIC观察0、监控认证错误0。无活动GPU/worker。最终RESULT_FROZEN.json/FINAL_INTEGRITY.json及docs/results/modelopt-concat-performance-2026-10-28.json为当前结论；早期“待构建/待测/待认证”均为历史。

决定：保留Concat候选e568f1962c9b01191f24d419cd73c8f22be94466d0acb985c32c758896c05455为后续Batch4/Context2模型优化参照，父inputpacking ca0d49…保留；不替换部署。原RAW Runtime7bf4bc…和同顺序input-pack/Concat两库2c46fc…/cf1227…共同绑定。548张val AP28.120879%，原FP16b1/b4与十类门槛均通过，INT8/FP16有效MAC90.583635%/9.131294%保持，未知0.285071%，无额外零MAC。C1同轮也通过容量四配对和尾延迟，未改变系统配置决定。完整吞吐/Mean/P95/P99以及每组CPU/GPU°C/功耗min/mean/max、CPU/GPU/EMC范围必须从正式JSON或性能表一并引用，25W id1/100ms保守正式内部窗口，不单摘FPS。

同轮Profile的129→125 RF/完整m.0七Conv邻域及父Split层已分别分账；部分相同Tactic Conv成本上升，块外12Tactic/22签名变化保留，不唯一因果。全部201raw/23重放/40硬件指标已封闭，硬件方法覆盖工作量/合并sector/向量/寄存器spill/线程/TensorCore/流水线/roofline及干预反证；无直接DRAM或C2硬件效率证明，不宣称已达高效率/极限。原85/921及旧兼容警告原因仍开放，本轮18日志没有该警告也不消除历史问题。所有原失败、修复和原27核心保持，禁止重跑run_local/run_counter_*/run_full或worker419047，无commit/push。

**下一大步仅建议m.1 Concat/Q，尚未执行，先说明并等确认。** 以新Concat Engine为控制，保留两支路、原残差算术、消费cv3和所有准备；独立使用m.1原尺度0.085205078125做有限half oracle，不复用m.0尺度。产物是ONNX→融合层→真实格式/舍入清单、单因素候选及完整邻域对照；原生逐值通过、局部至少5%且四配对均更快后才独立Builder5/548val/逐类原线/C1C2。全模型C2四配对均提高且P95/P99不退化、质量RAW资源都过才保留。备选第二input packing写入线程映射，第三Detect P3分类首Conv布局/局部Tactic；详见性能文档前三位置表，不同时开展。四路720p各15FPS、60/72和原延迟/零丢帧/1h24h目标不变，当前模型仍不足，禁止自动视频/DeepStream/训练/换模型/降640/重搜全局参数。

以下为历史交接记录，当前状态以上述终态和原始完成标记为准；旧过程快照已闭合保留。

更新日期：2026-10-28（Asia/Shanghai）。这是给新对话读取的交接快照；实验状态以当前工作区、原始数据与完成标记为准。它不替代项目的五份主文档。

**10-28当前已确认大步：Concat局部候选正确性通过，已完成采集准备，待交互sudo。** 新批次仍`outputs/modelopt_concat_20261027_v1/`，不改日期重建。前一批input packing为已过质量的Context2参照；本轮只改model.2.m.0的Concat/Q，保留双支路、尺度、残差算术和消费cv3。三组原生各9830400输出逐字节一致，七个Conv Tactic一致、cv2 SiLU/Q融合保留；局部Reformat7→5、kgen3→2不等于性能通过。纯Q图改写没有消除实际Reformat/kgen，不测速重复方案。全Engine尚未构建、无新AP/性能结论，局部5%/四配对筛选通过后才完整Builder5/548val/C1C2，原精度线和60/72目标保持。

用户补充已落实为完整硬件方法：工作量/访存合并sector与活跃lane/向量化/寄存器spill/线程与尾波/共享bank/Tensor Core/流水线/roofline/反证验证，见性能主文档和本轮公开JSON。现有数据不证明高硬件效率；静态输入packing两条128位store各触及半sector的预测待动态验证，不直接推定DRAM加倍。新Kernel SASS为REG10、LOCAL/SHARED/STACK0、LDG64/STG32/HMUL2，仅编译证据。量化oracle各覆盖全部63488种有限FP16位型：a支路为half倒数/half乘法后RNE，b为原生FP32量化，不能共用公式或合并m.1不同尺度。

本轮原生构建/检查、三个单批诊断资格均已完成，所有worker结束，勿重跑。25项工具检查、68项闭包/77项主机绑定和板端103项真实资产预检通过，当前SSH已由用户重新认证。原生证据在封闭native_qualified_pull，不冻结会刷新的pulled；非向量化API首失败18份、CPU导出字符串首失败/旧READY、恢复命令大小写错误全部保留。旧REFERENCE_CORRECTNESS_FAILED仅为已修复准备历史；NATIVE_LOCAL_CORRECTNESS_PASS/REFERENCE_CORRECTNESS_EXPORTS_COMPLETE为现资格。旧27核心、上批4144/4JSON/10源码保持；库/调用快照/READY绑定后不再改。

下一认证入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_concat_20261027_v1/run_local.sh`。当前measurement目录尚未创建，先查标记禁止重复。入口将8轮完整邻域、2份独立Profile，随后3份限定单批LaunchStats映射和2个自定义Kernel各20项动态指标；预计5–15分钟。GA10B静态目录不提供拟用DRAM指标，不当零/不画伪DRAM roofline；实际sudo查询/首份payload必须先过，缺项停止，原始数据保留。仅唯一实际函数可按函数过滤，重放每次≥50批/2秒预热、正式1批且输出SHA一致；无Graph/新视频/训练/部署。正式计时和NCU分开，不由C1诊断证明C2效率。

实际sudo -n仍要求密码；只需用户VS Code交互终端认证，不是再次确认方案。日志自动取回助手自读。当前准备阶段已授权，认证后继续至完整局部结论；本轮之内必要修复与验证无需再问方案。历史85/921和旧兼容性警告根因开放。LOCAL_QUALITY_FROZEN封闭本轮局部资格/源码/READY，后续正式与counter数据另存；无commit/push。

**10-27上一批终态：输入量化/CHW32 packing完整实验已结束，限定Batch4/Context2保留为后续模型优化参照，Context1收益未确立。** `outputs/modelopt_stem_20261027_v1/`局部8轮及全部正式16轮/2份独立Profile已取回、两端严格审计，局部95项和正式271项清单通过，正式6400批/25600图。18个正式进程退出0，无剩余采集任务，勿重跑入口或任何旧worker。原0.01ms RAW物理保护不变，RSS/HWM有效；历史85/921及旧控制兼容警告根因开放。

候选Engine SHAca0d49b40c3331342fbcd06b7ba31f95d13f446be9a0d92d28c1339f26d75b9c，548张val AP28.121780%/AP5048.088977%，对FP16 b4 AP损失0.412923pp，十类和全部原门槛通过。原B图只改输入Cast+Q，保留原尺度/weights/DQ/Conv/640/有效MAC，实际INT8/FP16 MAC90.583635%/9.131294%保持、零MAC0。原生局部生成/真实量化各4915200有效值及padding精确，两组完整首层各39321600输出精确；匹配当前TensorRT FP32输入量化行为，不称严格ONNX Cast中间half舍入等价。

原RAW Runtime SHA7bf4bc8e2450ffa932b8830d659c005f147ab6cd9f833efaec53f61c04e56f9f及version1库SHA2c46fcc0a5f4a73d8043f0a2b4449e4ef9c01ea373a245775777edb92cb78b00共同绑定，两版同一LD_PRELOAD。构建期块外13处Tactic/24处签名改变，首层Conv Tactic保持；运行期映射和完整输入边界实测另存。正式吞吐、Mean/P95/P99、温功频率/内存和逐层归因见docs/results/modelopt-input-pack-performance-2026-10-27.json与性能主文档，不拼接局部和旧Engine时差。采用只作用于后续模型优化参照，未替换部署或宣称四路达标。

首次const编译失败10项、主机input已存在的准备失败4项和修复全部封存；旧NATIVE_COMPLETION_FAILED是已修复主机准备史，PREPARATION_REPAIRED明确现资格。22项新工具保护、43项正式输入/54项READY主机绑定/板端67项真实资产预检通过。局部资格237项、局部结果103项、完整质量2991项全部原封回读（不冻结可刷新缓存）；旧address3810项/4份JSON/10源码和27核心保持。FINAL_INTEGRITY及RESULT_FROZEN封存本轮、四份公开JSON/十份源码/六文档快照；无commit/push。

下一大步建议：只研究model.2.m.0的Concat量化/CHW32打包边界：以本轮已通过质量的输入packing Engine为Context2参照，先建立保留双支路、原尺度、原残差算术和消费Conv的完整原生邻域；先检查Q/Concat图改写是否已被TensorRT实现，再决定是否值得做单个边界融合候选。暂不扩大到m.1或重写残差。 产物：完整双支路的ONNX→融合层→实际格式/尺度/别名关系清单；单因素独立候选及原生逐值比较；含两侧准备和cv3 Conv的局部计时/完整资源报告。只有局部筛选通过才生成独立Builder5 Engine，做548张val/逐类原质量线及B4 C1/C2同轮正式对照，记录MAC、全部Reformat和块外Tactic变化。若图已等价或无法保留原生融合，记录具体限制并停止无收益构建。 正确结果：原尺度/学习值/640与有效INT8/FP16 MAC保持，不新增零MAC，不自行放宽精度线；局部原生逐值检查通过，完整邻域至少5%收益且四组配对均更快；通过后全模型全部原质量线、RAW/资源审计必须通过，C2同轮容量四组配对均提高且P95/P99不退化才保留。局部收益不替代60 FPS模型需求、72 FPS完整流水线容量或视频E2E验收。 先向用户说明并等确认，本轮未执行。不要重跑已否定残差/补零/Graph/tiling/64KiB或盲搜全局Builder；最终仍四路720p各15 FPS/60 FPS检测及72 FPS完整容量。

**10-27上一批终态：固定形状残差寻址完整实验已结束，不采用为Engine优化基线。** `outputs/modelopt_address_20261027_v1/`局部12轮和完整16轮/2份Profile均已结束。原严格局部审计RSS全缺失败，CPU-only探针确认缺少proc children接口；私有限定复核保留计时/必需系统监控和原5%/四配对筛选，RSS/HWM明确不可用，138项原始清单通过，没有重采GPU。原失败封存，不能宣称原严格审计通过。

新完整Engine SHA3fdf95096f0958473c0cd2b997188164209ea8ad01f04c02d04461ec38ce83e9，548张val AP28.121780%/AP5048.088977%，相对FP16 b4 AP损失0.412923pp，各类均过原线。INT8/FP16有效MAC90.583635%/9.131294%保持，零MAC0。原Runtime SHA7bf4bc8e2450ffa932b8830d659c005f147ab6cd9f833efaec53f61c04e56f9f与version3库SHAb5ea8b913bec04814012639f6af593e29f5f2e7b57f79ccd2ee3c269bbdb3d62共同组成运行身份，两版同一LD_PRELOAD。新旧两个完整Engine的同轮对照并非仅有地址差；局部旧/新Plugin才隔离地址因素，块外27处Tactic/36处构建签名变化也记录。

用户已完成run_full.sh，16轮/2份Profile、6400批/25600图、271项正式清单两端独立RAW审计通过。正式直接Runtime PID RSS/HWM有效，18个进程退出0，无剩余采集任务；勿重启任何入口/worker。RAW物理保护仍0.01ms，历史85/921与旧兼容警告根因保持开放。完整吞吐、批Mean/P95/P99、温功频率、内存和局部路径归因见[正式JSON](docs/results/modelopt-address-performance-2026-10-27.json)及[性能文档](docs/performance-optimization.md#固定形状残差寻址2026-10-27)。决定理由：C1容量仅+0.036%，四组配对有一组退化，未形成可信收益；C2容量−0.451%，四组均退化。局部替换集合虽更快，仍被邻域和块外原生实现成本抵消，故不采用。 未替换部署或宣布四路达标。

24项新工具检查、53项READY主机哈希/43项运行闭包/板端67项实际资产已通过。质量3278项中3277项、局部资格208项、上一批3480项和27核心原封核验；一份pulled准备探针缓存被最终rsync刷新，旧字节未找回，原快照/首失败及QUALITY_CACHE_RECONCILIATION.json保留。刷新内容与READY/原件/stage一致，53项正式绑定和271项raw严格通过，不能宣称全部质量快照逐字节保持；最终`RESULT_FROZEN.json`封存本批、四份公开JSON/十份源码及六文档快照，`FINAL_INTEGRITY.json`记录核验。下一大步建议model.0输入量化/CHW4→CHW32 packing的完整边界融合：先现有数据拆解和局部逐值参考，再测准备+Conv总成本，不能免费排除预量化/packing；通过才建全Engine/val/C1/C2。先说明产物与成功线并等确认；本轮未执行。不要扩大标量Plugin、补零或重跑无益Graph/tiling/64KiB/全局Builder/旧NCU。最终仍四路720p各15 FPS/60 FPS及72 FPS容量。

**10-27最新终态：原48通道model.2残差融合完整实验已结束，当前实现不采用。** 用户已完成run_fusion.sh，16轮/2份独立Profile、6400批/25600图均已取回并通过两端独立RAW审计，271项正式清单通过，18个进程退出0，无剩余采集任务，勿重启任何入口。新批次`outputs/modelopt_fusion_20261027_v1/`只替换第一条SiLU/DQ/Add/Q为CHW32 PluginV3 version2；原权重/尺度/48通道/640/有效MAC保持。原生4915200有效元素逐值一致；候选548张val AP28.120879%/AP50=48.089781%，全部原门槛通过，控制raw与原参照逐字节一致。首版3557处差1和编译/fixture故障均保留。

正式容量无提升，保留原Builder5参照；完整吞吐、RAW批Mean/P95/P99、CPU/GPU温度/功耗/频率、RSS/HWM/context需求、逐类AP在[本轮实测JSON](docs/results/modelopt-residual-fusion-performance-2026-10-27.json)及[性能主文档](docs/performance-optimization.md#原48通道残差布局融合2026-10-27)。Reformat130→126且其Profile总成本下降，但Plugin自身消耗大部分原4层预算；块外12处Tactic/20处签名改变也保留，不把全Engine差唯一归因于局部。INT8/FP16有效MAC占比90.583635%/9.131294%不变，额外零MAC为0。原Runtime与27核心不改，Plugin独立库SHA/版本/相同LD_PRELOAD共同组成两版实际身份，不可只核二进制。

质量阶段2994项在`QUALITY_FROZEN.json`，本轮最终证据/两份公开JSON/源码与五份主文档快照在`RESULT_FROZEN.json`，完整性见`FINAL_INTEGRITY.json`。READY仍绑定52项主机输入/源码；不得修改调用快照或库后复用旧资格。正式结束后只用cuobjdump离线查看sm87 SASS/resource，无新GPU/NCU：REG19、STACK/LOCAL/SHARED均0，仍有动态整数除法和标量计算；条件宽整数辅助路径不等于每元素都执行，不据此断言主要运行时瓶颈或occupancy。下一大步建议先固定48×160×160 CHW32寻址，复用小型原生参考逐值检查并测含布局的完整隔离邻域；局部收益成立后才构建全Engine/val/C1/C2，向量化另作单因素。不要扩展当前标量Plugin、重复补零/全局Builder/64KiB/Graph/tiling或采旧NCU。下一新的大步先说明产物和成功标准，等用户确认；当前本轮收尾已授权。旧85/921计时和旧兼容警告根因仍未解决，不清除。

**上一批10-27已授权并完成：完整图/Engine审计后，直接实施一次有依据的单因素深度优化。** 用户明确本轮不做视频、不换YOLO26x、不改640、不训练、不盲搜全局参数；已授权独立修改、原生Builder5构建、完整val与C1/C2同轮对照，无需再次确认本轮实验方案。最终仍为四路720p各15 FPS及72 FPS容量余量。继续使用原AP/AP50/逐类门槛，不把“可以稍微降低”解释为自行放宽门槛。

新批次`outputs/modelopt_deep_20261027_v1/`：完整1192个ONNX节点、455原生层、130 Reformat、280对Q/DQ与83个既有回退边界已审计，候选排序见[离线分析JSON](docs/results/modelopt-deep-graph-analysis-2026-10-27.json)。原始全清单在`analysis/complete_graph_engine.json`，含每个Reformat的相邻层/shape/type/format、尺度、FP16回退归属和既有NCU证据。不把同格式copy当作可直接删除的冗余；三个等尺度Reshape已是NoOp，无直接DQ→Q或同源同参重复对。

本轮已实际派生`model.2.m.0`内部48→64补零候选，SHA c89f287197c9eb6a331e84a137aaca783a904e623f09c09c65761caee8250d15；外部96进/96出、原学习值/尺度/量化边界保持，7个Conv嵌入，额外1.8087936 GMAC/图（原有效MAC的1.864997%），填零开销必须独立记账。ONNX检查、5项嵌入保护、FP64局部参考逐值一致；8图实际主机CUDA Conv/MatMul执行已证，原生浮点路径仍可能变化，不能宣称主机数值无差或原生质量已过。原Engine/Runtime/27核心/属性板端身份一致，原生构建及548张val已完成。控制AP28.073562%，候选28.011383%，相对FP16 b4损失0.523320pp，超过原0.5pp门槛；候选不可采用。原质量保护拒绝记录保留，明确诊断模式经41项依赖/板端66项真实资产预检后，用户已完成run_deep.sh；16轮/2份Profile全部取回并通过两端独立RAW审计，25600图、271项正式原始清单、RAW/Event错误0、次级MONOTONIC观察0，勿重跑。默认level5继续为已过质量的容量参照，补零候选不采用；完整吞吐/批Mean/P95/P99、温功频率、RSS/HWM/context需求与局部成本见[本轮性能结果](docs/results/modelopt-deep-performance-2026-10-27.json)和性能主文档。本轮身份、原始证据和文档快照由`outputs/modelopt_deep_20261027_v1/RESULT_FROZEN.json`封存，以`FINAL_INTEGRITY.json`为最终完整性记录。没有视频或部署替换。复用原质量导出/计分与RAW采集/审计，新增图规范，实际16轮/2份独立Profile已完成，本轮没有新增NCU；当前无采集任务。下一步优先原48宽度的model.2残差/Concat布局融合，再研究输入量化/packing；不能扩大补零或重复全局64KiB/Graph/tiling。下一新的大步按原协作要求先给产物和成功标准，再等确认。

**当前标准已由用户改为四路各15 FPS、总检测吞吐量≥60 FPS，并确认优秀完整流水线容量≥72 FPS（20%余量）。** 四路本地H.264/1280×720、模型640×640、计划释放→结果可用的端到端口径、基础Mean150/P95200/P99300ms/零丢帧/1小时及优秀Mean100/P95150/P99200ms/24小时保持。现行要求以[当前标准JSON](docs/results/four-stream-targets-2026-10-26.json)和[README验收表](README.md#四路720p实时检测目标2026-10-26修订)为准；下文96/115及四路24 FPS是历史实验目标，冻结JSON/SVG与原始数据不改。输入源固定15 FPS，不因队列拥塞放慢或跳帧；若原素材为24 FPS，后续先按原时间轴离线选帧制备并冻结15 FPS文件/映射，再按全部输入帧核算零丢帧。

10-26标准修订时仅维护要求及可达性判断，未运行新GPU/视频任务；10-27另行授权的实际优化见顶部。保留YOLO26x/ModelOpt B默认level5参照，原96 FPS下提出的YOLO26l训练评估暂缓。已有纯推理结果仍不足以证明新目标达标，全部精度门槛和INT8计算代价账本不变。本轮之外的新大步仍须先给操作、产物和正确结果并等确认，不把改帧率当作授权训练或重复已结束实验。

**上一批终态（10-26）：64KiB候选的8轮正式容量、2份Profile和六热点已全部采完、取回并完成两端独立审计；本轮不采用64KiB。** 当前批次`outputs/modelopt_shmem_20261026_v1/`的正式172项、counter555项原始清单通过，3200批/12800图、84项指标、54次选定热点重放及新映射另1批raw均匹配；无GPU/后台采集任务。本轮3754份本地证据及两份公开JSON/SVG已在RESULT_FROZEN.json封存并核验。AP28.094529%、INT8/FP16 MAC仍90.583635%/9.131294%，但同轮容量与尾延迟退化。两个卷积共享内存降为49KiB、warp驻留提高，Tensor管线活跃却下降，具体tile/grid变化和完整温度/功耗/频率见[性能主文档](docs/performance-optimization.md)及[精选结果](docs/results/modelopt-shmem-performance-2026-10-26.json)。默认level5只保留为当前容量参照，未替换部署Engine，仍未达四路目标。

**上一大步（builder3→5）已完成：8轮正式容量、2份Profile与6份硬件计数器均已审计，勿重复任何旧采集入口。** 单批目录`counter_hotspots_single_20261026_v1/`取得6份真实报告/84项指标，主机与板端summary逐字节一致，546项原始清单通过；54次重放均≥50批/2000ms预热、只排空1批，全部4图raw与各自旧参照逐字节一致。原200/89/246份冻结文件不变，本轮562份文件封存在`COUNTER_SINGLE_FROZEN.json`。当前采集/NCU/测器/watch均结束（watch39489已退出）。没有重跑正式容量、Profile、全val、ModelOpt量化或Engine构建。

硬件判读：model.2 cv2寄存器分配248/线程、共享内存含驱动65KiB，均限2块/SM，warp约16.34%、Tensor约55.75%；model.5为97KiB、限1块/SM，但Tensor约89.4–89.6%、math throttle约36–37%，不能只凭低占用判低效。实际CHW4→CHW32转换warp约92%、long scoreboard约58%，支持访问依赖压力，不证明DRAM饱和。两版所选3个函数/启动资源相同，不把NCU时差当正式加速比。Conv的IMMA/BMMA族计数为3,686,400/8,294,400、HMMA/HFMA2.MMA族0；转换后者409,600，现有报告无SASS，CPU导出已证缺失，未重采，不能直接归为FP16 Conv或改变MAC分母。完整温度/功耗/频率和限制见性能主文档终态及精选JSON。

故障历史全部保留：最初application-only截获初始化800；其后两份512-kernel映射取得但CLI富NVTX CSV转义异常，官方二进制API离线恢复（`COUNTER_RETRY1_FROZEN.json`89份）；v2六热点各240秒超时、14项全缺（`COUNTER_HOTSPOTS_V2_FROZEN.json`246份），重放尾部仍100批导致58–73秒/次循环。独立counter模式缩成1批后实际成功。曾准备--kill候选，但移动平台不支持其结合application replay，部署/GPU执行前已拒绝；`counter_hotspots_20261026_v3_early_stop/`入口禁用且无有效READY，勿运行。

独立诊断binary SHA92526377e4e5970b2feb537f49ca4377bd7fd54937194466e360074b6c317f1d，原正式Runtime SHA7bf4bc8e2450ffa932b8830d659c005f147ab6cd9f833efaec53f61c04e56f9f；原27核心/Engine/预热/allocator保持。公开`tools/optimization_runtime/single_batch_counter.patch`生成的私有源码与实际编译源码逐字节一致；诊断source/限定四图gate在`counter_single_batch_20261026_v1/`，不充当新Runtime完整val或吞吐资格。公开counter工具有首份payload门槛和限定诊断身份审计；原callers/READY不改，不用旧READY核对维护后的公共源。

**64KiB模型准备已完成，现正式性能也已审计（详见开头）。** 新批次`outputs/modelopt_shmem_20261026_v1/`，控制为现有builder5默认上限，候选仅设tacticSharedMem64KiB，其他参数及B图不变。新Engine SHA d1c19f1e2921bf35a02dccebc40b7dd5cb1e84d2f9aa360199a56c0cd622a73d；AP28.094529%、AP5048.076689%，对FP16 b1/b4全部线通过，INT8/FP16 MAC仍90.583635%/9.131294%，未知/混合0.285071%。控制本轮548张raw/metadata与原level5逐字节一致，原分数适用。两版独立counter入口4图输入/raw一致、仅1批，未重编译Runtime。首次logs目录缺失在GPU启动前失败并保留，attempt2成功；构建10条Myelin策略跳过保留，最终退出0。新Engine质量日志无兼容性警告，默认控制仍有，未据此解除旧警告根因。

**正式启动缺文件故障已修复，用户已重新认证并完成本轮采集；勿重复入口。** 原89/77项预检只验证清单内哈希，漏掉顶层ncu_plan.json，不能当完整性通过。用户启动后在读配置处失败，未创建正式/counter measurement，未开始GPU推理。原READY/调用快照/失败日志两端封存：主机`missing_plan_repair_20261026_v1/BEFORE_FROZEN.json`86项，板端`failures/missing_ncu_plan_20261026_v1/FROZEN.json`46项。

修复后READY为主机93项/板端78项，强制覆盖76项运行输入；真实入口--preflight-only走通计划生成/71项资产/设备属性/策略检查，13项新保护及18项既有检查通过。用户已重新执行并完成；原27核心/1097旧冻结文件、两Engine/两Runtime、旧映射/API不变。当前正式和counter两组主机/板端summary逐字节一致，无认证错误、RAW物理失败或Event错误，本轮MONOTONIC次级超差0；正式/C1/C2 Profile和NCU诊断分别记账，不能混算视频FPS。计数器54次重放raw及新512-kernel映射另1次单批raw均一致。原失败快照86/46份保持，全部源日志保留，正式与counter各自原始清单172/555项。`run_shmem.sh`已有measurement并已结束，勿重跑，后续只读分析无需再认证/采集。

10-26隔夜恢复的totalGlobalMem增加4096字节仅为观察；其余已记录CUDA/TRT属性相同，两版均有加载兼容性警告。四组八图及两版各548张完整val与各自前日输入/raw/metadata逐字节一致，2314项新回归清单已核对；旧快照在两端`pre_resume_20261026/`保存后重绑定当前完整快照，未放宽属性检查，具体因果未证明。后续仅为当前环境的同轮工程对照，不标记最终兼容验收。

## 1. 新对话先做什么

1. 读取本文件，确认项目仍位于 `/home/zls/workspace/Jetson-VisDrone`，先看 `git status --short`，保护已有修改。
2. 阅读下面的主文档，核对是否已有更新的实验结果；不要照着旧“下一步”重复执行。
3. 向用户说明下一大步的目的、操作、产物和成功标准，得到确认后执行。现有 FP16 关键基线与一次逐层分析已完成；用户已明确 INT8 采用 NVIDIA ModelOpt、以 Jetson 为目标，并要求解释每个参数选择。当前按用户补充采用主机 GPU ModelOpt 校准/导出、Jetson 原生构建/验收的分工，冻结依赖并说明首版参数，不重复询问工具选择。

| 文档 | 用途 |
|---|---|
| [README](/home/zls/workspace/Jetson-VisDrone/README.md) | 项目全貌、当前状态和入口 |
| [开发与部署](/home/zls/workspace/Jetson-VisDrone/docs/development.md) | 环境、连接、命令、故障恢复 |
| [模型分析](/home/zls/workspace/Jetson-VisDrone/docs/model-analysis.md) | PT → FP32 ONNX → TRT FP32 → mixed FP16，每步结构、变化、对照和下一步 |
| [性能优化全过程](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md) | Python → C++ → CUDA → FP16；问题、分析、措施、验证，全部速度/内存/资源结果 |
| [精度与正确性](/home/zls/workspace/Jetson-VisDrone/docs/accuracy-validation.md) | 输入回归、官方源码计分、完整质量和待办 |

## 2. 用户的工作与教学要求

- 使用中文，先明确告诉用户怎么做，再解释原因。每一步可以大一些，提供完整可执行的代码块，并说明运行后看到什么才是正确结果。
- **每一个新的大步执行前，先说明计划，等用户确认。** 同一已确认大步内的检查、修复和验证连续完成，不反复询问。
- 实际检查 → 数据分析 → 找出问题 → 提出措施 → 实施 → 验证。优先复用源码、环境、模型和 Engine；不凭结构猜测运行瓶颈。
- **以 Jetson 上的精度、延迟、内存、功耗和真实算子支持决定方案，采用 NVIDIA ModelOpt。不能因主机 CPU 更容易跑通而另选量化工具、校准/调优路线或用主机计时代表 Jetson。** 主机可以运行 ModelOpt 校准与 Q/DQ 导出，CPU/GPU EP 按实际能力和数值支持选择；以 Jetson 为目标不要求所有步骤都在板端。目标 Engine 的构建、布局候选计时和验收在 Jetson。
- **每个有影响的参数都解释“选了什么、为什么、代价、怎样验证/何时调整”，包括影响结果的默认值。** 区分已验证结论、首版实验假设与尚待探测的版本/EP 能力；不把 Entropy、256 图或 Autotune default 宣称为已证明最优。
- 每完成一个阶段，简洁展示真实结果、结论与限制，再确定下一大步。每次优化改变一个主要因素，无收益也如实记录。
- 用户已补充：**AP恢复与牺牲的INT8计算必须同时比较。** 全部精度线通过后，优先在Jetson测试高精度保留代价较小的候选；用MAC加权筛选、原生Inspector格式和实测延迟分别记账，不能用Q/DQ对数或层数代替计算量，也不能由MAC直接推导速度。
- **凡是报告测速，必须同时交代温度、实际功耗和频率。** 记录 CPU/GPU 温度与板级输入功耗的 min/mean/max、CPU/GPU/EMC 频率范围、功耗模式、采样周期、测量窗口；尽量记录利用率、共享 RAM、进程 RSS。缺项写“未采集”，不能写成零。
- 日常内容维护在上述五份主文档；详细性能和内存演进集中在性能文档，避免继续增加零散说明。小型 JSON/SVG 在 `docs/results/`，完整原始证据在忽略的 `outputs/`。本文件是交接用途的辅助文件。
- 用户需要在阶段完成、适合提交 GitHub 时得到提醒；未经请求不自行 commit/push。数据、权重、Engine、raw 输出和大日志不上传 GitHub。
- 用户主要在 VS Code 终端操作，必要时自行输入 SSH/sudo 密码。不要让用户把密码发到对话。
- **系统完整 stdout/stderr 写入每批次日志文件；板端落盘后自动取回，助手自己读取并分析。** 终端仅给简短状态和路径，不再要求用户手工粘贴大段输出。日志、结构化 JSON、退出码和完成标记分别保留，失败也尝试取回；密码不记录。

## 3. 项目目标与当前边界

用 YOLO26x/VisDrone 完成 Jetson 目标检测，理解并记录模型分析、TensorRT 优化、瓶颈定位、量化与部署的完整工程过程。

**现有 mixed FP16 Engine 的关键基线与一次逐层 Profile 已于 2026-10-22 完成并通过独立审计；用户于 10-23 指定首版 INT8 使用 ModelOpt，并要求按 Jetson 优化及解释参数。** 首版完整val失败后，条件敏感度研究已得到两版Jetson完整val全部质量线通过的候选；10-24当前原生副本再次通过完整val，四版同轮纯推理、完整图片请求和独立Profile已审计，A/B满足当前短测目标。长期部署及历史异常根因仍待验收/定位，最新状态见第10节。主机GPU准备、Jetson原生构建/验收，不要求先在板端安装完整量化工具栈。复用模型与已验收Engine，不在没有证据时修改网络结构；无需先完成全部FP16优化、CUDA Kernel重写或完整Nsight分析。

用户于 2026-10-22 要求将最新建议纳入交接，顺序为：**FP16 关键基线 + 一次逐层分析（已完成） → 首版 INT8 PTQ → 根据精度与速度结果做针对性分析/优化 → 视频与长时部署**。第 9 节是已完成一步的证据，第 10 节说明下一步 INT8 的安排和后续判断。

原生 PT 全量精度参照可以提前或在上述过程中补齐，是最终判断模型精度损失的依据。它尚未完成时，首版 INT8 可先相对已有 FP16/FP32 做可行性对照，但不能把这个结果宣称为已相对原始 best.pt 完成最终质量验收。

## 4. 路径、环境与 SSH

| 项目 | 路径/信息 |
|---|---|
| 主机仓库 | `/home/zls/workspace/Jetson-VisDrone` |
| 外部资产 | `/home/zls/workspace/visdrone-assets` |
| 主机 Python | `/home/zls/workspace/Jetson-VisDrone/.venv/bin/python`，CPU 环境 |
| Jetson SSH | `zhang@192.168.50.2` |
| Jetson 仓库 | `/home/zhang/Jetson-VisDrone` |
| Jetson GPU Python | `/home/zhang/.venvs/jetson-visdrone-gpu/bin/python` |
| Jetson 推理程序 | `/home/zhang/Jetson-VisDrone/build-jetson/detect_images` |

主机历史 `.venv` 分析环境：Python 3.12.14、torch 2.14.0+cpu、Ultralytics 8.4.163、ONNX 1.23.0，无本地 TensorRT。主机实际有 RTX 2070 SUPER（CC7.5/8GB）；新隔离 ModelOpt 环境用 ORT CUDA EP 运行校准，不根据 CPU Torch 或沙箱 nvidia-smi 失败推断主机无 GPU。

板端历史验收环境：Orin CC8.7、Ubuntu 24.04.4/aarch64、JetPack 7.2.1/L4T 39.2.1、CUDA Toolkit 13.2.2、TensorRT 10.16.2.10；GPU venv 为 Python 3.12.3、torch 2.14.0+cu130、torchvision 0.29.0+cu130、Ultralytics 8.4.163、opencv-python 4.11.0.86。这些是历史记录，重新测量前检查当前实际环境。

SSH 曾遇到全局配置权限和连接关闭问题，使用 `ssh -F /dev/null -o IdentitiesOnly=yes zhang@192.168.50.2`。用户最后确认地址不变且可以交互登录；工具会话此前没有可用的免密认证。连接状态可能变化，本次写交接没有重新连接板子。认证失败不能认定 Engine 不兼容。

## 5. 模型身份与不可混淆的契约

| 产物 | 位置 | SHA256 |
|---|---|---|
| best.pt | `/home/zls/workspace/visdrone-assets/models/yolo26x-visdrone/best.pt` | `0292dfafe94d08ba9db9cecbef482f1c0dc156e1575284cd2ba6f28547723936` |
| FP32 ONNX | `/home/zls/workspace/Jetson-VisDrone/models/visdrone-yolo26x.onnx` | `0fa60b36521d04ca65b6647dcb12c760f0eb0656dd8f891f41ef9cc458122847` |
| TRT FP32 | 板端 `/home/zhang/Jetson-VisDrone/outputs/trt_quality_20261019_v2/engine/model.engine` | `3512fe707a55ef11f918a43f50cf6a41753e2c0c8e8f03e1d52ce8b096d53374` |
| mixed FP16 | 板端 `/home/zhang/Jetson-VisDrone/outputs/trt_fp16_20261019/engine/model.engine` | `561dc85a3f279875dcf8751236ed4c09bebba2f6b5d860daa54961e7fc07870b` |

- 固定输入：`images` FP32 `[1,3,640,640]`；输出：`output0` FP32 `[1,15,8400]`，4 个 xywh 通道加 11 个类别分数。
- 当前是 **raw One-to-Many + 外部 class-aware NMS**。模型 11 类含 `others`；官方 DET 主任务统计十类。忽略区和类别映射按精度文档处理。
- 部署/速度后处理：conf=.25、IoU=.7、max_det=300；完整质量：.001/.7/8400。不能混用两套结果范围。
- 预处理：OpenCV BGR → 居中 letterbox/114 填充 → RGB CHW FP32 `/255`；尺寸取整、插值和边界行为必须匹配。
- Ultralytics 固定 8.4.163。当前导出 `nms=None` 选择 raw O2M，`nms=False` 会选择可用的 NMS-free head。不要随意替换参数；`[1,300,6]` 不符合当前 runtime 契约。
- FP32/FP16 Engine 都从同一个 FP32 ONNX 分别构建。mixed FP16 启用 `--fp16`、保留 FP32 I/O、禁用 TF32；不是所有层/累加器均已证明为 FP16。

## 6. 已完成的模型分析

实际分析读取权重、固定版本源码、ONNX 和已有 Inspector；没有依赖必须存在的某个 `model_structure.json`。

- 原始对象：58,833,978 参数、178 个 BN、208.018944 GFLOPs；实际 Detect 为 `end2end=False`、`reg_max=1`、DFL=Identity，保留 O2O。
- fuse 推理路径：55,646,253 参数、0 个 BN、193.9728384 GFLOPs，删除不用的 O2O。**参数减少不是 FP16 造成的。** PyTorchBackend 默认也 fuse，不能说旧 Python 基线浪费执行了双头。
- FLOPs 仅计 Conv/MatMul、2 FLOPs/MAC，不含 bias、激活、Softmax、池化、Resize、Concat、解码和复制。PT 与 ONNX 此口径一致。
- 原始/fuse 的零输入 allclose 已通过；这不是完整图片/质量验证。融合 PT↔ONNX 的完整数值和质量参照尚未补齐。
- ONNX：630 节点，55,646,253 初始化元素，无 BN/O2O 命名节点/NMS。TRT FP32：601 条目；FP16：334 条目，其中 Reformat 68。节点/层数不等于运行耗时或计算量降低。
- Backbone 0–10，Neck 11–22，Detect 23 接收 16/19/22。高计算量 C3k2、大特征图和 Reformat 仅是待 profile 候选，不能宣布已定位瓶颈。
- Inspector 中 `output0` 的 `[1,11,8400]`、`[1,4,8400]` 是 Concat 别名片段；完整绑定仍为 `[1,15,8400]`，要用运行日志/Engine API 再核对。

入口：[analyze_fp16_project.py](/home/zls/workspace/Jetson-VisDrone/tools/analyze_fp16_project.py)；公开证据：[结构 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/model-structure-2026-10-21.json)。完整结果在 `/home/zls/workspace/Jetson-VisDrone/outputs/model_fp16_analysis_20261021/`。

## 7. 已完成的性能实验与限制

正式批次：`outputs/pipeline_20261019_abcd/`，ABCDDCBA 八轮，固定 16 张真实 JPEG，batch1/640，每轮预热 50、正式 400，每阶段 800，总计 3200 请求；25W 模式 id1，四线程，缓存已热但每次仍解码，无绘图/逐请求日志开销。

| 阶段 | Mean ms | P50 ms | P95 ms | 请求/秒 |
|---|---:|---:|---:|---:|
| A Python / PyTorch FP32 | 254.043 | 253.858 | 271.349 | 3.935 |
| B C++ / TRT FP32 / CPU 预处理 | 190.396 | 189.810 | 217.499 | 5.249 |
| C C++ / TRT FP32 / CUDA 预处理 | 184.702 | 184.548 | 211.932 | 5.414 |
| D C++ / TRT mixed FP16 / CUDA 预处理 | 53.485 | 53.889 | 79.860 | 18.692 |

下表温度/实际板级输入功耗依次为 min/mean/max；100ms 名义采样，时间戳分辨率 1 秒、正式窗口边界不确定性≤1秒，均值按样本数加权。

| 阶段 | CPU °C | GPU °C | 实际板级 W | 样本 |
|---|---|---|---|---:|
| A | 49.875/56.012/58.687 | 52.062/59.406/62.250 | 9.936/17.110/17.625 | 1779 |
| B | 55.468/56.619/57.718 | 58.375/60.216/61.500 | 12.991/16.301/16.948 | 1339 |
| C | 55.906/56.584/57.468 | 58.968/60.272/61.312 | 13.544/16.615/17.183 | 1295 |
| D | 55.562/55.987/56.437 | 57.437/59.066/59.937 | 12.379/15.378/15.914 | 379 |

| 阶段 | 活跃 CPU MHz | GPU MHz | EMC MHz | 功耗模式 |
|---|---|---|---|---|
| A | 728–1344 | 305–917 | 2133–3199 | 25W，id1 |
| B | 729–1344 | 611–917 | 2133–3199 | 25W，id1 |
| C | 729–1344 | 901–917 | 2133–3199 | 25W，id1 |
| D | 364–1344 | 509–917 | 3199 | 25W，id1 |

A→D 为 4.750×；C→D 为 3.453×。A→B 同时改变语言、后端、后处理和内存，不能称为 C++ 单独收益；B→C 改预处理，C→D 切换 Engine 精度配置。两轮/阶段不证明长期稳定、统计显著或无降频，图片请求率不等于真实视频 FPS。

对 D 历史两轮的离线重算：推理 CUDA-event 区间平均 34.886330ms，读图/解码 16.288770ms，完整请求 53.484600ms；前两项约占完整请求 65.23%/30.46%，细分计时存在包含关系，不能全表求和。GPU 利用率均值 68.361%，系统 CPU 平均 8.676%，共享 RAM 已用 min/mean/max=1749/1995.121/2028MB，总量 7485MB；这些不是进程独占资源。进程 RSS、Engine 分配量仍未采集。

独立 trtexec 纯推理与逐层实测已于 10-22 完成，见第 9 节及性能主文档。不能把它与本节 10-19 的应用计时拼接计算新加速比；68 个 Reformat 的成本现已有实测，不再仅由数量或 GFLOPs 推断。

证据：[四阶段 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/optimization-four-stage-2026-10-19.json)、[FP16 重算 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/fp16-baseline-2026-10-21.json)；正式原始结果在 `/home/zls/workspace/Jetson-VisDrone/outputs/pipeline_20261019_abcd/`，冻结归档在 `outputs/pipeline_milestone_20261019_abcd/`。不同日期/工作负载/频率批次不能拼接计算加速比。

## 8. 精度已完成什么，尚缺什么

val=548 张、test-dev=1610 张，使用固定官方 DET 源码的 Python 移植协议 `visdrone-det-toolkit-0054457-python-port`，官方源码 commit 为 `005445782213e20cb91bc50a597db3dd949e749a`。

| 划分 | ONNX AP50–95 % | TRT FP32 % | mixed FP16 % | FP16−FP32 百分点 |
|---|---:|---:|---:|---:|
| val | 28.511637 | 28.511697 | 28.507261 | −0.004436 |
| test-dev | 26.101467 | 26.101465 | 26.096381 | −0.005084 |

完整 ONNX↔TRT FP32、TRT FP32↔FP16 均通过绝对 AP 差≤0.1 个百分点的项目检查线；不是官方阈值，也不代表每个框或每类指标不变。

**原生 best.pt 全量 AP、完整 Precision/Recall、小目标/密集目标专项和实际 MATLAB 运行时对照仍待完成。** 不把 ONNX 的成绩直接标为 PT 成绩，不宣称已相对原生 PT 完成 FP16 无损证明。Python 移植通过独立 Python 参考与边界测试不等于已由 MATLAB 验证。

已有 ONNX/TRT FP32/FP16 全量结果可以作为首版 INT8 的可追溯参照；新实验须标明参照身份和验证范围。原生 PT 参照继续补齐，最终精度结论需要覆盖这条验证链路；不以“PT 待补”为由无限期推迟 INT8 可行性实验。

旧 FP16 质量 JSON 的 `performance_pending` 是历史状态；之后已完成正式四阶段测速，以独立性能 JSON 为准，不能为更新状态而改写旧证据。

## 9. 已完成：现有 FP16 独立计时与逐层 Profile

已准备工具：[启动脚本](/home/zls/workspace/Jetson-VisDrone/tools/run_fp16_engine_profile.sh)、[采集与审计](/home/zls/workspace/Jetson-VisDrone/tools/fp16_engine_profile.py)、[15 项专用测试](/home/zls/workspace/Jetson-VisDrone/tests/fp16_engine_profile_test.py)。2026-10-21 的历史检查共 22 项通过，记录在 [工具准备 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/fp16-profile-tools-2026-10-21.json)；10-22 修复隔离快照依赖后共 23 项通过，记录在[修复 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/fp16-profile-tools-2026-10-22.json)，均不是 GPU 验收。

2026-10-22 最初检查仅找到准备目录；随后已完成批次 `fp16_profile_20261022_142237_depsfix`，本地有正式 `PROFILE_COMPLETE.txt`、summary/report 和三份层表。**新对话先读取这些已有结果，不重复安排采集。**

2026-10-22 用户确认本大步后，交互登录成功，检查显示 `NO_EXISTING_PROFILE_EVIDENCE`。首次批次 `fp16_profile_20261022_141432` 因私有快照漏依赖在导入阶段失败；补齐三个传递依赖并通过 23 项工具检查后，新批次 `fp16_profile_20261022_142237_depsfix` 已完成三轮各 400 次正式纯推理和一次独立逐层 Profile，板端及主机审计均通过。随后在完整副本上再次独立审计，68 个清单条目通过，summary/report/三份层表与原文件逐字节一致，原目录全部 81 个文件保持不变。Engine、输入、九个调用源文件、27 个质量链路源码与前后资产身份均核对通过。

正式资源、进程 RSS、context 分配日志和独立诊断资源均已取得；334 个层条目全部匹配 Inspector，但 12 个 kgen 的 PT 模块归属仍保留为 unattributed。三轮短测没有需先排除的大幅未解释波动，满足本大步范围；不据此宣称长期稳定或无降频。完整数字与温度/功耗/频率统一见[性能主文档](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md#fp16-独立测速与逐层结果2026-10-22)和[实测 JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/fp16-engine-profile-2026-10-22.json)。当前继续点见第10节最新完成项：两版ModelOpt条件回退候选的当前原生val与纯推理/图片请求短测门槛已通过，长期部署和PT全量参照继续补齐。

文档准备记录在 `outputs/fp16_profile_readiness_20261022_140936/`，依赖修复在 `outputs/fp16_profile_import_fix_20261022_141711/`，本轮分析、副本和原始保护哈希在 `outputs/fp16_profile_review_20261022_142705/`。旧失败目录、历史 JSON 和冻结归档不改写。

若以后确需新建独立 FP16 批次，在主机 VS Code 的交互终端使用[采集复现命令](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md#fp16-独立采集工具与复现)，按提示输入 SSH/sudo 密码；先停止其他推理负载。该命令先查板端证据，找到则打印路径并停止新采集；SSH 失败立即停止。当前结果已完整取回，日常复审使用性能主文档的副本审计命令即可，不需要重新登录。

下面仅保留未来确需新批次时的采集入口，当前已完成批次无需运行：

```bash
(
  set -euo pipefail
  cd /home/zls/workspace/Jetson-VisDrone
  profile_batch="fp16_profile_$(date +%Y%m%d_%H%M%S)"
  bash tools/run_fp16_engine_profile.sh zhang@192.168.50.2 "$profile_batch"
  cat "outputs/$profile_batch/measurement/PROFILE_COMPLETE.txt"
  cat "outputs/$profile_batch/measurement/report.md"
)
```

正确顺序是 `[host 1/4]` 私有调用快照同步 → `[host 2/4]` 预检和采集 → `[host 3/4]` 取回 → `[host 4/4]` 主机审计，最终出现：

```text
PASS: existing FP16 pure inference, separate per-layer profile and formal-interior monitoring audited.
```

关键条件与解释：

- 只加载现有 accepted FP16 Engine，不重新导出/构建，不改功耗模式或锁频。使用固定真实 `scene.input.bin`，不是随机输入。
- 三轮正式纯推理，另起一轮逐层 profile；warmUp=2000**毫秒**，iterations 至少 400、记录实际次数，单 stream、`--noDataTransfers`，无 CUDA Graph/spin wait。不要写成严格预热 50 次/正式恰好 400 次。
- Profile 采用 `--separateProfileRun`，与正式基线分开；诊断进程的整段资源也单独报告。
- 100ms 监控；正式资源使用保守内部时间窗口。进程生命周期 VmHWM 包含加载/预热，系统共享 RAM 不等于模型独占显存，缺失内存数据不能填零。
- trtexec 的 managed I/O/预先 enqueue 与阻塞 C++ pinned 路径边界不同，不能把二者计时差直接称为优化收益。
- 输出在 `outputs/<批次>/measurement/`：`summary.json`、`report.md`、`layers.derived.csv`、`layer_types.derived.csv`、`modules.derived.csv`、原始时间/监控和 `PROFILE_COMPLETE.txt`。
- 完成后按真实耗时排序，区分跨模块融合和未映射项，保留 FP16 原始结果与 Engine 身份。详情以性能文档为准。

这一大步的完成范围：现有 Engine 成功加载、三轮正式基线和独立逐层 Profile 审计通过、关键资源与测量边界明确，能够说明主要层/pipeline 开销及测量波动。若出现无法解释的波动、缺失必需监控或审计失败，先排除这些影响对照有效性的问题。

达到上述范围后，下一大步就可以提出首版 INT8 实验并请用户确认。**不要求先把 FP16 每一层优化完成，也不要求先消除所有 Reformat 或获得完整 kernel 级分析。** Nsight、CUDA Kernel 或深度内存优化，按后续对照结果和实际证据决定。

## 10. FP16 分析后怎样推进 INT8

### 首版 INT8 的目的与固定条件

2026-10-23 最新选择：**使用 NVIDIA ModelOpt，以 Jetson 部署效果为目标。** 首选 `accepted FP32 ONNX → ModelOpt ONNX INT8 Q/DQ → Jetson 原生 TensorRT`，沿用原图是为了固定已验收的 head/接口和归因，而非主机方便。主机 GPU 进行校准和导出，Jetson 构建与验收；首版关闭 Autotune、保留默认布局，需要时才按板端实际时延评估 Autotune default；高精度路径初版 FP16、FP32 I/O，按数据决定后续 FP16 I/O 等单因素实验。校准首先 Entropy、256 图/种子 20261022，理由、代价、扩图与 Max 对照条件见[完整参数记录](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md#modelopt-路线与参数选择2026-10-23)。每次偏离和影响结果的默认值也需解释。

工作区存在旧 [ORT 主机准备记录](/home/zls/workspace/Jetson-VisDrone/docs/results/int8-ptq-preparation-2026-10-22.json)：用 `quantize_static`、MinMax 和仅 Conv 插点得到 Q/DQ 图，没有板端 Engine/质量/速度结果，不能当作 ModelOpt 结果；原目录保留，不重用其中的尺度。其引用的三个 INT8 工具脚本当前不在工作区，新路线已单独准备 ModelOpt 工具。ModelOpt 的内部 ORT EP 使用与旧的直接 ORT 量化器不同，不要仅凭日志出现 ORT 就混淆路线。

用户随后执行并粘贴板端探测报告：GPU venv 缺 ModelOpt、ONNX、ORT、TensorRT Python 和 CuPy，Torch 能发现 Orin 但有 CC8.7 警告；不据此否定历史 GPU 实算或系统 TensorRT。旧采集器因 PTY 合流误判 JSON 并漏存文件，已修复为远端日志/JSON 分文件、非 PTY、失败也取回。用户粘贴证据明确标注来源，位于 `outputs/modelopt_host_split_20261023_v1/user_provided_capabilities.json`，不冒充完整原始日志。当前无需重复跑这次板端探测。

用户已确认继续，并强调使用本机 GPU 加快量化且保证 Jetson 实际可用。主机原 `.venv` 的 Torch/ORT 为 CPU 版，但受限会话查询失败不是无 GPU：隔离限制外已识别 RTX 2070 SUPER，CC7.5/8GB，驱动 595.99.02。新隔离环境 `outputs/modelopt_int8_20261023_v1/env/` 安装 ModelOpt 0.47.0、ORT GPU 1.24.4、ONNX 1.21.0 与 CUDA 12/cuDNN 9 运行库，不替换原环境。新批次已重建 256 图输入，通过四图固定预处理与 2158 张评价集图片的哈希隔离检查，且新旧 256 图张量逐值一致。GPU 依赖已安装且 pip check 通过；实际原模型的 166 个 Conv、6 个 MatMul 由 ORT CUDA 执行，单图 ModelOpt 静态检查通过，完整 256 图校准与 Jetson 原生 Engine/四图已完成，完整 val 精度未通过，性能正在单独诊断（详情见本节最新结果）。主机只导出 Q/DQ ONNX，不将桌面 Engine 或布局计时当 Orin 结果。本地前期选择保留在 `outputs/modelopt_decisions_20261023_v1/`，本次修正在 `outputs/modelopt_host_split_20261023_v1/`。

首版样本与检查线沿用此前建议：DET-train 固定 256 图、种子 20261022，完整质量与同批次 FP16/INT8 性能对照；阈值及产物详见[性能文档的下一步](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md#下一步与优化优先级)。ModelOpt 工具选择已由用户明确，具体参数须解释并在正式执行配置中冻结；目前仍是首版实验设定，不能当作已验证的最佳值或已有成绩。

第一版用于回答“能否以可接受的精度变化获得实际收益”，尚不预设 INT8 一定更快。确认当前 Jetson/TensorRT 的量化支持和实施方式后，准备来自 DET-train 的代表性校准数据，固定图片清单、哈希、随机种子及预处理；校准与诊断/最终评价数据分开。

保留未修改的 FP16 Engine 和原始基线。INT8 对照保持 batch、尺寸、head、输入/后处理、线程、功耗模式、负载、预热和测量口径一致，分别比较纯推理与完整端到端，不能让量化和解码/调度改造同时发生而混淆归因。预先明确可接受的 AP/逐类变化及性能目标；历史 FP16 的 0.1 个百分点检查线不会自动成为 INT8 的验收标准。

验收同时检查 mAP50、mAP50–95、逐类 AP、框/分数变化、小目标/密集场景，以及延迟/P50/P95、吞吐、内存、温度、实际功耗、频率和利用率。确认实际 INT8 计算覆盖和高精度保留路径，不仅依据 Engine 文件名判断。正式性能、逐层 Profile 和质量实验各自保留证据与范围。

### 性能问题与精度问题分别定位

**最耗时的层与量化后最敏感的层不一定相同。** FP16 Profile 用于建立性能参照和选择运行开销问题；INT8 掉点则需要检查量化误差。仅回头分析 FP16 耗时，无法解释 INT8 为什么损失精度。

| INT8 结果 | 优先分析什么 | 下一项措施 |
|---|---|---|
| 精度满足要求且有实际性能收益 | 收益是否可复现，逐类/场景有无隐患 | 保留该版本，补齐原生 PT 参照与完整验收，再做稳定性和部署验证 |
| 掉点超出要求，速度有收益 | 校准代表性、量化尺度、逐层输出误差、敏感层 | 先排除输入/head/后处理差异，再逐项调整校准；必要时让部分计算保留 FP16，若 PTQ 仍难达标再研究 QAT |
| 精度满足要求，速度无收益或更慢 | 实际 INT8 覆盖、Q/DQ/格式转换、融合及 pipeline 占比 | 用 profile/必要的时间线确认开销，针对性调整；没有收益可保留 FP16 |
| 精度和速度都不满足要求 | 分别验证量化误差与执行开销，确认实验条件 | 保存结果，先判断继续投入的价值，避免盲目增加优化复杂度 |

每次只改一个主要因素，按相同条件复测。量化不会直接消除 JPEG 解码、输入读取等开销，应结合端到端结果判断价值。

方法依据：NVIDIA 的 [TensorRT 10.x 量化说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html)指出，Q/DQ 的放置会影响精度与融合，不能有效融合时可能降低性能；[精度排查说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/accuracy-builder.html)建议比较层输出、改进代表性校准数据并研究精度调整。具体 API/工具在实验前按板端实际版本确认。

本节的 ModelOpt 首版已实际执行，结果与继续点见下文；旧 ORT 主机准备仅作历史证据。新对话先遵循本文件的最新顺序；其他主文档中较早的“FP16 优化后再量化”描述，不应解释为必须先完成所有 FP16 优化。

### 10-23 已执行结果与当前继续点

- 用户多次“继续”已确认本首版 INT8 大步；同一步的质量/性能取回、审计和文档记录连续完成，不再重复询问工具选择。新的优化实验仍先说明下一大步、产物和正确结果，等确认。
- 主机批次 `outputs/modelopt_int8_20261023_v1/`：ModelOpt 0.47.0、ORT GPU1.24.4、ONNX1.21.0、OpenCV4.11.0.86，独立 CUDA12/cuDNN9 运行库；原 `.venv` freeze 前后相同。真实 ORT profile 和三个校准 session 均有 CUDA166Conv/6MatMul，TorchCPU 不表示校准跑 CPU。
- 256张 DET-train，seed20261022，Entropy、batch1/640、非量化路径FP16、FP32 I/O、opset19、Autotune关闭，默认 TRT 适配分区。256个不同样本全部消费；新输入与旧张量逐值相同，四图max_abs0，val/test-dev的2158张图片哈希与校准图不重合。参数及默认值的理由见性能主文档。
- 最终Q/DQ SHA256 `58a79be844e439b4a9529b4f20cb28f31126a6851b306d9373c7ed3c72a6dcba`，363Q/363DQ/166Conv按通道INT8权重。只补回原names元数据，graph序列化SHA前后相同。ModelOpt写回主模型的错误与恢复见第11节，不描述为“主ONNX从未变动”。
- Jetson批次 `modelopt_int8_board_20261023_v1`，完整证据取回 `outputs/modelopt_int8_board_20261023_v1/pulled/`；原生 Engine SHA256 `7f73e2c4e4ec535efee717da2c90b83dcb1c7a84f90c2c69d58f5fce0522e658`，59277452字节；stronglyTyped/noTF32、workspace2048M。Inspector169个INT8计算格式条目，不能宣称所有融合指令/累加器INT8。部分Myelin tactic被跳过但最终构建成功，四图实际推理通过。
- 完整val548张已取回并计分：AP FP16=28.507261%，INT8=21.320954%，下降7.186307个百分点，AP50下降7.069701，十个评分类别的AP下降均超过2pp。**首版精度未通过；不跑test-dev最终对照，不自动验收为部署版。** 比较 `comparisons/val/`，诊断 `val_diagnostics/`，聚合状态 `quality_comparison.json` 为review_required/val_full_only。
- 精度已核对输入（四图和val8图均max_abs0）、同图片/标注/head/NMS/源码身份；val原始anchor定位、分数与高置信框数量均有变化，密集111图与小目标占比较高479图子集也掉点。它们只描述误差，不证明某层或校准方法是原因。后续先定位量化误差/尺度饱和，再单独选择Max、补样本或敏感计算保留高精度，别盲排整个Detect。
- 性能批次 `modelopt_int8_performance_20261023_v1` 已全部采集并取回，含明确 `--diagnostic-quality-failed`。每scope为FP16/INT8/INT8/FP16/INT8/FP16/FP16/INT8各四短轮。**纯推理独立审计通过：每版1600次，均值34.877421→23.399056ms，降低32.910591%；全部温度/功耗/频率及窗口见性能主文档与精选JSON。应用审计失败：85/3200条CPU区间小于CUDA子区间和，最大超差0.130939ms，原因待查，不发布端到端加速比。** 235个原始清单条目哈希已核对，原目录无完整`PAIRED_MEASUREMENT_COMPLETE.txt`；新建`pure_review/`仅有`PURE_REVIEW_COMPLETE.txt`，不将其混为完整通过。不要重复采集或放宽检查线。
- 质量适配器 `tools/modelopt_int8_quality.py` 与原生builder冻结在run/Engine记录里；已有export后不要随意改该文件，否则身份检查应拒绝。原27核心源码、81旧FP16测量文件、34归档和acceptedFP16 Engine不改。21项新工具测试已通过（含新增2项独立纯推理审计的证据保护检查），属于离线工具验证，不是AP/测速证据。
- 精选结果已保存为[ModelOpt首版对照JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-int8-first-comparison-2026-10-23.json)，五份主文档已同步。当时下一大步为分别定位量化误差/尺度饱和与CPU/CUDA计时不一致；用户随后明确授权敏感度/传播研究，最新结果见下节。原计划产物为层误差排序和明确的单因素候选、计时诊断证据，之后按同一val检查线复验。不要直接重跑相同256图校准、放宽AP阈值、整段排除Detect或用test-dev调参。
- SSH当前共享socket `/tmp/jetson-visdrone-modelopt.sock`，用户此次以ControlPersist10800重建。认证过期只重连，不重跑已完成量化/build。密码只在终端，完整日志落盘自动取回。

### 最新已完成：敏感度与《量化误差传播分析》

用户随后明确确认直接开工，并要求新增“哪组计算产生误差→框/分数变化→逐类AP→保留高精度能恢复多少”的专题报告；本大步已执行，不再当成待确认计划。报告在[docs/reports/quantization-error-propagation-2026-10-23.md](/home/zls/workspace/Jetson-VisDrone/docs/reports/quantization-error-propagation-2026-10-23.md)，[精选JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-sensitivity-2026-10-23.json)，原始批次 `outputs/modelopt_sensitivity_20261023_v1/`。

- 17个主机完整val对照：固定ModelOpt首版363对Q/DQ和尺度，旁路指定对、不重新校准，63对多消费者边界显式记账。粗分输入/Backbone/Neck/回归/分类，细分权重与激活、P3/P4/P5及组合。主机匹配高精度/首版AP28.379062%/21.182348%；回归分支恢复4.915083pp，分类1.034882pp。主机回归回退分数逐元素不变，分类回退框逐元素不变。
- 三个回归末端输入边界回退主机恢复4.058868pp，三个末端权重仅0.031001pp；32图197个激活边界及局部舍入统计显示末端31%–35%非零值变零，99.95%–100%局部误差能量在可表示范围内，不直接断言Max/扩图即可解决。整个回归+分类一起回退主机AP也仅27.005295%，敏感性依赖上下文，不能相加或宣称全局最小FP16集合。
- 原生匹配高精度Engine `40294e337f1ad576801b045f0adb7b2aa040f2c5be2e7c9e012f41ef90863619`，val AP28.366280%，比原FP16低0.140981pp，未满足历史0.1pp等价线。三边界候选Engine `a40cb6d2962666d5ae660cf614eee9e079bcc2709e13c56a69684f47098991f5`，166个INT8计算格式条目，原生val AP25.323985%，恢复4.003031pp，仍低原FP16 3.183276pp。**精度仍失败；保留原FP16部署，不跑test-dev最终验收，不冒用首版性能成绩。** 两版8图输入max_abs全0。
- 原生重建后分数也变化，不能把主机逐位隔离照搬到原生Engine。post-head反事实完整val：候选框+首版分数AP25.336788%，首版框+候选分数21.223488%，支持主要改善定位；这些输出组合不能部署，贡献非加性，原生融合内部未逐指令归因。
- 新工具为 modelopt_quantization_analysis.py、modelopt_error_propagation.py、modelopt_sensitivity_board.py、modelopt_sensitivity_quality.py，15项专用离线检查通过。builder和初版质量核心保持冻结。第一次新增intervention.json漏复制导致导出末尾校验失败；独立quality适配器修复后用val_smoke_v2/新full目录验收，未重建控制Engine。首次远端顶层失败log被后续wrapper覆盖的范围如实记入incident JSON，后续日志已用唯一时间戳，不伪造原始日志。
- 时钟独立探测200次，本次未复现；原应用85条异常仍未解决，不宣称端到端性能通过。候选正式性能、原生PT全量参照、MATLAB parity仍待。
- 此步结束后，新的精度优化先说明并等确认：在train上比较针对激活分辨率的校准/尺度方案，研究组合回退后的上游条件敏感性，单因素复验；不要盲目扩大图数、换Max、排除整个Detect或进入QAT。复用已有研究，不重跑全部17个筛查。

### 最新完成：条件敏感度、INT8计算代价与两版原生通过候选

用户已确认第二版混合精度方案并要求直接开工，补充不能只追求AP，需比较恢复AP时牺牲的INT8计算。本步已经完成：`outputs/modelopt_conditional_20261023_v1/` 复用旧17个筛查，新增19个主机CUDA完整val；冻结首版256图/Entropy尺度，先只改变激活回退位置，最后只恢复已转FP16卷积的24对权重精度，不增加静态MAC损失，没有重新校准，保留参数字节不变。Orin原生两版8图输入max_abs均0、完整548图val通过全部约定质量线。

| 新候选 | 原生AP % | 相对原FP16差pp | 明确INT8 MAC % | 明确FP16 MAC % | Engine SHA256 |
|---|---:|---:|---:|---:|---|
| A：第19组 | 28.073212 | -0.434049 | 85.475166 | 14.239764 | `c0cb9b34171c97bcd42467798781203fc0bf9db8a7233f0c24e84c2a0ba01642` |
| B：外层精简+权重恢复 | 28.082309 | -0.424952 | 90.583635 | 9.131294 | `59748a51ffcb9a2186ec93bbe8e98b84d885b1556d32f9b9fb549fa4fcd42477` |

六个MatMul的0.285071% MAC仍保守记为未知/混合。A回退70对激活，剩293对；B回退59对激活+24对权重，剩280对。INT8 Conv数130/142、INT8计算格式条目133/145和MAC比例是不同口径。原生权重/输入格式不是所有指令、累加器或利用率的证明。完整[新JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-conditional-precision-2026-10-23.json)、[传播报告](/home/zls/workspace/Jetson-VisDrone/docs/reports/quantization-error-propagation-2026-10-23.md)与[计算代价图](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-precision-budget-2026-10-23.svg)已经同步；不要重复19个GPU筛查或重建已有Engine。

用户交互输入sudo后，批次 `outputs/modelopt_conditional_performance_20261023_v1/` 已完成三版同轮12个正式纯推理轮次（FP16/B/A/A/B/FP16/B/FP16/A/A/FP16/B，每版1600次）及A/B各一份独立Profile。完整温度/功耗/频率、模式、100ms采样和保守内部窗口与时延统一见[性能主文档](/home/zls/workspace/Jetson-VisDrone/docs/performance-optimization.md)。主机重审summary与板端逐字节相同，只有 `PURE_BUDGET_MEASUREMENT_COMPLETE.txt`：**纯推理门槛通过不等于应用/部署通过**。B保留更多INT8、RSS更低，但比A略慢；Profile多出Reformat，不能仅凭INT8 MAC或AP宣布Jetson最优。保留A作速度参照、B作更少FP16/更低RSS参照，不替换accepted FP16。

新增工具：`modelopt_precision_budget.py`、`replay_modelopt_precision.py`、`modelopt_precision_performance.py`、`run_modelopt_precision_performance.sh`。预算7项、性能工具4项离线检查通过；两版ONNX已逐字节重现。较高代价全Neck诊断构建在取消请求前已完成，实际未发终止信号；保留Engine和日志，不继续质量/性能。所有失败和临界未通过结果保留，未改精度门槛。

下一大步应先说明并等确认：在已通过精度的候选上检查Reformat/布局代价，同时独立修复应用85条计时异常，再做可信完整应用和长期稳定性对照。原生PT全量参照、MATLAB parity、test-dev最终对照仍未完成；不要把新的纯推理通过用于修复旧应用失败状态。新的校准/布局/QAT实验属于新大步，不自动执行。

日志复审补充：四个原FP16正式轮次都有设备兼容性警告（10-22旧日志已存在），原构建与本次运行打印的UUID、CC、8 SM、共享内存、总内存、总线和应用时钟字段一致，但触发字段尚未定位；新候选正式/Profile均无警告/错误。新 `baseline_warning_review.json` 和精选JSON记录此限制；时延收益仅相对现有accepted FP16，不代表最佳FP16或最终部署验收。后续需独立检查该警告，不改写旧测量，不擅自替换原Engine。

### 10-24 已完成：当前原生质量与同轮应用短测

用户已确认并在终端完成sudo采集，本大步的当前原生质量、四版同轮纯推理/应用、分离Profile和原始数据审计已完成；不要重复启动。研究批次`outputs/modelopt_application_20261024_v1/`，正式批次`outputs/modelopt_application_performance_20261024_v1/`，板端/主机summary逐字节一致、494项原始文件通过，6400次纯推理+6400次应用、A/B各一份独立Profile；只有`DATA_AUDIT_COMPLETE.txt`，不代表最终部署。

新FP16 SHA `5ebd7bdde7c9f382b5566927a599e48c51edb96594fc04272ae667a1c76143a3`，val AP28.519154%；当前A SHA `1f86f0f5a8ce49b70c8697a5870ff500e708a0e5cf8eb59e50fbb587c583cb6f`，AP28.075894%；当前B SHA `3910731f57c2e7c14650b497a3108c5bb59aca7b349cc175daf62ccd5d24f9f3`，AP28.043877%。三版8图输入max_abs0、548完整val通过，A/B相对新旧FP16均通过全部质量线。Q/DQ/尺度/精度位置不改，INT8/FP16 MAC比例保持85.475166%/14.239764%与90.583635%/9.131294%，另0.285071%未知/混合。旧三Engine当前加载警告仍在，新原生副本无该警告；旧精确不匹配字段未知，旧件保留。

本轮A/B达到纯GPU均值降时≥10%和应用Mean/P95不退化。优先B继续后续验收，因为较少FP16计算、较低RSS且当前性能目标通过；保留A作更大AP余量参照。B相对新FP16的AP门槛余量仅约0.0247pp，小延迟/功耗差异未建立统计显著性。**所有时延与完整温度/功耗/频率统一见性能主文档和[本轮JSON](/home/zls/workspace/Jetson-VisDrone/docs/results/modelopt-application-acceptance-2026-10-24.json)**。实际GPU本轮约1GHz、此前约0.91GHz，不能跨批次拼速度；CPU/EMC随应用负载变化，JPEG解码也更快，不能把所有应用收益归为INT8内核。测后GPU governor=performance、CPU=schedutil，未采集开始前governor，工具未改写策略。

历史85/3200失败按原0.01ms线准确离线重现；14轮/5600次应用诊断未复现。本轮6400条正式应用也全部通过原检查，但**历史原因仍未定位，旧失败不变**。旧24,693个研究文件、27核心、81旧FP16、235首版性能和161上轮性能文件已复核。8项新离线工具检查通过。当前Reformat151/167条，具体格式/维度/相邻层已映射；旧Profile绑定旧Engine，不拼接新时间。

五份主文档和传播报告已更新；当前实验无新校准/QAT/精度位置优化，无部署替换、commit/push。原ModelOpt匹配高精度控制0.141pp问题仍独立。PT全量、MATLAB parity、test-dev、视频/长时稳定性未完成。下一大步仍先说明再等确认：优先B独立精度/稳定性验收；若要隔离内核贡献，明确CPU/EMC控制后复测；Reformat优化以本次当前Profile为依据。用户只需密码时在终端认证，完整日志由助手读取，不要求粘贴。

### 10-24 最新已确认大步：test-dev、B持续运行及85条根因调查

用户明确确认新方案，并补充要求调查/修复历史85条异常。新批次`outputs/modelopt_acceptance_20261024_v1/`。三版当前Engine的8图输入均max_abs0，1610张test-dev已完成并通过：新FP16 AP26.093546%，A25.753226%，B25.707712%；B较新FP16下降0.385833pp，质量余量0.114167pp。新FP16较旧FP16为-0.002835pp，原0.1pp等价线通过。尺度/精度位置/Engine均未改变，不根据test-dev重新调参，不重复已完成导出。

6000条无模型GPU计时探针已完成并核验，未复现CPU/外层GPU包含超差，同一Event重复读数一致；历史原因仍未定位。新的私有应用探针已比较原FP16、首版INT8、新FP16和B，各2000条正式诊断记录；包围Event的GPU globaltimer/主机区间无超差，EventQuery均成功，同一Event重复读数一致。额外读取API耗时也已保留，仍未复现或定位历史原因。原生产源码与检查线未改。

长测工具`tools/modelopt_long_run.py`已通过7项离线检查及9600条旧/新记录回归：准确重现原85/3200失败，上轮6400条仍零失败。用户终端认证入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_acceptance_20261024_v1/run_acceptance.sh`。用户已完成该终端认证；918MHz对照4800条未复现，原GPU上限1.02GHz及governor/min已恢复，正在15/30/15min正式长测，切勿重复启动。先做原GPU上限→支持的918MHz→恢复原值的有界根因诊断，自动核对恢复，再新FP16≥15min/B连续≥30min/新FP16≥15min（用户已要求时长减半）。原程序预热50、16图、四线程、25W id1、100ms监控，以实际时长验收；次数估算加10%余量，首尾5min Mean/P95恶化≤5%、RSS均值增长≤16MiB为本步工程警戒线。每5min请求窗口保守计入所有未记录循环间隙，不能虚构逐请求时间戳。

当前只有test-dev质量通过，没有长测或根因修复通过结论。完整日志自动取回，助手自己检查；活动任务见新STATE及日志，不要重复运行批次。原先6322项冻结研究和原始失败状态保留。原生PT/MATLAB仍待，性能/精度分别给结论，无自动部署替换或commit/push。

用户最新修订：原两小时长测缩短一半，目标15/30/15min，比较窗口10→5min避免重叠；其余门槛不变。旧READY_FOR_TERMINAL_120min_superseded.json仅为作废历史，使用新的READY_FOR_TERMINAL.json；同一终端命令已更新，不再请求方案确认。

当前只读进度观察器每55秒保存`logs/live_progress_*.json`；后台watch会话43156。长测全部GPU工作退出后，独立等待器会话98906才编译post_project并做历史两Engine各1008条低扰动时钟取证，不与正式测量争用资源。新增历史异常SVG及标量舍入预算分析，已排除标量表示误差量级；仍没有历史根因修复结论。

### 10-24 最新终态：冻结质量与有界稳定性通过，历史根因仍开放

冻结三版1610张test-dev对照全部通过；B已连续32.88分钟、52,112条请求，前后FP16对照与有界稳定性检查通过。历史85条根因仍未知、没有生产修复，不能称最终部署通过。正式请求总数92,592，原0.01ms全部通过，板端/主机summary逐字节相同、76项原始清单核验。当前实际时长、首尾5分钟、RSS和完整温度/功耗/频率见性能主文档；禁止只摘时延而省资源条件。缩短后的15/30/15分钟采集已经结束，不要重复用户终端命令、量化或构建。

低扰动后探针2016条已完成，所有正式GPU工作结束后运行；原stream不增加marker，区间外GPU脉冲/CPU RAW/CNTVCT和只读adjtimex已取回核验。历史失败缺少这些字段，仍没有唯一根因，不虚称修复。原失败状态与原27核心保留，新JSON为`testdev_and_bounded_stability_pass_historical_cause_open`；以FINAL_STUDY_RECORD及final_integrity的实际存在为最终冻结依据。进度watch和后探针会话已终止，不再等待旧session。

当前已授权的质量/有界运行范围完成；历史原因保持未解决。新的现场取证、重启或视频负载均属于下一大步，先给目的/产物/正确结果并等确认。PT全量、MATLAB、旧匹配高精度控制0.140981pp与旧警告精确字段仍待，不自动部署、commit或push。

### 10-25 最新已授权执行：四路720p目标第一阶段

用户确认自研C++ TensorRT Runtime主线、DeepStream工业对照/工程参考；四路本地H.264、1280×720、各24 FPS、模型640，延迟从固定计划释放到结果可用。基础96 FPS、Mean150/P95200/P99300ms、零丢帧/1h；优秀115 FPS独立全流水线容量、Mean100/P95150/P99200ms/24h。用户“开始”已授权第一阶段容量/瓶颈分析；后续视频实现、深度优化、完整DeepStream和长测仍按阶段展示后确认。

批次`outputs/modelopt_capacity_20261025_v1/`。六份新Engine全部构建，权重/尺度/QDQ保持，只调整15处专用Reshape常量及IO批维度。旧batch1三Engine复用。13项离线守卫通过；用旧FP16全部548张raw回归新计分器，指标与548份预测文件逐字节一致。27原核心和前批15,777冻结文件/3控制文件已核对，旧研究不改写。

原生18组八图输入逐值一致，九份模型/batch的context1/2 raw逐值一致，同SHA batch1与旧raw八图逐值一致。六份batch2/4完整548图val计分完成：FP16 b2/b4 AP=28.380308%/28.534703%，A=28.138917%/28.114972%，B=28.067218%/28.116036%。A/B同时对当前batch1与同batch FP16通过AP≤0.5pp/AP50≤1pp/各类≤2pp；FP16 b2相对b1为-0.138846pp，越过0.1pp，两个context只能诊断。其余16配置具备本轮精度资格。新batch没有test-dev、PT或MATLAB最终对照。具体算子/跨batch数值变化原因仍未定位，不把变化全归于INT8。

A/B b2/b4原生INT8/FP16 MAC比例保持85.475166%/14.239764%和90.583635%/9.131294%，0.285071%未知/混合；每图Conv/MatMul约96.9864192GMAC。九份Engine实际aux streams=0，context设备内存需求另记，不当GPU独占峰值。原生budget与构建日志在native_builds/。

共享SSH socket为`/tmp/jetson-visdrone-modelopt.sock`，用户已执行终端入口。现已完成36轮、14,644批/33,844图、9份独立Profile与2份成功导出的Nsight CUDA时间线，原始日志已取回。板端和主机独立审计summary逐字节一致；**发现921条Event区间超过包围它的主机区间0.01ms，集中在第30–33轮，因此状态为REVIEW_REQUIRED，未通过最终计时审计**。原始失败、原门槛和全部行保留；当前无GPU工作，watch28181也已退出，不要重复启动原批次。第30轮中途突发，后续三轮逐渐减少；正在检查MONOTONIC/RAW、GPU计时与系统校时记录，尚未确定原因。历史85条仍未解决，不能用新异常直接推定同一根因。新字段/修复应在私有新版诊断中进行，不能改写冻结源文件或清除旧失败。完整复核见host_review与logs/interval_anomaly_inventory.json。

正式矩阵为FP16/A/B×batch1/2/4×context1/2，共18组合正逆两轮，每轮≥400批且≥10s；预热≥2s且≥50批，50μs轮询、100ms完整遥测。共享同Engine权重，各context独立cudaMalloc缓冲。NVTX=none、IProfiler未挂载、CUDA Graph关闭；吞吐用完成图像数/完整单调墙钟时间，不能叠加并发GPU区间。9份trtexec Profile及最多2份Nsight短跟踪单独采集，后者仅诊断（FP16 b1c1与质量合格且吞吐最高配置），失败留能力缺项。当前无最终容量/FPS/尾延迟结论，设备驻留纯推理不是视频吞吐/E2E；未达96先基于Profile评估图/Batch/算子优化，不立即换模型。历史85条根因仍开放。

本轮分析已同步五份主文档与传播报告，公开结果为`docs/results/four-stream-model-capacity-2026-10-25.json`。最佳精度合格且自身两轮区间检查通过的是B b4/c2（约48.17图/秒），整批921失败不清除；完整温度/功耗/频率与范围见性能文档。独立Profile显示B b4卷积约60.60%、Reformat约27.12%，仅去Reformat的理想加和上限约1.372×，不能承诺整体2×。后续3600条私有RAW/ARM/MONOTONIC/Event/adjtimex探针已完成并核对21项清单，零复现、零重复读数/完成查询错误，但新921和历史85原因均未解决。无活动GPU/watch会话。下一大步建议有界计时取证及图/布局/调度可行性研究，须先用户确认；不自动四路视频/DeepStream/长测或替换模型。

准备故障均保留：首次误用板端Engine元数据路径，改从冻结本地副本取身份；首次独立CMake找不到nvcc，失败build/、原日志和QUALITY_FAILED_attempt1.txt保留，CMake先定位Toolkit再enable CUDA，第二次显式nvcc绝对路径并在build_attempt2成功。质量脚本为board_quality_attempt2.py；最终runner SHA d30a42ef509ef8bac364e18b4ae280a40a2a9a0f152796b2665b252285566add，来源为最终公共C++/CMake，原27源码未改。没有部署替换、commit/push。五份文档和传播报告已记录质量结果，正式测量后还需更新容量、热点、资源、限制及下一大步。


### 10-25 最新已确认执行：配对时钟与图/布局/调度可行性研究

用户已“确认”，同一步检查/修复/验证已授权，不再问方案。新批次`outputs/modelopt_layout_20261025_v1/`，起点HEAD7e48783且工作区干净；本助手无commit/push。原第一阶段620项原始清单、旧921及历史85失败不改，起点20项上步复核产物核对通过，七份日常文档允许演进。

两份新Engine已原生构建，同一ModelOpt B batch4 ONNX SHA b38fb5ddd9e8c3cb7e2824f71b969949a686ca63e113a2962fba5f0e1735e224。control_t0为builder3/tiling0，tiling_t1只改tiling=1；共同stronglyTyped/noTF32、workspace2048MiB、avgTiming8、aux0，默认tactic源/maxTactics=-1/L2 hint不改。旧B保留同Engine enqueue/Graph控制，尺度/权重/回退位置未改变。新Engine原生INT8/FP16 MAC均90.583635%/9.131294%，0.285071%未知/混合。

四组548张完整val质量已审阅：旧B enqueue/Graph/新control_t0 raw全部与此前B逐值一致，AP28.116036%；tiling_t1重新计分AP28.055536%，对FP16 batch1/batch4全部质量线通过，最紧AP余量0.020833pp。八组smoke输入逐值一致，context1/2 raw逐值一致。Graph不静默fallback，每Graph固定context/IO地址，Event在Graph外。质量通过不代表性能收益。

计时方面出现重要新证据：只读NTP与CPU映射捕获明显速率变化后，两段120秒GPU诊断共2898批，复现118条Event>MONOTONIC+0.01ms；全部Event仍处于RAW内边界及ARM包围区间，最大超差0.027297ms，边界不确定性最大0.001376ms。当前跨时钟误报机制已实际复现。**旧85/921缺少对应RAW，仍不能逐条唯一追认，原失败状态不变。**

据此新Runtime使用RAW为主吞吐/服务时延/预热与停止时钟，MONOTONIC及同0.01ms比较完整保留为secondary观察；RAW物理包含线仍0.01ms，未知RAW/ARM越界和Event状态错误照常失败。系统NTP、时钟和频率策略未改，原27核心/第一阶段测器未改。v1源码/审计/质量gate与失败都保留；源码在source/、v2在source_raw_v2/。新RAW版build_raw_v2/optimization_runner SHA 7bf4bc8e2450ffa932b8830d659c005f147ab6cd9f833efaec53f61c04e56f9f；四组完整val和八组smoke共2256份输出/metadata与已计分v1逐值一致，重新绑定新gate。RAW版800批实际预检零物理包含失败、零重复Event/查询错误，同时保留130条MONOTONIC观察，未发布无完整资源监控的速度。

新工具tools/optimization_runtime/、modelopt_optimization.py、modelopt_optimization_collect.py、modelopt_clock_observer.py及run_modelopt_optimization.sh；14项离线审计检查通过。原生Graph捕获、full质量、设备属性、依赖和25W预检通过。READY已封存并板端复核：60项主机文件、36项板端准备文件、27原核心。封存时尚未执行正式性能，现已结束，见下方最新终态；原计划8配置正逆16轮、3份独立Profile、2份正式段Nsight，预计15–20分钟；当前无GPU或观察器任务，不要重建/重做量化。

具体认证入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_layout_20261025_v1/run_optimization.sh`。需用户VS Code交互终端输入Jetson sudo密码；普通工具sudo不可用，属于已确认实验的认证步骤。完整日志自动取回，助手自己审阅；查measurement标记和实际进度，不因用户简短回复推断完成，不重复启动。SSH socket仍/tmp/jetson-visdrone-modelopt.sock，用户本步已重建。

准备故障：首次prepare_quality.py遗漏板端logs目录，CMake前退出；原脚本/QUALITY_FAILED.txt保留，attempt2在build_attempt2成功。之后RAW修正使用prepare_quality_raw_v2.py、新source_raw_v2/build_raw_v2/quality_raw_v2，所有新旧文件均保留。源代码/参数/完整质量、当前计时机制与限制同步五份主文档和传播报告；公开JSON docs/results/modelopt-layout-preparation-2026-10-25.json。没有四路视频/DeepStream/长测或部署替换，历史85/921仍单列开放。

### 10-25 最新终态：RAW正式审计通过，Graph/tiling无容量突破

用户已完成终端认证。`outputs/modelopt_layout_20261025_v1/`正式16轮、6400批/25600图、3份独立Profile已结束并取回，板端/主机summary逐字节相同、308项原始清单通过；RAW/ARM物理包含失败0、Event状态/重复错误0。1139条MONOTONIC次级观察完整保留且全部符合紧RAW/ARM边界。当前复现机制已修正新测器；历史85/921缺少当时配对值，仍不能逐条唯一追认，原失败不改。

Graph只在context1有小幅容量收益，context2无收益；tiling1两配置无加速且AP余量更小。保留原B普通enqueue/context2容量参照，以及Graph/context1工程备选。完整数值、温度/功耗/频率、MAC和限制见性能主文档最新正式结果及`docs/results/modelopt-layout-performance-2026-10-25.json`，不要只摘FPS而遗漏资源。当前仍不足96，设备驻留不等于视频E2E，未更换模型/权重/尺度/回退位置。

初次两份Nsight捕获结束后不退出，目标被有界终止，143退出和原文件保留。关闭重复flush的独立复验Graph正常退出，enqueue（含wait=primary对照）仍超时；CSV/报告已落盘，新目录CPU离线导出两份各100批/42200条kernel，物理区间/Event/捕获范围核验通过。enqueue可用payload与收尾失败同时保留，不能称两次进程都正常；复验无完整资源，不发布其FPS。Nsight收尾原因仍开放，不影响已完成16轮容量与3份Profile。没有继续无界GPU重试。

公开采集器在原正式采集冻结后补120秒timeout、10秒kill-after、90秒导出上限及仅本批binary/session残留清理；隔离检查确认同binary其他session不被终止。`post_formal_collector_maintenance.json`保存新旧哈希；原正式callers/source_snapshot不改，旧READY对应当时版本。正式16轮不重跑，ModelOpt/Engine不重做，所有watch/诊断/GPU任务均结束后再冻结最终记录。

下一大步仅建议：有界算子级计算/带宽取证，并保持B图/尺度/tiling0，单因素builder level3→5原生tactic深搜，完整val/MAC/同轮资源复核。先向用户说明目的、产物和正确结果并等确认。没有自动执行新构建、视频、DeepStream、1h/24h或小模型替换；没有commit/push。完成阶段后可提醒提交工具/文档/小型JSON/SVG，大资产留本地。

### 10-25 当前已确认执行：算子计数器与builder level3→5

用户最新“确认”已授权本大步，不再询问方案。新批次`outputs/modelopt_tactics_20261025_v1/`。level5原生构建成功，1415.409秒；同一B batch4 ONNX/尺度/回退位置与tiling0，其他构建参数与控制一致。复用旧RAW runner，不编译新Runtime。两版各548图完整val通过，AP level3=28.116036%、level5=28.073562%，后者对FP16 b4余量0.038859pp；四组八图输入max_abs0、context1/2 raw逐值一致。INT8/FP16 MAC保持90.583635%/9.131294%，未知/混合0.285071%。

新Engine SHA3554358b27cb1b7130d2a2d59cad639e17d5e5c5e77f71e611539620c20f3343；控制SHA4d85658facbae57d7d7576daa177b67ccef99a35eb7305e0e43a7226d674d506。旧10,669冻结文件和原27核心已核对；原失败85/921不改。原生构建/质量已结束，不要重复。

当前准备为8轮容量、2份Profile；NCU先两版各一份最多512-launch的LaunchStats映射，后两版各三个热点、每个case一个kernel、14项指标。C1/application replay/strict、clock-control none/cache-control none，重放每次独立输出目录；没有直接DRAM计数器。NCU2026.1.1默认boost已显式禁用锁频。普通用户不带过滤实际探测退出9，带旧过滤退出0但没有kernel，两者均未当采样通过；硬件计数器仍待sudo真实验证。

新工具modelopt_tactic_collect.py/modelopt_tactic_study.py/run_modelopt_tactics.sh，12项离线保护检查通过。主机56项/板端48项已准备；copy热点必须用实际函数过滤避开同NVTX范围中的量化kernel，该封存前修正与旧READY保留为修订历史。主机首次漏读复用控制Inspector路径的失败及score已保留，第二次复核成功，无额外GPU导出。

当前正式性能尚未启动。终端入口：`bash /home/zls/workspace/Jetson-VisDrone/outputs/modelopt_tactics_20261025_v1/run_tactics.sh`。需用户VS Code交互终端sudo认证（普通工具sudo不可用，实际NCU计数器也权限受限）；不是再次确认方案。日志自动取回，助手自己审阅。用户回复运行完成后先看measurement和标记，不能推断完成或重复启动。共享SSH仍/tmp/jetson-visdrone-modelopt.sock，刚已验证可用。后续视频/DeepStream/长测/小模型替换未授权；无commit/push。

## 11. 已知故障与证据保护

- ModelOpt 0.47.0 预处理会写回输入 ONNX。首次单图调用直接传入主模型路径是错误做法；主机原模型曾被改写，已保存改变文件并从未改动的 Jetson 原件取回，严格按原 SHA256 恢复。证据在 `outputs/modelopt_int8_20261023_v1/input_recovery/`。后续只向量化器传入批次私有可写副本，并在 finally 检查主模型哈希。ModelOpt 还会丢失 names 元数据，现只补回类别映射并验证 graph 序列化字节未变；不修改尺度或计算。
- 曾遇到系统 Python 缺 torch，应选现有 GPU venv，不重复覆盖安装。
- 曾出现检测数量 expected95/actual96。CUDA/OpenCV 插值与取整、OpenCV 版本都影响输入；已修复并通过回归。固定四图数量为 **99/95/12/0**。不要改参照、放宽数量或调整阈值掩盖问题。
- 板端 OpenCV 5.0.0.93 的输入回放有差异，现已切换验收的 4.11.0.86。不要无依据升级依赖。
- 构建架构曾因 CMake 缓存类型失败，已有修复要求 `-DCMAKE_CUDA_ARCHITECTURES:STRING=87`，并先探测设备；继续分析已有 Engine 不必重编译。
- 质量 gate 绑定 Engine、runner 和核心源码。修改 `CMakeLists.txt`、`src/`、`runtime/`、`include/` 或 gate 记录的质量工具后，不能沿用不匹配的旧 gate；先查看实际 `implementation_sha256`。专项 profile 使用私有 callers 快照保护原链路。
- 断连/失败时保留目录和部分证据，检查完成标记与身份后恢复。raw 导出完成不等于计分、质量或性能完成；新实验使用新批次名，不覆盖旧结果。
- 工作区有大量未提交的源码、工具和文档变更，包括文档归档产生的旧路径删除。不要 reset/clean、回滚或把它们当作可丢弃的临时文件。此次交接没有提交或推送 GitHub。

## 12. 最近完成的文档工作与检查入口

五份主文档已经整合，历史原文保存在 `/home/zls/workspace/Jetson-VisDrone/docs/archive/2026-10-21/`，34 个归档文件有固定哈希，不能改写历史快照。

2026-10-22 已按用户确认重排 `docs/model-analysis.md`，四个模型阶段各有六小节，资产/类别/契约/数据放附录；README 入口及开发文档的 FP16 链接已更新。整理检查通过 176 处链接、12 个 Bash 块和 34 个归档哈希，并核对数字与原 JSON；这只是文档检查。本地整理记录在 `outputs/model_doc_reorder_20261022_133834/`。

可以在主机做以下只读/本地工具检查；它们不启动 Jetson 推理。只有修改相关工具或排查回归时才需要重新运行全部测试：

```bash
cd /home/zls/workspace/Jetson-VisDrone
.venv/bin/python tools/check_project_docs.py
.venv/bin/python tests/fp16_engine_profile_test.py
.venv/bin/python tests/fp16_project_analysis_test.py
.venv/bin/python tests/benchmark_environment_test.py
git diff --check
```

新对话的首条消息可直接使用：

> 请先读取 `/home/zls/workspace/Jetson-VisDrone/HANDOFF.md`，再核对当前工作区和五份主文档。沿用里面的协作要求，先告诉我下一大步做什么、产物和正确结果是什么，等我确认再执行。先检查是否已有 FP16 独立测速/逐层结果；关键基线与一次 Profile 完成后，开展首版 INT8 对照，不必先完成全部 FP16 优化。精度问题和性能问题分别分析。


## 10-26 64KiB比较最终状态与下一步

本已确认大步全部完成，结果为负：不采用全局64KiB，保留默认上限level5容量参照。精度全部过线且INT8计算代价不变，两个所选Conv实际IMMA族计数不变；函数大tile换成64×64×64、grid块数增4/8倍，warp更多而Tensor活跃降低，支持当前替代实现效率退化；不唯一归因复用/调度各项。无直接DRAM/SASS/C2竞争证明，旧默认Engine兼容警告与85/921原因仍开放；没有部署替换、额外cap、视频/DeepStream/长测或新模型训练。五份主文档/JSON/SVG已记录，适合整理工具/文档/小型结果提交GitHub，大资产留本地；未commit/push。

下一步建议已因用户改为60/72 FPS而修订：先复核现有YOLO26x/ModelOpt B的定向优化空间与四路15 FPS视频预算，产物为剩余瓶颈、计算/解码/预处理/后处理/调度预算及下一项可验证实验方案。正确结果是能判断优先优化x还是需要小模型备选，不能以纯推理、理论MAC或排空后的平均吞吐宣布四路达标；新实验先说明并等确认。原基于96/115目标提出的YOLO26l训练评估尚未执行，现暂缓；若后续仍不足，再核对l的实际raw-O2M/11类结构、训练资源及相对x的绝对质量门槛，不自动下载/训练/量化或放宽精度线。
