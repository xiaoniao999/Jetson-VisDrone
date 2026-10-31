from pathlib import Path
import json,html,math
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent
rows=[]
def add(phase,name,obs,metric,infer,action,result,status,source='docs/performance-optimization.md'):
 rows.append(dict(phase=phase,name=name,cells=[obs,metric,infer,action,result],status=status,source=source))
add('A · 建立可信基线','01 输入契约与环境','相同图片出现不同检测数量','输入像素、raw可重复性；主机重放板端输入','相同输入差异可复现输出偏差，先排查预处理','隔离验证OpenCV版本与letterbox；固定阈值/颜色/尺度','恢复输入一致；这是正确性修复，不计速度收益','evidence')
add('A · 建立可信基线','02 Python → C++','框架与完整图片请求成本偏高','同轮16张JPEG；请求Mean/P95，解码/预处理/推理分段','区分运行时开销与模型计算；不能用纯推理替代应用','同输入/后处理，对照PyTorch与C++ TensorRT','建立C++ Runtime基线；后续不再重复测同一迁移','adopt')
add('A · 建立可信基线','03 CUDA预处理','CPU resize/归一化存在可迁移工作','输入数值容差；完整图片请求；GPU推理占主要时间','预处理加速的整体收益受推理占比限制','CUDA letterbox/归一化，保持坐标与输入契约','验证完整请求改善；继续优化计算占比更高的推理','adopt')
add('A · 建立可信基线','04 FP32 → mixed FP16','推理是当前主要耗时','全量精度、逐类AP；同轮四阶段请求对照','允许低精度TensorRT计算，但必须先过质量线','同一模型构建mixed FP16/FP32 Engine','FP16成为质量/性能参照；不降低640输入','adopt')
add('A · 建立可信基线','05 拆开测量范围','应用耗时无法定位Engine内部','独立trtexec、Inspector、逐层Profile；真实固定tensor','纯GPU/应用请求/插桩Profile属于不同口径','分别保存吞吐、层耗时、资源；不拼接成单条FPS曲线','建立Engine级基线，开始ModelOpt INT8','evidence')
add('B · 量化与可用容量','06 首版ModelOpt INT8','更低精度可能提速，却损伤检测精度','548 val：FP16 AP 28.5073% → INT8 AP 21.3210%','精度损失约7.1863pp，不能用速度覆盖精度失败','主机GPU量化/校准；Jetson原生构建与完整val','精度否决；性能仅作诊断，转敏感度分析','reject')
add('B · 量化与可用容量','07 敏感度与误差传播','哪些量化边界影响框/类别分数？','分组回退、框与分数误差、逐类AP恢复；固定原尺度','区分回归/分类及输入/权重敏感位置','先筛查，再做条件组合；不是逐层结果简单相加','形成合格混合精度候选；保留敏感FP16位置','adopt','docs/reports/quantization-error-propagation-2026-10-23.md')
add('B · 量化与可用容量','08 A/B：精度与INT8代价','AP相近时，哪版更值得部署？','A/B AP均过线；实际INT8 MAC约85.48%/90.58%','更高INT8比例不自动更快：还受Reformat/Tactic影响','比较AP、计算份额、RSS和原生Engine；保持双参照','B为较低FP16代价研究主线；A为速度对照','adopt')
add('B · 量化与可用容量','09 计时可信度与长测','出现CPU/CUDA区间包含异常','85/921历史异常；RAW/ARM与Event边界、资源和持续运行','先识别跨时钟机制；旧样本不能被事后全部洗白','新增RAW时钟审计；缺陷与性能分开归档','新批按RAW验收；历史逐条原因及兼容问题仍开放','evidence')
add('B · 量化与可用容量','10 Batch / Context容量','四路目标需要模型容量与余量','Batch1/2/4，C1/C2；吞吐、批尾延迟、RSS、精度','并发吞吐增益要对照尾延迟/内存；部分配置质量失败','原生构建、逐配置质量资格与同轮容量','后续B4；历史C2主线，用户后改C1主评估/C2容量对照','evidence')
add('B · 量化与可用容量','11 Graph / Tiling','提交API开销与计算开销混在一起','Graph降低提交开销；C1/C2整体收益方向不同','CPU提交变快不等于GPU计算吞吐相同比例提升','同一Engine Graph对照；独立tiling=1对照','不做无依据全局扫描；Graph收益限定配置，不普遍化','mixed')
add('B · 量化与可用容量','12 Builder Level 5','原生候选搜索是否仍有收益？','同轮C1/C2、完整val、Inspector与Profile','需要以原生实际结果确认，不能只看Builder等级','固定其他参数，Builder3→5','Level5通过本轮质量/性能要求，成为后续参照','adopt')
add('B · 量化与可用容量','13 shared上限64 KiB','高shared可能限制驻留CTA','实际REG/shared/CTA；Conv分账；Reformat绝对成本','占用率变好仍可能损失原生卷积效率','只限制tactic shared上限，其余条件保持','完整模型退化，否决；Reformat占比降不代表搬运改善','reject')
add('C · 图、量化边界与搬运','14 全图审计与优先级','Reformat多，究竟该改哪里？','约130 RF；原独立Profile约20.27%层时间；Q/DQ尺度与邻接','按实际成本和可消除性排序；ONNX≠融合层≠Kernel','完整图→Engine层→CUDA映射；核对数据格式','没有证据可随意删除Q/DQ；选择具体生产者—消费者边界','evidence')
add('C · 图、量化边界与搬运','15 C48 → C64补零','物理padding和布局转换可疑','候选AP相对FP16 b4损失0.5233pp；原阈值0.5pp','数学等价图仍可能改变有限精度实现与Tactic','独立补零图、Builder5、548 val；只做诊断性能','精度否决；不因AP50/逐类线通过而放行','reject')
add('C · 图、量化边界与搬运','16 FP16残差算术融合','SiLU/残差/量化边界存在中间工作','原生Half舍入、逐值输出；Profile及完整C1/C2','融合要保留原语义；局部省工作可能被块外成本抵消','自定义残差量化Plugin，保持卷积与尺度','数值/质量过，但整模型无可信净收益：否决','reject')
add('C · 图、量化边界与搬运','17 固定形状寻址','原Plugin运行时除模成本可疑','静态SASS减少、REG19→17；局部与完整模型分开测','静态指令少不等于动态执行或整模型等比例加速','C48/160×160常量寻址，保持算术','局部改善没有兑现整模型收益：否决','reject')
add('C · 图、量化边界与搬运','18 输入量化＋packing','首层输入量化与CHW32准备存在多段搬运','完整“输入准备＋卷积”逐值/计时；val与C1/C2尾部','直接生成正确物理布局，减少中间准备','InputPacking v1 Plugin；量化公式/全部padding保持','历史仅C2收益确立并保留；不能写成当时C1已受益','mixed')
add('C · 图、量化边界与搬运','19 Concat m.0融合','混合精度分支到Concat/Q存在中间准备','half oracle、尺度、全邻域；NCU与完整模型','把分支量化和CHW32拼接合并，保留原舍入','专用ConcatQuantizePack；完整上下文验证','局部→val→整模型验收通过，更新研究参照','adopt')
add('C · 图、量化边界与搬运','20 Concat m.1融合','相邻m.1有相似结构，但不能照搬收益','独立scale/oracle；15Conv Tactic；完整C1/C2','结构相似只支持提出假设；尺度与融合上下文需独立核准','独立Plugin/量化尺度，重复局部到整模型闭环','整模型通过；注意块外Tactic改变，不能唯一归因Plugin','adopt')
add('C · 图、量化边界与搬运','21 InputPacking 16B线程映射','32B/线程写入，能否改善warp合并访问？','L1写sector减半；load请求翻倍；warp指令约1.98倍','活跃lane减少、更多读取/循环抵消合并写入收益','仅改每线程16B片；公式/尺寸/卷积保持','完整首层邻域四配对均慢：否决，保留v1','reject','docs/reports/cuda-kernel-performance-analysis.md')
add('C · 图、量化边界与搬运','22 Detect P3布局专用化','纯布局copy与共享消费者成本偏高','逐warp地址、实际sector/shared；完整10Conv与全模型','必须计入cls/reg/neck全部消费者；不能只测copy','保持原生卷积，专用P3布局搬运','质量与整模型通过，进入P3研究参照','adopt')
add('D · Tensor Core与CUDA硬件推理','23 model.2 cv2局部Tactic','1×1卷积仍是热点','实际IMMA相同；改tile后输入请求/实际L1读增加','增加权重复用会牺牲输入复用，总量可能更坏','Editable Timing Cache只改1 key；相邻实现锁定','完整17Conv四组都更慢：否决，不继续完整模型','reject','outputs/modelopt_conv2_20261028_v1/local_result.md')
add('D · Tensor Core与CUDA硬件推理','24 model.3专用3×3 Tactic','专用寻址或许减少整数工作','相同IMMA/REG/shared/流量；动态整数指令减少','整数优化兑现，不代表Tensor供给和净收益足够','只改目标Tactic；完整原18Conv对照','四配对快但仅约1.56%改善，未过5%晋级线','reject','outputs/modelopt_conv3_20261028_v1/local_result.md')
add('D · Tensor Core与CUDA硬件推理','25 model.5输入/权重复用','stride2卷积的复用取舍能否改善局部性？','REG降低但仍1CTA限制；L2读略增；Tensor活跃下降','少几个寄存器未跨驻留阈值；一项流量减少不够','只切换有依据的输入/权重tile取舍','完整18Conv四组都更慢：否决','reject','outputs/modelopt_conv5_20261028_v1/hardware_result.md')
add('D · Tensor Core与CUDA硬件推理','26 单处FP16布局copy','CHW32→HWC8原生copy指令/请求偏多','读写requests减少；L1字节不变；实际REG40→16','同字节搬运可减少指令，但单处占比可能不足','每线程16B直接copy；全部Half位型/邻域逐位一致','局部未达5%：不晋级；不把低REG当成功','reject','outputs/modelopt_fp16_layout_20261029_v1/hardware_result.md')
add('D · Tensor Core与CUDA硬件推理','27 四处C48同类copy','单处收益不足，规则可覆盖同类位置？','四处逐值一致；15Conv不变；完整C1尾延迟/RSS','扩大真实受益范围，再按整模型判断，不外推单核倍率','同一库规则覆盖四copy；全val与同轮C1/C2','C1正式验收通过，采用copy4_l5；块外6Tactic变化保留','adopt','outputs/modelopt_fp16_family_20261029_v1/ENGINEERING_DECISION.json')
add('D · Tensor Core与CUDA硬件推理','28 model.3空间复用Plugin','3×3/s2输入空间重叠值得去重','L1读下降但L2读增加；warp工作约3倍；Tensor活跃明显低','少取部分输入，被寻址/shared/依赖工作抵消','自研空间staging＋IMMA，保持原数学与18Conv','原生数值过，四组邻域都慢：否决','reject','outputs/modelopt_conv3_reuse_20261029_v1/hardware_result.md')
add('D · Tensor Core与CUDA硬件推理','29 地址/metadata预计算','慢Plugin循环内metadata读取偏多','shared读wavefront减少；REG186→229；L1字节保持','假设部分兑现，但预算低估select/解码与保留寻址','几何地址移出MMA循环；固定tile/stage/cache','快于旧慢Plugin却仍慢于原生：否决并停止分支','reject','outputs/modelopt_conv3_address_20261029_v1/hardware_result.md')
add('E · 先减少真正的执行工作','30 model.1原生取证','低occupancy是否意味着免费加速？','REG254/alloc256、shared81920、2CTA、local0；矩阵尾部仅少量','仅消除尾部的邻域预算不足以支持5%线','Profile＋映射＋38指标/SASS；不盲猜最近Tactic','证据不足：不选候选、不做无依据GPU实验','stop','docs/reports/cuda-kernel-performance-analysis.md')
add('E · 先减少真正的执行工作','31 model.0空间相位重排','首层实际矩阵工作远高于原有用MAC','实际IMMA 4,096,000→1,638,400；REG/shared保持','减少的是无效矩阵工作；Tensor活跃下降未必坏','2×2像素→12通道；重索引卷积；保留640全部像素','局部、548val、整模型C1验收通过：采用s2d_l5','adopt','outputs/modelopt_conv0_20261029_v1/hardware_result.md')
add('E · 先减少真正的执行工作','32 P3 depthwise＋SiLU融合','DW与独立FP16激活之间有中间读写','原生helper/main和Myelin别名；候选有DP4A与IMAD，非纯scalar','减少中间流量却新增参数请求/shared/整数与同步工作','halo shared DW＋SiLU，严格保留Half舍入与原9Conv','逐位过，完整10Conv四组都慢：否决，保留s2d','reject','outputs/modelopt_p3_dw_20261030_v1/candidate_hardware_result.md')
add('E · 先减少真正的执行工作','33 P3参数shared复用预算','参数约83%读sector，看似优化空间巨大','参数load只约2.62%动态warp指令；标量LDS并不删除指令','流量占比≠执行成本；新增shared/寄存器/同步有代价','先枚举bank与发射工作预算，不先编译/测GPU','依据不足：预算阶段停止；不是实测失败或不可能证明','stop','outputs/modelopt_p3_param_20261030_v1/budget.md')
add('E · 先减少真正的执行工作','34 当前：model.4图与布局','需要寻找更大范围实际工作可削减的位置','原模块16Conv；固定邻域19Conv；复用425-Kernel映射','先核准生产者/全部消费者与热点实现，缺证据不选机制','离线图/布局账本已做；仍缺三个原生目标硬件报告','当前取证阶段：未选候选，未有新收益','pending','outputs/modelopt_m4_20261030_v1/CURRENT_PHASE.json')
for r in rows:assert (ROOT/r['source']).exists(),r['source']
(OUT/'data.json').write_text(json.dumps(dict(date='2026-10-30',scope='Snapshot of retained experiment records; chronological arrows do not imply adoption; no cross-run FPS aggregation',rows=rows),ensure_ascii=False,indent=2)+'\n')
# One data model drives the vector poster and its raster view.
W=3000;cw=[440,610,610,610,440];gap=38;left=69;xs=[];xx=left
for w in cw:xs.append(xx);xx+=w+gap
RH=250;HEADER=650;SH=85;FOOT=550
phases=list(dict.fromkeys(r['phase'] for r in rows));H=HEADER+len(rows)*RH+len(phases)*SH+FOOT
fontfile='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fonts={n:ImageFont.truetype(fontfile,n) for n in [20,23,25,27,30,35,52]}
im=Image.new('RGB',(W,H),'#f3f6fa');draw=ImageDraw.Draw(im);svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img"><title>YOLO26x Jetson 优化判断全景图</title><desc>34步优化，每步包括问题、指标、判断、干预、结果；按日期分阶段。精度否决、性能否决和预算停止分别标记。</desc>']
C={'adopt':('#dcf2e8','#17724e','采用 / 推进主线'),'reject':('#fbe7e5','#ac342d','否决候选'),'evidence':('#e8e9fb','#5b53a4','取证 / 正确性'),'mixed':('#fff0d6','#966000','限定保留 / 权衡'),'stop':('#eee8f7','#73538e','预算停止 / 未实施'),'pending':('#e7edf5','#48627c','当前待补证据')}
def rect(x,y,w,h,fill,stroke=None,r=14):
 draw.rounded_rectangle((x,y,x+w,y+h),radius=r,fill=fill,outline=stroke,width=1)
 svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"'+(f' stroke="{stroke}"' if stroke else '')+'/>')
def txt(x,y,s,size=23,color='#24354a'):
 draw.text((x,y),s,font=fonts[size],fill=color)
 svg.append(f'<text x="{x}" y="{y+size}" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="{size}" fill="{color}">{html.escape(s)}</text>')
def wrap(s,width,size=23):
 out=[];line=''
 for c in s:
  if c=='\n' or draw.textlength(line+c,font=fonts[size])>width:
   out.append(line);line='' if c=='\n' else c
  else:line+=c
 if line:out.append(line)
 return out
def para(x,y,s,width,size=23):
 lines=wrap(s,width,size)
 for j,l in enumerate(lines):txt(x,y+j*(size+12),l,size)
 return len(lines)*(size+12)
def arrow(x1,y1,x2,y2,color='#aab9ca',width=3):
 draw.line((x1,y1,x2,y2),fill=color,width=width);dx=x2-x1;dy=y2-y1;a=math.atan2(dy,dx);pts=[(x2,y2),(x2-12*math.cos(a-.5),y2-12*math.sin(a-.5)),(x2-12*math.cos(a+.5),y2-12*math.sin(a+.5))];draw.polygon(pts,fill=color)
 svg.append(f'<path d="M{x1},{y1} L{x2},{y2}" fill="none" stroke="{color}" stroke-width="{width}"/><polygon points="'+ ' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)+f'" fill="{color}"/>')
rect(0,0,W,220,'#152c46',r=0)
txt(70,35,'YOLO26x · Jetson 深度优化判断全景图',52,'#ffffff')
txt(72,126,'截至 2026-10-30 ｜ Orin Nano Super 8GB ｜ 640×640 ｜ ModelOpt混合精度 ｜ 当前C1主评估',27,'#d7e3f0')
txt(70,245,'目标：4路720p × 15 FPS；总检测≥60 FPS，优秀容量≥72 FPS。模型容量通过仍不等于视频系统验收。',27)
txt(70,300,'采用路径：FP16 → 混合INT8 B → Builder5 → InputPacking（当时C2限定）→ Concat m.0 → m.1',25)
txt(70,345,'                     → P3布局 → copy4_l5（C1）→ s2d_l5（当前C1参照）；红/紫分支未进入采用链。',25)
for i,(k,(fill,col,label)) in enumerate(C.items()):
 x=70+i*475;rect(x,411,25,25,fill,col,r=5);txt(x+38,407,label,23,col)
txt(70,474,'读法：每行从左到右沿箭头看；向下是研究顺序，不表示该候选被采用。点击节点可在缩放版中查看记录出处。',23)
for i,label in enumerate(['① 发现了什么问题','② 看了哪些指标 / 数据','③ 如何推理 / 形成假设','④ 做了什么单因素干预','⑤ 得出什么 / 是否保留']):
 rect(xs[i],555,cw[i],63,'#e2e9f2',r=10);txt(xs[i]+17,570,label,25)
y=HEADER;lastphase=None;positions={};maxlines=0
for idx,row in enumerate(rows):
 if row['phase']!=lastphase:
  rect(54,y,W-108,60,'#243f5d',r=10);txt(75,y+10,row['phase'],30,'#ffffff');positions[row['phase']]=y;y+=SH;lastphase=row['phase']
 row['y']=y
 fill,col,label=C[row['status']]
 for c in range(5):
  svg.append(f'<g class="map-node" data-row="{idx}" style="cursor:pointer"><title>'+html.escape(row['name']+'：'+row['cells'][c]+'\n记录：'+row['source'])+'</title>')
  cellfill=fill if c==4 else '#ffffff';rect(xs[c],y,cw[c],215,cellfill,'#d3dde9')
  title=row['name'] if c==0 else (['','指标与作用域','解释与限制','唯一干预 / 验证',label][c])
  h=para(xs[c]+18,y+14,title,cw[c]-36,25)
  lines=wrap(row['cells'][c],cw[c]-36,23);assert h+len(lines)*35+36<=215,(row['name'],c,lines)
  para(xs[c]+18,y+22+h,row['cells'][c],cw[c]-36,23)
  svg.append('</g>')
  if c<4:arrow(xs[c]+cw[c]+4,y+108,xs[c+1]-6,y+108)
 if idx+1<len(rows) and rows[idx+1]['phase']==row['phase']:arrow(xs[0]+28,y+220,xs[0]+28,y+RH-5)
 y+=RH
rect(54,y+10,W-108,FOOT-55,'#e4ebf5',r=14)
txt(78,y+34,'所有新候选的共同出口：先正确，再局部，最后整模型',35)
txt(78,y+108,'原生生成 / 真实数值资格 → 完整邻域均值改善≥5%且四配对更快 → Builder5独立Engine → 548 val / 原逐类线',25)
arrow(110,y+180,650,y+180,'#17724e');txt(680,y+157,'C1整模型吞吐＋RAW/GPU P95/P99＋RSS/HWM＋温功频率；C2只作容量代价对照',25)
txt(78,y+220,'精度失败 → 不采用；局部失败 → 不做无必要全模型；预算不足 → 可在实现前停止。历史阶段按当时门槛解读。',25)
txt(78,y+280,'指标不能单看：更多INT8、更多Occupancy、更少sector、更多Tensor活跃、更少静态指令，都不自动等于更快。',25)
txt(78,y+335,'计时口径：应用请求 / Engine容量 / 完整邻域 / 独立Profile / NCU分开。各轮变化不可连乘，插桩时间不可拼接。',23)
txt(78,y+380,'图中只列判断所需AP/工作量和结论；绝对FPS、时间、温功频率与窗口请读原记录。原精度线未降低，视频与长期稳定仍待验收。',23)
txt(78,y+423,'记录保留政策：历史原始张量已按用户要求清理；方法、参数、日志、指标、失败原因及本图出处继续留存。',23)
svg.append('</svg>');svgtext='\n'.join(svg);(OUT/'optimization-process.svg').write_text(svgtext)
im.save(OUT/'optimization-process.png',optimize=True)
im.resize((1200,round(H*.4))).save(OUT/'overview.png',optimize=True)
# A compact readable preview of the method header, not a fake reduced detail poster.
im.crop((0,0,W,650)).resize((1500,325)).save(OUT/'reading-guide.png',optimize=True)
(OUT/'geometry.json').write_text(json.dumps(dict(width=W,height=H,phases=positions),ensure_ascii=False,indent=2)+'\n')
(OUT/'viewer.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>YOLO26x 优化全景图</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#20334b;font:15px system-ui,"Microsoft YaHei",sans-serif}header{padding:15px 22px;background:#152c46;color:#fff}header strong{font-size:22px}nav{display:flex;flex-wrap:wrap;gap:8px;padding:12px 20px;align-items:center}button,select{padding:8px 13px;border:1px solid #b4c5d7;border-radius:7px;background:white;color:#20334b;cursor:pointer}button:focus-visible,select:focus-visible{outline:3px solid #488ed4}#view{height:70vh;min-height:380px;overflow:auto;cursor:grab;border-top:1px solid #cdd8e5;border-bottom:1px solid #cdd8e5;background:#dde5ee;touch-action:pan-x pan-y}#canvas{transform-origin:0 0}svg{display:block}.map-node:hover rect{stroke:#2677bb;stroke-width:3}#detail{padding:15px 22px;max-width:1300px}#detail h2{margin:0 0 10px;font-size:19px}#detail p{margin:8px 0;line-height:1.6}#path{overflow-wrap:anywhere;color:#526a83}.hint{margin-left:auto;font-size:13px}a{color:#2563a5}label{display:flex;gap:8px;align-items:center}
</style><header><strong>YOLO26x 优化过程 · 全景图</strong>　2026-10-30记录快照</header><nav><button id="fit">适合宽度</button><button id="one">原尺寸</button><button id="minus" aria-label="缩小">−</button><label>缩放<input id="zoom" type="range" min="18" max="150" value="38"><span id="pct"></span></label><button id="plus" aria-label="放大">＋</button><select id="phase" aria-label="跳到阶段"></select><span class="hint">拖动平移 · 点击任一节点看完整文字与出处</span></nav><div id="view" tabindex="0" aria-label="可滚动的优化全景图"><div id="size"><div id="canvas">'''+svgtext+'''</div></div></div><section id="detail" aria-live="polite"><h2>每行从左向右：问题 → 指标 → 判断 → 干预 → 结果</h2><p>绿色为采用/推进，红色为实测或精度否决，紫色为取证或预算停止。向下为研究顺序，失败候选不进入采用链。</p><p>点击节点查看对应记录；这里只展示留存结论，不重跑实验。</p></section><script>
const DATA='''+json.dumps(rows,ensure_ascii=False)+''',G='''+json.dumps(dict(width=W,height=H,phases=positions),ensure_ascii=False)+''';
const view=document.getElementById('view'),size=document.getElementById('size'),canvas=document.getElementById('canvas'),zoom=document.getElementById('zoom'),pct=document.getElementById('pct'),phase=document.getElementById('phase');let scale=.38;
function setScale(v){v=Math.max(.18,Math.min(1.5,v));const ratio=v/scale;scale=v;canvas.style.transform='scale('+scale+')';size.style.width=G.width*scale+'px';size.style.height=G.height*scale+'px';view.scrollLeft*=ratio;view.scrollTop*=ratio;zoom.value=Math.round(scale*100);pct.textContent=Math.round(scale*100)+'%'}
zoom.oninput=()=>setScale(Number(zoom.value)/100);document.getElementById('fit').onclick=()=>setScale((view.clientWidth-16)/G.width);document.getElementById('one').onclick=()=>setScale(1);document.getElementById('plus').onclick=()=>setScale(scale+.12);document.getElementById('minus').onclick=()=>setScale(scale-.12);
Object.entries(G.phases).forEach(([n,y])=>{const o=document.createElement('option');o.textContent=n;o.value=y;phase.append(o)});phase.onchange=()=>view.scrollTop=Number(phase.value)*scale;
let drag=null,moved=false;view.onpointerdown=e=>{if(e.button!==0||e.pointerType==='touch')return;drag={x:e.clientX,y:e.clientY,l:view.scrollLeft,t:view.scrollTop};moved=false};view.onpointermove=e=>{if(!drag||!e.buttons){drag=null;return}if(Math.abs(e.clientX-drag.x)+Math.abs(e.clientY-drag.y)>5)moved=true;view.scrollLeft=drag.l-e.clientX+drag.x;view.scrollTop=drag.t-e.clientY+drag.y};window.addEventListener('pointerup',()=>drag=null);
view.addEventListener('click',e=>{if(moved)return;const n=e.target.closest('.map-node');if(!n)return;const r=DATA[Number(n.dataset.row)],d=document.getElementById('detail');d.replaceChildren();const h=document.createElement('h2');h.textContent=r.name;d.append(h);['问题','指标','判断','干预','结果'].forEach((label,i)=>{const p=document.createElement('p');p.textContent=label+' → '+r.cells[i];d.append(p)});const path=document.createElement('p');path.id='path';path.textContent='留存记录：/home/zls/workspace/Jetson-VisDrone/'+r.source;d.append(path)});setScale((view.clientWidth-16)/G.width);
</script></html>''')
print(json.dumps(dict(rows=len(rows),width=W,height=H,files=[f.name for f in OUT.iterdir()]),ensure_ascii=False))
