# 验证记录

## 模型结构与 FP16 基线补全（2026-10-21）

实际加载固定 SHA256 的 best.pt，检查本地 Ultralytics 8.4.163 源码、ONNX 与保存的 Engine Inspector：原始参数 58,833,978，融合部署参数 55,646,253；Conv/MatMul 为 193.9728384 GFLOPs（2 FLOPs/MAC），PyTorch 与 ONNX 独立计算一致。旧结构 24 层的路由、参数和形状核对通过，旧 JSON 仅作为交叉检查；完整口径见[结构报告](results/model-structure-2026-10-21.md)。

未连接 Jetson。已验证历史实测清单 191 个文件哈希，重算 FP16 两轮 800 请求、379 个正式窗口监控样本，补出 CPU/GPU 利用率和共享 RAM，保持原来的温度、实际板级功耗与频率口径。见[基线补全报告](results/fp16-baseline-2026-10-21.md)。这不是新的板端测速，当前兼容性、独立 trtexec、逐层耗时、进程 RSS/Engine 分配量仍待测。

新增分析工具的 4 项检查通过，覆盖监控单位/离线核心、缺失和越界数值、哈希篡改/目录逃逸、分组卷积与批量矩阵乘公式；两项真实本地分析运行完成。未改推理核心或声称新增 GPU 验收。复现流程与后续顺序见[分析说明](fp16-model-analysis.md)。

## 主机检查（2026-10-18）

| 检查 | 结果 |
| --- | --- |
| best.pt SHA256 | 与固定版本的发布者清单一致；Detect head 为 11 类，含 others |
| ONNX 导出与元数据契约 | 通过；FP32 `images [1,3,640,640]` → `output0 [1,15,8400]` |
| DET-val 四图参照 | ONNX CPU 检测数：99 / 95 / 12 / 0 |
| C++ 几何/后处理 vs ONNX + Ultralytics NMS | 四图通过 |
| 无 SDK 的 CMake/CTest、Runtime/工作流模拟、数据契约及 Git 工具沙盒测试 | 通过 |
| CUDA 纯像素数学 vs OpenCV | 修复后 63 个合成用例逐值一致，包含精确 2 倍缩小；另有独立取整 golden |
| CUDA 像素数学 + ONNX | 修复后四图通过：99 / 95 / 12 / 0；输入张量与原参照逐值一致 |
| Jetson 编译、推理与性能 | Orin CC 8.7 编译通过；CPU/CUDA 四图正确性与首轮 1600 请求 ABBA 测量通过 |
| 完整 ONNX CPU 质量基线 | val 548 张、test-dev 1610 张按固定官方源码 Python 移植重计分；AP50–95 为 28.512% / 26.101% |
| 资产完整性 | 最新下载状态为 DET/VID 八个数据包均已校验解压；无 `.part` 文件 |

主机检查覆盖模型导出、CPU 推理、后处理和工作流；CUDA 编译与实际 GPU 执行由板端验收覆盖。

## CUDA 一致性修复

`wide_odd` 用例中，CUDA 像素数学模拟生成的输入与 CPU 参照相差不超过一个灰度级，但后续 ONNX 推理的检测数量由 95 变为 96，未满足检测数量一致的验收条件。

原实现使用浮点双线性插值后统一四舍五入；修复后使用 OpenCV uint8 `INTER_LINEAR` 的 11-bit 定点权重、分阶段整数截断与取整，并在纵轴边缘复制时保留插值权重。算法依据见 [OpenCV resize.cpp](https://github.com/opencv/opencv/blob/5.x/modules/imgproc/src/resize.cpp)。坐标计算在设备端显式分开乘法与加法，避免 FMA 收缩改变权重量化。

未修改原始四图参照、ONNX、检测阈值或比较容差。`bash tools/test_cuda_preprocess_host.sh outputs/image_inputs` 已通过：63 个合成用例与四图输入张量逐值一致，四图检测数恢复为 99 / 95 / 12 / 0，框、类别及分数均通过原有比较。历史失败记录保留在 `outputs/restart_checks/`，修复后的记录在 `outputs/cuda_preprocess_fix/`。

主机回归只编译共享像素数学并执行 ONNX CPU 推理。随后已完成 Jetson CUDA 编译与执行，CPU/CUDA 各四图重复两轮均与原参照输入逐值一致，检测数 99 / 95 / 12 / 0。

## 首轮 Jetson FP32 基准

已取回实验 `outputs/jetson/cuda_benchmark_20261018_155306.dXVQog/`，`PERFORMANCE_COMPLETE.txt` 与正确性完成标记均存在。Orin、compute capability 8.7、编译架构 87，25W 模式前后不变；显式跳过 Nsight。

ABBA 四轮各 400 个正式请求，CPU/CUDA 各 800 个。CPU 平均请求 213.183 ms、实际循环吞吐 4.683 requests/s；CUDA 206.438 ms、4.844 requests/s。该轮平均请求耗时减少约 3.16%。TensorRT 推理约 153–155 ms，读取解码约 51 ms，CUDA 预处理 kernel 约 1.024 ms。

这是四图固定负载下的一轮性能观察，频率未锁定；不作为完整检测精度、摄像头帧率、长期稳定性或统计显著性结论。

可随仓库查看的记录见 [FP32 性能汇总 JSON](results/jetson-fp32-2026-10-18.json)；原始计时和监控文件保留在本地实验目录。

## 完整 ONNX CPU 质量基线：官方源码 Python 移植

使用 `tools/score_visdrone_official.py` 复用已有预测完成 `outputs/official_quality_20261018_Gh5xmS/`，未重跑推理或重排、改写预测。两个划分完整完成，原图、GT、预测数量与哈希、清单、移植源码及九个官方源文件均复核。

| 划分 | 图片 | AP50–95 (%) | AP50 (%) | AP75 (%) | AR500 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DET-val | 548 | 28.512 | 48.421 | 28.245 | 38.419 |
| DET-test-dev | 1610 | 26.101 | 43.765 | 26.964 | 35.683 |

协议为 `visdrone-det-toolkit-0054457-python-port`，官方源固定 commit `005445782213e20cb91bc50a597db3dd949e749a`。保留重复 evalClass 权重、score=0 GT 分母、文件原行序预算、匹配和 VOC 积分规则，不再自行改成类别等权。原预测使用 raw one-to-many、640、conf=0.001、NMS IoU=0.7。val/test-dev 有 14/42 张达到官方 500 框指标预算，8400 保存上限未截断。

22 项移植边界/独立参考测试、13 项重计分工作流及完整主机测试通过；24 组随机多图的完整 AP/AR 数组、40 组匹配结果及 5 张真实图像的忽略区处理和完整指标与独立逐行 Python 参考一致（容差 1e-12）。**尚未实际运行 MATLAB 原程序，matlab_parity_verified=false；不称为已完成 MATLAB 数值等价验证或官方平台认证成绩。**

全量执行中发现少数非正尺寸候选，评测器已与 C++ decoder 一致在 NMS 前剔除并计数。val/test-dev 分别剔除 1/3 个，其中高于置信度阈值为 0/1 个；异常非有限值与非法分数仍使评测失败。15 项指标测试、14 项工作流测试、两张真实失败图回归及完整主机测试均通过。

原 `visdrone-det-python-macro-v1` 与 `outputs/quality_baseline_20261018_K8qrSl/` 仅保留为历史诊断和预测来源，不再作为主精度基线。仓库内提供 [精度汇总 JSON](results/official-quality-2026-10-18.json)，完整本地汇总为 `outputs/official_quality_20261018_Gh5xmS/summary.zh-CN.md`。该表为 ONNX CPU 结果，后续已完成 TensorRT FP32 与 mixed FP16 质量对照，见下节及 [FP16 质量记录](results/tensorrt-fp16-quality-2026-10-19.md)。版本、规则和复现命令见 [完整质量评测](quality-evaluation.md)。

## TensorRT FP32 全量质量基线（2026-10-19）

Orin CC 8.7、TensorRT 10.16.2，受控 FP32 I/O、`--noTF32` engine 完成两个完整划分。CUDA 预处理及推理在 Jetson 执行，主机采用与 ONNX 相同的 decoder/NMS 和官方源码 Python 评测器。

| 划分 | 图片 | TensorRT AP50–95 (%) | ONNX AP50–95 (%) | 差值（百分点） |
| --- | ---: | ---: | ---: | ---: |
| val | 548 | 28.511697 | 28.511637 | +0.000060 |
| test-dev | 1610 | 26.101465 | 26.101467 | −0.000001 |

两组均通过项目指定的绝对 AP 差 ≤0.1 个百分点检查线；该线不是 VisDrone 官方要求。每划分 8 图输入张量最大误差均为 0，图片/GT 哈希、模型、候选参数及类别相同，8400 保存上限均未截断。

结果和证据哈希见 [FP32 基线报告](results/tensorrt-fp32-quality-2026-10-19.md)。完整数据保存在 `outputs/trt_quality_20261019_v2/`，当前计分源码快照保存在 `outputs/trt_fp32_baseline_20261019/source_snapshot/`。这轮是质量对照，未测量对应 engine 的新性能结果，MATLAB 运行时数值对拍仍未完成。板端构建日志墙钟为 1970-01-01，后续监控性能实验前需同步设备时间。

## 记录位置与覆盖范围

本地准备阶段的 19 项模拟工作流测试、C++ raw 序列化/参数检查及主机回归通过；真实 ONNX CPU 的 val/test-dev 各 8 图 raw/NMS 回归与原预测逐字节一致。8 图分别覆盖对应划分的全部 3/6 种原图尺寸。历史准备记录见 [工具验证 JSON](results/trt-quality-tools-2026-10-19.json)，当前已完成的板端结果见上节，复现命令见 [TensorRT 全量质量评测](tensorrt-quality.md)。SSH 编排另覆盖 stdin、连接复用、完成划分续跑及未完成目录保留检查。

本地生成物位于 `models/`、`outputs/image_inputs/`、`outputs/restart_checks/` 和 `outputs/asset_inventory.json`，由 Git 忽略规则管理。

四图 bundle 用于预处理与部署回归，包含一张场景图、横竖尺寸派生图和空白图。完整精度评测与视频容量测试按 [技术路线](technical-roadmap.md) 分别开展。

## 四阶段实测与 FP16 全量质量（2026-10-19）

`pipeline_20261019_abcd` 完成 16 张真实图片、八轮、3200 正式请求的 Python/PyTorch FP32→C++/TensorRT FP32 CPU 预处理→CUDA 预处理→mixed FP16 正反向实验。四阶段平均延迟为 **254.043 / 190.396 / 184.702 / 53.485 ms**，吞吐为 **3.935 / 5.249 / 5.414 / 18.692 请求/秒**。相对 Python 加速 4.750×，C→D 加速 3.453×。

四阶段平均 CPU 温度为 **56.012 / 56.619 / 56.584 / 55.987°C**，平均 GPU 温度为 **59.406 / 60.216 / 60.272 / 59.066°C**，平均实际板级功耗为 **17.110 / 16.301 / 16.615 / 15.378 W**。25W 模式一致；CPU/GPU/EMC 频率、各轮温度/功耗最小/平均/最大值及采样窗口见[完整四阶段记录](results/optimization-four-stage-2026-10-19.md)。未声称全程锁频、从未降频或长期稳定。

FP16 全量 val/test-dev AP50–95 为 **28.507261% / 26.096381%**，相对 FP32 **−0.004436 / −0.005084 个百分点**，均通过项目 0.1 个百分点检查线。主机重新审计已核对质量 gate、engine/runner/source、输入与 GT 身份、正式请求及监控。与本轮实测匹配的 65 个源码文件、完整实验和质量元数据归档在 `outputs/pipeline_milestone_20261019_abcd/`。

这是当前固定图片负载下的观测。Python 原生全量 AP、MATLAB 运行时对拍、实时视频容量、长期热稳定性及 CPU/GPU 利用率和 RAM 汇总仍不在本次完成范围。
