# CUDA 算子优化实验

在 Jetson 上比较替代算子时，同一个改动要看三个尺度。Nsight Compute 记录单个 kernel 的指令、访存与占用率。包含相邻卷积和格式转换的子图可以看出成本转移到了哪里。最后在完整 Engine 上测吞吐、尾延迟和精度，因为重新构建可能改变其他层的实现。

## 首层卷积

model.0 的 phase2 方案按空间相位重排输入和卷积权重。原有 2,592 个学习权重只改变位置，另外填入 2,016 个零槽。原生 INT32 累加和量化输出经过逐值核对。板端计数器显示首层 IMMA 指令减少 60%，输出量保持一致。[数值验证](../results/modelopt-conv0-s2d-native-quality-2026-10-30.json) · [硬件计数](../results/modelopt-conv0-s2d-hardware-2026-10-30.json)

完整模型通过 548 图验证，AP 为 28.073562%，相对同轮控制下降约 0.0473 个百分点。B4、单 context 下四组配对吞吐均改善。构建后有 13 处计算策略发生变化，其中 11 处在所测子图之外，因此整网收益只能归到这次 Engine 对照。[整网实验](../results/modelopt-conv0-s2d-performance-2026-10-30.json)

## 窗口复用与共享内存的代价

| 实验 | 观察 | 取舍 |
|---|---|---|
| model.3 空间复用 | L1 读取 sector 字节减少 5.94%，动态 warp 指令增至 3.04 倍。IMMA 工作量相同，Tensor 活跃率从 84.75% 降至 30.08% | 完整卷积邻域四组配对都更慢，停止该方案。[测量](../results/modelopt-conv3-reuse-performance-2026-10-29.json) |
| model.3 / model.5 窗口打包后做 1×1 INT8 卷积 | model.5 卷积本体省约 0.239 ms，但打包增加约 0.946 ms。整段从 2.987 ms 增至 3.684 ms | 数值验证通过，耗时增加，未进入整网验证。[对照](../results/modelopt-conv35-pack-2026-10-31.json) |
| model.5 直接计算 | 不再物化窗口后，第一版仍产生约 863 万次共享内存读冲突。修改行映射后从 4.105 ms 降至 4.032 ms，同轮原生卷积为 2.987 ms | 保留 TensorRT 原生实现。[计数与计时](../results/modelopt-conv5-direct-2026-10-31.json) |

## Attention 转置与量化融合

model.10 的两处 attention 和 model.22 的一处 attention 在转置后紧接量化与反量化。融合 kernel 复现了原生 Half 运算的舍入顺序。最初的 Float 实现在边界值上产生差异，修正后全部 63,488 个有限 Half 值通过核对。完整 Engine 的两侧 MatMul 和 Softmax 策略保持一致，另有 12 处卷积策略发生变化。

| 正式测量，B4 / 单 context / CUDA Graph | model.14 对照 | attention 候选 |
|---|---:|---:|
| 常驻推理吞吐（FPS） | 60.480493 | 61.095431 |
| RAW 时延 P99（ms/batch） | 68.973888 | 67.700384 |
| 检测进程平均 RSS（MiB） | 796.374 | 756.680 |
| 验证集 AP（%） | 28.129947 | 28.120879 |

八轮 ABBA、每轮 400 批，四组配对吞吐均提高。attention 版本用于后续视频对照。全局选用的 Engine 仍是 `m8_m2unary_l5`。[attention 正式实验](../results/modelopt-attention-20261106.json) · [选用记录](../results/modelopt-current-selected-reference.json)

其他算子的局部与整网实验可按模块检索。[实验索引](../experiments/README.md) · [插件源码与库映射](../../plugins/README.md)
