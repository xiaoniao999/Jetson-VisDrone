# INT8首版至当前视频路径：功率与RSS完整记录

整理日期：2026-11-05。仅离线读取保留证据，没有重新运行模型或GPU测速。

共211条配置/实验记录。包含同轮控制、未采用候选、局部实验、C1/C2、视频正常/故障/诊断及保留的失败运行；同一Engine不同日期复测分别列出。

功率单位W，为板端VDD_IN模块输入功率。RSS单位MiB，指推理进程；发送进程RSS另存JSON。表内“平均/峰值”为原聚合平均与采样最大；HWM是全程已记录高水位，含加载/预热，不能混作正式RSS采样最大。

“—”表示该指标没有采集或没有保留在所引用聚合中，绝不代表0。局部引擎、B1/B4、C1/C2、纯模型、图片应用和视频负载需按范围比较。

模型正式结果沿用各自保守内部窗口；视频功率采用完整保留日志，含启动/收尾。有resources.csv的视频RSS采用t0+10秒至输入窗口结束；早期视频只留全程HWM。未用不明确的时钟映射裁剪视频功率日志。

这些是采样记录，不保证捕获每个瞬时尖峰；不同轮次频率、温度和测器差异均保留在源文件。

## 主线版本速览

下表按研发顺序列主线版本及主要候选；同轮参照、其余C2、局部版本和故障记录在后文完整表。多数10月26日之后的C1为B4/C1/enqueue，具体执行方式按表；不是所有候选都被采用。

| 日期 | 版本 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB |
| --- | --- | --- | ---: | ---: |
| 10-23 | 首轮FP16对照 | 1/1/enqueue | 19.73 / 19.88 | 803.16 / 804.76 |
| 10-23 | 最初INT8（精度失败） | 1/1/enqueue | 16.39 / 16.48 | 757.08 / 759.50 |
| 10-23 | 精度修复A | 1/1/enqueue | 17.47 / 17.55 | 655.41 / 655.42 |
| 10-23 | 精度修复B | 1/1/enqueue | 17.34 / 17.47 | 615.78 / 615.79 |
| 10-24 | 重建后的B，纯推理 | 1/1/enqueue | 19.29 / 19.56 | 730.70 / 733.37 |
| 10-24 | 重建后的B，图片应用 | 1/1/enqueue | 14.15 / 15.48 | 754.21 / 757.36 |
| 10-25 | 最初B4容量观察 | 4/1/enqueue | 19.51 / 19.65 | 722.68 / 722.83 |
| 10-25 | 最初B4双context容量观察 | 4/2/enqueue | 20.43 / 20.55 | 906.47 / 910.07 |
| 10-25 | 首次Graph候选 | 4/1/graph | 19.59 / 19.76 | 709.84 / 713.38 |
| 10-25 | 布局对照tiling0 | 4/1/enqueue | 19.45 / 19.57 | 700.95 / 706.46 |
| 10-25 | tiling1候选 | 4/1/enqueue | 19.36 / 19.45 | 704.57 / 706.57 |
| 10-26 | Builder5 | 4/1/enqueue | 20.97 / 21.13 | 950.72 / 956.17 |
| 10-26 | Builder5双context | 4/2/enqueue | 21.77 / 21.91 | 1161.90 / 1166.43 |
| 10-26 | 64KiB共享内存上限候选 | 4/1/enqueue | 21.60 / 21.84 | 844.36 / 850.45 |
| 10-27 | 通道对齐64候选 | 4/1/enqueue | 21.55 / 21.80 | 835.18 / 840.32 |
| 10-27 | 早期残差融合候选 | 4/1/enqueue | 21.11 / 21.41 | 798.86 / 804.51 |
| 10-27 | 地址计算候选 | 4/1/enqueue | 21.15 / 21.37 | 800.71 / 806.55 |
| 10-27 | 输入量化packing | 4/1/enqueue | 21.24 / 21.53 | 813.10 / 819.17 |
| 10-28 | Concat m.0 packing | 4/1/enqueue | 21.27 / 21.60 | 809.95 / 815.44 |
| 10-28 | Concat m.1 packing | 4/1/enqueue | 21.46 / 21.76 | 805.12 / 810.59 |
| 10-28 | P3布局 | 4/1/enqueue | 21.26 / 21.53 | 783.65 / 790.81 |
| 10-29 | 四处FP16布局copy | 4/1/enqueue | 21.62 / 22.11 | 819.46 / 825.05 |
| 10-30 | 首层phase2/s2d | 4/1/enqueue | 21.56 / 21.88 | 785.13 / 789.79 |
| 10-30 | model.4线性布局 | 4/1/enqueue | 21.66 / 22.00 | 807.36 / 808.23 |
| 10-31 | model.16线性布局 | 4/1/enqueue | 21.48 / 22.00 | 784.53 / 789.98 |
| 10-31 | model.2四处融合 | 4/1/enqueue | 21.55 / 21.92 | 779.42 / 785.12 |
| 10-31 | model.6/13八处融合 | 4/1/enqueue | 21.72 / 22.07 | 767.27 / 772.69 |
| 10-31 | model.19融合/enqueue | 4/1/enqueue | 21.74 / 22.07 | 770.25 / 776.07 |
| 10-31 | model.19融合/Graph | 4/1/graph | 21.92 / 22.15 | 777.79 / 782.18 |
| 10-31 | 最终m8+m2 unary/Graph | 4/1/graph | 21.91 / 22.23 | 799.94 / 806.49 |
| 10-31 | 同一最终Engine正式复测 | 4/1/graph | 21.79 / 22.15 | 797.64 / 798.77 |

## 视频阶段速览

这里的早期视频RSS只有HWM，故单独列全程高水位；功率为含启动/收尾的完整日志。

| 阶段/配置 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | ---: | ---: | ---: |
| V002 single_stream1 | — | — | — |
| V003 dual_01 | 18.52 / 19.32 | — | 984.45 |
| V003 four_0123 | 17.74 / 18.49 | — | 1088.51 |
| V004 four_baseline | 17.42 / 18.33 | — | 1089.04 |
| V004 four_overlap | 19.87 / 20.58 | — | 1112.39 |
| V004 four_reuse | 17.97 / 18.85 | — | 1083.95 |
| V005 copy_inline | 19.55 / 20.42 | — | 1104.78 |
| V005 direct_inline | 20.11 / 20.85 | — | 1104.73 |
| V005 direct_overlap | 20.51 / 21.67 | — | 1114.30 |
| V006 normal_24_12 | 18.74 / 19.67 | — | 1056.79 |
| V007 normal_6s_ready | 16.71 / 19.43 | — | — |
| V008 staggered_pause_12s（故障注入） | 14.44 / 19.43 | — | — |
| V009 looping_30min | 19.95 / 20.51 | 918.32 / 925.91 | 929.31 |
| V010 hz12 | 19.49 / 20.03 | 919.34 / 926.48 | 928.42 |
| V010 hz14 | 21.59 / 21.95 | 923.41 / 928.41 | 933.07 |
| V010 hz15 | 21.78 / 22.11 | 924.83 / 935.34 | 937.55 |
| V011 hz14_enqueue | 21.38 / 21.87 | 920.72 / 928.05 | 930.22 |
| V011 hz14_graph | 21.66 / 21.99 | 931.31 / 936.48 | 938.36 |
| V011 hz15_enqueue | 21.94 / 22.19 | 923.32 / 936.70 | 937.27 |
| V011 hz15_graph | 21.95 / 22.23 | 931.82 / 941.62 | 947.62 |
| V012 graph15_trace（Nsight诊断） | 19.04 / 21.83 | 1543.05 / 1553.16 | 1555.35 |
| V013 overlap_retry | 21.70 / 22.19 | 1110.25 / 1118.06 | 1122.77 |
| V013 serial | 21.82 / 22.15 | 925.99 / 939.14 | 941.44 |
| V013 slots_serial | 21.79 / 22.19 | 1110.99 / 1123.94 | 1123.94 |

## 一、早期Batch1纯推理


### 2026-10-23 · modelopt-conditional-precision-2026-10-23

[原始记录](../results/modelopt-conditional-precision-2026-10-23.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| candidate | 1/1/enqueue | 17.34 / 17.47 | 615.78 / 615.79 | — |
| comparison | 1/1/enqueue | 17.47 / 17.55 | 655.41 / 655.42 | — |
| fp16 | 1/1/enqueue | 19.81 / 19.99 | 678.74 / 678.75 | — |

### 2026-10-23 · modelopt-int8-first-comparison-2026-10-23

[原始记录](../results/modelopt-int8-first-comparison-2026-10-23.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| fp16 | 1/1/enqueue | 19.73 / 19.88 | 803.16 / 804.76 | 804.77 |
| int8 | 1/1/enqueue | 16.39 / 16.48 | 757.08 / 759.50 | 759.59 |

### 2026-10-24 · modelopt-application-acceptance-2026-10-24

[原始记录](../results/modelopt-application-acceptance-2026-10-24.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| pure/A | 1/1/enqueue | 19.54 / 19.72 | 769.35 / 773.39 | — |
| pure/B | 1/1/enqueue | 19.29 / 19.56 | 730.70 / 733.37 | — |
| pure/fresh_fp16 | 1/1/enqueue | 22.35 / 22.54 | 793.76 / 796.98 | — |
| pure/legacy_fp16 | 1/1/enqueue | 21.88 / 22.11 | 801.14 / 804.13 | — |

## 二、Batch1图片应用和持续运行


### 2026-10-24 · modelopt-application-acceptance-2026-10-24

[原始记录](../results/modelopt-application-acceptance-2026-10-24.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| application/A | 1/1/enqueue | 14.26 / 15.36 | 795.32 / 800.28 | — |
| application/B | 1/1/enqueue | 14.15 / 15.48 | 754.21 / 757.36 | — |
| application/fresh_fp16 | 1/1/enqueue | 17.03 / 17.63 | 819.08 / 824.38 | — |
| application/legacy_fp16 | 1/1/enqueue | 16.76 / 17.39 | 826.75 / 831.18 | — |

### 2026-10-24 · modelopt-heldout-stability-2026-10-24

[原始记录](../results/modelopt-heldout-stability-2026-10-24.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| 01_fp16_before | 1/1/enqueue | 16.92 / 18.97 | 689.32 / 690.07 | 690.09 |
| 02_B | 1/1/enqueue | 13.92 / 16.09 | 623.34 / 627.18 | 627.19 |
| 03_fp16_after | 1/1/enqueue | 16.98 / 19.18 | 684.08 / 684.62 | 684.63 |

## 三、完整模型容量/布局/融合/Graph各配置


### 2026-10-25 · four-stream-model-capacity-2026-10-25

[原始记录](../results/four-stream-model-capacity-2026-10-25.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| A_batch1_context1 | 1/1/enqueue | 17.65 / 17.70 | 644.55 / 645.91 | 645.92 |
| A_batch1_context2 | 1/2/enqueue | 19.75 / 20.04 | 705.86 / 707.29 | 707.30 |
| A_batch2_context1 | 2/1/enqueue | 18.90 / 19.06 | 687.38 / 690.18 | 690.18 |
| A_batch2_context2 | 2/2/enqueue | 20.36 / 20.51 | 790.56 / 793.62 | 793.62 |
| A_batch4_context1 | 4/1/enqueue | 19.71 / 19.85 | 765.34 / 770.39 | 770.48 |
| A_batch4_context2 | 4/2/enqueue | 20.50 / 20.71 | 949.78 / 951.52 | 951.61 |
| B_batch1_context1 | 1/1/enqueue | 17.48 / 17.60 | 602.73 / 605.69 | 605.69 |
| B_batch1_context2 | 1/2/enqueue | 19.60 / 19.77 | 667.20 / 669.19 | 669.29 |
| B_batch2_context1 | 2/1/enqueue | 18.62 / 18.83 | 650.37 / 654.52 | 654.52 |
| B_batch2_context2 | 2/2/enqueue | 20.18 / 20.32 | 752.64 / 756.14 | 756.14 |
| B_batch4_context1 | 4/1/enqueue | 19.51 / 19.65 | 722.68 / 722.83 | 722.83 |
| B_batch4_context2 | 4/2/enqueue | 20.43 / 20.55 | 906.47 / 910.07 | 910.07 |
| fresh_fp16_batch1_context1 | 1/1/enqueue | 21.14 / 21.29 | 669.87 / 673.84 | 673.94 |
| fresh_fp16_batch1_context2 | 1/2/enqueue | 22.23 / 22.34 | 731.85 / 736.32 | 736.32 |
| fresh_fp16_batch2_context1 | 2/1/enqueue | 21.25 / 21.49 | 728.52 / 732.70 | 735.58 |
| fresh_fp16_batch2_context2 | 2/2/enqueue | 21.89 / 22.03 | 849.75 / 852.54 | 852.54 |
| fresh_fp16_batch4_context1 | 4/1/enqueue | 21.85 / 21.99 | 846.93 / 852.11 | 852.20 |
| fresh_fp16_batch4_context2 | 4/2/enqueue | 21.95 / 22.07 | 1086.90 / 1091.91 | 1091.91 |

### 2026-10-25 · modelopt-layout-performance-2026-10-25

[原始记录](../results/modelopt-layout-performance-2026-10-25.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| control_t0_enqueue_c1 | 4/1/enqueue | 19.45 / 19.57 | 700.95 / 706.46 | 719.55 |
| control_t0_enqueue_c2 | 4/2/enqueue | 20.44 / 20.67 | 887.04 / 893.04 | 903.44 |
| old_B_enqueue_c1 | 4/1/enqueue | 19.37 / 19.57 | 700.52 / 704.03 | 718.64 |
| old_B_enqueue_c2 | 4/2/enqueue | 20.41 / 20.51 | 880.36 / 881.32 | 899.98 |
| old_B_graph_c1 | 4/1/graph | 19.59 / 19.76 | 709.84 / 713.38 | 725.51 |
| old_B_graph_c2 | 4/2/graph | 20.02 / 20.16 | 894.84 / 899.38 | 913.69 |
| tiling_t1_enqueue_c1 | 4/1/enqueue | 19.36 / 19.45 | 704.57 / 706.57 | 723.25 |
| tiling_t1_enqueue_c2 | 4/2/enqueue | 20.40 / 20.51 | 893.24 / 899.30 | 908.89 |

### 2026-10-26 · modelopt-shmem-performance-2026-10-26

[原始记录](../results/modelopt-shmem-performance-2026-10-26.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| default_l5_c1 | 4/1/enqueue | 21.25 / 21.64 | 845.52 / 849.75 | 862.74 |
| default_l5_c2 | 4/2/enqueue | 21.98 / 22.23 | 1055.43 / 1059.81 | 1072.34 |
| shmem64_l5_c1 | 4/1/enqueue | 21.60 / 21.84 | 844.36 / 850.45 | 859.79 |
| shmem64_l5_c2 | 4/2/enqueue | 22.31 / 22.46 | 1049.11 / 1051.73 | 1066.91 |

### 2026-10-26 · modelopt-tactic-performance-2026-10-26

[原始记录](../results/modelopt-tactic-performance-2026-10-26.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| builder_l5_c1 | 4/1/enqueue | 20.97 / 21.13 | 950.72 / 956.17 | 967.13 |
| builder_l5_c2 | 4/2/enqueue | 21.77 / 21.91 | 1161.90 / 1166.43 | 1176.74 |
| control_l3_c1 | 4/1/enqueue | 20.82 / 21.06 | 894.46 / 900.34 | 911.29 |
| control_l3_c2 | 4/2/enqueue | 21.69 / 21.80 | 1079.70 / 1087.16 | 1095.16 |

### 2026-10-27 · modelopt-address-performance-2026-10-27

[原始记录](../results/modelopt-address-performance-2026-10-27.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| address_l5_c1 | 4/1/enqueue | 21.15 / 21.37 | 800.71 / 806.55 | 818.61 |
| address_l5_c2 | 4/2/enqueue | 21.88 / 22.15 | 1007.47 / 1012.96 | 1024.82 |
| default_l5_c1 | 4/1/enqueue | 21.15 / 21.49 | 799.85 / 805.75 | 816.01 |
| default_l5_c2 | 4/2/enqueue | 21.93 / 22.23 | 1006.55 / 1011.78 | 1024.18 |

### 2026-10-27 · modelopt-deep-performance-2026-10-27

[原始记录](../results/modelopt-deep-performance-2026-10-27.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| align64_l5_c1 | 4/1/enqueue | 21.55 / 21.80 | 835.18 / 840.32 | 851.41 |
| align64_l5_c2 | 4/2/enqueue | 22.17 / 22.38 | 1048.11 / 1054.08 | 1064.46 |
| default_l5_c1 | 4/1/enqueue | 21.42 / 21.72 | 829.11 / 835.02 | 845.13 |
| default_l5_c2 | 4/2/enqueue | 22.06 / 22.27 | 1034.87 / 1040.24 | 1053.13 |

### 2026-10-27 · modelopt-input-pack-performance-2026-10-27

[原始记录](../results/modelopt-input-pack-performance-2026-10-27.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| default_l5_c1 | 4/1/enqueue | 21.13 / 21.53 | 811.77 / 813.19 | 831.38 |
| default_l5_c2 | 4/2/enqueue | 21.89 / 22.11 | 1021.59 / 1027.89 | 1038.07 |
| packed_l5_c1 | 4/1/enqueue | 21.24 / 21.53 | 813.10 / 819.17 | 830.44 |
| packed_l5_c2 | 4/2/enqueue | 22.04 / 22.23 | 1019.43 / 1025.11 | 1037.15 |

### 2026-10-27 · modelopt-residual-fusion-performance-2026-10-27

[原始记录](../results/modelopt-residual-fusion-performance-2026-10-27.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| default_l5_c1 | 4/1/enqueue | 21.13 / 21.49 | 796.89 / 802.79 | 811.81 |
| default_l5_c2 | 4/2/enqueue | 21.90 / 22.15 | 1004.62 / 1008.81 | 1021.31 |
| residual_fused_l5_c1 | 4/1/enqueue | 21.11 / 21.41 | 798.86 / 804.51 | 814.66 |
| residual_fused_l5_c2 | 4/2/enqueue | 21.84 / 22.07 | 1005.17 / 1009.88 | 1020.13 |

### 2026-10-28 · modelopt-concat-m1-performance-2026-10-28

[原始记录](../results/modelopt-concat-m1-performance-2026-10-28.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| concat0_l5_c1 | 4/1/enqueue | 21.37 / 21.76 | 808.85 / 814.60 | 824.83 |
| concat0_l5_c2 | 4/2/enqueue | 22.08 / 22.30 | 1015.32 / 1018.51 | 1029.52 |
| concat1_l5_c1 | 4/1/enqueue | 21.46 / 21.76 | 805.12 / 810.59 | 820.66 |
| concat1_l5_c2 | 4/2/enqueue | 22.20 / 22.38 | 1010.02 / 1014.35 | 1024.24 |

### 2026-10-28 · modelopt-concat-performance-2026-10-28

[原始记录](../results/modelopt-concat-performance-2026-10-28.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| concat_l5_c1 | 4/1/enqueue | 21.27 / 21.60 | 809.95 / 815.44 | 826.43 |
| concat_l5_c2 | 4/2/enqueue | 22.08 / 22.30 | 1015.47 / 1021.61 | 1031.89 |
| inputpack_l5_c1 | 4/1/enqueue | 21.26 / 21.56 | 809.94 / 816.67 | 826.32 |
| inputpack_l5_c2 | 4/2/enqueue | 22.08 / 22.30 | 1013.36 / 1019.28 | 1032.00 |

### 2026-10-28 · modelopt-p3-performance-2026-10-28

[原始记录](../results/modelopt-p3-performance-2026-10-28.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| m1_l5_c1 | 4/1/enqueue | 21.26 / 21.53 | 784.47 / 790.63 | 799.47 |
| m1_l5_c2 | 4/2/enqueue | 22.06 / 22.30 | 983.27 / 989.63 | 1001.42 |
| p3_l5_c1 | 4/1/enqueue | 21.26 / 21.53 | 783.65 / 790.81 | 801.42 |
| p3_l5_c2 | 4/2/enqueue | 22.06 / 22.26 | 986.87 / 987.81 | 1006.46 |

### 2026-10-29 · modelopt-fp16-family-performance-2026-10-29

[原始记录](../results/modelopt-fp16-family-performance-2026-10-29.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| copy4_l5_c1 | 4/1/enqueue | 21.62 / 22.11 | 819.46 / 825.05 | 836.13 |
| copy4_l5_c2 | 4/2/enqueue | 22.30 / 22.54 | 1023.42 / 1030.33 | 1039.44 |
| p3_l5_c1 | 4/1/enqueue | 21.53 / 21.92 | 820.11 / 825.91 | 836.30 |
| p3_l5_c2 | 4/2/enqueue | 22.25 / 22.46 | 1022.01 / 1029.33 | 1040.30 |

### 2026-10-30 · modelopt-conv0-s2d-performance-2026-10-30

[原始记录](../results/modelopt-conv0-s2d-performance-2026-10-30.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| copy4_l5_c1 | 4/1/enqueue | 21.51 / 21.84 | 795.14 / 801.35 | 812.09 |
| copy4_l5_c2 | 4/2/enqueue | 22.28 / 22.54 | 1001.75 / 1006.74 | 1016.01 |
| s2d_l5_c1 | 4/1/enqueue | 21.56 / 21.88 | 785.13 / 789.79 | 801.91 |
| s2d_l5_c2 | 4/2/enqueue | 22.26 / 22.46 | 978.05 / 981.54 | 991.84 |

### 2026-10-30 · modelopt-model4-full-performance-2026-10-30

[原始记录](../results/modelopt-model4-full-performance-2026-10-30.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| m4_linear_l5_c1 | 4/1/enqueue | 21.66 / 22.00 | 807.36 / 808.23 | 826.88 |
| m4_linear_l5_c2 | 4/2/enqueue | 22.37 / 22.61 | 997.77 / 999.66 | 1016.54 |
| s2d_l5_c1 | 4/1/enqueue | 21.63 / 22.03 | 808.25 / 810.36 | 827.62 |
| s2d_l5_c2 | 4/2/enqueue | 22.34 / 22.54 | 998.41 / 999.79 | 1018.45 |

### 2026-10-31 · modelopt-model16-full-performance-2026-10-31

[原始记录](../results/modelopt-model16-full-performance-2026-10-31.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| m16_linear_l5_c1 | 4/1/enqueue | 21.48 / 22.00 | 784.53 / 789.98 | 800.94 |
| m16_linear_l5_c2 | 4/2/enqueue | 22.27 / 22.46 | 972.52 / 979.01 | 990.05 |
| m4_linear_l5_c1 | 4/1/enqueue | 21.53 / 21.96 | 787.12 / 792.28 | 802.55 |
| m4_linear_l5_c2 | 4/2/enqueue | 22.32 / 22.61 | 976.81 / 982.00 | 994.58 |

### 2026-10-31 · modelopt-model19-graph-full-2026-10-31

[原始记录](../results/modelopt-model19-graph-full-2026-10-31.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| m19_fused_l5_enqueue_c1 | 4/1/enqueue | 21.74 / 22.07 | 770.25 / 776.07 | — |
| m19_fused_l5_graph_c1 | 4/1/graph | 21.92 / 22.15 | 777.79 / 782.18 | — |
| m613_fused_l5_enqueue_c1 | 4/1/enqueue | 21.72 / 22.07 | 770.19 / 771.44 | — |
| m613_fused_l5_graph_c1 | 4/1/graph | 21.88 / 22.15 | 778.00 / 784.17 | — |

### 2026-10-31 · modelopt-model2-full-performance-2026-10-31

[原始记录](../results/modelopt-model2-full-performance-2026-10-31.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| m16_linear_l5_c1 | 4/1/enqueue | 21.54 / 21.95 | 791.03 / 795.78 | 806.37 |
| m16_linear_l5_c2 | 4/2/enqueue | 22.28 / 22.54 | 977.76 / 984.80 | 997.23 |
| m2_fused_l5_c1 | 4/1/enqueue | 21.55 / 21.92 | 779.42 / 785.12 | 796.78 |
| m2_fused_l5_c2 | 4/2/enqueue | 22.25 / 22.50 | 958.34 / 964.26 | 975.39 |

### 2026-10-31 · modelopt-model613-full-performance-2026-10-31

[原始记录](../results/modelopt-model613-full-performance-2026-10-31.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| m2_fused_l5_c1 | 4/1/enqueue | 21.56 / 21.88 | 767.49 / 775.49 | 787.80 |
| m2_fused_l5_c2 | 4/2/enqueue | 22.26 / 22.42 | 947.92 / 954.00 | 964.90 |
| m613_fused_l5_c1 | 4/1/enqueue | 21.72 / 22.07 | 767.27 / 772.69 | 785.45 |
| m613_fused_l5_c2 | 4/2/enqueue | 22.24 / 22.54 | 944.29 / 947.67 | 964.12 |

### 2026-10-31 · modelopt_next60_20261031_v1

原始记录（本地归档：`outputs/modelopt_next60_20261031_v1/FULL_RESULT.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| m19_fused_l5_graph_c1 | 4/1/graph | 21.83 / 22.23 | 798.64 / 803.19 | — |
| m8_m2unary_l5_graph_c1 | 4/1/graph | 21.91 / 22.23 | 799.94 / 806.49 | — |

### 2026-10-31 · modelopt_next60_retest_20261031_v1

原始记录（本地归档：`outputs/modelopt_next60_retest_20261031_v1/RETEST_RESULT.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| m19_fused_l5/复测 | 4/1/graph | 21.78 / 22.19 | 798.77 / 800.63 | — |
| m8_m2unary_l5/复测 | 4/1/graph | 21.79 / 22.15 | 797.64 / 798.77 | — |

## 三附、model.4收尾缺时钟观察的历史诊断


### 2026-10-30 · modelopt-model4-formal-repair-2026-10-30

[原始记录](../results/modelopt-model4-formal-repair-2026-10-30.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| m4_linear_l5_c1 | 4/1/enqueue | 21.62 / 21.80 | 807.50 / 809.18 | 826.65 |
| m4_linear_l5_c2 | 4/2/enqueue | 22.33 / 22.50 | 997.43 / 997.88 | 1016.52 |
| s2d_l5_c1 | 4/1/enqueue | 21.59 / 21.80 | 808.19 / 809.07 | 827.72 |
| s2d_l5_c2 | 4/2/enqueue | 22.33 / 22.54 | 999.50 / 999.71 | 1018.36 |

## 四、局部目标与完整邻域实验


### 2026-10-27 · modelopt-address-local-performance-2026-10-27

[原始记录](../results/modelopt-address-local-performance-2026-10-27.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| control | 4/1/enqueue | 12.99 / 13.05 | — | — |
| fixed | 4/1/enqueue | 12.64 / 12.68 | — | — |
| reference | 4/1/enqueue | 20.18 / 20.26 | — | — |

### 2026-10-27 · modelopt-input-pack-local-performance-2026-10-27

[原始记录](../results/modelopt-input-pack-local-performance-2026-10-27.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 19.06 / 19.21 | 460.84 / 462.19 | 462.33 |
| reference | 4/1/enqueue | 18.10 / 18.26 | 469.49 / 470.09 | 470.16 |

### 2026-10-28 · modelopt-concat-local-2026-10-28

[原始记录](../results/modelopt-concat-local-2026-10-28.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 21.03 / 21.13 | 447.76 / 449.38 | 449.39 |
| reference | 4/1/enqueue | 20.40 / 20.51 | 460.74 / 461.14 | 461.32 |

### 2026-10-28 · modelopt-concat-m1-local-2026-10-28

[原始记录](../results/modelopt-concat-m1-local-2026-10-28.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 21.30 / 21.52 | 493.28 / 494.69 | 494.81 |
| reference | 4/1/enqueue | 20.86 / 21.01 | 505.96 / 506.55 | 506.65 |

### 2026-10-28 · modelopt-conv2-performance-2026-10-28

[原始记录](../results/modelopt-conv2-performance-2026-10-28.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 21.10 / 21.25 | 514.52 / 516.09 | 516.17 |
| reference | 4/1/enqueue | 21.21 / 21.29 | 515.09 / 516.16 | 516.16 |

### 2026-10-28 · modelopt-conv3-performance-2026-10-28

[原始记录](../results/modelopt-conv3-performance-2026-10-28.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| c1 | 4/1/enqueue | 21.26 / 21.53 | 783.65 / 790.81 | — |
| c2 | 4/2/enqueue | 22.06 / 22.26 | 986.87 / 987.81 | — |
| packed | 4/1/enqueue | 21.16 / 21.32 | 496.71 / 496.95 | 496.95 |
| reference | 4/1/enqueue | 21.00 / 21.17 | 495.91 / 497.20 | 497.20 |

### 2026-10-28 · modelopt-conv5-performance-2026-10-28

[原始记录](../results/modelopt-conv5-performance-2026-10-28.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| c1 | 4/1/enqueue | 21.26 / 21.53 | 783.65 / 790.81 | — |
| c2 | 4/2/enqueue | 22.06 / 22.26 | 986.87 / 987.81 | — |
| packed | 4/1/enqueue | 21.30 / 21.37 | 426.58 / 426.88 | 426.94 |
| reference | 4/1/enqueue | 21.46 / 21.60 | 425.63 / 426.88 | 426.88 |

### 2026-10-28 · modelopt-input-mapping-performance-2026-10-28

[原始记录](../results/modelopt-input-mapping-performance-2026-10-28.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 18.69 / 18.77 | 464.60 / 464.86 | 464.93 |
| reference | 4/1/enqueue | 19.03 / 19.13 | 462.52 / 464.38 | 464.59 |

### 2026-10-28 · modelopt-p3-local-performance-2026-10-28

[原始记录](../results/modelopt-p3-local-performance-2026-10-28.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 22.14 / 22.26 | 472.94 / 473.74 | 473.75 |
| reference | 4/1/enqueue | 21.52 / 21.68 | 481.22 / 482.05 | 482.05 |

### 2026-10-29 · modelopt-conv3-address-performance-2026-10-29

[原始记录](../results/modelopt-conv3-address-performance-2026-10-29.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 19.17 / 19.49 | 505.40 / 506.95 | 506.96 |
| reference | 4/1/enqueue | 21.10 / 21.17 | 505.80 / 506.78 | 506.78 |
| slow | 4/1/enqueue | 18.97 / 19.17 | 506.26 / 506.95 | 506.95 |

### 2026-10-29 · modelopt-conv3-reuse-performance-2026-10-29

[原始记录](../results/modelopt-conv3-reuse-performance-2026-10-29.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 18.89 / 19.05 | 512.37 / 513.25 | 513.25 |
| reference | 4/1/enqueue | 21.04 / 21.21 | 512.24 / 513.11 | 513.11 |

### 2026-10-29 · modelopt-fp16-family-performance-2026-10-29

[原始记录](../results/modelopt-fp16-family-performance-2026-10-29.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| c1 | 4/1/enqueue | 21.26 / 21.53 | 783.65 / 790.81 | — |
| c2 | 4/2/enqueue | 22.06 / 22.26 | 986.87 / 987.81 | — |

### 2026-10-29 · modelopt-fp16-layout-performance-2026-10-29

[原始记录](../results/modelopt-fp16-layout-performance-2026-10-29.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 21.25 / 21.48 | 514.89 / 515.67 | 515.71 |
| reference | 4/1/enqueue | 21.21 / 21.56 | 514.38 / 515.55 | 515.59 |

### 2026-10-30 · modelopt-conv0-s2d-local-performance-2026-10-30

[原始记录](../results/modelopt-conv0-s2d-local-performance-2026-10-30.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 21.32 / 21.48 | 530.77 / 530.89 | 532.52 |
| reference | 4/1/enqueue | 21.25 / 21.44 | 555.57 / 555.92 | 555.92 |

### 2026-10-30 · modelopt-model4-local-performance-2026-10-30

[原始记录](../results/modelopt-model4-local-performance-2026-10-30.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 21.40 / 21.52 | 550.12 / 551.96 | 551.96 |
| reference | 4/1/enqueue | 21.37 / 21.56 | 574.94 / 580.44 | 580.53 |

### 2026-10-30 · modelopt-p3-dw-local-performance-2026-10-30

[原始记录](../results/modelopt-p3-dw-local-performance-2026-10-30.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 21.59 / 21.75 | 458.83 / 459.69 | 459.79 |
| reference | 4/1/enqueue | 21.93 / 22.14 | 458.19 / 459.69 | 459.70 |

### 2026-10-31 · FOUR_SITE_SCREEN_REVIEW

原始记录（本地归档：`outputs/modelopt_m2_compact_20261031_v1/FOUR_SITE_SCREEN_REVIEW.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| model.2四位置紧凑映射/候选 | 4/1/? | — | — | — |
| model.2四位置紧凑映射/原生 | 4/1/? | — | — | — |

### 2026-10-31 · SCREEN_REVIEW

原始记录（本地归档：`outputs/modelopt_m8_20261031_v1/SCREEN_REVIEW.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| model.8局部/原生 | 4/1/? | — | — | — |
| model.8局部/融合 | 4/1/? | — | — | — |

### 2026-10-31 · UNARY_REVIEW

原始记录（本地归档：`outputs/modelopt_m2_compact_20261031_v1/UNARY_REVIEW.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| model.2 unary紧凑映射/候选 | 4/1/? | — | — | — |
| model.2 unary紧凑映射/原生 | 4/1/? | — | — | — |

### 2026-10-31 · modelopt-conv35-pack-2026-10-31

[原始记录](../results/modelopt-conv35-pack-2026-10-31.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| model.3窗口打包/候选 | 4/1/? | — | — | — |
| model.3窗口打包/原生 | 4/1/? | — | — | — |
| model.5窗口打包/候选 | 4/1/? | — | — | — |
| model.5窗口打包/原生 | 4/1/? | — | — | — |

### 2026-10-31 · modelopt-conv5-direct-2026-10-31

[原始记录](../results/modelopt-conv5-direct-2026-10-31.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| model.5直接读取/修正版 | 4/1/? | — | — | — |
| model.5直接读取/原生 | 4/1/? | — | — | — |
| model.5直接读取/第一版 | 4/1/? | — | — | — |

### 2026-10-31 · modelopt-conv5-sparse-2026-10-31

[原始记录](../results/modelopt-conv5-sparse-2026-10-31.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| model.5稀疏/原权重 | 4/1/? | — | — | — |
| model.5稀疏/掩码dense | 4/1/? | — | — | — |
| model.5稀疏/掩码sparse | 4/1/? | — | — | — |

### 2026-10-31 · modelopt-model16-local-performance-2026-10-31

[原始记录](../results/modelopt-model16-local-performance-2026-10-31.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 21.70 / 21.84 | 519.48 / 520.18 | 520.19 |
| reference | 4/1/enqueue | 21.65 / 21.87 | 523.67 / 524.41 | 524.42 |

### 2026-10-31 · modelopt-model2-local-performance-2026-10-31

[原始记录](../results/modelopt-model2-local-performance-2026-10-31.json)

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 21.23 / 21.41 | 501.64 / 502.56 | 502.56 |
| reference | 4/1/enqueue | 21.25 / 21.44 | 516.01 / 516.88 | 516.88 |

### 2026-10-31 · modelopt_m13_20261031_v1

原始记录（本地归档：`outputs/modelopt_m13_20261031_v1/local_v1/host_local_review/summary.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 20.93 / 21.29 | 394.92 / 396.66 | 396.80 |
| reference | 4/1/enqueue | 20.80 / 21.01 | 415.35 / 415.64 | 415.77 |

### 2026-10-31 · modelopt_m19_20261031_v1

原始记录（本地归档：`outputs/modelopt_m19_20261031_v1/local_v1/host_local_review/summary.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 22.04 / 22.19 | 433.63 / 433.95 | 434.03 |
| reference | 4/1/enqueue | 21.80 / 22.11 | 433.96 / 435.52 | 435.53 |

### 2026-10-31 · modelopt_m6_20261031_v1

原始记录（本地归档：`outputs/modelopt_m6_20261031_v1/local_v1/host_local_review/summary.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| packed | 4/1/enqueue | 21.22 / 21.33 | 386.99 / 389.29 | 389.45 |
| reference | 4/1/enqueue | 20.95 / 21.05 | 408.06 / 409.34 | 409.35 |

## 五、视频正常运行


### 2026-11-01 · video_multi_20261101_v1

原始记录（本地归档：`outputs/video_multi_20261101_v1/board/dual_01/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| dual_01 | 4/1/enqueue | 18.52 / 19.32 | — | 984.45 |
| four_0123 | 4/1/enqueue | 17.74 / 18.49 | — | 1088.51 |

### 2026-11-01 · video_overlap_20261101_v1

原始记录（本地归档：`outputs/video_overlap_20261101_v1/board/four_baseline/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| four_baseline | 4/1/enqueue | 17.42 / 18.33 | — | 1089.04 |
| four_overlap | 4/1/enqueue | 19.87 / 20.58 | — | 1112.39 |
| four_reuse | 4/1/enqueue | 17.97 / 18.85 | — | 1083.95 |

### 2026-11-01 · video_pinned_20261101_v1

原始记录（本地归档：`outputs/video_pinned_20261101_v1/board/copy_inline/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| copy_inline | 4/1/enqueue | 19.55 / 20.42 | — | 1104.78 |
| direct_inline | 4/1/enqueue | 20.11 / 20.85 | — | 1104.73 |
| direct_overlap | 4/1/enqueue | 20.51 / 21.67 | — | 1114.30 |

### 2026-11-01 · video_single_20261101_v1

原始记录（本地归档：`outputs/video_single_20261101_v1/board/single_stream1/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| single_stream1 | 4/1/enqueue | — | — | — |

### 2026-11-02 · video_realtime_20261102_v1

原始记录（本地归档：`outputs/video_realtime_20261102_v1/board/normal_24_12/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| normal_24_12 | 4/1/enqueue | 18.74 / 19.67 | — | 1056.79 |

### 2026-11-04 · video_h2d_overlap_20261104_v1

原始记录（本地归档：`outputs/video_h2d_overlap_20261104_v1/board/comparison/overlap_retry/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| overlap_retry | 4/2/graph | 21.70 / 22.19 | 1110.25 / 1118.06 | 1122.77 |
| serial | 4/1/graph | 21.82 / 22.15 | 925.99 / 939.14 | 941.44 |
| slots_serial | 4/2/graph | 21.79 / 22.19 | 1110.99 / 1123.94 | 1123.94 |

### 2026-11-04 · video_uvc_20261104_v1

原始记录（本地归档：`outputs/video_uvc_20261104_v1/board/normal_6s_ready/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| normal_6s_ready | 4/1/enqueue | 16.71 / 19.43 | — | — |

### 2026-11-04 · video_uvc_capacity_20261104_v1

原始记录（本地归档：`outputs/video_uvc_capacity_20261104_v1/board/ladder/hz12/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| hz12 | 4/1/enqueue | 19.49 / 20.03 | 919.34 / 926.48 | 928.42 |
| hz14 | 4/1/enqueue | 21.59 / 21.95 | 923.41 / 928.41 | 933.07 |
| hz15 | 4/1/enqueue | 21.78 / 22.11 | 924.83 / 935.34 | 937.55 |

### 2026-11-04 · video_uvc_graph_20261104_v1

原始记录（本地归档：`outputs/video_uvc_graph_20261104_v1/board/comparison/hz14_enqueue/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| hz14_enqueue | 4/1/enqueue | 21.38 / 21.87 | 920.72 / 928.05 | 930.22 |
| hz14_graph | 4/1/graph | 21.66 / 21.99 | 931.31 / 936.48 | 938.36 |
| hz15_enqueue | 4/1/enqueue | 21.94 / 22.19 | 923.32 / 936.70 | 937.27 |
| hz15_graph | 4/1/graph | 21.95 / 22.23 | 931.82 / 941.62 | 947.62 |

### 2026-11-04 · video_uvc_stability_20261104_v1

原始记录（本地归档：`outputs/video_uvc_stability_20261104_v1/board/looping_30min/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| looping_30min | 4/1/enqueue | 19.95 / 20.51 | 918.32 / 925.91 | 929.31 |

## 六、视频故障注入、诊断和失败记录


### 2026-11-01 · video_multi_20261101_v1

原始记录（本地归档：`outputs/video_multi_20261101_v1/board/diagnostic/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| diagnostic | 4/1/enqueue | — | — | — |

### 2026-11-01 · video_overlap_20261101_v1

原始记录（本地归档：`outputs/video_overlap_20261101_v1/board/diagnostic_overlap/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| diagnostic_overlap | 4/1/enqueue | — | — | — |

### 2026-11-01 · video_pinned_20261101_v1

原始记录（本地归档：`outputs/video_pinned_20261101_v1/board/diagnostic_direct_overlap/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| diagnostic_direct_overlap | 4/1/enqueue | — | — | — |

### 2026-11-01 · video_single_20261101_v1

原始记录（本地归档：`outputs/video_single_20261101_v1/board/diagnostic/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| diagnostic | 4/1/enqueue | — | — | — |

### 2026-11-02 · video_realtime_20261102_v1

原始记录（本地归档：`outputs/video_realtime_20261102_v1/board/stall_240ms/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| stall_240ms | 4/1/enqueue | 15.98 / 19.43 | — | 1072.14 |

### 2026-11-04 · video_h2d_overlap_20261104_v1

原始记录（本地归档：`outputs/video_h2d_overlap_20261104_v1/board/comparison/overlap/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| overlap | 4/2/graph | 22.01 / 22.27 | 1109.27 / 1115.52 | 1120.08 |
| overlap_trace | 4/2/graph | 18.47 / 21.72 | 1721.12 / 1731.87 | 1731.87 |

### 2026-11-04 · video_uvc_20261104_v1

原始记录（本地归档：`outputs/video_uvc_20261104_v1/board/normal_6s/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| normal_6s | 4/1/enqueue | 10.93 / 10.93 | — | — |
| stall_240ms | 4/1/enqueue | 16.25 / 19.40 | — | — |

### 2026-11-04 · video_uvc_recovery_20261104_v1

原始记录（本地归档：`outputs/video_uvc_recovery_20261104_v1/board/staggered_pause_12s/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| staggered_pause_12s | 4/1/enqueue | 14.44 / 19.43 | — | — |

### 2026-11-04 · video_uvc_trace_20261104_v1

原始记录（本地归档：`outputs/video_uvc_trace_20261104_v1/board/graph15_trace/launch.json`）

| 配置 | B/C/执行 | 功率平均/峰值 W | RSS平均/采样峰值 MiB | 全程HWM MiB |
| --- | --- | ---: | ---: | ---: |
| graph15_trace | 4/1/graph | 19.04 / 21.83 | 1543.05 / 1553.16 | 1555.35 |

## 范围补充与缺失项

- 首版INT8精度失败，其功率不代表最终采用模型。
- 10月25日第一轮容量记录存在原RAW跨时钟审计问题；资源保留为历史观察，后续layout轮已修正，不把旧容量当通过验收。
- 局部实验的reference/packed/control/fixed等名称仅在各自实验内有效。
- model.3/5窗口打包、model.5直接读取/稀疏和末轮m8/m2紧凑映射探索短测未给出正式功率/RSS结果，已逐版留空。
- V001只做素材与解码，未接模型，不作为INT8推理版本；其余视频launch记录全部纳入。
- V013首次overlap启动器退出1，保留在失败表；overlap_retry为正常退出的补跑。
- V012/V013带Nsight的诊断行包含工具影响，不能当普通性能或内存基准。
- 所有数值的JSON定位、GPU频率、资源窗口、退出状态和发送端RSS见[结构化明细](../results/resource-history-2026-11-05.json)。

复现本汇总：在项目根目录执行`python3 tools/summarize_resource_history.py`。脚本只读本地保留证据，输出本报告与结构化明细；独立Profile/NCU不混入版本功率表。

记录数：{"image_application": 4, "image_stability": 3, "local": 48, "local_screen_missing": 16, "model_b1_pure": 9, "model_full": 94, "model_full_diagnostic": 4, "video": 22, "video_diagnostic": 6, "video_failed": 2, "video_fault": 3}
