# outputs 空间审计（2026-10-29）

**后续规则已调整：用户明确不需要保留历史原始数据证据。以下为最初的只读空间审计；现行可删除数据范围以[实验记录索引与保留规则](experiment-records-and-retention-2026-10-29.md)为准。审计数字保留为当时记录。**

**结论：主要问题是相同张量、模型与报告重复落盘。不能按 `.bin` 后缀整批删除；建议先清可再生缓存，再对已完成、不可变的证据文件去重。此次只核查，未删除、链接、压缩或改写实验文件。**

主机扫描 206,392 个普通文件、1,159 个符号链接，普通文件分配空间约 95.82 GiB。开始时磁盘使用率94%、可用约12 GiB。不同扫描时刻有在进行的工程写入，因此总量取近似值。已排除最新 `modelopt_conv1_20261029_v1` 的去重候选，未操作Jetson。

## 可以优先处理的内容

| 内容 | 当前占用或可减少空间 | 建议 |
| --- | ---: | --- |
| pip下载缓存 | 1.97 GiB | 可清理：已安装环境继续保留，后续重装可能需要重新下载 |
| `__pycache__` 字节码 | 0.086 GiB | 可清理：本轮所有pyc均有对应源文件，未匹配已扫描封存路径 |
| 已SHA256核准的重复文件 | 最多 52.42 GiB | 保留逻辑路径和SHA，审查后做物理去重；不是全部可以直接删 |
| 其中：封存清单哈希匹配的重复子集 | 35.09 GiB | 可作为优先审查范围；不是上一行之外的额外空间 |

下载缓存目录：`/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_int8_20261023_v1/pipcache`。缓存总计 2.05 GiB，5113 个文件。未删除虚拟环境，虚拟环境本身约3.42 GiB，仍用于既有流程。

## 大文件分布与精确重复

| 类型 | 当前分配空间 GiB | SHA256相同副本可减少的上限 GiB | 封存匹配子集 GiB |
| --- | ---: | ---: | ---: |
| `.bin` | 51.31 | 40.01 | 28.98 |
| `.onnx` | 15.98 | 7.45 | 3.92 |
| `.npy` | 11.86 | 1.24 | 0.04 |
| `.ncu-rep` | 3.97 | 2.98 | 1.64 |
| `.engine` | 1.52 | 0.45 | 0.39 |

已完整SHA256读取 28,633 个候选文件（62.47 GiB），确认 3,785 组精确重复；无读取变化/哈希错误。筛选条件是相同长度、抽样匹配后再完整哈希，最小256 KiB；不能仅凭抽样或文件名去重。66份封存清单中覆盖的重复路径与实测SHA没有冲突。本轮不重跑全部实验完整性检查。

## `.bin` 实际有什么用

- `quality/.../raw.bin`：检测头原始输出，供重新计分、逐类AP与精度审计使用。已有工具 `trt_quality.py` 明确核对长度、SHA和metadata，删除会破坏复核。
- `input.bin`、`images.bin`、`a.bin`：固定输入或中间激活，用于同条件测速和邻域实验；删除会破坏loadInputs及资格预检。
- `reference/candidate/generated/real` 输出：原生与候选逐位/逐值正确性证据。只有相同内容的物理副本可以合并，不能把不同输出当作无用。
- `passes/pass.*/out.bin`：NCU每次application replay的结果核验。多个pass常相同，保留每次路径与记录即可，适合审查去重。

## 最大的几个重复例子

| 内容例子 | 副本数 | 可减少空间 GiB |
| --- | ---: | ---: |
| [outputs/modelopt_conv2_20261028_v1/stage_candidate/real_conv/a.bin](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv2_20261028_v1/stage_candidate/real_conv/a.bin) | 155 | 5.640 |
| [outputs/modelopt_input_mapping_20261028_v1/preparation_qualified/stage_local/correctness/quant_packed_real.bin](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_input_mapping_20261028_v1/preparation_qualified/stage_local/correctness/quant_packed_real.bin) | 89 | 4.297 |
| [outputs/modelopt_conv3_address_20261029_v1/plugin_v1/outputs/real_candidate.bin](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv3_address_20261029_v1/plugin_v1/outputs/real_candidate.bin) | 184 | 3.351 |
| [outputs/modelopt_conv2_20261028_v1/stage_candidate/generated_conv/a.bin](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv2_20261028_v1/stage_candidate/generated_conv/a.bin) | 50 | 1.795 |
| [outputs/modelopt_tactics_20261025_v1/counter_retry_20261026_v1/pulled/measurement/ncu/map_builder_l5/report.ncu-rep](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_tactics_20261025_v1/counter_retry_20261026_v1/pulled/measurement/ncu/map_builder_l5/report.ncu-rep) | 6 | 1.653 |
| [outputs/modelopt_conv2_20261028_v1/stage_diagnostics/correctness_v2/real_candidate.bin](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_conv2_20261028_v1/stage_diagnostics/correctness_v2/real_candidate.bin) | 140 | 1.273 |
| [outputs/modelopt_tactics_20261025_v1/counter_retry_20261026_v1/pulled/measurement/ncu/map_control_l3/report.ncu-rep](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_tactics_20261025_v1/counter_retry_20261026_v1/pulled/measurement/ncu/map_control_l3/report.ncu-rep) | 5 | 1.269 |
| [outputs/modelopt_input_mapping_20261028_v1/preparation_qualified/stage_local/real_neighborhood/images.bin](/home/zls/workspace/Jetson-VisDrone/outputs/modelopt_input_mapping_20261028_v1/preparation_qualified/stage_local/real_neighborhood/images.bin) | 68 | 1.227 |

所有重复组的完整路径、SHA和封存匹配路径，以及可再生缓存逐文件清单，见[机器可读清单](../results/outputs-storage-audit-2026-10-29.json)。

## 执行边界与后续建议

1. 先清下载缓存和有源文件的Python字节码，预计释放约2.05 GiB。
2. 对已经完成、承诺不再覆盖写的重复证据，先按封存子集逐组复核，再采用保留原路径的去重；不要删除整个 `pulled/`、`stage_*/` 或失败目录。
3. 硬链接会共享后续写入。需要独立修改的stage、Timing Cache、正在进行的工作不直接做硬链接；新候选始终写新文件。去重执行必须先复核SHA/路径/同一文件系统，并在替换后核对封存哈希。
4. 52.42 GiB是所有已确认重复物理副本的上限，不代表当前全部满足去重执行资格；35.09 GiB封存子集也要确认不可变与当前用途。二者不相加。
5. 保留唯一模型/Engine/Plugin、唯一原始测量与失败证据。若以后要归档移出当前工作盘，应先定义恢复路径和离线核验方式，不能让现有脚本静默失效。

本报告不授权删除，不更改现有封存清单或历史实验结果。
