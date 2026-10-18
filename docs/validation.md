# 验证记录

## 主机检查（2026-10-18）

| 检查 | 结果 |
| --- | --- |
| best.pt SHA256 | 与固定版本的发布者清单一致；Detect head 为 11 类，含 others |
| ONNX 导出与元数据契约 | 通过；FP32 `images [1,3,640,640]` → `output0 [1,15,8400]` |
| DET-val 四图参照 | ONNX CPU 检测数：99 / 95 / 12 / 0 |
| C++ 几何/后处理 vs ONNX + Ultralytics NMS | 四图通过 |
| 无 SDK 的 CMake/CTest、Runtime/工作流模拟、数据契约及 Git 工具沙盒测试 | 通过 |
| CUDA 纯像素数学 vs OpenCV | 54 个合成用例在一个灰度级容差内 |
| CUDA 像素数学 + ONNX | 未通过：wide_odd 检测数为 96，参照为 95 |
| Jetson 编译、推理与性能 | 待验证 |
| 资产完整性 | VID-train 下载未完成，保留 `.part` 文件 |

主机检查覆盖模型导出、CPU 推理、后处理和工作流；CUDA 编译与实际 GPU 执行由板端验收覆盖。

## CUDA 一致性问题

`wide_odd` 用例中，CUDA 像素数学模拟生成的输入与 CPU 参照相差不超过一个灰度级，但后续 ONNX 推理的检测数量由 95 变为 96，未满足检测数量一致的验收条件。

后续工作是定位插值和检测输出差异，在现有容差下完成主机回归，再进行 Jetson CPU/CUDA 对照。

## 记录位置与覆盖范围

本地生成物位于 `models/`、`outputs/image_inputs/`、`outputs/restart_checks/` 和 `outputs/asset_inventory.json`，由 Git 忽略规则管理。

四图 bundle 用于预处理与部署回归，包含一张场景图、横竖尺寸派生图和空白图。完整精度评测与视频容量测试按 [技术路线](technical-roadmap.md) 分别开展。
