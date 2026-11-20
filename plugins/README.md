# 最终模型与后续候选的 CUDA 插件源码

本目录保存 22 个逐字节复制的源码文件，覆盖当前选用模型的 13 个运行库，以及 model.14、attention 两次后续优化新增的 2 个运行库。源码、原始运行库和三份 Engine 的 SHA-256 均在整理时核对；没有重新编译模型或运行 GPU 实验。

## 模型继承关系

| 构建参数 | 模型身份 | 原始运行库数 | 记录中的状态 |
| --- | --- | ---: | --- |
| `selected` | `m8_m2unary_l5`，Engine `7b2058c2…` | 13 | 全局索引中当前选用模型 |
| `m14` | Engine `e8d355f8…` | 14 | 在 selected 基础上增加 resize/concat 融合，已验证候选 |
| `attention` | Engine `007c6b71…` | 15 | 在 m14 基础上增加 transpose/QDQ 融合，已验证候选，V019 使用 |

保留 attention 源码不改变全局选用索引。三个模型的完整身份、库加载顺序和原始二进制哈希见 [manifest.json](manifest.json)。不同实验记录的 FPS 不应直接作为同轮配对比较。

## 源码与依赖

每个子目录对应一个插件库。`native_gate.cuh` 是残差插件的激活与舍入实现，须与同目录 `residual_pack.cu` 一起保留。`m4_linear96/residual96.cu` 是设备内核，`plugin_v3.cpp` 是 TensorRT 封装，按原流程分两步编译。

selected 的 13 库中，9 个由其 Engine 直接引用；另外 4 个随原加载组合保留。映射中的 `directly_referenced_by_selected_engine` 仅针对 selected，不能据此删减后续候选的加载组合。attention 的完整 15 库已验证与原 candidate bundle 一致。

manifest 的 `source_files.path` 均相对本目录，可在任意克隆路径校验。`provenance`、`historical_path` 和 `source_record` 是历史来源标识；这些本机实验文件不参与构建，也不要求上传到 GitHub。

## 编译插件

需要目标平台的 CUDA 编译器、TensorRT 开发头文件及 `libnvinfer` / `libnvinfer_plugin`。历史目标为 Jetson aarch64 / `sm_87`。脚本要求显式选择目标架构和 TensorRT 路径，首先验证全部源码哈希，再按记录的库顺序构建。以下先预览命令：

```bash
bash plugins/build.sh \
  --variant selected \
  --cuda-arch sm_87 \
  --nvcc /usr/local/cuda/bin/nvcc \
  --trt-include /usr/include/aarch64-linux-gnu \
  --trt-lib /usr/lib/aarch64-linux-gnu \
  --output build-plugins/selected \
  --dry-run
```

在对应 Jetson 环境中去掉 `--dry-run` 即编译；改为 `--variant attention` 可构建 15 库。输出目录必须尚不存在，避免覆盖已验证的二进制。成功后生成 `commands.json`、`build-result.json` 和按原加载顺序排列的 `LD_PRELOAD.txt`。

历史命令的关键数值参数已保留：前六个插件使用 `--fmad=false`，残差与后续融合插件使用原 `-O3` / `-lineinfo` 参数，M4 设备代码为 `-O3`、封装链接为 `-O2`。命令来源与哈希记在各库的 `build_recipe` 中。

## 构建范围与限制

构建脚本只生成 `.so`，不生成 ONNX / Engine，不运行推理，不连接远程设备。模型权重、图改写结果和正式 Engine 仍是独立资产；仅凭本目录无法从零恢复全部模型构建流程。

manifest 中二进制哈希标识原始已验证模型包。编译器、CUDA、TensorRT 版本或目标架构变化后，新 `.so` 不承诺具有相同哈希、数值或性能。新编译产物必须另做加载、精度和性能验证，不能继承历史实验结论。本次整理只完成源码一致性与命令预览检查，没有声称完成板端编译验证。
