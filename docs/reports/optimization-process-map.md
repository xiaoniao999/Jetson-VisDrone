# YOLO26x 模型优化路线图

这张图记录从单图 FP32 基线到首层空间相位重排、model.4 布局分析的 34 步实验。每行依次给出问题、测量指标、判断、改动和结果。双执行上下文用于早期容量探索，后续以一个执行上下文为主，并保留双上下文对照。

[交互图（下载后用浏览器打开）](optimization-map/viewer.html) · [查看 SVG](optimization-map/optimization-process.svg) · [查看 PNG](optimization-map/optimization-process.png) · [34 步实验与数据来源](optimization-map/data.json)

图中每个吞吐或耗时变化只与该次实验的参照比较。红色标出实测未达标的版本，紫色标出估算收益不足并在实际实现前停止的方案。后续局部候选的晋级门槛为完整邻域耗时改善至少 5%，较早的实验使用各自的验收条件。

路线图止于首层方案 `s2d_l5` 和 model.4 的初步取证。后续 model.4、model.16、model.2、model.6/13 与 attention 的整网吞吐及视频交付数据见[性能对照](../performance-optimization.md)。
