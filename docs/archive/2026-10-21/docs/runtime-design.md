# Runtime 设计与资源所有权

## 当前实现

- `TensorRTExecutor`：一个设备 0、一个 runtime/engine/context、一个 stream、若干计时事件、一个 BufferPool lease。
- 验证一输入 `images` / 一输出 `output0`，固定 shape、device、linear FP32 I/O。通用 Executor 不解释类别；图片入口额外检查 VisDrone 张量契约。
- `prepareInput()` 将调用者输入复制到拥有的 host 缓冲；`run()` 执行 H2D → enqueueV3 → D2H → 同步。
- `runWithCudaInput()` 让受约束的 writer 在同一 stream 产生 device 输入，随后推理与输出回传。当前 CUDA 预处理的输入是 CPU BGR 图，数据路径包含原图上传。
- 输出访问只能发生在成功完成后；下一次准备/运行会使上次输出失效。GPU 请求异常后 Executor 标为不可复用。

## 生命周期约束

资源销毁前先等待 GPU 工作完成，再依次释放 context、lease、缓冲、事件/stream、engine/runtime/logger。成员声明顺序承担这一销毁依赖，修改时需保持资源生命周期约束。

一个 Executor 是**阻塞、串行、非线程安全**的。`detect_images` 只构建一次 Executor，跨预热和请求复用。多路首版采用单推理 worker 串行调用；并发多 context 需要单独管理资源与同步。

主机测试覆盖 pinned/pageable 模式、纯几何与 CUDA 像素数学、异常回收和模拟 SDK 工作流。模拟 SDK 与生产构建隔离，TensorRT 和 CUDA 执行由板端测试覆盖。

## 计时边界

CPU request：读取/解码、预处理、准备 host 缓冲、传输与推理等待、CPU 后处理。CUDA request 另外提供原图上传、kernel、输入阶段 CUDA event 计时。CUDA event 与 CPU wall time 分别统计，分析时按各自覆盖的区间比较。

`--benchmark` 关闭逐请求写 PNG/JSON/张量和逐请求日志；全部请求后统一导出计时。实际吞吐用测量循环总时间算，包含循环记账，不等于 `1000 / 推理均值`。预热与模型加载不纳入稳态循环；冷启动单独报告。
