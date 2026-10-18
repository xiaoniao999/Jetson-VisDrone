#pragma once

#include "jetson_visdrone/buffer_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace jetson_visdrone {

struct InferenceTiming {
    double h2d_ms;
    double inference_ms;
    double d2h_ms;
    double wall_ms;
};

// Defined in tensorrt_executor_cuda.hpp; CPU callers need no CUDA SDK types.
struct CudaInputWriter;

struct DeviceInferenceTiming {
    double input_stage_ms;
    double inference_ms;
    double d2h_ms;
    double wall_ms;
};

// One fixed-shape FP32 input "images" and output "output0", on CUDA device 0.
// Owns one context, stream, event set and pool lease. Serial, blocking requests.
class TensorRTExecutor {
public:
    explicit TensorRTExecutor(const std::string& engine_path,
                              HostMemoryMode mode = HostMemoryMode::Pageable);
    ~TensorRTExecutor();
    TensorRTExecutor(const TensorRTExecutor&) = delete;
    TensorRTExecutor& operator=(const TensorRTExecutor&) = delete;
    TensorRTExecutor(TensorRTExecutor&&) = delete;
    TensorRTExecutor& operator=(TensorRTExecutor&&) = delete;

    std::size_t inputCount() const noexcept;
    std::size_t outputCount() const noexcept;

    // Fixed logical dimensions, without exposing TensorRT SDK types.
    const std::vector<std::int64_t>& inputShape() const noexcept;
    const std::vector<std::int64_t>& outputShape() const noexcept;

    // Copies CPU input into owned storage, outside run()'s measured interval.
    // The caller may release/change its input after this returns.
    void prepareInput(const float* values, std::size_t count);

    // H2D -> enqueueV3 -> D2H -> synchronization, using existing allocations.
    // Repeated calls reuse the prepared input; no allocation in the request.
    InferenceTiming run();

    // Calls the writer once to queue input production on the owned stream,
    // then inference and D2H. Blocks until all submitted work completes.
    // A valid request discards prepared CPU input; prepareInput() is required
    // before returning to run(). Failures poison this Executor and perform
    // best-effort stream synchronization before propagating the exception.
    DeviceInferenceTiming runWithCudaInput(const CudaInputWriter& writer);

    // Diagnostic D2H copy of the actual device input, outside request timing.
    // Requires a healthy Executor with a completed output. Blocks until copied.
    void copyDeviceInputToHost(float* destination, std::size_t count);

    // Valid after a successful request, until next prepareInput/run/
    // runWithCudaInput/destruction.
    const float* output() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace jetson_visdrone
