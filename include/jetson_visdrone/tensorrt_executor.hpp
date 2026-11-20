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

// Fixed-size cacheable pinned host input; allocated once, movable, no device
// allocation. The caller owns it and must not write/move/destroy it during a
// runWithPinnedInput call. Keep separate buffers for concurrent CPU production.
class PinnedInputBuffer {
  public:
    explicit PinnedInputBuffer(std::size_t count, bool mapped = false);
    ~PinnedInputBuffer();
    PinnedInputBuffer(PinnedInputBuffer &&) noexcept;
    PinnedInputBuffer &operator=(PinnedInputBuffer &&) noexcept;
    PinnedInputBuffer(const PinnedInputBuffer &) = delete;
    PinnedInputBuffer &operator=(const PinnedInputBuffer &) = delete;
    float *data() noexcept;
    const float *data() const noexcept;
    std::size_t size() const noexcept;
    // Non-null only for mapped allocations; CPU and GPU refer to the same bytes.
    float *deviceData() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One fixed-shape FP32 input "images" and output "output0", on CUDA device 0.
// Defaults to one context and compute stream. Optional input slots add a second
// context and copy stream; inference requests remain serial and blocking.
class TensorRTExecutor {
  public:
    // external_input_only omits owned host input; prepareInput/run are then
    // unavailable. Borrowed pinned/CUDA input paths and output storage remain.
    explicit TensorRTExecutor(const std::string &engine_path,
                              HostMemoryMode mode = HostMemoryMode::Pageable,
                              bool external_input_only = false);
    ~TensorRTExecutor();
    TensorRTExecutor(const TensorRTExecutor &) = delete;
    TensorRTExecutor &operator=(const TensorRTExecutor &) = delete;
    TensorRTExecutor(TensorRTExecutor &&) = delete;
    TensorRTExecutor &operator=(TensorRTExecutor &&) = delete;

    std::size_t inputCount() const noexcept;
    std::size_t outputCount() const noexcept;

    // Fixed logical dimensions, without exposing TensorRT SDK types.
    const std::vector<std::int64_t> &inputShape() const noexcept;
    const std::vector<std::int64_t> &outputShape() const noexcept;

    // Copies CPU input into owned storage, outside run()'s measured interval.
    // The caller may release/change its input after this returns.
    void prepareInput(const float *values, std::size_t count);

    // H2D -> inference (enqueue or captured graph) -> D2H -> synchronization.
    // Repeated calls reuse the prepared input; no allocation in the request.
    InferenceTiming run();

    // Borrow a pinned input directly for H2D, avoiding prepareInput's CPU copy.
    // Blocking until GPU work completes; on failure synchronize before throwing
    // so the borrowed allocation can safely be released. Invalidates previously
    // prepared input; prepareInput is required before returning to run().
    InferenceTiming runWithPinnedInput(const PinnedInputBuffer &input);

    // Capture inference only after a successful warmup request. Device tensors
    // and context stay fixed; H2D/D2H remain outside the graph, so callers may
    // alternate pinned host inputs. Call before starting producer threads.
    // Failure is reported, never silently replaced with ordinary enqueue.
    void enableCudaGraph();
    bool cudaGraphEnabled() const noexcept;

    // Optional two fixed-address inputs, with one context/Graph per input.
    // Both share this Engine and output allocation; inference remains serial.
    // Enable after warmup/optional Graph capture, before starting worker threads.
    void enableInputSlots();

    // Bind two borrowed mapped allocations before any Graph is captured. Each
    // context keeps one fixed address. Inputs must remain alive and immutable
    // during their blocking runUploadedInput(), including exception cleanup.
    // uploadInput() then publishes the generation without copying any bytes.
    void enableMappedInputSlots(const PinnedInputBuffer &first, const PinnedInputBuffer &second,
                                bool graph);

    // One preparation thread may upload a free slot while the GPU worker runs
    // the OTHER slot. Its host input and slot lease must remain alive/immutable
    // until waitInputUpload() or runUploadedInput() completes. Generation IDs
    // prevent accidentally executing an old batch after a slot is recycled.
    void uploadInput(unsigned slot, const PinnedInputBuffer &input, std::uint64_t generation);
    void waitInputUpload(unsigned slot);
    void drainInputUploads() noexcept; // Cleanup before pending host inputs are destroyed.
    InferenceTiming runUploadedInput(unsigned slot, std::uint64_t generation);

    // Calls the writer once to queue input production on the owned stream,
    // then inference and D2H. Blocks until all submitted work completes.
    // A valid request discards prepared CPU input; prepareInput() is required
    // before returning to run(). Failures poison this Executor and perform
    // best-effort stream synchronization before propagating the exception.
    DeviceInferenceTiming runWithCudaInput(const CudaInputWriter &writer);

    // Diagnostic D2H copy of the actual device input, outside request timing.
    // Requires a healthy Executor with a completed output. Blocks until copied.
    void copyDeviceInputToHost(float *destination, std::size_t count);

    // Valid after a successful request, until next prepareInput/run/runWithPinnedInput/
    // runWithCudaInput/destruction.
    const float *output() const;

  private:
    void configureInputSlots(const PinnedInputBuffer *first, const PinnedInputBuffer *second);
    InferenceTiming runCpuInput(const float *input);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace jetson_visdrone
