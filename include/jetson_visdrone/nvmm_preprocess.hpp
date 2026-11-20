#pragma once

#include "jetson_visdrone/video_decoder.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace jetson_visdrone {

struct NvmmPreparationTiming {
    // VIC is measured on the host around synchronous transform calls. pack_ms
    // sums per-slot CUDA-event spans; neither field is pure hardware occupancy.
    double vic_ms = 0;
    double pack_ms = 0;
    double wall_ms = 0;
};

// One prepared-batch slot. Owns four small RGBA surfaces, a device FP32 tensor,
// a preparation stream and a ready event. Use two instances for the existing
// producer/consumer double buffer; do not call methods concurrently on one slot.
//
// The decoder's original NVMM surface survives until prepare() completes. Only
// selected frames are converted; 720p images become 640x360 inside a 640x640
// tensor with 114 padding, RGB NCHW order and the existing byte/255 FP32 lookup.
class NvmmBatchPreprocessor {
public:
    static constexpr std::size_t input_count = 4 * 3 * 640 * 640;
    static constexpr std::size_t rgba_bytes_per_slot = 640 * 360 * 4;

    NvmmBatchPreprocessor();
    ~NvmmBatchPreprocessor();
    NvmmBatchPreprocessor(NvmmBatchPreprocessor&&) noexcept;
    NvmmBatchPreprocessor& operator=(NvmmBatchPreprocessor&&) noexcept;
    NvmmBatchPreprocessor(const NvmmBatchPreprocessor&) = delete;
    NvmmBatchPreprocessor& operator=(const NvmmBatchPreprocessor&) = delete;

    // Completes work on this private stream before returning. Other streams,
    // including the previous batch's inference, remain able to execute.
    NvmmPreparationTiming prepare(const std::array<const DecodedVideoFrame*, 4>& frames,
                                 unsigned valid_mask);

    // Bits identify slots that became expired after preparation and must be
    // replaced by gray before inference. This refreshes the same ready event.
    void patchGray(unsigned mask);

    // Queue ready-event wait + D2D into the Executor's fixed input on its stream.
    // This intentionally keeps one context/Graph and does not claim no copies:
    // the old 18.75 MiB host upload is replaced by one explicit device copy.
    // The slot must remain alive until the blocking Executor request returns.
    void copyTo(float* destination, std::size_t count, void* cuda_stream) const;

    // Diagnostic readbacks only; production video never downloads these images
    // or tensors. RGBA is tightly packed without the tensor's letterbox border.
    void copyToHost(float* destination, std::size_t count) const;
    void copyRgbaToHost(unsigned slot, std::uint8_t* destination, std::size_t bytes) const;

    std::size_t ownedDeviceTensorBytes() const noexcept;
    std::size_t rgbaSurfaceBytes() const noexcept;
    std::uint64_t deviceCopyBytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace jetson_visdrone
