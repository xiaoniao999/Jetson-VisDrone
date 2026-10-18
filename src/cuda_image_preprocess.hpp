#pragma once

#include "yolo_postprocess.hpp"
#include <cuda_runtime_api.h>
#include <opencv2/core/mat.hpp>

#include <cstddef>
#include <memory>

namespace vision {

struct CudaPreprocessTiming {
    double upload_ms;
    double kernel_ms;
};

// Serial image preprocessing on the executor's stream. Source staging, device
// storage and timing events are allocated once, up to capacity_bytes of BGR8.
// The supplied stream must outlive this object until its submitted work finishes.
class CudaImagePreprocessor {
public:
    explicit CudaImagePreprocessor(std::size_t capacity_bytes);
    ~CudaImagePreprocessor();
    CudaImagePreprocessor(const CudaImagePreprocessor&) = delete;
    CudaImagePreprocessor& operator=(const CudaImagePreprocessor&) = delete;
    CudaImagePreprocessor(CudaImagePreprocessor&&) = delete;
    CudaImagePreprocessor& operator=(CudaImagePreprocessor&&) = delete;

    // Copies rows into owned pinned storage, including non-contiguous cv::Mat.
    // Rejects reuse while the previous kernel is still running.
    void prepare(const cv::Mat& image, const LetterboxGeometry& geometry);

    // Upload BGR8 and write RGB NCHW FP32 [1,3,640,640] directly to destination.
    // Never stores the caller's destination pointer. The caller synchronizes.
    void enqueue(float* destination, std::size_t input_count, cudaStream_t stream);

    // Only query after the caller has synchronized the supplied stream.
    CudaPreprocessTiming timing() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace vision
