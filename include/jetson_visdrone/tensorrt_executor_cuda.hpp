#pragma once

#include "jetson_visdrone/tensorrt_executor.hpp"
#include <cuda_runtime.h>

#include <functional>

namespace jetson_visdrone {

// The Executor owns destination and stream. submit must queue every upload and
// kernel on the supplied stream and write exactly count FP32 input values.
// Do not retain destination, use another stream, rebind tensors or recursively
// call the Executor. A producer may borrow the stream only for completion and
// cleanup while its owning Executor remains alive. Producer staging must remain
// alive until runWithCudaInput returns or throws. An error triggers best-effort
// synchronization; a fatal CUDA failure cannot guarantee normal completion.
struct CudaInputWriter {
    std::function<void(float* destination, std::size_t count, cudaStream_t stream)> submit;
};

}  // namespace jetson_visdrone
