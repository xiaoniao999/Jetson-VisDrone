#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace jetson_visdrone::detail {

inline void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

}  // namespace jetson_visdrone::detail
