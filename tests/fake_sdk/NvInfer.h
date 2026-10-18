#pragma once

#include "cuda_runtime.h"
#include <cstdint>
#include <limits>

namespace nvinfer1 {

enum class DataType { kFLOAT, kHALF };
enum class TensorIOMode { kINPUT, kOUTPUT };
enum class TensorLocation { kDEVICE, kHOST };
enum class TensorFormat { kLINEAR, kCHW4 };
struct Dims { int nbDims; std::int64_t d[8]; };

class ILogger {
public:
    enum class Severity { kINTERNAL_ERROR, kERROR, kWARNING, kINFO, kVERBOSE };
    virtual ~ILogger() = default;
    virtual void log(Severity, const char*) noexcept = 0;
};

class IExecutionContext {
public:
    IExecutionContext() { ++fake_sdk::state.contexts; }
    virtual ~IExecutionContext() {
        if (fake_sdk::hasPending()) fake_sdk::state.lifetime_violation = true;
        --fake_sdk::state.contexts;
    }
    Dims getTensorShape(const char* name) const {
        using fake_sdk::Model;
        if (fake_sdk::state.model == Model::Dynamic) return {2, {1, -1}};
        if (fake_sdk::state.model == Model::Overflow) {
            const auto size = std::numeric_limits<std::int64_t>::max();
            return {2, {size, size}};
        }
        return {2, {1, std::strcmp(name, "images") == 0 ? 4 : 3}};
    }
    bool setTensorAddress(const char* name, void* pointer) {
        if (fake_sdk::state.model == fake_sdk::Model::BindFailure) return false;
        if (std::strcmp(name, "images") == 0) input_ = static_cast<float*>(pointer);
        else output_ = static_cast<float*>(pointer);
        return true;
    }
    bool enqueueV3(cudaStream_t stream) {
        if (fake_sdk::state.fail_enqueue || !input_ || !output_) return false;
        const auto* input = input_;
        auto* output = output_;
        stream->pending.push_back([input, output] {
            for (int i = 0; i < 3; ++i) output[i] = input[i] * 2.0f + 1.0f;
            fake_sdk::state.clock_ms += 1.0f;
        });
        return true;
    }
private:
    float* input_ = nullptr;
    float* output_ = nullptr;
};

class ICudaEngine {
public:
    ICudaEngine() { ++fake_sdk::state.engines; }
    virtual ~ICudaEngine() {
        if (fake_sdk::state.contexts != 0) fake_sdk::state.lifetime_violation = true;
        --fake_sdk::state.engines;
    }
    int getNbIOTensors() const { return 2; }
    const char* getIOTensorName(int index) const {
        if (fake_sdk::state.model == fake_sdk::Model::WrongNames) return "unknown";
        return index == 0 ? "images" : "output0";
    }
    TensorIOMode getTensorIOMode(const char* name) const {
        return std::strcmp(name, "images") == 0 ? TensorIOMode::kINPUT : TensorIOMode::kOUTPUT;
    }
    DataType getTensorDataType(const char*) const {
        return fake_sdk::state.model == fake_sdk::Model::WrongType ? DataType::kHALF : DataType::kFLOAT;
    }
    TensorLocation getTensorLocation(const char*) const {
        return fake_sdk::state.model == fake_sdk::Model::WrongLocation ? TensorLocation::kHOST
                                                                     : TensorLocation::kDEVICE;
    }
    TensorFormat getTensorFormat(const char*) const {
        return fake_sdk::state.model == fake_sdk::Model::WrongFormat ? TensorFormat::kCHW4
                                                                   : TensorFormat::kLINEAR;
    }
    IExecutionContext* createExecutionContext() {
        return fake_sdk::state.model == fake_sdk::Model::ContextFailure ? nullptr : new IExecutionContext;
    }
};

class IRuntime {
public:
    IRuntime() { ++fake_sdk::state.runtimes; }
    virtual ~IRuntime() {
        if (fake_sdk::state.engines != 0) fake_sdk::state.lifetime_violation = true;
        --fake_sdk::state.runtimes;
    }
    ICudaEngine* deserializeCudaEngine(const void*, std::size_t) {
        return fake_sdk::state.model == fake_sdk::Model::EngineFailure ? nullptr : new ICudaEngine;
    }
};

inline IRuntime* createInferRuntime(ILogger&) {
    return fake_sdk::state.model == fake_sdk::Model::RuntimeFailure ? nullptr : new IRuntime;
}
}  // namespace nvinfer1
