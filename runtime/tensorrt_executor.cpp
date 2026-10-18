#include "jetson_visdrone/tensorrt_executor.hpp"
#include "jetson_visdrone/tensorrt_executor_cuda.hpp"
#include "cuda_check.hpp"

#include <NvInfer.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace jetson_visdrone {
namespace {

constexpr char kInputName[] = "images";
constexpr char kOutputName[] = "output0";

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "TensorRT: " << message << '\n';
        }
    }
};

std::vector<char> readEngine(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open engine: " + path);
    const auto size = file.tellg();
    if (size <= 0) throw std::runtime_error("Engine is empty: " + path);
    std::vector<char> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Cannot read engine: " + path);
    }
    return bytes;
}

std::size_t elementCount(const nvinfer1::Dims& shape) {
    if (shape.nbDims < 0) throw std::runtime_error("Engine tensor shape is invalid");
    std::size_t count = 1;
    for (int i = 0; i < shape.nbDims; ++i) {
        if (shape.d[i] <= 0) {
            throw std::runtime_error("Engine has an unresolved tensor shape");
        }
        const auto dimension = static_cast<std::size_t>(shape.d[i]);
        if (dimension > std::numeric_limits<std::size_t>::max() / count) {
            throw std::runtime_error("Engine tensor element count overflows");
        }
        count *= dimension;
    }
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::runtime_error("Engine tensor byte count overflows");
    }
    return count;
}

void validateIO(const nvinfer1::ICudaEngine& engine) {
    if (engine.getNbIOTensors() != 2) {
        throw std::runtime_error("Expected one FP32 input and one FP32 output");
    }
    bool found_input = false;
    bool found_output = false;
    for (int i = 0; i < engine.getNbIOTensors(); ++i) {
        const char* name = engine.getIOTensorName(i);
        if (!name) throw std::runtime_error("Engine tensor name is invalid");
        if (std::strcmp(name, kInputName) == 0 &&
            engine.getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
            found_input = true;
        } else if (std::strcmp(name, kOutputName) == 0 &&
                   engine.getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT) {
            found_output = true;
        } else {
            throw std::runtime_error("Expected input images and output output0");
        }
        if (engine.getTensorDataType(name) != nvinfer1::DataType::kFLOAT ||
            engine.getTensorLocation(name) != nvinfer1::TensorLocation::kDEVICE ||
            engine.getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR) {
            throw std::runtime_error("Expected linear FP32 device tensors");
        }
    }
    if (!found_input || !found_output) {
        throw std::runtime_error("Expected input images and output output0");
    }
}

struct CudaExecutionResources {
    CudaExecutionResources() = default;
    CudaExecutionResources(const CudaExecutionResources&) = delete;
    CudaExecutionResources& operator=(const CudaExecutionResources&) = delete;

    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t after_input = nullptr;
    cudaEvent_t after_inference = nullptr;
    cudaEvent_t after_output = nullptr;

    ~CudaExecutionResources() {
        if (after_output) cudaEventDestroy(after_output);
        if (after_inference) cudaEventDestroy(after_inference);
        if (after_input) cudaEventDestroy(after_input);
        if (start) cudaEventDestroy(start);
        if (stream) cudaStreamDestroy(stream);
    }
};

struct StreamCompletionGuard {
    CudaExecutionResources& cuda;

    ~StreamCompletionGuard() {
        // Runs before context/buffers are destroyed, even if Impl construction
        // failed. Keep the stream alive while TensorRT releases its context.
        if (cuda.stream) cudaStreamSynchronize(cuda.stream);
    }
};

}  // namespace

struct TensorRTExecutor::Impl {
    // Reverse destruction: wait -> context -> lease -> buffers -> events/stream
    // -> engine -> runtime -> logger. Do not reorder these ownership members.
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    CudaExecutionResources cuda;
    std::unique_ptr<BufferPool> pool;
    BufferPool::Lease buffers;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    StreamCompletionGuard completion{cuda};
    std::size_t input_count = 0;
    std::size_t output_count = 0;
    std::vector<std::int64_t> input_shape;
    std::vector<std::int64_t> output_shape;
    bool prepared = false;
    bool output_ready = false;
    bool failed = false;

    Impl(const std::string& path, HostMemoryMode mode) {
        detail::checkCuda(cudaSetDevice(0), "cudaSetDevice");
        auto bytes = readEngine(path);
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime) throw std::runtime_error("Cannot create TensorRT runtime");
        engine.reset(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (!engine) throw std::runtime_error("Cannot load TensorRT engine");
        validateIO(*engine);
        context.reset(engine->createExecutionContext());
        if (!context) throw std::runtime_error("Cannot create execution context");
        const auto input_dims = context->getTensorShape(kInputName);
        const auto output_dims = context->getTensorShape(kOutputName);
        input_count = elementCount(input_dims);
        output_count = elementCount(output_dims);
        input_shape.assign(input_dims.d, input_dims.d + input_dims.nbDims);
        output_shape.assign(output_dims.d, output_dims.d + output_dims.nbDims);
        pool = std::make_unique<BufferPool>(input_count, output_count, mode);
        buffers = pool->acquire();

        detail::checkCuda(cudaStreamCreate(&cuda.stream), "cudaStreamCreate");
        detail::checkCuda(cudaEventCreate(&cuda.start), "cudaEventCreate start");
        detail::checkCuda(cudaEventCreate(&cuda.after_input), "cudaEventCreate after input");
        detail::checkCuda(cudaEventCreate(&cuda.after_inference), "cudaEventCreate after inference");
        detail::checkCuda(cudaEventCreate(&cuda.after_output), "cudaEventCreate after output");
        if (!context->setTensorAddress(kInputName, buffers.deviceInput()) ||
            !context->setTensorAddress(kOutputName, buffers.deviceOutput())) {
            throw std::runtime_error("Cannot bind engine tensors");
        }
    }

    void requireHealthy() const {
        if (failed) throw std::logic_error("Executor cannot be reused after a failed GPU request");
    }
};

TensorRTExecutor::TensorRTExecutor(const std::string& engine_path, HostMemoryMode mode)
    : impl_(std::make_unique<Impl>(engine_path, mode)) {}

TensorRTExecutor::~TensorRTExecutor() = default;

std::size_t TensorRTExecutor::inputCount() const noexcept { return impl_->input_count; }
std::size_t TensorRTExecutor::outputCount() const noexcept { return impl_->output_count; }
const std::vector<std::int64_t>& TensorRTExecutor::inputShape() const noexcept {
    return impl_->input_shape;
}
const std::vector<std::int64_t>& TensorRTExecutor::outputShape() const noexcept {
    return impl_->output_shape;
}

void TensorRTExecutor::prepareInput(const float* values, std::size_t count) {
    impl_->requireHealthy();
    if (!values || count != impl_->input_count) {
        throw std::invalid_argument("Input count does not match engine shape");
    }
    std::memcpy(impl_->buffers.hostInput(), values, count * sizeof(float));
    impl_->prepared = true;
    impl_->output_ready = false;
}

InferenceTiming TensorRTExecutor::run() {
    impl_->requireHealthy();
    if (!impl_->prepared) throw std::logic_error("Prepare input before running inference");
    impl_->output_ready = false;
    auto& cuda = impl_->cuda;
    try {
        const auto wall_start = std::chrono::steady_clock::now();
        detail::checkCuda(cudaEventRecord(cuda.start, cuda.stream), "cudaEventRecord start");
        detail::checkCuda(cudaMemcpyAsync(impl_->buffers.deviceInput(), impl_->buffers.hostInput(),
                                         impl_->input_count * sizeof(float), cudaMemcpyHostToDevice,
                                         cuda.stream), "cudaMemcpyAsync input");
        detail::checkCuda(cudaEventRecord(cuda.after_input, cuda.stream), "cudaEventRecord after input");
        if (!impl_->context->enqueueV3(cuda.stream)) {
            throw std::runtime_error("TensorRT inference failed");
        }
        detail::checkCuda(cudaEventRecord(cuda.after_inference, cuda.stream), "cudaEventRecord after inference");
        detail::checkCuda(cudaMemcpyAsync(impl_->buffers.hostOutput(), impl_->buffers.deviceOutput(),
                                         impl_->output_count * sizeof(float), cudaMemcpyDeviceToHost,
                                         cuda.stream), "cudaMemcpyAsync output");
        detail::checkCuda(cudaEventRecord(cuda.after_output, cuda.stream), "cudaEventRecord after output");
        detail::checkCuda(cudaStreamSynchronize(cuda.stream), "cudaStreamSynchronize");
        const auto wall_end = std::chrono::steady_clock::now();

        float h2d_ms = 0.0f;
        float inference_ms = 0.0f;
        float d2h_ms = 0.0f;
        detail::checkCuda(cudaEventElapsedTime(&h2d_ms, cuda.start, cuda.after_input), "cudaEventElapsedTime H2D");
        detail::checkCuda(cudaEventElapsedTime(&inference_ms, cuda.after_input, cuda.after_inference),
                          "cudaEventElapsedTime inference");
        detail::checkCuda(cudaEventElapsedTime(&d2h_ms, cuda.after_inference, cuda.after_output),
                          "cudaEventElapsedTime D2H");
        impl_->output_ready = true;
        return {h2d_ms, inference_ms, d2h_ms,
                std::chrono::duration<double, std::milli>(wall_end - wall_start).count()};
    } catch (...) {
        // Prevent CPU input overwrite/output access after an incomplete request.
        impl_->failed = true;
        throw;
    }
}

DeviceInferenceTiming TensorRTExecutor::runWithCudaInput(const CudaInputWriter& writer) {
    impl_->requireHealthy();
    if (!writer.submit) throw std::invalid_argument("CUDA input writer is empty");
    impl_->prepared = false;
    impl_->output_ready = false;
    auto& cuda = impl_->cuda;
    try {
        const auto wall_start = std::chrono::steady_clock::now();
        detail::checkCuda(cudaEventRecord(cuda.start, cuda.stream), "cudaEventRecord start");
        writer.submit(static_cast<float*>(impl_->buffers.deviceInput()), impl_->input_count,
                      cuda.stream);
        detail::checkCuda(cudaEventRecord(cuda.after_input, cuda.stream), "cudaEventRecord after input");
        if (!impl_->context->enqueueV3(cuda.stream)) {
            throw std::runtime_error("TensorRT inference failed");
        }
        detail::checkCuda(cudaEventRecord(cuda.after_inference, cuda.stream), "cudaEventRecord after inference");
        detail::checkCuda(cudaMemcpyAsync(impl_->buffers.hostOutput(), impl_->buffers.deviceOutput(),
                                         impl_->output_count * sizeof(float), cudaMemcpyDeviceToHost,
                                         cuda.stream), "cudaMemcpyAsync output");
        detail::checkCuda(cudaEventRecord(cuda.after_output, cuda.stream), "cudaEventRecord after output");
        detail::checkCuda(cudaStreamSynchronize(cuda.stream), "cudaStreamSynchronize");
        const auto wall_end = std::chrono::steady_clock::now();

        float input_stage_ms = 0.0f;
        float inference_ms = 0.0f;
        float d2h_ms = 0.0f;
        detail::checkCuda(cudaEventElapsedTime(&input_stage_ms, cuda.start, cuda.after_input),
                          "cudaEventElapsedTime input stage");
        detail::checkCuda(cudaEventElapsedTime(&inference_ms, cuda.after_input, cuda.after_inference),
                          "cudaEventElapsedTime inference");
        detail::checkCuda(cudaEventElapsedTime(&d2h_ms, cuda.after_inference, cuda.after_output),
                          "cudaEventElapsedTime D2H");
        impl_->output_ready = true;
        return {input_stage_ms, inference_ms, d2h_ms,
                std::chrono::duration<double, std::milli>(wall_end - wall_start).count()};
    } catch (...) {
        impl_->failed = true;
        // The callback may own temporary producer buffers. Drain its queued
        // work before unwinding back to their owner, rather than at destruction.
        cudaStreamSynchronize(cuda.stream);
        throw;
    }
}

void TensorRTExecutor::copyDeviceInputToHost(float* destination, std::size_t count) {
    impl_->requireHealthy();
    if (!destination || count != impl_->input_count) {
        throw std::invalid_argument("Diagnostic input count does not match engine shape");
    }
    if (!impl_->output_ready) throw std::logic_error("No completed inference output");
    auto& cuda = impl_->cuda;
    try {
        detail::checkCuda(cudaMemcpyAsync(destination, impl_->buffers.deviceInput(),
                                         count * sizeof(float), cudaMemcpyDeviceToHost,
                                         cuda.stream), "cudaMemcpyAsync diagnostic input");
        detail::checkCuda(cudaStreamSynchronize(cuda.stream), "cudaStreamSynchronize diagnostic input");
    } catch (...) {
        impl_->failed = true;
        impl_->prepared = false;
        impl_->output_ready = false;
        cudaStreamSynchronize(cuda.stream);
        throw;
    }
}

const float* TensorRTExecutor::output() const {
    impl_->requireHealthy();
    if (!impl_->output_ready) throw std::logic_error("No completed inference output");
    return impl_->buffers.hostOutput();
}

}  // namespace jetson_visdrone
