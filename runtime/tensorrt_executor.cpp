#include "jetson_visdrone/tensorrt_executor.hpp"
#include "cuda_check.hpp"
#include "jetson_visdrone/tensorrt_executor_cuda.hpp"

#include <NvInfer.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace jetson_visdrone {
namespace {

constexpr char kInputName[] = "images";
constexpr char kOutputName[] = "output0";

class Logger final : public nvinfer1::ILogger {
  public:
    void log(Severity severity, const char *message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "TensorRT: " << message << '\n';
        }
    }
};

std::vector<char> readEngine(const std::string &path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("Cannot open engine: " + path);
    const auto size = file.tellg();
    if (size <= 0)
        throw std::runtime_error("Engine is empty: " + path);
    std::vector<char> bytes(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Cannot read engine: " + path);
    }
    return bytes;
}

std::size_t elementCount(const nvinfer1::Dims &shape) {
    if (shape.nbDims < 0)
        throw std::runtime_error("Engine tensor shape is invalid");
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

void validateIO(const nvinfer1::ICudaEngine &engine) {
    if (engine.getNbIOTensors() != 2) {
        throw std::runtime_error("Expected one FP32 input and one FP32 output");
    }
    bool found_input = false;
    bool found_output = false;
    for (int i = 0; i < engine.getNbIOTensors(); ++i) {
        const char *name = engine.getIOTensorName(i);
        if (!name)
            throw std::runtime_error("Engine tensor name is invalid");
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
    CudaExecutionResources(const CudaExecutionResources &) = delete;
    CudaExecutionResources &operator=(const CudaExecutionResources &) = delete;

    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t after_input = nullptr;
    cudaEvent_t after_inference = nullptr;
    cudaEvent_t after_output = nullptr;

    ~CudaExecutionResources() {
        if (after_output)
            cudaEventDestroy(after_output);
        if (after_inference)
            cudaEventDestroy(after_inference);
        if (after_input)
            cudaEventDestroy(after_input);
        if (start)
            cudaEventDestroy(start);
        if (stream)
            cudaStreamDestroy(stream);
    }
};

struct CudaGraphResources {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;

    ~CudaGraphResources() {
        if (executable)
            cudaGraphExecDestroy(executable);
        if (graph)
            cudaGraphDestroy(graph);
    }
};

struct InputSlotResources {
    cudaEvent_t begin = nullptr, ready = nullptr;
    std::uint64_t generation = 0;
    bool uploaded = false;
    ~InputSlotResources() {
        if (ready)
            cudaEventDestroy(ready);
        if (begin)
            cudaEventDestroy(begin);
    }
};

struct InputSlots {
    cudaStream_t copy_stream = nullptr;
    void *second_input = nullptr;
    std::array<const float *, 2> mapped_hosts{};
    void *first_mapped_input = nullptr;
    bool owns_second_input = true;
    unsigned last_slot = 0;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    CudaGraphResources graph;
    std::array<InputSlotResources, 2> slots;
    std::mutex copy_mutex;

    ~InputSlots() {
        // Impl's completion guard has already drained compute. Also drain H2D
        // before the copied input or event resources can be released.
        if (copy_stream)
            cudaStreamSynchronize(copy_stream);
        if (graph.executable) {
            cudaGraphExecDestroy(graph.executable);
            graph.executable = nullptr;
        }
        if (graph.graph) {
            cudaGraphDestroy(graph.graph);
            graph.graph = nullptr;
        }
        context.reset();
        if (second_input && owns_second_input)
            cudaFree(second_input);
        if (copy_stream)
            cudaStreamDestroy(copy_stream);
    }
};

struct StreamCompletionGuard {
    CudaExecutionResources &cuda;

    ~StreamCompletionGuard() {
        // Runs before context/buffers are destroyed, even if Impl construction
        // failed. Keep the stream alive while TensorRT releases its context.
        if (cuda.stream)
            cudaStreamSynchronize(cuda.stream);
    }
};

} // namespace

struct PinnedInputBuffer::Impl {
    float *data = nullptr;
    float *device = nullptr;
    std::size_t count;
    explicit Impl(std::size_t n, bool mapped) : count(n) {
        if (!n || n > std::numeric_limits<std::size_t>::max() / sizeof(float))
            throw std::invalid_argument("Invalid pinned input size");
        detail::checkCuda(cudaHostAlloc(reinterpret_cast<void **>(&data), n * sizeof(float),
                                        mapped ? cudaHostAllocMapped : cudaHostAllocDefault),
                          "cudaHostAlloc external input");
        if (mapped) {
            const auto status =
                cudaHostGetDevicePointer(reinterpret_cast<void **>(&device), data, 0);
            if (status != cudaSuccess) {
                cudaFreeHost(data);
                data = nullptr;
                detail::checkCuda(status, "cudaHostGetDevicePointer input");
            }
        }
    }
    ~Impl() {
        if (data)
            cudaFreeHost(data);
    }
};
PinnedInputBuffer::PinnedInputBuffer(std::size_t n, bool mapped)
    : impl_(std::make_unique<Impl>(n, mapped)) {}
PinnedInputBuffer::~PinnedInputBuffer() = default;
PinnedInputBuffer::PinnedInputBuffer(PinnedInputBuffer &&) noexcept = default;
PinnedInputBuffer &PinnedInputBuffer::operator=(PinnedInputBuffer &&) noexcept = default;
float *PinnedInputBuffer::data() noexcept {
    return impl_ ? impl_->data : nullptr;
}
const float *PinnedInputBuffer::data() const noexcept {
    return impl_ ? impl_->data : nullptr;
}
std::size_t PinnedInputBuffer::size() const noexcept {
    return impl_ ? impl_->count : 0;
}
float *PinnedInputBuffer::deviceData() const noexcept {
    return impl_ ? impl_->device : nullptr;
}

struct TensorRTExecutor::Impl {
    // Reverse destruction: wait -> optional input slots -> graph -> context -> lease
    // -> buffers -> events/stream -> engine -> runtime -> logger. Preserve this order.
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    CudaExecutionResources cuda;
    std::unique_ptr<BufferPool> pool;
    BufferPool::Lease buffers;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    CudaGraphResources graph;
    std::unique_ptr<InputSlots> input_slots;
    StreamCompletionGuard completion{cuda};
    std::size_t input_count = 0;
    std::size_t output_count = 0;
    std::vector<std::int64_t> input_shape;
    std::vector<std::int64_t> output_shape;
    bool prepared = false;
    bool output_ready = false;
    std::atomic<bool> failed{false};

    Impl(const std::string &path, HostMemoryMode mode, bool external_input_only) {
        detail::checkCuda(cudaSetDevice(0), "cudaSetDevice");
        auto bytes = readEngine(path);
        runtime.reset(nvinfer1::createInferRuntime(logger));
        if (!runtime)
            throw std::runtime_error("Cannot create TensorRT runtime");
        engine.reset(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (!engine)
            throw std::runtime_error("Cannot load TensorRT engine");
        validateIO(*engine);
        context.reset(engine->createExecutionContext());
        if (!context)
            throw std::runtime_error("Cannot create execution context");
        const auto input_dims = context->getTensorShape(kInputName);
        const auto output_dims = context->getTensorShape(kOutputName);
        input_count = elementCount(input_dims);
        output_count = elementCount(output_dims);
        input_shape.assign(input_dims.d, input_dims.d + input_dims.nbDims);
        output_shape.assign(output_dims.d, output_dims.d + output_dims.nbDims);
        // Video already owns two pinned producer inputs. Do not allocate a
        // third host tensor when this Executor exclusively borrows those inputs.
        pool =
            std::make_unique<BufferPool>(input_count, output_count, mode, 1, !external_input_only);
        buffers = pool->acquire();

        detail::checkCuda(cudaStreamCreate(&cuda.stream), "cudaStreamCreate");
        detail::checkCuda(cudaEventCreate(&cuda.start), "cudaEventCreate start");
        detail::checkCuda(cudaEventCreate(&cuda.after_input), "cudaEventCreate after input");
        detail::checkCuda(cudaEventCreate(&cuda.after_inference),
                          "cudaEventCreate after inference");
        detail::checkCuda(cudaEventCreate(&cuda.after_output), "cudaEventCreate after output");
        if (!context->setTensorAddress(kInputName, buffers.deviceInput()) ||
            !context->setTensorAddress(kOutputName, buffers.deviceOutput())) {
            throw std::runtime_error("Cannot bind engine tensors");
        }
    }

    void enqueueInference() {
        if (graph.executable) {
            detail::checkCuda(cudaGraphLaunch(graph.executable, cuda.stream), "cudaGraphLaunch");
        } else if (!context->enqueueV3(cuda.stream)) {
            throw std::runtime_error("TensorRT inference failed");
        }
    }

    void requireHealthy() const {
        if (failed)
            throw std::logic_error("Executor cannot be reused after a failed GPU request");
    }
};

TensorRTExecutor::TensorRTExecutor(const std::string &engine_path, HostMemoryMode mode,
                                   bool external_input_only)
    : impl_(std::make_unique<Impl>(engine_path, mode, external_input_only)) {}

TensorRTExecutor::~TensorRTExecutor() = default;

std::size_t TensorRTExecutor::inputCount() const noexcept {
    return impl_->input_count;
}
std::size_t TensorRTExecutor::outputCount() const noexcept {
    return impl_->output_count;
}
const std::vector<std::int64_t> &TensorRTExecutor::inputShape() const noexcept {
    return impl_->input_shape;
}
const std::vector<std::int64_t> &TensorRTExecutor::outputShape() const noexcept {
    return impl_->output_shape;
}

void TensorRTExecutor::prepareInput(const float *values, std::size_t count) {
    impl_->requireHealthy();
    if (!values || count != impl_->input_count) {
        throw std::invalid_argument("Input count does not match engine shape");
    }
    if (!impl_->buffers.hostInput())
        throw std::logic_error("External-input-only Executor requires a borrowed input");
    std::memcpy(impl_->buffers.hostInput(), values, count * sizeof(float));
    impl_->prepared = true;
    impl_->output_ready = false;
}

InferenceTiming TensorRTExecutor::run() {
    impl_->requireHealthy();
    if (!impl_->prepared)
        throw std::logic_error("Prepare input before running inference");
    return runCpuInput(impl_->buffers.hostInput());
}

InferenceTiming TensorRTExecutor::runWithPinnedInput(const PinnedInputBuffer &input) {
    impl_->requireHealthy();
    if (input.size() != impl_->input_count || !input.data())
        throw std::invalid_argument("Pinned input count does not match engine shape");
    impl_->prepared = false;
    return runCpuInput(input.data());
}

void TensorRTExecutor::enableCudaGraph() {
    impl_->requireHealthy();
    if (impl_->graph.executable)
        return;
    if (!impl_->output_ready)
        throw std::logic_error("Complete a warmup request before graph capture");

    detail::checkCuda(cudaSetDevice(0), "cudaSetDevice graph owner");
    auto &cuda = impl_->cuda;
    bool capturing = false;
    try {
        // Warmup has already flushed TensorRT's deferred initialization. Only
        // inference is captured: alternating host addresses are never baked in.
        detail::checkCuda(cudaStreamBeginCapture(cuda.stream, cudaStreamCaptureModeGlobal),
                          "cudaStreamBeginCapture");
        capturing = true;
        if (!impl_->context->enqueueV3(cuda.stream))
            throw std::runtime_error("TensorRT graph capture enqueue failed");
        const auto status = cudaStreamEndCapture(cuda.stream, &impl_->graph.graph);
        capturing = false;
        detail::checkCuda(status, "cudaStreamEndCapture");
        detail::checkCuda(cudaGraphInstantiate(&impl_->graph.executable, impl_->graph.graph, 0),
                          "cudaGraphInstantiate");
        impl_->output_ready = false;
    } catch (...) {
        // End even an invalidated capture before draining/destroying the context.
        // Both graph handles are owned by Impl and released before that context.
        if (capturing)
            cudaStreamEndCapture(cuda.stream, &impl_->graph.graph);
        impl_->failed = true;
        cudaStreamSynchronize(cuda.stream);
        throw;
    }
}

bool TensorRTExecutor::cudaGraphEnabled() const noexcept {
    return impl_->graph.executable != nullptr;
}

void TensorRTExecutor::enableInputSlots() {
    configureInputSlots(nullptr, nullptr);
}

void TensorRTExecutor::enableMappedInputSlots(const PinnedInputBuffer &first,
                                              const PinnedInputBuffer &second, bool graph) {
    impl_->requireHealthy();
    if (impl_->input_slots || impl_->graph.executable)
        throw std::logic_error("Configure mapped inputs before Graph capture or input slots");
    if (first.size() != inputCount() || second.size() != inputCount() || !first.deviceData() ||
        !second.deviceData() || first.data() == second.data())
        throw std::invalid_argument("Expected two distinct mapped inputs matching the Engine");
    detail::checkCuda(cudaSetDevice(0), "cudaSetDevice mapped inputs");
    try {
        // Rebind only before capture, then flush TensorRT's deferred state.
        // No copy is needed: the caller has already initialized these bytes.
        if (!impl_->context->setTensorAddress(kInputName, first.deviceData()))
            throw std::runtime_error("Cannot bind mapped input");
        for (unsigned i = 0; i < 5; ++i)
            if (!impl_->context->enqueueV3(impl_->cuda.stream))
                throw std::runtime_error("Mapped input warmup failed");
        detail::checkCuda(cudaStreamSynchronize(impl_->cuda.stream), "Mapped warmup sync");
        impl_->output_ready = true;
        if (graph)
            enableCudaGraph();
        configureInputSlots(&first, &second);
    } catch (...) {
        impl_->failed = true;
        cudaStreamSynchronize(impl_->cuda.stream);
        throw;
    }
}

void TensorRTExecutor::configureInputSlots(const PinnedInputBuffer *first,
                                           const PinnedInputBuffer *second) {
    impl_->requireHealthy();
    if (impl_->input_slots)
        return;
    detail::checkCuda(cudaSetDevice(0), "cudaSetDevice input slots");
    auto slots = std::make_unique<InputSlots>();
    bool capturing = false;
    try {
        detail::checkCuda(cudaStreamCreateWithFlags(&slots->copy_stream, cudaStreamNonBlocking),
                          "cudaStreamCreate H2D");
        if (second) {
            slots->mapped_hosts = {first->data(), second->data()};
            slots->first_mapped_input = first->deviceData();
            slots->second_input = second->deviceData();
            slots->owns_second_input = false;
        } else {
            detail::checkCuda(cudaMalloc(&slots->second_input, impl_->input_count * sizeof(float)),
                              "cudaMalloc second input");
        }
        for (auto &slot : slots->slots) {
            detail::checkCuda(cudaEventCreate(&slot.begin), "cudaEventCreate H2D begin");
            detail::checkCuda(cudaEventCreate(&slot.ready), "cudaEventCreate H2D ready");
        }
        // Never change a captured context's tensor bindings. The second context
        // gets a fixed input, while the output is shared under serial execution.
        slots->context.reset(impl_->engine->createExecutionContext());
        if (!slots->context || !slots->context->setTensorAddress(kInputName, slots->second_input) ||
            !slots->context->setTensorAddress(kOutputName, impl_->buffers.deviceOutput()))
            throw std::runtime_error("Cannot create/bind second input context");
        auto stream = impl_->cuda.stream;
        if (!second)
            detail::checkCuda(cudaMemcpyAsync(slots->second_input, impl_->buffers.deviceInput(),
                                              impl_->input_count * sizeof(float),
                                              cudaMemcpyDeviceToDevice, stream),
                              "Initialize second input");
        for (unsigned i = 0; i < 5; ++i) {
            if (!slots->context->enqueueV3(stream))
                throw std::runtime_error("Second context warmup failed");
        }
        detail::checkCuda(cudaStreamSynchronize(stream), "Second context warmup sync");
        if (impl_->graph.executable) {
            detail::checkCuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
                              "Second graph begin capture");
            capturing = true;
            if (!slots->context->enqueueV3(stream))
                throw std::runtime_error("Second graph capture failed");
            const auto status = cudaStreamEndCapture(stream, &slots->graph.graph);
            capturing = false;
            detail::checkCuda(status, "Second graph end capture");
            detail::checkCuda(cudaGraphInstantiate(&slots->graph.executable, slots->graph.graph, 0),
                              "Second graph instantiate");
        }
        impl_->input_slots = std::move(slots);
        impl_->output_ready = false;
    } catch (...) {
        if (capturing)
            cudaStreamEndCapture(impl_->cuda.stream, &slots->graph.graph);
        impl_->failed = true;
        cudaStreamSynchronize(impl_->cuda.stream);
        throw;
    }
}

void TensorRTExecutor::uploadInput(unsigned slot, const PinnedInputBuffer &input,
                                   std::uint64_t generation) {
    impl_->requireHealthy();
    if (!impl_->input_slots || slot > 1 || input.size() != impl_->input_count)
        throw std::invalid_argument("Invalid input slot or pinned input");
    detail::checkCuda(cudaSetDevice(0), "cudaSetDevice H2D producer");
    auto &state = *impl_->input_slots;
    if (state.first_mapped_input) {
        if (input.data() != state.mapped_hosts[slot])
            throw std::invalid_argument("Mapped slot must retain its captured input allocation");
        // Producer/consumer leases provide CPU ownership ordering. The GPU
        // reads these same mapped bytes; runUploadedInput synchronizes before
        // returning the lease, so the CPU cannot overwrite an in-flight batch.
        state.slots[slot].generation = generation;
        state.slots[slot].uploaded = true;
        return;
    }
    // A rare expiry repair from the GPU worker can enqueue alongside preparation
    // of the other slot. Keep each transfer's event pair contiguous on the stream.
    std::lock_guard<std::mutex> lock(state.copy_mutex);
    auto &target = state.slots[slot];
    try {
        detail::checkCuda(cudaEventRecord(target.begin, state.copy_stream), "H2D begin");
        detail::checkCuda(cudaMemcpyAsync(slot ? state.second_input : impl_->buffers.deviceInput(),
                                          input.data(), impl_->input_count * sizeof(float),
                                          cudaMemcpyHostToDevice, state.copy_stream),
                          "H2D upload");
        detail::checkCuda(cudaEventRecord(target.ready, state.copy_stream), "H2D ready");
        target.generation = generation;
        target.uploaded = true;
    } catch (...) {
        impl_->failed = true;
        cudaStreamSynchronize(state.copy_stream);
        throw;
    }
}

void TensorRTExecutor::waitInputUpload(unsigned slot) {
    if (!impl_->input_slots || slot > 1)
        throw std::invalid_argument("Invalid input slot");
    detail::checkCuda(cudaSetDevice(0), "cudaSetDevice H2D wait");
    auto &target = impl_->input_slots->slots[slot];
    if (target.uploaded && !impl_->input_slots->first_mapped_input)
        detail::checkCuda(cudaEventSynchronize(target.ready), "Wait H2D before host mutation");
}

void TensorRTExecutor::drainInputUploads() noexcept {
    if (impl_->input_slots) {
        cudaSetDevice(0);
        cudaStreamSynchronize(impl_->input_slots->copy_stream);
    }
}

InferenceTiming TensorRTExecutor::runUploadedInput(unsigned slot, std::uint64_t generation) {
    impl_->requireHealthy();
    if (!impl_->input_slots || slot > 1)
        throw std::invalid_argument("Invalid input slot");
    auto &state = *impl_->input_slots;
    auto &input = state.slots[slot];
    if (!input.uploaded || input.generation != generation)
        throw std::logic_error("Input slot generation mismatch");
    detail::checkCuda(cudaSetDevice(0), "cudaSetDevice uploaded inference");
    impl_->prepared = impl_->output_ready = false;
    auto &cuda = impl_->cuda;
    try {
        const auto begin = std::chrono::steady_clock::now();
        if (!state.first_mapped_input)
            detail::checkCuda(cudaStreamWaitEvent(cuda.stream, input.ready, 0),
                              "Compute waits for H2D");
        detail::checkCuda(cudaEventRecord(cuda.after_input, cuda.stream),
                          "Uploaded inference begin");
        if (!slot) {
            impl_->enqueueInference();
        } else if (state.graph.executable) {
            detail::checkCuda(cudaGraphLaunch(state.graph.executable, cuda.stream),
                              "Second graph launch");
        } else if (!state.context->enqueueV3(cuda.stream)) {
            throw std::runtime_error("Second context inference failed");
        }
        detail::checkCuda(cudaEventRecord(cuda.after_inference, cuda.stream),
                          "Uploaded inference end");
        detail::checkCuda(cudaMemcpyAsync(impl_->buffers.hostOutput(),
                                          impl_->buffers.deviceOutput(),
                                          impl_->output_count * sizeof(float),
                                          cudaMemcpyDeviceToHost, cuda.stream),
                          "Uploaded D2H");
        detail::checkCuda(cudaEventRecord(cuda.after_output, cuda.stream), "Uploaded output end");
        detail::checkCuda(cudaStreamSynchronize(cuda.stream), "Uploaded inference synchronize");
        float h2d = 0, inference = 0, d2h = 0;
        if (!state.first_mapped_input)
            detail::checkCuda(cudaEventElapsedTime(&h2d, input.begin, input.ready),
                              "Uploaded H2D time");
        detail::checkCuda(cudaEventElapsedTime(&inference, cuda.after_input, cuda.after_inference),
                          "Uploaded GPU time");
        detail::checkCuda(cudaEventElapsedTime(&d2h, cuda.after_inference, cuda.after_output),
                          "Uploaded D2H time");
        input.uploaded = false;
        state.last_slot = slot;
        impl_->output_ready = true;
        return {h2d, inference, d2h,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                    .count()};
    } catch (...) {
        impl_->failed = true;
        cudaStreamSynchronize(cuda.stream);
        cudaStreamSynchronize(state.copy_stream);
        throw;
    }
}

InferenceTiming TensorRTExecutor::runCpuInput(const float *input) {
    if (impl_->input_slots && impl_->input_slots->first_mapped_input)
        throw std::logic_error("Mapped contexts require runUploadedInput");
    detail::checkCuda(cudaSetDevice(0), "cudaSetDevice request owner");
    impl_->output_ready = false;
    auto &cuda = impl_->cuda;
    try {
        const auto wall_start = std::chrono::steady_clock::now();
        detail::checkCuda(cudaEventRecord(cuda.start, cuda.stream), "cudaEventRecord start");
        detail::checkCuda(cudaMemcpyAsync(impl_->buffers.deviceInput(), input,
                                          impl_->input_count * sizeof(float),
                                          cudaMemcpyHostToDevice, cuda.stream),
                          "cudaMemcpyAsync input");
        detail::checkCuda(cudaEventRecord(cuda.after_input, cuda.stream),
                          "cudaEventRecord after input");
        impl_->enqueueInference();
        detail::checkCuda(cudaEventRecord(cuda.after_inference, cuda.stream),
                          "cudaEventRecord after inference");
        detail::checkCuda(cudaMemcpyAsync(impl_->buffers.hostOutput(),
                                          impl_->buffers.deviceOutput(),
                                          impl_->output_count * sizeof(float),
                                          cudaMemcpyDeviceToHost, cuda.stream),
                          "cudaMemcpyAsync output");
        detail::checkCuda(cudaEventRecord(cuda.after_output, cuda.stream),
                          "cudaEventRecord after output");
        detail::checkCuda(cudaStreamSynchronize(cuda.stream), "cudaStreamSynchronize");
        const auto wall_end = std::chrono::steady_clock::now();

        float h2d_ms = 0.0f;
        float inference_ms = 0.0f;
        float d2h_ms = 0.0f;
        detail::checkCuda(cudaEventElapsedTime(&h2d_ms, cuda.start, cuda.after_input),
                          "cudaEventElapsedTime H2D");
        detail::checkCuda(
            cudaEventElapsedTime(&inference_ms, cuda.after_input, cuda.after_inference),
            "cudaEventElapsedTime inference");
        detail::checkCuda(cudaEventElapsedTime(&d2h_ms, cuda.after_inference, cuda.after_output),
                          "cudaEventElapsedTime D2H");
        impl_->output_ready = true;
        return {h2d_ms, inference_ms, d2h_ms,
                std::chrono::duration<double, std::milli>(wall_end - wall_start).count()};
    } catch (...) {
        // Drain before a caller-owned pinned input can be released on unwind.
        impl_->failed = true;
        cudaStreamSynchronize(cuda.stream);
        throw;
    }
}

DeviceInferenceTiming TensorRTExecutor::runWithCudaInput(const CudaInputWriter &writer) {
    if (impl_->input_slots && impl_->input_slots->first_mapped_input)
        throw std::logic_error("Mapped contexts require runUploadedInput");
    impl_->requireHealthy();
    if (!writer.submit)
        throw std::invalid_argument("CUDA input writer is empty");
    impl_->prepared = false;
    impl_->output_ready = false;
    auto &cuda = impl_->cuda;
    try {
        const auto wall_start = std::chrono::steady_clock::now();
        detail::checkCuda(cudaEventRecord(cuda.start, cuda.stream), "cudaEventRecord start");
        writer.submit(static_cast<float *>(impl_->buffers.deviceInput()), impl_->input_count,
                      cuda.stream);
        detail::checkCuda(cudaEventRecord(cuda.after_input, cuda.stream),
                          "cudaEventRecord after input");
        impl_->enqueueInference();
        detail::checkCuda(cudaEventRecord(cuda.after_inference, cuda.stream),
                          "cudaEventRecord after inference");
        detail::checkCuda(cudaMemcpyAsync(impl_->buffers.hostOutput(),
                                          impl_->buffers.deviceOutput(),
                                          impl_->output_count * sizeof(float),
                                          cudaMemcpyDeviceToHost, cuda.stream),
                          "cudaMemcpyAsync output");
        detail::checkCuda(cudaEventRecord(cuda.after_output, cuda.stream),
                          "cudaEventRecord after output");
        detail::checkCuda(cudaStreamSynchronize(cuda.stream), "cudaStreamSynchronize");
        const auto wall_end = std::chrono::steady_clock::now();

        float input_stage_ms = 0.0f;
        float inference_ms = 0.0f;
        float d2h_ms = 0.0f;
        detail::checkCuda(cudaEventElapsedTime(&input_stage_ms, cuda.start, cuda.after_input),
                          "cudaEventElapsedTime input stage");
        detail::checkCuda(
            cudaEventElapsedTime(&inference_ms, cuda.after_input, cuda.after_inference),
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

void TensorRTExecutor::copyDeviceInputToHost(float *destination, std::size_t count) {
    impl_->requireHealthy();
    if (!destination || count != impl_->input_count) {
        throw std::invalid_argument("Diagnostic input count does not match engine shape");
    }
    if (!impl_->output_ready)
        throw std::logic_error("No completed inference output");
    auto &cuda = impl_->cuda;
    try {
        const void *source = impl_->buffers.deviceInput();
        if (impl_->input_slots && impl_->input_slots->first_mapped_input) {
            const auto &slots = *impl_->input_slots;
            source = slots.last_slot ? slots.second_input : slots.first_mapped_input;
        }
        detail::checkCuda(cudaMemcpyAsync(destination, source, count * sizeof(float),
                                          cudaMemcpyDeviceToHost, cuda.stream),
                          "cudaMemcpyAsync diagnostic input");
        detail::checkCuda(cudaStreamSynchronize(cuda.stream),
                          "cudaStreamSynchronize diagnostic input");
    } catch (...) {
        impl_->failed = true;
        impl_->prepared = false;
        impl_->output_ready = false;
        cudaStreamSynchronize(cuda.stream);
        throw;
    }
}

const float *TensorRTExecutor::output() const {
    impl_->requireHealthy();
    if (!impl_->output_ready)
        throw std::logic_error("No completed inference output");
    return impl_->buffers.hostOutput();
}

} // namespace jetson_visdrone
