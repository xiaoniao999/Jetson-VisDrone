// Native fixture execution only. No performance claim; optional bounded NCU batch.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#include <ctime>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
using namespace nvinfer1;
struct Logger : ILogger {
    void log(Severity s, char const* text) noexcept override {
        if (s <= Severity::kWARNING) std::cerr << text << '\n';
    }
};
void require(bool value, char const* message) { if (!value) throw std::runtime_error(message); }
void cu(cudaError_t result) { if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result)); }
double rawSeconds() {
    timespec t{}; require(clock_gettime(CLOCK_MONOTONIC_RAW, &t) == 0, "RAW clock failed");
    return double(t.tv_sec) + double(t.tv_nsec) * 1e-9;
}
struct Buffer {
    void* device{};
    size_t bytes{};
    std::vector<char> host;
    ~Buffer() { if (device) cudaFree(device); }
};
size_t storageBytes(ICudaEngine const& engine, char const* name) {
    auto d = engine.getTensorShape(name);
    require(engine.getTensorFormat(name) == TensorFormat::kLINEAR && engine.getTensorVectorizedDim(name) == -1,
            "Full accepted Engine external IO must be scalar LINEAR");
    require(engine.getTensorDataType(name) == DataType::kFLOAT, "Expected FP32 external IO");
    require(d.nbDims == 3 || d.nbDims == 4, "Only fixed rank3/rank4 accepted");
    size_t count = 1;
    for (int i = 0; i < d.nbDims; ++i) {
        require(d.d[i] > 0 && size_t(d.d[i]) <= 100U * 1024U * 1024U / 4U / count, "Dynamic/oversized shape");
        count *= size_t(d.d[i]);
    }
    return count * 4U;
}
int main(int argc, char** argv) try {
    require(argc == 4 || (argc == 5 && std::string(argv[4]) == "--diagnostic"),
            "Usage: check_p3_dw engine input_directory output.bin [--diagnostic]");
    bool diagnostic = argc == 5;
    Logger logger;
    std::ifstream file(argv[1], std::ios::binary);
    require(bool(file), "Engine missing");
    std::vector<char> serialized((std::istreambuf_iterator<char>(file)), {});
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    require(bool(runtime), "Runtime failed");
    std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(serialized.data(), serialized.size()));
    require(bool(engine), "Deserialize failed");
    require(engine->getNbIOTensors() == 2, "Expected full Engine two external tensors");
    std::unique_ptr<IExecutionContext> context(engine->createExecutionContext());
    require(bool(context), "Context failed");
    cudaStream_t stream{}; cu(cudaStreamCreate(&stream));
    std::vector<std::unique_ptr<Buffer>> buffers;
    Buffer* output{};
    std::cout << "{\"scope\":\"native_fixture_execution_no_performance\",\"io\":[";
    for (int i = 0; i < engine->getNbIOTensors(); ++i) {
        char const* name = engine->getIOTensorName(i);
        auto shape = engine->getTensorShape(name);
        auto stride = context->getTensorStrides(name);
        auto b = std::make_unique<Buffer>(); b->bytes = storageBytes(*engine, name); b->host.resize(b->bytes);
        cu(cudaMalloc(&b->device, b->bytes));
        bool input = engine->getTensorIOMode(name) == TensorIOMode::kINPUT;
        if (input) {
            require(std::string(name) == "images" && shape.nbDims == 4 && shape.d[0] == 4 && shape.d[1] == 3 && shape.d[2] == 640 && shape.d[3] == 640 && b->bytes == 19660800, "Changed accepted full input");
            std::ifstream in(std::string(argv[2]) + "/" + name + ".bin", std::ios::binary | std::ios::ate);
            require(bool(in) && size_t(in.tellg()) == b->bytes, "Input missing or physical byte count differs");
            in.seekg(0); in.read(b->host.data(), b->bytes); require(bool(in), "Input read failed");
            cu(cudaMemcpyAsync(b->device, b->host.data(), b->bytes, cudaMemcpyHostToDevice, stream));
        } else {
            require(!output && std::string(name) == "output0" && shape.nbDims == 3 && shape.d[0] == 4 && shape.d[1] == 15 && shape.d[2] == 8400 && b->bytes == 2016000, "Changed accepted full output");
            output = b.get(); cu(cudaMemsetAsync(b->device, 0x55, b->bytes, stream));
        }
        require(context->setTensorAddress(name, b->device), "Address failed");
        if (i) std::cout << ',';
        std::cout << "{\"name\":\"" << name << "\",\"input\":" << (input ? "true" : "false")
                  << ",\"dtype\":" << int(engine->getTensorDataType(name))
                  << ",\"format\":" << int(engine->getTensorFormat(name))
                  << ",\"physical_bytes\":" << b->bytes << ",\"logical_shape\":[";
        for (int k = 0; k < shape.nbDims; ++k) { if (k) std::cout << ','; std::cout << shape.d[k]; }
        std::cout << "],\"strides\":[";
        for (int k = 0; k < stride.nbDims; ++k) { if (k) std::cout << ','; std::cout << stride.d[k]; }
        std::cout << "]}";
        buffers.push_back(std::move(b));
    }
    require(output, "No output"); cu(cudaStreamSynchronize(stream));
    int warmBatches = 0; double warmSeconds = 0;
    if (diagnostic) {
        double start = rawSeconds();
        do {
            require(context->enqueueV3(stream), "Warm enqueue failed"); cu(cudaStreamSynchronize(stream));
            ++warmBatches; warmSeconds = rawSeconds() - start;
        } while (warmBatches < 50 || warmSeconds < 2.0);
        cu(cudaProfilerStart());
        nvtxRangePushA("ConcatDiagnostic");
    }
    require(context->enqueueV3(stream), "Enqueue failed"); cu(cudaStreamSynchronize(stream));
    if (diagnostic) { nvtxRangePop(); cu(cudaProfilerStop()); }
    std::unique_ptr<IEngineInspector> inspector(engine->createEngineInspector());
    require(bool(inspector) && inspector->setExecutionContext(context.get()), "Inspector context failed");
    char const* native = inspector->getEngineInformation(LayerInformationFormat::kJSON);
    require(native, "Inspector export failed");
    std::ofstream inspection(std::string(argv[3]) + ".layers.json");
    inspection << native << '\n'; require(bool(inspection), "Inspector write failed");
    cu(cudaMemcpy(output->host.data(), output->device, output->bytes, cudaMemcpyDeviceToHost));
    std::ofstream out(argv[3], std::ios::binary | std::ios::trunc);
    require(bool(out), "Output open failed"); out.write(output->host.data(), output->bytes); require(bool(out), "Output write failed");
    cu(cudaStreamDestroy(stream));
    std::cout << "],\"diagnostic\":" << (diagnostic ? "true" : "false")
              << ",\"warm_batches\":" << warmBatches << ",\"warm_RAW_seconds\":" << warmSeconds
              << ",\"formal_batches\":1,\"output_bytes\":" << output->bytes << "}\n";
    return 0;
} catch (std::exception const& e) { std::cerr << e.what() << '\n'; return 1; }
