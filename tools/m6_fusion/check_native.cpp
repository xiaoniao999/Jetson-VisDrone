// Native fixture execution only. No performance claim; optional bounded NCU batch.
#include <NvInfer.h>
#include <cuda_runtime.h>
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
    auto fmt = engine.getTensorFormat(name);
    require(fmt == TensorFormat::kLINEAR || fmt == TensorFormat::kCHW32 || fmt == TensorFormat::kHWC8 || fmt == TensorFormat::kHWC16,
            "Unsupported fixture format");
    require(d.nbDims == 4, "Expected NCHW logical rank");
    size_t count = 1;
    int axis = engine.getTensorVectorizedDim(name);
    // TRT10.16 returns -1 for scalar component getters, not one/four bytes.
    int vec = axis == -1 ? 1 : engine.getTensorComponentsPerElement(name);
    require((fmt == TensorFormat::kLINEAR && axis == -1) ||
            (fmt == TensorFormat::kCHW32 && axis == 1 && vec == 32) ||
            (fmt == TensorFormat::kHWC8 && axis == 1 && vec == 8) ||
            (fmt == TensorFormat::kHWC16 && axis == 1 && vec == 16), "Unexpected vectorized axis");
    for (int i = 0; i < d.nbDims; ++i) {
        require(d.d[i] > 0, "Dynamic shape not accepted");
        size_t extent = size_t(d.d[i]);
        if (i == axis) extent = (extent + vec - 1) / vec * vec;
        count *= extent;
    }
    auto dtype = engine.getTensorDataType(name);
    int component = dtype == DataType::kFLOAT ? 4 : dtype == DataType::kHALF ? 2 : dtype == DataType::kINT8 ? 1 : -1;
    require(axis == -1 || engine.getTensorBytesPerComponent(name) == component, "Vector component dtype differs");
    require(component > 0 && count * component <= 100U * 1024U * 1024U, "Fixture buffer exceeds bound");
    return count * component;
}
int main(int argc, char** argv) try {
    require(argc == 4 || (argc == 5 && std::string(argv[4]) == "--diagnostic"),
            "Usage: check_p3 engine input_directory output.bin [--diagnostic]");
    bool diagnostic = argc == 5;
    Logger logger;
    std::ifstream file(argv[1], std::ios::binary);
    require(bool(file), "Engine missing");
    std::vector<char> serialized((std::istreambuf_iterator<char>(file)), {});
    std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));
    require(bool(runtime), "Runtime failed");
    std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(serialized.data(), serialized.size()));
    require(bool(engine), "Deserialize failed");
    require(engine->getNbIOTensors() >= 2 && engine->getNbIOTensors() <= 6, "Expected bounded fixture input/output count");
    std::unique_ptr<IExecutionContext> context(engine->createExecutionContext());
    require(bool(context), "Context failed");
    cudaStream_t stream{}; cu(cudaStreamCreate(&stream));
    std::vector<std::unique_ptr<Buffer>> buffers;
    std::vector<std::pair<std::string,Buffer*>> outputs;
    std::cout << "{\"scope\":\"native_fixture_execution_no_performance\",\"io\":[";
    for (int i = 0; i < engine->getNbIOTensors(); ++i) {
        char const* name = engine->getIOTensorName(i);
        auto shape = engine->getTensorShape(name);
        auto stride = context->getTensorStrides(name);
        auto b = std::make_unique<Buffer>(); b->bytes = storageBytes(*engine, name); b->host.resize(b->bytes);
        cu(cudaMalloc(&b->device, b->bytes));
        bool input = engine->getTensorIOMode(name) == TensorIOMode::kINPUT;
        if (input) {
            require(std::string(name) == "images" || std::string(name) == "a" || std::string(name) == "b" || std::string(name) == "c", "Unexpected input name");
            std::ifstream in(std::string(argv[2]) + "/" + name + ".bin", std::ios::binary | std::ios::ate);
            require(bool(in) && size_t(in.tellg()) == b->bytes, "Input missing or physical byte count differs");
            in.seekg(0); in.read(b->host.data(), b->bytes); require(bool(in), "Input read failed");
            cu(cudaMemcpyAsync(b->device, b->host.data(), b->bytes, cudaMemcpyHostToDevice, stream));
        } else {
            require(std::string(name)=="a" || std::string(name)=="b" || std::string(name)=="cls" || std::string(name)=="reg" || std::string(name)=="neck", "Unexpected fixture output");
            require((engine->getTensorDataType(name)==DataType::kINT8 && (engine->getTensorFormat(name)==TensorFormat::kCHW32 || engine->getTensorFormat(name)==TensorFormat::kHWC16)) || (engine->getTensorDataType(name)==DataType::kHALF && (engine->getTensorFormat(name)==TensorFormat::kCHW32 || engine->getTensorFormat(name)==TensorFormat::kLINEAR || engine->getTensorFormat(name)==TensorFormat::kHWC8 || engine->getTensorFormat(name)==TensorFormat::kHWC16)), "Unexpected fixture output type/format");
            outputs.emplace_back(name,b.get()); cu(cudaMemsetAsync(b->device, 0x55, b->bytes, stream));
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
    require(!outputs.empty(), "No output"); cu(cudaStreamSynchronize(stream));
    int warmBatches = 0; double warmSeconds = 0;
    if (diagnostic) {
        double start = rawSeconds();
        do {
            require(context->enqueueV3(stream), "Warm enqueue failed"); cu(cudaStreamSynchronize(stream));
            ++warmBatches; warmSeconds = rawSeconds() - start;
        } while (warmBatches < 50 || warmSeconds < 2.0);
        nvtxRangePushA("P3Diagnostic");
    }
    require(context->enqueueV3(stream), "Enqueue failed"); cu(cudaStreamSynchronize(stream));
    if (diagnostic) nvtxRangePop();
    std::unique_ptr<IEngineInspector> inspector(engine->createEngineInspector());
    require(bool(inspector) && inspector->setExecutionContext(context.get()), "Inspector context failed");
    char const* native = inspector->getEngineInformation(LayerInformationFormat::kJSON);
    require(native, "Inspector export failed");
    std::ofstream inspection(std::string(argv[3]) + ".layers.json");
    inspection << native << '\n'; require(bool(inspection), "Inspector write failed");
    size_t outputBytes=0; for(auto const& item:outputs){auto* output=item.second; outputBytes+=output->bytes; cu(cudaMemcpy(output->host.data(), output->device, output->bytes, cudaMemcpyDeviceToHost));
    std::ofstream out(std::string(argv[3])+"."+item.first+".bin", std::ios::binary | std::ios::trunc);
    require(bool(out), "Output open failed"); out.write(output->host.data(), output->bytes); require(bool(out), "Output write failed");}
    cu(cudaStreamDestroy(stream));
    std::cout << "],\"diagnostic\":" << (diagnostic ? "true" : "false")
              << ",\"warm_batches\":" << warmBatches << ",\"warm_RAW_seconds\":" << warmSeconds
              << ",\"formal_batches\":1,\"output_bytes\":" << outputBytes << "}\n";
    return 0;
} catch (std::exception const& e) { std::cerr << e.what() << '\n'; return 1; }
