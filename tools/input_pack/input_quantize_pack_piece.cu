// Single-factor16B-piece thread mapping; identical FP32 quantization and C32 padding.
// Only the input boundary changes; no workspace or learned-value change.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

using namespace nvinfer1;
namespace visdrone_input_pack_piece {
constexpr char kName[] = "VisDroneInputQuantizePack";
constexpr char kNamespace[] = "JetsonVisDrone";

__device__ __forceinline__ uint32_t quantize(float x, float scale) {
    // Native Cast+Quantize fusion was measured to quantize original FP32.
    // No intermediate FP16 input round; original half-valued scale is exact FP32.
    float scaled = x / scale;
    int q = __float2int_rn(fminf(127.0F, fmaxf(-128.0F, scaled)));
    return uint32_t(uint8_t(int8_t(q)));
}
__global__ void inputQuantizePack(float const* input, uint4* output, int n, float scale) {
    constexpr uint32_t hw = 640U * 640U;
    uint32_t count = 2U * uint32_t(n) * hw;
    for (uint32_t piece = blockIdx.x * blockDim.x + threadIdx.x; piece < count;
         piece += blockDim.x * gridDim.x) {
        uint4 words = make_uint4(0, 0, 0, 0);
        if ((piece & 1U) == 0U) {
            uint32_t pixel = piece >> 1;
            uint32_t batch = pixel / hw;
            uint32_t xy = pixel - batch * hw;
            uint32_t offset = batch * (3U * hw) + xy;
            words.x = quantize(input[offset], scale)
                | (quantize(input[offset + hw], scale) << 8)
                | (quantize(input[offset + 2U * hw], scale) << 16);
        }
        // Adjacent lanes write adjacent16B pieces, after branch reconvergence.
        // All29 physical padding bytes remain explicitly initialized per pixel.
        output[piece] = words;
    }
}

class InputQuantizePack final : public IPluginV3, public IPluginV3OneCore,
    public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    InputQuantizePack(float scale) : scale_(scale) {}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) InputQuantizePack(scale_); }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "2"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (no != 1 || ni != 1 || in[0] != DataType::kFLOAT) return 1;
        out[0] = DataType::kINT8; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
        DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (ni != 1 || ns != 0 || no != 1 || in[0].nbDims != 4) return 1;
        out[0] = in[0]; return 0;
    }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io,
        int32_t ni, int32_t no) noexcept override {
        if (ni != 1 || no != 1 || pos < 0 || pos > 1) return false;
        return pos == 0 ? io[0].desc.type == DataType::kFLOAT && io[0].desc.format == TensorFormat::kLINEAR
                        : io[1].desc.type == DataType::kINT8 && io[1].desc.format == TensorFormat::kCHW32;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni,
        DynamicPluginTensorDesc const*, int32_t no) noexcept override { return ni == 1 && no == 1 ? 0 : 1; }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni,
        PluginTensorDesc const* out, int32_t no) noexcept override {
        if (ni != 1 || no != 1 || in[0].dims.nbDims != 4 || out[0].dims.nbDims != 4 ||
            !std::isfinite(scale_) || scale_ <= 0) return 1;
        for (int j=0; j<4; ++j)
            if (in[0].dims.d[j] <= 0 || in[0].dims.d[j] != out[0].dims.d[j]) return 1;
        if (in[0].dims.d[0] > 4 || in[0].dims.d[1] != 3 || in[0].dims.d[2] != 640 || in[0].dims.d[3] != 640) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override {
        if (onShapeChange(in, 1, out, 1)) return 1;
        int count = in[0].dims.d[0] * 640 * 640;
        int blocks = std::min((count+255)/256, 4096);
        inputQuantizePack<<<blocks,256,0,stream>>>(static_cast<float const*>(inputs[0]),
            static_cast<uint4*>(outputs[0]),in[0].dims.d[0],scale_);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        field_ = PluginField{"scale", &scale_, PluginFieldType::kFLOAT32, 1};
        collection_ = PluginFieldCollection{1, &field_}; return &collection_;
    }
private:
    float scale_;
    PluginField field_{};
    PluginFieldCollection collection_{};
};

class InputPackCreator final : public IPluginCreatorV3One {
public:
    InputPackCreator() {
        field_ = PluginField{"scale", nullptr, PluginFieldType::kFLOAT32, 1};
        collection_ = PluginFieldCollection{1, &field_};
    }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "2"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &collection_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        if (!fc || fc->nbFields != 1) return nullptr;
        auto const& f=fc->fields[0];
        if (!f.name || std::strcmp(f.name,"scale") || !f.data || f.type!=PluginFieldType::kFLOAT32 || f.length!=1) return nullptr;
        float scale=*static_cast<float const*>(f.data);
        if (!(scale>0 && std::isfinite(scale))) return nullptr;
        return new (std::nothrow) InputQuantizePack(scale);
    }
private:
    PluginField field_{};
    PluginFieldCollection collection_{};
};
struct Register {
    InputPackCreator creator;
    Register() { getPluginRegistry()->registerCreator(creator,kNamespace); }
};
static Register registration;
} // namespace visdrone_input_pack_piece
