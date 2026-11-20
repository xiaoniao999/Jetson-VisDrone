// Exact phase2 reindexing of all RGB640 pixels,fused with unchanged quantization.
// Used with sparse2x2 stride1 weight reindexing;external image input remains640.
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
namespace visdrone_stem_s2d {
constexpr char kName[] = "VisDroneStemSpaceToDepthPack";
constexpr char kNamespace[] = "JetsonVisDrone";

__device__ __forceinline__ uint32_t quantize(float x, float scale) {
    // Native Cast+Quantize fusion was measured to quantize original FP32.
    // No intermediate FP16 input round; original half-valued scale is exact FP32.
    float scaled = x / scale;
    int q = __float2int_rn(fminf(127.0F, fmaxf(-128.0F, scaled)));
    return uint32_t(uint8_t(int8_t(q)));
}
__global__ void inputQuantizeSpaceToDepth(float const* input, uint4* output, int n, float scale) {
    constexpr uint32_t hw = 640U * 640U, packed_hw = 320U * 320U;
    uint32_t count = uint32_t(n) * packed_hw;
    for (uint32_t pixel = blockIdx.x * blockDim.x + threadIdx.x; pixel < count;
         pixel += blockDim.x * gridDim.x) {
        uint32_t batch = pixel / packed_hw;
        uint32_t xy = pixel - batch * packed_hw;
        uint32_t y = xy / 320U, x = xy - y * 320U;
        uint32_t base = batch * (3U * hw) + 2U * y * 640U + 2U * x;
        uint32_t r00 = quantize(input[base], scale), g00 = quantize(input[base+hw], scale), b00 = quantize(input[base+2U*hw], scale);
        uint32_t r01 = quantize(input[base+1U], scale), g01 = quantize(input[base+hw+1U], scale), b01 = quantize(input[base+2U*hw+1U], scale);
        uint32_t r10 = quantize(input[base+640U], scale), g10 = quantize(input[base+hw+640U], scale), b10 = quantize(input[base+2U*hw+640U], scale);
        uint32_t r11 = quantize(input[base+641U], scale), g11 = quantize(input[base+hw+641U], scale), b11 = quantize(input[base+2U*hw+641U], scale);
        // DCR phase-major order:(00RGB,01RGB,10RGB,11RGB),then20 padding zeros.
        output[2U*pixel] = make_uint4(r00|(g00<<8)|(b00<<16)|(r01<<24),
            g01|(b01<<8)|(r10<<16)|(g10<<24), b10|(r11<<8)|(g11<<16)|(b11<<24), 0);
        output[2U*pixel+1U] = make_uint4(0,0,0,0);
    }
}

class StemSpaceToDepthPack final : public IPluginV3, public IPluginV3OneCore,
    public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    StemSpaceToDepthPack(float scale) : scale_(scale) {}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) StemSpaceToDepthPack(scale_); }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (no != 1 || ni != 1 || in[0] != DataType::kFLOAT) return 1;
        out[0] = DataType::kINT8; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
        DimsExprs* out, int32_t no, IExprBuilder& expr) noexcept override {
        if (ni != 1 || ns != 0 || no != 1 || in[0].nbDims != 4) return 1;
        out[0] = in[0]; out[0].d[1] = expr.constant(12); out[0].d[2] = expr.constant(320); out[0].d[3] = expr.constant(320); return 0;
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
        int n = in[0].dims.d[0];
        if (n < 1 || n > 4 || in[0].dims.d[1] != 3 || in[0].dims.d[2] != 640 || in[0].dims.d[3] != 640) return 1;
        if (out[0].dims.d[0] != n || out[0].dims.d[1] != 12 || out[0].dims.d[2] != 320 || out[0].dims.d[3] != 320) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override {
        if (onShapeChange(in, 1, out, 1)) return 1;
        int count = in[0].dims.d[0] * 320 * 320;
        int blocks = std::min((count+255)/256, 4096);
        inputQuantizeSpaceToDepth<<<blocks,256,0,stream>>>(static_cast<float const*>(inputs[0]),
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

class StemS2DCreator final : public IPluginCreatorV3One {
public:
    StemS2DCreator() {
        field_ = PluginField{"scale", nullptr, PluginFieldType::kFLOAT32, 1};
        collection_ = PluginFieldCollection{1, &field_};
    }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &collection_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        if (!fc || fc->nbFields != 1) return nullptr;
        auto const& f=fc->fields[0];
        if (!f.name || std::strcmp(f.name,"scale") || !f.data || f.type!=PluginFieldType::kFLOAT32 || f.length!=1) return nullptr;
        float scale=*static_cast<float const*>(f.data);
        if (!(scale>0 && std::isfinite(scale))) return nullptr;
        return new (std::nothrow) StemSpaceToDepthPack(scale);
    }
private:
    PluginField field_{};
    PluginFieldCollection collection_{};
};
struct Register {
    StemS2DCreator creator;
    Register() { getPluginRegistry()->registerCreator(creator,kNamespace); }
};
static Register registration;
} // namespace visdrone_stem_s2d
