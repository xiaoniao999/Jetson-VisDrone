// One fixed model.2.m.1 Concat/Q boundary. Original residual math stays upstream.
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
namespace visdrone_concat_pack_m1 {
constexpr char kName[] = "VisDroneConcatQuantizePackM1";
constexpr char kNamespace[] = "JetsonVisDrone";
constexpr float kScale = 0.085205078125F;

__device__ __forceinline__ uint32_t quantizeRoundedHalf(float value) {
    int q = __float2int_rn(fminf(127.0F, fmaxf(-128.0F, value)));
    return uint32_t(uint8_t(int8_t(q)));
}

__global__ void concatQuantizePack(__half const* residual, uint32_t const* conv,
                                 uint32_t* output, __half inverse) {
    constexpr uint32_t hw = 160U * 160U;
    constexpr uint32_t wordsPerGroup = hw * 8U;
    constexpr uint32_t count = 4U * 3U * wordsPerGroup;
    __half2 scale2 = __halves2half2(inverse, inverse);
    for (uint32_t word = blockIdx.x * blockDim.x + threadIdx.x; word < count;
         word += blockDim.x * gridDim.x) {
        uint32_t group = word / wordsPerGroup;
        uint32_t batch = group / 3U;
        uint32_t channel = (group - batch * 3U) * 32U + (word % 8U) * 4U;
        uint32_t pixel = (word / 8U) % hw;
        uint32_t packed;
        if (channel < 48U) {
            // HWC8 C48 has contiguous logical channels, no padding. Four halves
            // per thread keep the 8B load aligned while the output warp is 128B.
            uint32_t offset = (batch * hw + pixel) * 48U + channel;
            uint2 v = *reinterpret_cast<uint2 const*>(residual + offset);
            __half2 x = __halves2half2(__ushort_as_half(uint16_t(v.x)), __ushort_as_half(uint16_t(v.x >> 16)));
            __half2 y = __halves2half2(__ushort_as_half(uint16_t(v.y)), __ushort_as_half(uint16_t(v.y >> 16)));
            // Native Myelin residual branch: half reciprocal, half multiply
            // rounding, then round-to-nearest-even INT8. Not FP32 quantization.
            float2 a = __half22float2(__hmul2(x, scale2));
            float2 b = __half22float2(__hmul2(y, scale2));
            packed = quantizeRoundedHalf(a.x) | (quantizeRoundedHalf(a.y) << 8)
                   | (quantizeRoundedHalf(b.x) << 16) | (quantizeRoundedHalf(b.y) << 24);
        } else {
            // Preserve the Conv+SiLU+Q branch. Read only its useful C48 bytes
            // from physical C64 CHW32; write into the proper C96 Concat group.
            uint32_t c = channel - 48U;
            uint32_t source = ((batch * 2U + c / 32U) * hw + pixel) * 8U + (c % 32U) / 4U;
            packed = conv[source];
        }
        output[word] = packed;
    }
}

class ConcatQuantizePack final : public IPluginV3, public IPluginV3OneCore,
    public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    explicit ConcatQuantizePack(float scale) : scale_(scale), inverse_(__float2half_rn(1.0F / scale)) {}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) ConcatQuantizePack(scale_); }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (ni != 2 || no != 1 || in[0] != DataType::kHALF || in[1] != DataType::kINT8) return 1;
        out[0] = DataType::kINT8; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
        DimsExprs* out, int32_t no, IExprBuilder& builder) noexcept override {
        if (ni != 2 || no != 1 || ns != 0 || in[0].nbDims != 4 || in[1].nbDims != 4) return 1;
        out[0] = in[0]; out[0].d[1] = builder.constant(96); return 0;
    }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io,
        int32_t ni, int32_t no) noexcept override {
        if (ni != 2 || no != 1 || pos < 0 || pos > 2) return false;
        if (pos == 0) return io[0].desc.type == DataType::kHALF && io[0].desc.format == TensorFormat::kHWC8;
        return io[pos].desc.type == DataType::kINT8 && io[pos].desc.format == TensorFormat::kCHW32;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni,
        DynamicPluginTensorDesc const*, int32_t no) noexcept override { return ni == 2 && no == 1 ? 0 : 1; }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni,
        PluginTensorDesc const* out, int32_t no) noexcept override {
        if (ni != 2 || no != 1 || scale_ != kScale) return 1;
        for (int k = 0; k < 3; ++k) {
            auto const& d = k < 2 ? in[k].dims : out[0].dims;
            if (d.nbDims != 4 || d.d[0] != 4 || d.d[1] != (k < 2 ? 48 : 96) || d.d[2] != 160 || d.d[3] != 160) return 1;
        }
        if (in[0].type != DataType::kHALF || in[0].format != TensorFormat::kHWC8 ||
            in[1].type != DataType::kINT8 || in[1].format != TensorFormat::kCHW32 ||
            out[0].type != DataType::kINT8 || out[0].format != TensorFormat::kCHW32) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override {
        if (onShapeChange(in, 2, out, 1)) return 1;
        constexpr int words = 4 * 96 * 160 * 160 / 4;
        int blocks = std::min((words + 255) / 256, 4096);
        concatQuantizePack<<<blocks,256,0,stream>>>(static_cast<__half const*>(inputs[0]),
            static_cast<uint32_t const*>(inputs[1]), static_cast<uint32_t*>(outputs[0]), inverse_);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        field_ = PluginField{"scale", &scale_, PluginFieldType::kFLOAT32, 1};
        fields_ = PluginFieldCollection{1, &field_}; return &fields_;
    }
private:
    float scale_;
    __half inverse_;
    PluginField field_{};
    PluginFieldCollection fields_{};
};
class Creator final : public IPluginCreatorV3One {
public:
    Creator() { field_ = PluginField{"scale", nullptr, PluginFieldType::kFLOAT32, 1}; fields_ = PluginFieldCollection{1, &field_}; }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &fields_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        if (!fc || fc->nbFields != 1) return nullptr;
        auto const& f = fc->fields[0];
        if (!f.name || std::strcmp(f.name, "scale") || !f.data || f.type != PluginFieldType::kFLOAT32 || f.length != 1) return nullptr;
        float scale = *static_cast<float const*>(f.data);
        if (scale != kScale) return nullptr;
        return new (std::nothrow) ConcatQuantizePack(scale);
    }
private:
    PluginField field_{};
    PluginFieldCollection fields_{};
};
struct Register { Creator creator; Register() { getPluginRegistry()->registerCreator(creator, kNamespace); } };
static Register registration;
} // namespace visdrone_concat_pack_m1
