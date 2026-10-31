// Local FP16 SiLU + INT8 residual dequantization + Add + INT8 quantization.
// Explicit CHW32 addressing includes padded channels; no allocator or global state.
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
namespace visdrone_address {
constexpr char kName[] = "VisDroneResidualQuantize";
constexpr char kNamespace[] = "JetsonVisDrone";

__global__ void residualQuantize(half const* x, int8_t const* residual, int8_t* output,
    int n, int channels, int hw, float residualScale, float outputScale)
{
    // onShapeChange admits only N<=4,C48,H160,W160. Physical C is64.
    // At most6,553,600 elements: 32-bit index/stride cannot overflow.
    constexpr uint32_t kChannelBlock = 160U * 160U * 32U;
    uint32_t count = uint32_t(n) * 64U * 160U * 160U;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < count; i += blockDim.x * gridDim.x) {
        int channel = int((i / kChannelBlock) & 1U) * 32 + int(i & 31U);
        if (channel >= channels) { output[i] = 0; continue; }
        float v = __half2float(x[i]);
        // Match the measured native Myelin SiLU+Add fusion: SiLU in FP32,
        // dequantized residual rounded to FP16, then one FP16 Add output round.
        float activated = v / (1.0F + expf(-v));
        half skip = __float2half_rn(float(residual[i]) * residualScale);
        half sum = __float2half_rn(activated + __half2float(skip));
        float scaled = __half2float(sum) / outputScale;
        int q = __float2int_rn(fminf(127.0F, fmaxf(-128.0F, scaled)));
        output[i] = int8_t(q);
    }
}

class ResidualQuantize final : public IPluginV3, public IPluginV3OneCore,
    public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    ResidualQuantize(float rs, float os) : residualScale_(rs), outputScale_(os) {}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) ResidualQuantize(residualScale_, outputScale_); }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "3"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (no != 1 || ni != 2 || in[0] != DataType::kHALF || in[1] != DataType::kINT8) return 1;
        out[0] = DataType::kINT8; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
        DimsExprs* out, int32_t no, IExprBuilder&) noexcept override {
        if (ni != 2 || ns != 0 || no != 1 || in[0].nbDims != 4 || in[1].nbDims != 4) return 1;
        out[0] = in[0]; return 0;
    }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io,
        int32_t ni, int32_t no) noexcept override {
        if (ni != 2 || no != 1 || pos < 0 || pos > 2) return false;
        return io[pos].desc.format == TensorFormat::kCHW32 &&
            io[pos].desc.type == (pos == 0 ? DataType::kHALF : DataType::kINT8);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni,
        DynamicPluginTensorDesc const*, int32_t no) noexcept override {
        return ni == 2 && no == 1 ? 0 : 1;
    }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni,
        PluginTensorDesc const* out, int32_t no) noexcept override {
        if (ni != 2 || no != 1 || in[0].dims.nbDims != 4 || in[1].dims.nbDims != 4 || out[0].dims.nbDims != 4 ||
            !std::isfinite(residualScale_) || !std::isfinite(outputScale_) || residualScale_ <= 0 || outputScale_ <= 0) return 1;
        for (int j=0; j<4; ++j)
            if (in[0].dims.d[j] <= 0 || in[0].dims.d[j] != in[1].dims.d[j] || in[0].dims.d[j] != out[0].dims.d[j]) return 1;
        if (in[0].dims.d[0] > 4 || in[0].dims.d[1] != 48 || in[0].dims.d[2] != 160 || in[0].dims.d[3] != 160) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override {
        if (onShapeChange(in, 2, out, 1)) return 1;
        auto const& d = in[0].dims;
        int64_t count = int64_t(d.d[0]) * ((d.d[1]+31)/32*32) * d.d[2] * d.d[3];
        int blocks = int(std::min<int64_t>((count+255)/256, 4096));
        residualQuantize<<<blocks, 256, 0, stream>>>(static_cast<half const*>(inputs[0]),
            static_cast<int8_t const*>(inputs[1]), static_cast<int8_t*>(outputs[0]),
            d.d[0], int(d.d[1]), int(d.d[2]*d.d[3]), residualScale_, outputScale_);
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        fields_[0] = PluginField{"residual_scale", &residualScale_, PluginFieldType::kFLOAT32, 1};
        fields_[1] = PluginField{"output_scale", &outputScale_, PluginFieldType::kFLOAT32, 1};
        collection_ = PluginFieldCollection{2, fields_}; return &collection_;
    }
private:
    float residualScale_, outputScale_;
    PluginField fields_[2]{};
    PluginFieldCollection collection_{};
};

class ResidualCreator final : public IPluginCreatorV3One {
public:
    ResidualCreator() {
        fields_[0] = PluginField{"residual_scale", nullptr, PluginFieldType::kFLOAT32, 1};
        fields_[1] = PluginField{"output_scale", nullptr, PluginFieldType::kFLOAT32, 1};
        collection_ = PluginFieldCollection{2, fields_};
    }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "3"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &collection_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        float rs=0, os=0;
        if (!fc || fc->nbFields != 2) return nullptr;
        for (int i=0; i<fc->nbFields; ++i) {
            auto const& f=fc->fields[i];
            if (!f.name || !f.data || f.type != PluginFieldType::kFLOAT32 || f.length != 1) return nullptr;
            if (std::strcmp(f.name,"residual_scale") == 0) rs=*static_cast<float const*>(f.data);
            else if (std::strcmp(f.name,"output_scale") == 0) os=*static_cast<float const*>(f.data);
            else return nullptr;
        }
        if (!(rs>0 && os>0 && std::isfinite(rs) && std::isfinite(os))) return nullptr;
        return new (std::nothrow) ResidualQuantize(rs, os);
    }
private:
    PluginField fields_[2]{};
    PluginFieldCollection collection_{};
};
ResidualCreator creator;
struct Registration {
    Registration() { getPluginRegistry()->registerCreator(creator, kNamespace); }
} registration;
} // namespace visdrone_address
