// C96 V3 adapter only. Device object is shared with the qualified numerical probe.
// New plugin identity; old C48 implementation and library are unchanged.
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
namespace visdrone_m4_linear_plugin {
constexpr char kName[] = "VisDroneM4Residual96";
constexpr char kNamespace[] = "JetsonVisDrone";

extern "C" int launch_m4_linear96(void const*, void const*, void*, int, float, float, cudaStream_t, void*, void*);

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
    char const* getPluginVersion() const noexcept override { return "1"; }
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
        if (in[0].dims.d[0] > 4 || in[0].dims.d[1] != 96 || in[0].dims.d[2] != 80 || in[0].dims.d[3] != 80) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override {
        if (onShapeChange(in, 2, out, 1)) return 1;
        return launch_m4_linear96(inputs[0], inputs[1], outputs[0], in[0].dims.d[0],
            residualScale_, outputScale_, stream, nullptr, nullptr) == 0 ? 0 : 1;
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
    char const* getPluginVersion() const noexcept override { return "1"; }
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
} // namespace visdrone_m4_linear_plugin
