// Fixed B4 INT8 CHW32 3x3/s2 fused Conv+SiLU+Q V3 wrapper.
// Calls the exact numerical-qualified device object; original weights/scales.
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
namespace visdrone_spatial3addr {
constexpr char kName[] = "VisDroneSpatial3Address";
constexpr char kNamespace[] = "JetsonVisDrone";

extern "C" int spatial3_address_setup(int*,int*,int*);
extern "C" int spatial3_address_launch(int8_t const*,int8_t const*,float const*,float const*,float,int8_t*,int32_t*,cudaStream_t);

class Spatial3Address final : public IPluginV3, public IPluginV3OneCore,
    public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    Spatial3Address(float inverse_scale) : inverse_scale_(inverse_scale) {}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) Spatial3Address(inverse_scale_); }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (no != 1 || ni != 4 || in[0] != DataType::kINT8 || in[1] != DataType::kINT8 || in[2] != DataType::kFLOAT || in[3] != DataType::kFLOAT) return 1;
        out[0] = DataType::kINT8; return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in, int32_t ni, DimsExprs const*, int32_t ns,
        DimsExprs* out, int32_t no, IExprBuilder& expr) noexcept override {
        if (ni != 4 || ns != 0 || no != 1 || in[0].nbDims != 4) return 1;
        out[0] = in[0]; out[0].d[2]=expr.constant(80);out[0].d[3]=expr.constant(80);return 0;
    }
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* io,
        int32_t ni, int32_t no) noexcept override {
        if (ni!=4 || no!=1 || pos<0 || pos>4) return false;
        if(pos==0 || pos==4)return io[pos].desc.type==DataType::kINT8 && io[pos].desc.format==TensorFormat::kCHW32;
        return io[pos].desc.format==TensorFormat::kLINEAR && io[pos].desc.type==(pos==1?DataType::kINT8:DataType::kFLOAT);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni,
        DynamicPluginTensorDesc const*, int32_t no) noexcept override { return ni == 4 && no == 1 ? 0 : 1; }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni,
        PluginTensorDesc const* out, int32_t no) noexcept override {
        if(ni!=4 || no!=1 || in[0].dims.nbDims!=4 || out[0].dims.nbDims!=4 || inverse_scale_!=17.485591888427734f)return 1;
        int expected_in[4]={4,384,160,160},expected_out[4]={4,384,80,80};
        for(int j=0;j<4;j++)if(in[0].dims.d[j]!=expected_in[j] || out[0].dims.d[j]!=expected_out[j])return 1;
        for(int j=1;j<4;j++)if(in[j].dims.nbDims!=1 || in[j].dims.d[0]!=(j==1?1327104:384))return 1;
        int regs,local,blocks;int e=spatial3_address_setup(&regs,&local,&blocks);return e==0 && local==0 && regs<=255 && blocks>=2?0:1;
    }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override {
        return spatial3_address_launch(static_cast<int8_t const*>(inputs[0]),static_cast<int8_t const*>(inputs[1]),static_cast<float const*>(inputs[2]),static_cast<float const*>(inputs[3]),inverse_scale_,static_cast<int8_t*>(outputs[0]),nullptr,stream)==int(cudaSuccess)?0:1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        field_ = PluginField{"inverse_scale", &inverse_scale_, PluginFieldType::kFLOAT32, 1};
        collection_ = PluginFieldCollection{1, &field_}; return &collection_;
    }
private:
    float inverse_scale_;
    PluginField field_{};
    PluginFieldCollection collection_{};
};

class Spatial3AddressCreator final : public IPluginCreatorV3One {
public:
    Spatial3AddressCreator() {
        field_ = PluginField{"inverse_scale", nullptr, PluginFieldType::kFLOAT32, 1};
        collection_ = PluginFieldCollection{1, &field_};
    }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &collection_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        if (!fc || fc->nbFields != 1) return nullptr;
        auto const& f=fc->fields[0];
        if (!f.name || std::strcmp(f.name,"inverse_scale") || !f.data || f.type!=PluginFieldType::kFLOAT32 || f.length!=1) return nullptr;
        float inverse_scale=*static_cast<float const*>(f.data);
        if (inverse_scale != 17.485591888427734f) return nullptr;
        return new (std::nothrow) Spatial3Address(inverse_scale);
    }
private:
    PluginField field_{};
    PluginFieldCollection collection_{};
};
struct Register {
    Spatial3AddressCreator creator;
    Register() { getPluginRegistry()->registerCreator(creator,kNamespace); }
};
static Register registration;
} // namespace visdrone_spatial3addr
