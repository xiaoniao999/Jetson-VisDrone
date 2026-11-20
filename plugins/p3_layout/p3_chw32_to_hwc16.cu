// Pure byte-preserving fixed-shape INT8 CHW32 to HWC16 boundary copy.
// No quantization arithmetic, convolution, weight or scale change.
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
namespace visdrone_p3_layout {
constexpr char kName[] = "VisDroneP3Layout";
constexpr char kNamespace[] = "JetsonVisDrone";

// A tile moves32 pixels x128channels. Each lane loads one aligned16B piece.
// Shared row stride10uint4 is chosen from an8-lane/128B bank-address model.
// Actual SASS transaction width and hardware conflicts still need validation.
__global__ void transposeC32ToHWC16(uint4 const* input, uint4* output) {
    __shared__ uint4 tile[32][10];
    unsigned tid=threadIdx.x;
    unsigned inPixel=blockIdx.x*32U+(tid/2U)%32U;
    unsigned channel32=blockIdx.y*4U+tid/64U;
    unsigned half=tid%2U;
    unsigned part=2U*(tid/64U)+half;
    unsigned source=((blockIdx.z*12U+channel32)*6400U+inPixel)*2U+half;
    tile[(tid/2U)%32U][part]=input[source];
    __syncthreads();
    unsigned outPixel=blockIdx.x*32U+tid/8U;
    unsigned outPart=blockIdx.y*8U+tid%8U;
    output[(blockIdx.z*6400U+outPixel)*24U+outPart]=tile[tid/8U][tid%8U];
}

class P3Layout final : public IPluginV3, public IPluginV3OneCore,
    public IPluginV3OneBuild, public IPluginV3OneRuntime {
public:
    P3Layout(int tile) : tile_(tile) {}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if (t == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
        if (t == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
        if (t == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override { return new (std::nothrow) P3Layout(tile_); }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    int32_t getNbOutputs() const noexcept override { return 1; }
    int32_t getOutputDataTypes(DataType* out, int32_t no, DataType const* in, int32_t ni) const noexcept override {
        if (no != 1 || ni != 1 || in[0] != DataType::kINT8) return 1;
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
        return pos == 0 ? io[0].desc.type == DataType::kINT8 && io[0].desc.format == TensorFormat::kCHW32
                        : io[1].desc.type == DataType::kINT8 && io[1].desc.format == TensorFormat::kHWC16;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*, int32_t ni,
        DynamicPluginTensorDesc const*, int32_t no) noexcept override { return ni == 1 && no == 1 ? 0 : 1; }
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t ni,
        PluginTensorDesc const* out, int32_t no) noexcept override {
        if (ni != 1 || no != 1 || in[0].dims.nbDims != 4 || out[0].dims.nbDims != 4 ||
            tile_ != 32) return 1;
        for (int j=0; j<4; ++j)
            if (in[0].dims.d[j] <= 0 || in[0].dims.d[j] != out[0].dims.d[j]) return 1;
        if (in[0].dims.d[0] > 4 || in[0].dims.d[1] != 384 || in[0].dims.d[2] != 80 || in[0].dims.d[3] != 80) return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in, PluginTensorDesc const* out, void const* const* inputs,
        void* const* outputs, void*, cudaStream_t stream) noexcept override {
        if (onShapeChange(in, 1, out, 1)) return 1;
        dim3 grid(200,3,unsigned(in[0].dims.d[0]));
        transposeC32ToHWC16<<<grid,256,0,stream>>>(static_cast<uint4 const*>(inputs[0]),static_cast<uint4*>(outputs[0]));
        return cudaPeekAtLastError() == cudaSuccess ? 0 : 1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        field_ = PluginField{"tile", &tile_, PluginFieldType::kINT32, 1};
        collection_ = PluginFieldCollection{1, &field_}; return &collection_;
    }
private:
    int tile_;
    PluginField field_{};
    PluginFieldCollection collection_{};
};

class P3LayoutCreator final : public IPluginCreatorV3One {
public:
    P3LayoutCreator() {
        field_ = PluginField{"tile", nullptr, PluginFieldType::kINT32, 1};
        collection_ = PluginFieldCollection{1, &field_};
    }
    char const* getPluginName() const noexcept override { return kName; }
    char const* getPluginVersion() const noexcept override { return "1"; }
    char const* getPluginNamespace() const noexcept override { return kNamespace; }
    PluginFieldCollection const* getFieldNames() noexcept override { return &collection_; }
    IPluginV3* createPlugin(char const*, PluginFieldCollection const* fc, TensorRTPhase) noexcept override {
        if (!fc || fc->nbFields != 1) return nullptr;
        auto const& f=fc->fields[0];
        if (!f.name || std::strcmp(f.name,"tile") || !f.data || f.type!=PluginFieldType::kINT32 || f.length!=1) return nullptr;
        int tile=*static_cast<int const*>(f.data);
        if (tile != 32) return nullptr;
        return new (std::nothrow) P3Layout(tile);
    }
private:
    PluginField field_{};
    PluginFieldCollection collection_{};
};
struct Register {
    P3LayoutCreator creator;
    Register() { getPluginRegistry()->registerCreator(creator,kNamespace); }
};
static Register registration;
} // namespace visdrone_p3_layout
