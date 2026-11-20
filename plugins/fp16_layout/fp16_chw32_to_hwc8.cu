// Pure16-bit-pattern C48 CHW32-to-HWC8 copy. No FP arithmetic or shared memory.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <new>
using namespace nvinfer1;
namespace visdrone_fp16_layout {
constexpr char kName[]="VisDroneFP16LayoutCopy";
constexpr char kNamespace[]="JetsonVisDrone";

// One CTA owns32pixels x48halves =192 aligned16B pieces.
// Warps0..3 read four pieces/pixel from C0..31; warps4..5 read two
// pieces/pixel from C32..47. Both branches are uniform within each warp.
// C48 padding occupies C48..63 in the second input block and is never read.
__global__ void copyC48ToHWC8(uint4 const* input,uint4* output) {
    uint32_t t=threadIdx.x,pixel,group,piece;
    if(t<128U) {pixel=blockIdx.x*32U+t/4U;group=0;piece=t%4U;}
    else {uint32_t u=t-128U;pixel=blockIdx.x*32U+u/2U;group=1;piece=u%2U;}
    uint32_t source=((blockIdx.z*2U+group)*25600U+pixel)*4U+piece;
    uint32_t dest=(blockIdx.z*25600U+pixel)*6U+group*4U+piece;
    output[dest]=input[source];
}

class FP16Layout final: public IPluginV3,public IPluginV3OneCore,
    public IPluginV3OneBuild,public IPluginV3OneRuntime {
public:
    explicit FP16Layout(int tile):tile_(tile){}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if(t==PluginCapabilityType::kCORE)return static_cast<IPluginV3OneCore*>(this);
        if(t==PluginCapabilityType::kBUILD)return static_cast<IPluginV3OneBuild*>(this);
        if(t==PluginCapabilityType::kRUNTIME)return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override{return new(std::nothrow) FP16Layout(tile_);}
    char const* getPluginName() const noexcept override{return kName;}
    char const* getPluginVersion() const noexcept override{return "1";}
    char const* getPluginNamespace() const noexcept override{return kNamespace;}
    int32_t getNbOutputs() const noexcept override{return 1;}
    int32_t getOutputDataTypes(DataType* out,int32_t no,DataType const* in,int32_t ni) const noexcept override {
        if(no!=1||ni!=1||in[0]!=DataType::kHALF)return 1;
        out[0]=DataType::kHALF;return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,
        DimsExprs* out,int32_t no,IExprBuilder&) noexcept override {
        if(ni!=1||ns!=0||no!=1||in[0].nbDims!=4)return 1;
        out[0]=in[0];return 0;
    }
    bool supportsFormatCombination(int32_t pos,DynamicPluginTensorDesc const* io,int32_t ni,int32_t no) noexcept override {
        if(ni!=1||no!=1||pos<0||pos>1)return false;
        return io[pos].desc.type==DataType::kHALF&&io[pos].desc.format==(pos==0?TensorFormat::kCHW32:TensorFormat::kHWC8);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*,int32_t ni,DynamicPluginTensorDesc const*,int32_t no) noexcept override {
        return ni==1&&no==1?0:1;
    }
    int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,PluginTensorDesc const* out,int32_t no) noexcept override {
        if(ni!=1||no!=1||in[0].dims.nbDims!=4||out[0].dims.nbDims!=4||tile_!=32)return 1;
        for(int j=0;j<4;++j)if(in[0].dims.d[j]<=0||in[0].dims.d[j]!=out[0].dims.d[j])return 1;
        if(in[0].dims.d[0]>4||in[0].dims.d[1]!=48||in[0].dims.d[2]!=160||in[0].dims.d[3]!=160)return 1;
        if(in[0].type!=DataType::kHALF||out[0].type!=DataType::kHALF||in[0].format!=TensorFormat::kCHW32||out[0].format!=TensorFormat::kHWC8)return 1;
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in,PluginTensorDesc const* out,void const* const* inputs,void* const* outputs,void*,cudaStream_t stream) noexcept override {
        if(onShapeChange(in,1,out,1))return 1;
        copyC48ToHWC8<<<dim3(800,1,unsigned(in[0].dims.d[0])),192,0,stream>>>(static_cast<uint4 const*>(inputs[0]),static_cast<uint4*>(outputs[0]));
        return cudaPeekAtLastError()==cudaSuccess?0:1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override{return clone();}
    PluginFieldCollection const* getFieldsToSerialize() noexcept override {
        field_=PluginField{"tile",&tile_,PluginFieldType::kINT32,1};collection_=PluginFieldCollection{1,&field_};return &collection_;
    }
private:
    int tile_;PluginField field_{};PluginFieldCollection collection_{};
};
class Creator final:public IPluginCreatorV3One {
public:
    Creator(){field_=PluginField{"tile",nullptr,PluginFieldType::kINT32,1};collection_=PluginFieldCollection{1,&field_};}
    char const* getPluginName() const noexcept override{return kName;}
    char const* getPluginVersion() const noexcept override{return "1";}
    char const* getPluginNamespace() const noexcept override{return kNamespace;}
    PluginFieldCollection const* getFieldNames() noexcept override{return &collection_;}
    IPluginV3* createPlugin(char const*,PluginFieldCollection const* fields,TensorRTPhase) noexcept override {
        if(!fields||fields->nbFields!=1)return nullptr;auto const& f=fields->fields[0];
        if(!f.name||std::strcmp(f.name,"tile")||!f.data||f.type!=PluginFieldType::kINT32||f.length!=1)return nullptr;
        int tile=*static_cast<int const*>(f.data);return tile==32?new(std::nothrow) FP16Layout(tile):nullptr;
    }
private:PluginField field_{};PluginFieldCollection collection_{};
};
struct Registration{Creator creator;Registration(){getPluginRegistry()->registerCreator(creator,kNamespace);}};
static Registration registration;
} // namespace visdrone_fp16_layout
