// C48 compact work mapping. Every thread computes four valid channels.
// Same arithmetic/scales/formats; concat copy and padding stay in the same kernel.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <new>
#include "native_gate.cuh"
using namespace nvinfer1;
namespace visdrone_m2_compact {
constexpr char kName[]="VisDroneM2CompactResidualPack";
constexpr char kNamespace[]="JetsonVisDrone";

template<bool Concat>
__global__ void residualPack(__half const* x, uint32_t const* skip, uint32_t const* branch,
                             uint32_t* out, float rs, float inv, __half halfInv) {
    constexpr uint32_t hw=160U*160U, compactWords=hw*12U;
    uint32_t word=blockIdx.x*blockDim.x+threadIdx.x;
    if(word>=4U*compactWords)return;
    uint32_t batch=word/compactWords, within=word%compactWords;
    bool tail=within>=hw*8U;
    uint32_t local=tail?within-hw*8U:within;
    uint32_t pixel=tail?local/4U:local/8U;
    uint32_t piece=tail?local%4U:local%8U;
    uint32_t channel=(tail?32U:0U)+piece*4U;
    uint32_t source=((batch*2U+(tail?1U:0U))*hw+pixel)*8U+piece;
    uint32_t result=0;
    uint2 xb=*reinterpret_cast<uint2 const*>(x+source*4U);
    uint32_t sb=skip[source];
    __half const* v=reinterpret_cast<__half const*>(&xb);
    #pragma unroll
    for(int k=0;k<4;++k) {
        float raw=__half2float(v[k]);
        __half dq=__float2half_rn(__fmul_rn(float(int8_t(sb>>(8*k))),rs));
        __half sum=__float2half_rn(__fmaf_rn(raw,native_gate::gate(raw),__half2float(dq)));
        // Existing Concat quantization rounds reciprocal and multiply to Half.
        // Standalone native Q multiplies by an FP32 reciprocal.
        float scaled=Concat?__half2float(__hmul(sum,halfInv)):__fmul_rn(__half2float(sum),inv);
        int q=__float2int_rn(fminf(127.0f,fmaxf(-128.0f,scaled)));
        result|=uint32_t(uint8_t(int8_t(q)))<<(8*k);
    }
    if constexpr(Concat) {
        uint32_t dest=((batch*3U+channel/32U)*hw+pixel)*8U+(channel%32U)/4U;
        uint32_t branchChannel=channel+48U;
        uint32_t branchDest=((batch*3U+branchChannel/32U)*hw+pixel)*8U+(branchChannel%32U)/4U;
        out[dest]=result;
        out[branchDest]=branch[source];
    } else {
        out[source]=result;
        if(tail)out[source+4U]=0; // Initialize every padding word exactly once.
    }
}

class Plugin final:public IPluginV3,public IPluginV3OneCore,public IPluginV3OneBuild,public IPluginV3OneRuntime {
    float rs_,os_;int32_t concat_;PluginField fields_[3]{};PluginFieldCollection fc_{};
public:
    Plugin(float rs,float os,int32_t concat):rs_(rs),os_(os),concat_(concat){}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if(t==PluginCapabilityType::kCORE)return static_cast<IPluginV3OneCore*>(this);
        if(t==PluginCapabilityType::kBUILD)return static_cast<IPluginV3OneBuild*>(this);
        if(t==PluginCapabilityType::kRUNTIME)return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override{return new(std::nothrow)Plugin(rs_,os_,concat_);}
    char const* getPluginName() const noexcept override{return kName;}
    char const* getPluginVersion() const noexcept override{return "1";}
    char const* getPluginNamespace() const noexcept override{return kNamespace;}
    int32_t getNbOutputs() const noexcept override{return 1;}
    int32_t getOutputDataTypes(DataType* o,int32_t no,DataType const* in,int32_t ni)const noexcept override {
        if(no!=1||ni!=2+concat_||in[0]!=DataType::kHALF)return 1;
        for(int i=1;i<ni;++i)if(in[i]!=DataType::kINT8)return 1;
        o[0]=DataType::kINT8;return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,
        DimsExprs* out,int32_t no,IExprBuilder& b)noexcept override {
        if(ni!=2+concat_||ns||no!=1||in[0].nbDims!=4)return 1;
        out[0]=in[0];out[0].d[1]=b.constant(concat_?96:48);return 0;
    }
    bool supportsFormatCombination(int32_t pos,DynamicPluginTensorDesc const* io,int32_t ni,int32_t no)noexcept override {
        return ni==2+concat_&&no==1&&pos>=0&&pos<=ni&&io[pos].desc.format==TensorFormat::kCHW32
            &&io[pos].desc.type==(pos==0?DataType::kHALF:DataType::kINT8);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*,int32_t ni,DynamicPluginTensorDesc const*,int32_t no)noexcept override {
        return ni==2+concat_&&no==1?0:1;
    }
    int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,PluginTensorDesc const* out,int32_t no)noexcept override {
        if(ni!=2+concat_||no!=1)return 1;
        for(int i=0;i<=ni;++i){auto const& d=i<ni?in[i]:out[0];
            if(d.dims.nbDims!=4||d.dims.d[0]!=4||d.dims.d[1]!=(i==ni&&concat_?96:48)||d.dims.d[2]!=160||d.dims.d[3]!=160
                ||d.format!=TensorFormat::kCHW32||d.type!=(i==0?DataType::kHALF:DataType::kINT8))return 1;}
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in,PluginTensorDesc const* out,void const*const* inputs,
        void*const* outputs,void*,cudaStream_t stream)noexcept override {
        if(onShapeChange(in,2+concat_,out,1))return 1;
        unsigned words=4U*48U*160U*160U/4U;
        if(concat_)residualPack<true><<<(words+255)/256,256,0,stream>>>(static_cast<__half const*>(inputs[0]),
            static_cast<uint32_t const*>(inputs[1]),static_cast<uint32_t const*>(inputs[2]),static_cast<uint32_t*>(outputs[0]),rs_,1.f/os_,__float2half_rn(1.f/os_));
        else residualPack<false><<<(words+255)/256,256,0,stream>>>(static_cast<__half const*>(inputs[0]),
            static_cast<uint32_t const*>(inputs[1]),nullptr,static_cast<uint32_t*>(outputs[0]),rs_,1.f/os_,__float2half_rn(1.f/os_));
        return cudaPeekAtLastError()==cudaSuccess?0:1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*)noexcept override{return clone();}
    PluginFieldCollection const* getFieldsToSerialize()noexcept override {
        fields_[0]={"residual_scale",&rs_,PluginFieldType::kFLOAT32,1};
        fields_[1]={"output_scale",&os_,PluginFieldType::kFLOAT32,1};
        fields_[2]={"concat",&concat_,PluginFieldType::kINT32,1};fc_={3,fields_};return &fc_;
    }
};
class Creator final:public IPluginCreatorV3One {
    PluginField fields_[3]{{"residual_scale",nullptr,PluginFieldType::kFLOAT32,1},
        {"output_scale",nullptr,PluginFieldType::kFLOAT32,1},{"concat",nullptr,PluginFieldType::kINT32,1}};
    PluginFieldCollection fc_{3,fields_};
public:
    char const* getPluginName()const noexcept override{return kName;}
    char const* getPluginVersion()const noexcept override{return "1";}
    char const* getPluginNamespace()const noexcept override{return kNamespace;}
    PluginFieldCollection const* getFieldNames()noexcept override{return &fc_;}
    IPluginV3* createPlugin(char const*,PluginFieldCollection const* fc,TensorRTPhase)noexcept override {
        if(!fc||fc->nbFields!=3)return nullptr;
        float rs=0,os=0;int32_t cat=-1;unsigned seen=0;
        for(int i=0;i<3;++i){auto const& f=fc->fields[i];if(!f.name||!f.data||f.length!=1)return nullptr;
            unsigned bit=0;
            if(!std::strcmp(f.name,"residual_scale")&&f.type==PluginFieldType::kFLOAT32){rs=*static_cast<float const*>(f.data);bit=1;}
            if(!std::strcmp(f.name,"output_scale")&&f.type==PluginFieldType::kFLOAT32){os=*static_cast<float const*>(f.data);bit=2;}
            if(!std::strcmp(f.name,"concat")&&f.type==PluginFieldType::kINT32){cat=*static_cast<int32_t const*>(f.data);bit=4;}
            if(!bit||(seen&bit))return nullptr;seen|=bit;
        }
        if(seen!=7||!std::isfinite(rs)||!std::isfinite(os)||rs<=0||os<=0||(cat!=0&&cat!=1))return nullptr;
        // Only the four original scale pairs are supported by this experiment.
        bool valid=(!cat&&((rs==0.0406494140625f&&os==0.04254150390625f)||(rs==0.020538330078125f&&os==0.046875f)))
            ||(cat&&((rs==0.04254150390625f&&os==0.07818603515625f)||(rs==0.046875f&&os==0.085205078125f)));
        return valid?new(std::nothrow)Plugin(rs,os,cat):nullptr;
    }
};
struct Register{Creator creator;Register(){getPluginRegistry()->registerCreator(creator,kNamespace);}};
static Register registration;
}
