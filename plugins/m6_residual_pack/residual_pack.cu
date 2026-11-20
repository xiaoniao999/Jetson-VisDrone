// Fixed C192 B4/H40/W40 postprocessing, no weight/scale or Conv changes.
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
namespace visdrone_m6_pack {
constexpr char kName[]="VisDroneM6ResidualPack";
constexpr char kNamespace[]="JetsonVisDrone";

__global__ void residualPack(__half const* x, uint32_t const* skip, uint32_t* out, float rs, float inv) {
    uint32_t word=blockIdx.x*blockDim.x+threadIdx.x;
    if(word>=4U*192U*40U*40U/4U)return;
    uint2 xb=*reinterpret_cast<uint2 const*>(x+word*4U);
    uint32_t sb=skip[word],result=0;
    __half const* v=reinterpret_cast<__half const*>(&xb);
    #pragma unroll
    for(int k=0;k<4;++k) {
        float raw=__half2float(v[k]);
        __half dq=__float2half_rn(__fmul_rn(float(int8_t(sb>>(8*k))),rs));
        __half sum=__float2half_rn(__fmaf_rn(raw,native_gate::gate(raw),__half2float(dq)));
        float scaled=__fmul_rn(__half2float(sum),inv);
        int q=__float2int_rn(fminf(127.0f,fmaxf(-128.0f,scaled)));
        result|=uint32_t(uint8_t(int8_t(q)))<<(8*k);
    }
    out[word]=result;
}

class Plugin final:public IPluginV3,public IPluginV3OneCore,public IPluginV3OneBuild,public IPluginV3OneRuntime {
    float rs_,os_;PluginField fields_[2]{};PluginFieldCollection fc_{};
public:
    Plugin(float rs,float os):rs_(rs),os_(os){}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override {
        if(t==PluginCapabilityType::kCORE)return static_cast<IPluginV3OneCore*>(this);
        if(t==PluginCapabilityType::kBUILD)return static_cast<IPluginV3OneBuild*>(this);
        if(t==PluginCapabilityType::kRUNTIME)return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone() noexcept override{return new(std::nothrow)Plugin(rs_,os_);}
    char const* getPluginName() const noexcept override{return kName;}
    char const* getPluginVersion() const noexcept override{return "1";}
    char const* getPluginNamespace() const noexcept override{return kNamespace;}
    int32_t getNbOutputs() const noexcept override{return 1;}
    int32_t getOutputDataTypes(DataType* o,int32_t no,DataType const* in,int32_t ni)const noexcept override {
        if(no!=1||ni!=2||in[0]!=DataType::kHALF)return 1;
        for(int i=1;i<ni;++i)if(in[i]!=DataType::kINT8)return 1;
        o[0]=DataType::kINT8;return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,
        DimsExprs* out,int32_t no,IExprBuilder& b)noexcept override {
        if(ni!=2||ns||no!=1||in[0].nbDims!=4)return 1;
        out[0]=in[0];out[0].d[1]=b.constant(192);return 0;
    }
    bool supportsFormatCombination(int32_t pos,DynamicPluginTensorDesc const* io,int32_t ni,int32_t no)noexcept override {
        return ni==2&&no==1&&pos>=0&&pos<=ni&&io[pos].desc.format==TensorFormat::kCHW32
            &&io[pos].desc.type==(pos==0?DataType::kHALF:DataType::kINT8);
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*,int32_t ni,DynamicPluginTensorDesc const*,int32_t no)noexcept override {
        return ni==2&&no==1?0:1;
    }
    int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,PluginTensorDesc const* out,int32_t no)noexcept override {
        if(ni!=2||no!=1)return 1;
        for(int i=0;i<=ni;++i){auto const& d=i<ni?in[i]:out[0];
            if(d.dims.nbDims!=4||d.dims.d[0]!=4||d.dims.d[1]!=192||d.dims.d[2]!=40||d.dims.d[3]!=40
                ||d.format!=TensorFormat::kCHW32||d.type!=(i==0?DataType::kHALF:DataType::kINT8))return 1;}
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in,PluginTensorDesc const* out,void const*const* inputs,
        void*const* outputs,void*,cudaStream_t stream)noexcept override {
        if(onShapeChange(in,2,out,1))return 1;
        unsigned words=4U*192U*40U*40U/4U;
        residualPack<<<(words+255)/256,256,0,stream>>>(static_cast<__half const*>(inputs[0]),
            static_cast<uint32_t const*>(inputs[1]),static_cast<uint32_t*>(outputs[0]),rs_,1.f/os_);
        return cudaPeekAtLastError()==cudaSuccess?0:1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*)noexcept override{return clone();}
    PluginFieldCollection const* getFieldsToSerialize()noexcept override {
        fields_[0]={"residual_scale",&rs_,PluginFieldType::kFLOAT32,1};
        fields_[1]={"output_scale",&os_,PluginFieldType::kFLOAT32,1};
        fc_={2,fields_};return &fc_;
    }
};
class Creator final:public IPluginCreatorV3One {
    PluginField fields_[2]{{"residual_scale",nullptr,PluginFieldType::kFLOAT32,1},
        {"output_scale",nullptr,PluginFieldType::kFLOAT32,1}};
    PluginFieldCollection fc_{2,fields_};
public:
    char const* getPluginName()const noexcept override{return kName;}
    char const* getPluginVersion()const noexcept override{return "1";}
    char const* getPluginNamespace()const noexcept override{return kNamespace;}
    PluginFieldCollection const* getFieldNames()noexcept override{return &fc_;}
    IPluginV3* createPlugin(char const*,PluginFieldCollection const* fc,TensorRTPhase)noexcept override {
        if(!fc||fc->nbFields!=2)return nullptr;
        float rs=0,os=0;unsigned seen=0;
        for(int i=0;i<2;++i){auto const& f=fc->fields[i];if(!f.name||!f.data||f.length!=1)return nullptr;
            unsigned bit=0;
            if(!std::strcmp(f.name,"residual_scale")&&f.type==PluginFieldType::kFLOAT32){rs=*static_cast<float const*>(f.data);bit=1;}
            if(!std::strcmp(f.name,"output_scale")&&f.type==PluginFieldType::kFLOAT32){os=*static_cast<float const*>(f.data);bit=2;}
            if(!bit||(seen&bit))return nullptr;seen|=bit;
        }
        if(seen!=3||!std::isfinite(rs)||!std::isfinite(os)||rs<=0||os<=0)return nullptr;
        bool valid=(rs==0.0423583984375f&&os==0.052825927734375f)
            ||(rs==0.052825927734375f&&os==0.1029052734375f)
            ||(rs==0.101806640625f&&os==0.1011962890625f)
            ||(rs==0.1011962890625f&&os==0.11572265625f);
        return valid?new(std::nothrow)Plugin(rs,os):nullptr;
    }
};
struct Register{Creator creator;Register(){getPluginRegistry()->registerCreator(creator,kNamespace);}};
static Register registration;
}
