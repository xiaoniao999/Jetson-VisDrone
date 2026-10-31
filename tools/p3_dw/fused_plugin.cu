// V3 wrapper around the exact numerical-qualified device object. B4 only.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
using namespace nvinfer1;
namespace visdrone_p3_dw {
__global__ void depthwiseSilu8x8C32(int8_t const*,int8_t const*,float const*,float const*,__half*,__half*);
constexpr char NAME[]="VisDroneP3DepthwiseSiLU",SPACE[]="JetsonVisDrone";
using Weights=std::array<int32_t,3456>;using Params=std::array<float,384>;
class Fused final:public IPluginV3,public IPluginV3OneCore,public IPluginV3OneBuild,public IPluginV3OneRuntime {
    Weights w_;Params scale_,bias_;int8_t* dw_{};float* ds_{};float* db_{};
    std::array<PluginField,3> fields_{};PluginFieldCollection fc_{};
    bool upload() noexcept {
        std::array<int8_t,3456> tap{};for(int c=0;c<384;++c)for(int k=0;k<9;++k)tap[k*384+c]=int8_t(w_[c*9+k]);
        return cudaMalloc(&dw_,tap.size())==cudaSuccess&&cudaMalloc(&ds_,sizeof(scale_))==cudaSuccess&&cudaMalloc(&db_,sizeof(bias_))==cudaSuccess&&cudaMemcpy(dw_,tap.data(),tap.size(),cudaMemcpyHostToDevice)==cudaSuccess&&cudaMemcpy(ds_,scale_.data(),sizeof(scale_),cudaMemcpyHostToDevice)==cudaSuccess&&cudaMemcpy(db_,bias_.data(),sizeof(bias_),cudaMemcpyHostToDevice)==cudaSuccess;
    }
public:
    Fused(Weights const&w,Params const&s,Params const&b):w_(w),scale_(s),bias_(b){}
    ~Fused() override{if(dw_)cudaFree(dw_);if(ds_)cudaFree(ds_);if(db_)cudaFree(db_);}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override{
        if(t==PluginCapabilityType::kCORE)return static_cast<IPluginV3OneCore*>(this);
        if(t==PluginCapabilityType::kBUILD)return static_cast<IPluginV3OneBuild*>(this);
        if(t==PluginCapabilityType::kRUNTIME)return static_cast<IPluginV3OneRuntime*>(this);return nullptr;
    }
    IPluginV3* clone() noexcept override{return new(std::nothrow)Fused(w_,scale_,bias_);}
    char const*getPluginName()const noexcept override{return NAME;}
    char const*getPluginVersion()const noexcept override{return "1";}
    char const*getPluginNamespace()const noexcept override{return SPACE;}
    int32_t getNbOutputs()const noexcept override{return 1;}
    int32_t getOutputDataTypes(DataType*out,int32_t no,DataType const*in,int32_t ni)const noexcept override{
        if(ni!=1||no!=1||in[0]!=DataType::kINT8)return 1;out[0]=DataType::kHALF;return 0;
    }
    int32_t getOutputShapes(DimsExprs const*in,int32_t ni,DimsExprs const*,int32_t ns,DimsExprs*out,int32_t no,IExprBuilder&)noexcept override{
        if(ni!=1||no!=1||ns!=0||in[0].nbDims!=4)return 1;out[0]=in[0];return 0;
    }
    bool supportsFormatCombination(int32_t p,DynamicPluginTensorDesc const*io,int32_t ni,int32_t no)noexcept override{
        if(ni!=1||no!=1||p<0||p>1)return false;
        return p==0?io[0].desc.type==DataType::kINT8&&io[0].desc.format==TensorFormat::kHWC16:io[1].desc.type==DataType::kHALF&&io[1].desc.format==TensorFormat::kHWC8;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*,int32_t ni,DynamicPluginTensorDesc const*,int32_t no)noexcept override{return ni==1&&no==1?0:1;}
    int32_t onShapeChange(PluginTensorDesc const*in,int32_t ni,PluginTensorDesc const*out,int32_t no)noexcept override{
        if(ni!=1||no!=1||in[0].dims.nbDims!=4||out[0].dims.nbDims!=4)return 1;
        int shape[]={4,384,80,80};for(int i=0;i<4;++i)if(in[0].dims.d[i]!=shape[i]||out[0].dims.d[i]!=shape[i])return 1;return 0;
    }
    int32_t enqueue(PluginTensorDesc const*in,PluginTensorDesc const*out,void const*const*inputs,void*const*outputs,void*,cudaStream_t stream)noexcept override{
        if(onShapeChange(in,1,out,1)||!dw_||!ds_||!db_)return 1;
        depthwiseSilu8x8C32<<<4800,256,0,stream>>>(static_cast<int8_t const*>(inputs[0]),dw_,ds_,db_,static_cast<__half*>(outputs[0]),nullptr);
        return cudaPeekAtLastError()==cudaSuccess?0:1;
    }
    IPluginV3*attachToContext(IPluginResourceContext*)noexcept override{
        auto*p=new(std::nothrow)Fused(w_,scale_,bias_);if(p&&!p->upload()){delete p;p=nullptr;}return p;
    }
    PluginFieldCollection const*getFieldsToSerialize()noexcept override{
        fields_[0]=PluginField{"weights",w_.data(),PluginFieldType::kINT32,3456};fields_[1]=PluginField{"scales",scale_.data(),PluginFieldType::kFLOAT32,384};fields_[2]=PluginField{"bias",bias_.data(),PluginFieldType::kFLOAT32,384};fc_={3,fields_.data()};return &fc_;
    }
};
class Creator final:public IPluginCreatorV3One {
    std::array<PluginField,3> fields_{{{"weights",nullptr,PluginFieldType::kINT32,3456},{"scales",nullptr,PluginFieldType::kFLOAT32,384},{"bias",nullptr,PluginFieldType::kFLOAT32,384}}};PluginFieldCollection fc_{3,fields_.data()};
public:
    char const*getPluginName()const noexcept override{return NAME;}char const*getPluginVersion()const noexcept override{return "1";}char const*getPluginNamespace()const noexcept override{return SPACE;}
    PluginFieldCollection const*getFieldNames()noexcept override{return &fc_;}
    IPluginV3*createPlugin(char const*,PluginFieldCollection const*fc,TensorRTPhase)noexcept override{
        if(!fc||fc->nbFields!=3)return nullptr;Weights w{};Params s{},b{};int mask=0;
        for(int i=0;i<3;++i){auto const&f=fc->fields[i];if(!f.name||!f.data)return nullptr;
            if(!std::strcmp(f.name,"weights")&&f.type==PluginFieldType::kINT32&&f.length==3456&&!(mask&1)){std::memcpy(w.data(),f.data,sizeof(w));mask|=1;}
            else if(!std::strcmp(f.name,"scales")&&f.type==PluginFieldType::kFLOAT32&&f.length==384&&!(mask&2)){std::memcpy(s.data(),f.data,sizeof(s));mask|=2;}
            else if(!std::strcmp(f.name,"bias")&&f.type==PluginFieldType::kFLOAT32&&f.length==384&&!(mask&4)){std::memcpy(b.data(),f.data,sizeof(b));mask|=4;}else return nullptr;
        }
        if(mask!=7)return nullptr;for(auto v:w)if(v< -128||v>127)return nullptr;for(auto v:s)if(!std::isfinite(v)||v<=0)return nullptr;for(auto v:b)if(!std::isfinite(v))return nullptr;
        return new(std::nothrow)Fused(w,s,b);
    }
};
struct Register{Creator creator;Register(){getPluginRegistry()->registerCreator(creator,SPACE);}};static Register registration;
}
