// Exact INT8 CHW32 3x3/stride2/pad1 window materialization for two fixed shapes.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <new>
using namespace nvinfer1;
namespace visdrone_conv35 {
constexpr char kName[]="VisDroneStride2WindowPack";
constexpr char kNamespace[]="JetsonVisDrone";
template<int C,int H>
__global__ void pack(uint4 const* src,uint4* dst) {
    constexpr unsigned O=H/2, groups=C/32, vectors=4*groups*9*O*O*2;
    unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=vectors)return;
    unsigned ng=t/(O*O*2), pixel=(t/2)%(O*O), lane=t%2;
    unsigned batch=ng/(groups*9), cg=(ng%(groups*9))/9, tap=ng%9;
    int y=int(2*(pixel/O)+tap/3)-1, x=int(2*(pixel%O)+tap%3)-1;
    uint4 v=make_uint4(0,0,0,0);
    if(y>=0&&y<H&&x>=0&&x<H)v=src[(((batch*groups+cg)*H+y)*H+x)*2+lane];
    dst[t]=v;
}
class Plugin final:public IPluginV3,public IPluginV3OneCore,public IPluginV3OneBuild,public IPluginV3OneRuntime {
    int32_t c_;PluginField field_{};PluginFieldCollection fc_{};
public:
    explicit Plugin(int32_t c):c_(c){}
    IPluginCapability* getCapabilityInterface(PluginCapabilityType t)noexcept override {
        if(t==PluginCapabilityType::kCORE)return static_cast<IPluginV3OneCore*>(this);
        if(t==PluginCapabilityType::kBUILD)return static_cast<IPluginV3OneBuild*>(this);
        if(t==PluginCapabilityType::kRUNTIME)return static_cast<IPluginV3OneRuntime*>(this);
        return nullptr;
    }
    IPluginV3* clone()noexcept override{return new(std::nothrow)Plugin(c_);}
    char const* getPluginName()const noexcept override{return kName;}
    char const* getPluginVersion()const noexcept override{return "1";}
    char const* getPluginNamespace()const noexcept override{return kNamespace;}
    int32_t getNbOutputs()const noexcept override{return 1;}
    int32_t getOutputDataTypes(DataType* out,int32_t no,DataType const* in,int32_t ni)const noexcept override {
        if(ni!=1||no!=1||in[0]!=DataType::kINT8)return 1;out[0]=DataType::kINT8;return 0;
    }
    int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,DimsExprs* out,int32_t no,IExprBuilder& b)noexcept override {
        if(ni!=1||no!=1||ns||in[0].nbDims!=4)return 1;
        out[0]=in[0];out[0].d[1]=b.constant(c_*9);out[0].d[2]=b.constant(c_==384?80:40);out[0].d[3]=out[0].d[2];return 0;
    }
    bool supportsFormatCombination(int32_t pos,DynamicPluginTensorDesc const* io,int32_t ni,int32_t no)noexcept override {
        return ni==1&&no==1&&pos>=0&&pos<2&&io[pos].desc.type==DataType::kINT8&&io[pos].desc.format==TensorFormat::kCHW32;
    }
    int32_t configurePlugin(DynamicPluginTensorDesc const*,int32_t ni,DynamicPluginTensorDesc const*,int32_t no)noexcept override{return ni==1&&no==1?0:1;}
    int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,PluginTensorDesc const* out,int32_t no)noexcept override {
        if(ni!=1||no!=1)return 1;int h=c_==384?160:80;
        for(int i=0;i<2;++i){auto const& d=i?out[0]:in[0];
            if(d.dims.nbDims!=4||d.dims.d[0]!=4||d.dims.d[1]!=(i?c_*9:c_)||d.dims.d[2]!=(i?h/2:h)||d.dims.d[3]!=(i?h/2:h)
               ||d.type!=DataType::kINT8||d.format!=TensorFormat::kCHW32)return 1;}
        return 0;
    }
    int32_t enqueue(PluginTensorDesc const* in,PluginTensorDesc const* out,void const*const* inputs,void*const* outputs,void*,cudaStream_t stream)noexcept override {
        if(onShapeChange(in,1,out,1))return 1;int h=c_==384?160:80;unsigned vectors=4*c_*9*(h/2)*(h/2)/16;
        if(c_==384)pack<384,160><<<(vectors+255)/256,256,0,stream>>>(static_cast<uint4 const*>(inputs[0]),static_cast<uint4*>(outputs[0]));
        else pack<768,80><<<(vectors+255)/256,256,0,stream>>>(static_cast<uint4 const*>(inputs[0]),static_cast<uint4*>(outputs[0]));
        return cudaPeekAtLastError()==cudaSuccess?0:1;
    }
    IPluginV3* attachToContext(IPluginResourceContext*)noexcept override{return clone();}
    PluginFieldCollection const* getFieldsToSerialize()noexcept override {field_={"channels",&c_,PluginFieldType::kINT32,1};fc_={1,&field_};return &fc_;}
};
class Creator final:public IPluginCreatorV3One {
    PluginField field_{"channels",nullptr,PluginFieldType::kINT32,1};PluginFieldCollection fc_{1,&field_};
public:
    char const* getPluginName()const noexcept override{return kName;}
    char const* getPluginVersion()const noexcept override{return "1";}
    char const* getPluginNamespace()const noexcept override{return kNamespace;}
    PluginFieldCollection const* getFieldNames()noexcept override{return &fc_;}
    IPluginV3* createPlugin(char const*,PluginFieldCollection const* f,TensorRTPhase)noexcept override {
        if(!f||f->nbFields!=1||!f->fields||!f->fields[0].name||std::strcmp(f->fields[0].name,"channels")||!f->fields[0].data||f->fields[0].type!=PluginFieldType::kINT32||f->fields[0].length!=1)return nullptr;
        int32_t c=*static_cast<int32_t const*>(f->fields[0].data);return(c==384||c==768)?new(std::nothrow)Plugin(c):nullptr;
    }
};
struct Registration{Creator c;Registration(){getPluginRegistry()->registerCreator(c,kNamespace);}};
static Registration registration;
}
