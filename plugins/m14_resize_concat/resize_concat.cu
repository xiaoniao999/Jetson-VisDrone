// Exact INT8 nearest-neighbour x2 plus channel concatenation, B4 C768 40->80.
// Quantization remains in TensorRT. No arithmetic on INT8 payloads.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <new>
using namespace nvinfer1;
namespace visdrone_m14 {
constexpr char kName[]="VisDroneM14ResizeConcat", kNS[]="JetsonVisDrone";
__global__ void resizeConcatM14(uint4 const* a,uint4 const* b,uint4* out){
    unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr unsigned small=4*24*1600*2,large=4*24*6400*2;
    if(t<small){
        unsigned piece=t%2,p=t/2%1600,g=t/(1600*2),n=g/24,c=g%24;
        unsigned y=p/40,x=p%40,d=((n*48+c)*6400+y*160+x*2)*2+piece;
        uint4 v=a[t];out[d]=v;out[d+2]=v;out[d+160]=v;out[d+162]=v;
    }else if(t<small+large){
        unsigned i=t-small,g=i/(6400*2),n=g/24,c=g%24;
        out[(n*48+c+24)*6400*2+i%(6400*2)]=b[i];
    }
}
class Plugin final:public IPluginV3,public IPluginV3OneCore,public IPluginV3OneBuild,public IPluginV3OneRuntime{
public:
 IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override{
  if(t==PluginCapabilityType::kCORE)return static_cast<IPluginV3OneCore*>(this);
  if(t==PluginCapabilityType::kBUILD)return static_cast<IPluginV3OneBuild*>(this);
  if(t==PluginCapabilityType::kRUNTIME)return static_cast<IPluginV3OneRuntime*>(this);return nullptr;}
 IPluginV3* clone() noexcept override{return new(std::nothrow)Plugin;}
 char const* getPluginName()const noexcept override{return kName;}
 char const* getPluginVersion()const noexcept override{return "1";}
 char const* getPluginNamespace()const noexcept override{return kNS;}
 int32_t getNbOutputs()const noexcept override{return 1;}
 int32_t getOutputDataTypes(DataType* o,int32_t no,DataType const* in,int32_t ni)const noexcept override{
  if(ni!=2||no!=1||in[0]!=DataType::kINT8||in[1]!=DataType::kINT8)return 1;o[0]=DataType::kINT8;return 0;}
 int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,DimsExprs* out,int32_t no,IExprBuilder& e)noexcept override{
  if(ni!=2||no!=1||ns||in[0].nbDims!=4||in[1].nbDims!=4)return 1;
  out[0]=in[1];out[0].d[1]=e.constant(1536);return 0;}
 bool supportsFormatCombination(int32_t pos,DynamicPluginTensorDesc const* io,int32_t ni,int32_t no)noexcept override{
  return ni==2&&no==1&&pos>=0&&pos<3&&io[pos].desc.type==DataType::kINT8&&io[pos].desc.format==TensorFormat::kCHW32;}
 int32_t configurePlugin(DynamicPluginTensorDesc const*,int32_t ni,DynamicPluginTensorDesc const*,int32_t no)noexcept override{return ni==2&&no==1?0:1;}
 int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,PluginTensorDesc const* out,int32_t no)noexcept override{
  if(ni!=2||no!=1)return 1;
  for(int k=0;k<3;k++){auto const& x=k<2?in[k]:out[0];auto const& d=x.dims;
   if(x.type!=DataType::kINT8||x.format!=TensorFormat::kCHW32||d.nbDims!=4||d.d[0]!=4||d.d[1]!=(k==2?1536:768)||d.d[2]!=(k==0?40:80)||d.d[3]!=(k==0?40:80))return 1;}
  return 0;}
 int32_t enqueue(PluginTensorDesc const* in,PluginTensorDesc const* out,void const*const* inputs,void*const* outputs,void*,cudaStream_t stream)noexcept override{
  if(onShapeChange(in,2,out,1))return 1;
  resizeConcatM14<<<6000,256,0,stream>>>(static_cast<uint4 const*>(inputs[0]),static_cast<uint4 const*>(inputs[1]),static_cast<uint4*>(outputs[0]));
  return cudaPeekAtLastError()==cudaSuccess?0:1;}
 IPluginV3* attachToContext(IPluginResourceContext*)noexcept override{return clone();}
 PluginFieldCollection const* getFieldsToSerialize()noexcept override{fields_={0,nullptr};return &fields_;}
private:PluginFieldCollection fields_{};
};
class Creator final:public IPluginCreatorV3One{
public:
 char const* getPluginName()const noexcept override{return kName;}
 char const* getPluginVersion()const noexcept override{return "1";}
 char const* getPluginNamespace()const noexcept override{return kNS;}
 PluginFieldCollection const* getFieldNames()noexcept override{return &fields_;}
 IPluginV3* createPlugin(char const*,PluginFieldCollection const* f,TensorRTPhase)noexcept override{return f&&f->nbFields==0?new(std::nothrow)Plugin:nullptr;}
private:PluginFieldCollection fields_{0,nullptr};
};
struct Registration{Creator creator;Registration(){getPluginRegistry()->registerCreator(creator,kNS);}};static Registration registration;
}
