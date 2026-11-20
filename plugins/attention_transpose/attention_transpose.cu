// Fixed [4,6,400,400] Half LINEAR transpose + original INT8 Q/DQ.
// mode0 preserves the failed float-division control. mode1 preserves native Half multiply rounding.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <new>
using namespace nvinfer1;
namespace visdrone_attention {
constexpr char kName[]="VisDroneAttentionTransposeQDQ",kNS[]="JetsonVisDrone";
constexpr int kDims[4]={4,6,400,400};
constexpr float kScale=0.00787353515625f; // Exact original Half bits 0x2008.
constexpr float kInverseScale=1.0f/kScale;
bool valid(PluginTensorDesc const& x){
 if(x.type!=DataType::kHALF||x.format!=TensorFormat::kLINEAR||x.dims.nbDims!=4)return false;
 for(int i=0;i<4;i++)if(x.dims.d[i]!=kDims[i])return false;return true;
}
template<int Mode>__device__ __forceinline__ __half qdq(__half x){
 float v=__half2float(x);
 float scaled=Mode==0?__fdiv_rn(v,kScale):__half2float(__hmul(x,__float2half_rn(127.0f)));
 int q=__float2int_rn(fminf(127.0f,fmaxf(-128.0f,scaled)));
 return __float2half_rn(__fmul_rn(float(q),kScale));
}
template<int Mode>__global__ void transposeQdq(__half const* in,__half* out){
 __shared__ __half tile[32][33];
 int x=int(blockIdx.x)*32+int(threadIdx.x),y=int(blockIdx.y)*32+int(threadIdx.y);
 int plane=int(blockIdx.z)*400*400;
 for(int j=0;j<32;j+=8)if(x<400&&y+j<400)tile[threadIdx.y+j][threadIdx.x]=qdq<Mode>(in[plane+(y+j)*400+x]);
 __syncthreads();
 x=int(blockIdx.y)*32+int(threadIdx.x);y=int(blockIdx.x)*32+int(threadIdx.y);
 for(int j=0;j<32;j+=8)if(x<400&&y+j<400)out[plane+(y+j)*400+x]=tile[threadIdx.x][threadIdx.y+j];
}
class Plugin final:public IPluginV3,public IPluginV3OneCore,public IPluginV3OneBuild,public IPluginV3OneRuntime{
public:
 explicit Plugin(int mode=0):mode_(mode){}
 IPluginCapability* getCapabilityInterface(PluginCapabilityType t) noexcept override{
  if(t==PluginCapabilityType::kCORE)return static_cast<IPluginV3OneCore*>(this);
  if(t==PluginCapabilityType::kBUILD)return static_cast<IPluginV3OneBuild*>(this);
  if(t==PluginCapabilityType::kRUNTIME)return static_cast<IPluginV3OneRuntime*>(this);return nullptr;}
 IPluginV3* clone() noexcept override{return new(std::nothrow)Plugin(mode_);}
 char const* getPluginName()const noexcept override{return kName;}
 char const* getPluginVersion()const noexcept override{return "1";}
 char const* getPluginNamespace()const noexcept override{return kNS;}
 int32_t getNbOutputs()const noexcept override{return 1;}
 int32_t getOutputDataTypes(DataType* o,int32_t no,DataType const* in,int32_t ni)const noexcept override{
  if(ni!=1||no!=1||in[0]!=DataType::kHALF)return 1;o[0]=DataType::kHALF;return 0;}
 int32_t getOutputShapes(DimsExprs const* in,int32_t ni,DimsExprs const*,int32_t ns,DimsExprs* out,int32_t no,IExprBuilder& e)noexcept override{
  if(ni!=1||no!=1||ns||in[0].nbDims!=4)return 1;
  out[0]=in[0];for(int i=0;i<4;i++)out[0].d[i]=e.constant(kDims[i]);return 0;}
 bool supportsFormatCombination(int32_t pos,DynamicPluginTensorDesc const* io,int32_t ni,int32_t no)noexcept override{
  return ni==1&&no==1&&pos>=0&&pos<2&&io[pos].desc.type==DataType::kHALF&&io[pos].desc.format==TensorFormat::kLINEAR;}
 int32_t configurePlugin(DynamicPluginTensorDesc const* in,int32_t ni,DynamicPluginTensorDesc const* out,int32_t no)noexcept override{
  if(ni!=1||no!=1)return 1;
  for(auto p:{in,out})if(!valid(p[0].desc))return 1;return 0;}
 int32_t onShapeChange(PluginTensorDesc const* in,int32_t ni,PluginTensorDesc const* out,int32_t no)noexcept override{
  return ni==1&&no==1&&valid(in[0])&&valid(out[0])?0:1;}
 int32_t enqueue(PluginTensorDesc const* in,PluginTensorDesc const* out,void const*const* inputs,void*const* outputs,void*,cudaStream_t stream)noexcept override{
  if(onShapeChange(in,1,out,1))return 1;
  dim3 grid(13,13,24),block(32,8);
  if(mode_==0)transposeQdq<0><<<grid,block,0,stream>>>(static_cast<__half const*>(inputs[0]),static_cast<__half*>(outputs[0]));
  else transposeQdq<1><<<grid,block,0,stream>>>(static_cast<__half const*>(inputs[0]),static_cast<__half*>(outputs[0]));
  return cudaPeekAtLastError()==cudaSuccess?0:1;}
 IPluginV3* attachToContext(IPluginResourceContext*)noexcept override{return clone();}
 PluginFieldCollection const* getFieldsToSerialize()noexcept override{field_={"arithmetic_mode",&mode_,PluginFieldType::kINT32,1};fields_={1,&field_};return &fields_;}
private:int32_t mode_;PluginField field_{};PluginFieldCollection fields_{};
};
class Creator final:public IPluginCreatorV3One{
public:
 char const* getPluginName()const noexcept override{return kName;}
 char const* getPluginVersion()const noexcept override{return "1";}
 char const* getPluginNamespace()const noexcept override{return kNS;}
 PluginFieldCollection const* getFieldNames()noexcept override{return &fields_;}
 IPluginV3* createPlugin(char const*,PluginFieldCollection const* f,TensorRTPhase)noexcept override{if(!f||f->nbFields!=1||!f->fields)return nullptr;auto const& v=f->fields[0];
  if(!v.name||std::strcmp(v.name,"arithmetic_mode")||v.type!=PluginFieldType::kINT32||v.length!=1||!v.data)return nullptr;
  int mode=*static_cast<int32_t const*>(v.data);return mode>=0&&mode<=1?new(std::nothrow)Plugin(mode):nullptr;}
private:PluginField field_{"arithmetic_mode",nullptr,PluginFieldType::kINT32,1};PluginFieldCollection fields_{1,&field_};
};
struct Registration{Creator creator;Registration(){getPluginRegistry()->registerCreator(creator,kNS);}};static Registration registration;
}
