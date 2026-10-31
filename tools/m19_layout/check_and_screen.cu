// Exact source inclusion; device SASS must match the untouched plugin before execution.
#include "bitcopy.cu"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <iomanip>
namespace fs=std::filesystem;
void require(bool b,char const*s){if(!b)throw std::runtime_error(s);}
void cu(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
std::vector<char> load(fs::path p){std::ifstream f(p,std::ios::binary);require(bool(f),"File missing");return {(std::istreambuf_iterator<char>(f)),{}};}
void save(fs::path p,std::vector<char>const&v){std::ofstream f(p,std::ios::binary);f.write(v.data(),v.size());require(bool(f),"Write failed");}
struct Logger:nvinfer1::ILogger{void log(Severity s,char const*t)noexcept override{if(s<=Severity::kWARNING)std::cerr<<t<<'\n';}};
int main(int argc,char**argv)try{
 require(argc==3,"Usage: check_and_screen study new_output");fs::path r=argv[1],out=argv[2];require(!fs::exists(out),"Already ran");fs::create_directory(out);
 cudaFuncAttributes attr{};cu(cudaFuncGetAttributes(&attr,visdrone_m19_layout::copyM19ToHWC8));require(attr.numRegs==12&&attr.sharedSizeBytes==0&&attr.localSizeBytes==0,"Kernel resources differ");
 std::ofstream csv(out/"times.csv");csv<<"channels,round,label,chunks,launches_per_chunk,mean_kernel_ms,graph_nodes\n"<<std::setprecision(12);
 Logger logger;std::unique_ptr<nvinfer1::IRuntime> rt(nvinfer1::createInferRuntime(logger));require(bool(rt),"Runtime failed");
 for(int c:{384,768}){
  size_t bytes=size_t(4)*c*1600*2;void *input{},*allocation{};cu(cudaMalloc(&input,bytes));cu(cudaMalloc(&allocation,bytes+512));auto output=static_cast<char*>(allocation)+256;cudaStream_t stream{};cu(cudaStreamCreate(&stream));
  for(std::string mode:{"all_bits","address_random","finite"}){
   auto folder=r/"fixtures"/("c"+std::to_string(c)+"_"+mode);auto data=load(folder/"a.bin"),expected=load(folder/"expected.bin");require(data.size()==bytes&&expected.size()==bytes,"Wrong byte count");cu(cudaMemcpyAsync(input,data.data(),bytes,cudaMemcpyHostToDevice,stream));cu(cudaMemsetAsync(allocation,0x69,bytes+512,stream));
   visdrone_m19_layout::copyM19ToHWC8<<<dim3(25,c/32,4),256,0,stream>>>(static_cast<uint4 const*>(input),reinterpret_cast<uint4*>(output),unsigned(c/32));cu(cudaGetLastError());cu(cudaStreamSynchronize(stream));
   std::vector<char> actual(bytes),guards(bytes+512),unchanged(bytes);cu(cudaMemcpy(actual.data(),output,bytes,cudaMemcpyDeviceToHost));cu(cudaMemcpy(guards.data(),allocation,bytes+512,cudaMemcpyDeviceToHost));cu(cudaMemcpy(unchanged.data(),input,bytes,cudaMemcpyDeviceToHost));require(actual==expected&&unchanged==data,"Bit oracle or input mutation mismatch");for(size_t i=0;i<256;++i)require(static_cast<unsigned char>(guards[i])==0x69&&static_cast<unsigned char>(guards[bytes+256+i])==0x69,"Output guard changed");save(out/("bits_c"+std::to_string(c)+"_"+mode+".bin"),actual);
  }
  auto engineData=load(r/"build"/("c"+std::to_string(c)+"_reference")/"model.engine");std::unique_ptr<nvinfer1::ICudaEngine> engine(rt->deserializeCudaEngine(engineData.data(),engineData.size()));require(bool(engine),"Deserialize failed");require(engine->getNbIOTensors()==2&&engine->getTensorFormat("a")==nvinfer1::TensorFormat::kCHW32&&engine->getTensorFormat("cls")==nvinfer1::TensorFormat::kHWC8,"Native format differs");std::unique_ptr<nvinfer1::IExecutionContext> ctx(engine->createExecutionContext());require(bool(ctx)&&ctx->setTensorAddress("a",input)&&ctx->setTensorAddress("cls",output),"Context binding failed");
  require(ctx->enqueueV3(stream),"Reference initial enqueue failed");cu(cudaStreamSynchronize(stream));auto expected=load(r/"fixtures"/("c"+std::to_string(c)+"_finite")/"expected.bin");std::vector<char> native(bytes);cu(cudaMemcpy(native.data(),output,bytes,cudaMemcpyDeviceToHost));require(native==expected,"Native finite output mismatch");save(out/("reference_c"+std::to_string(c)+"_finite.bin"),native);
  cudaGraph_t graphs[2]{};cudaGraphExec_t executables[2]{};size_t nodes[2]{};
  for(int label=0;label<2;++label){cu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));if(label==0)require(ctx->enqueueV3(stream),"Reference capture failed");else visdrone_m19_layout::copyM19ToHWC8<<<dim3(25,c/32,4),256,0,stream>>>(static_cast<uint4 const*>(input),reinterpret_cast<uint4*>(output),unsigned(c/32));cu(cudaGetLastError());cu(cudaStreamEndCapture(stream,&graphs[label]));cu(cudaGraphGetNodes(graphs[label],nullptr,&nodes[label]));require(nodes[label]==1,"Expected one copy node per Graph");cu(cudaGraphInstantiate(&executables[label],graphs[label],0));}
  cudaEvent_t start{},end{};cu(cudaEventCreate(&start));cu(cudaEventCreate(&end));int order[8]={0,1,1,0,0,1,1,0};
  for(int round=0;round<8;++round){int label=order[round];for(int i=0;i<200;++i)cu(cudaGraphLaunch(executables[label],stream));cu(cudaStreamSynchronize(stream));double sum=0;for(int chunk=0;chunk<50;++chunk){cu(cudaEventRecord(start,stream));for(int i=0;i<100;++i)cu(cudaGraphLaunch(executables[label],stream));cu(cudaEventRecord(end,stream));cu(cudaEventSynchronize(end));float ms{};cu(cudaEventElapsedTime(&ms,start,end));sum+=ms/100;}
   csv<<c<<','<<round+1<<','<<(label?"candidate":"reference")<<",50,100,"<<sum/50<<','<<nodes[label]<<'\n';csv.flush();std::cout<<c<<' '<<round+1<<' '<<(label?"candidate":"reference")<<' '<<sum/50<<"ms\n"<<std::flush;
  }
  cu(cudaEventDestroy(start));cu(cudaEventDestroy(end));for(int i=0;i<2;++i){cu(cudaGraphExecDestroy(executables[i]));cu(cudaGraphDestroy(graphs[i]));}ctx.reset();engine.reset();cu(cudaStreamDestroy(stream));cu(cudaFree(allocation));cu(cudaFree(input));
 }
 std::ofstream complete(out/"COMPLETE.json");complete<<"{\"status\":\"all_candidate_bits_and_native_finite_equal_paired_micro_screen_complete\",\"formal_model_FPS\":false,\"kernel_registers\":"<<attr.numRegs<<"}\n";return 0;
}catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 1;}
