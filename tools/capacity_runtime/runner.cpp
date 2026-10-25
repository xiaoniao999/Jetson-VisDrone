// Independent fixed-batch capacity probe. Accepted production sources are read-only.
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>
#include <opencv2/imgcodecs.hpp>
#include "cuda_image_preprocess.hpp"
#include "raw_quality_output.hpp"
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <sstream>
#include <thread>
#include <vector>

namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
constexpr std::size_t kInput=3*640*640,kOutput=15*8400;
long long monoNs(){return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();}
long long epochNs(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
void require(bool ok,const std::string& text){if(!ok)throw std::runtime_error(text);}
void cudaCheck(cudaError_t status,const char* operation){if(status!=cudaSuccess)throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(status));}
struct Logger:nvinfer1::ILogger {
 void log(Severity severity,const char* text) noexcept override {
  if(severity<=Severity::kWARNING)std::cerr<<"TensorRT ["<<int(severity)<<"] "<<text<<'\n';
 }
};
std::vector<char> bytes(const fs::path& path){
 std::ifstream f(path,std::ios::binary|std::ios::ate);require(bool(f),"Cannot read "+path.string());
 auto size=f.tellg();require(size>0,"Empty input file");std::vector<char> data(static_cast<std::size_t>(size));
 f.seekg(0);require(bool(f.read(data.data(),size)),"Short input read");return data;
}
struct Slot {
 std::unique_ptr<nvinfer1::IExecutionContext> context;
 cudaStream_t stream=nullptr;cudaEvent_t start=nullptr,end=nullptr;
 float* input=nullptr;float* output=nullptr;float* hostOutput=nullptr;
 bool busy=false;std::uint64_t job=0;long long submitted=0;
 Slot(nvinfer1::ICudaEngine& engine,int batch,nvinfer1::ProfilingVerbosity nvtx){
  context.reset(engine.createExecutionContext());require(bool(context),"Context allocation failed");
  require(context->setNvtxVerbosity(nvtx)&&context->getNvtxVerbosity()==nvtx,"NVTX verbosity rejected");
  require(context->getProfiler()==nullptr,"Profiler must remain detached in this runner");
  cudaCheck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
  cudaCheck(cudaEventCreate(&start),"start event");cudaCheck(cudaEventCreate(&end),"end event");
  cudaCheck(cudaMalloc(reinterpret_cast<void**>(&input),batch*kInput*sizeof(float)),"input allocation");
  cudaCheck(cudaMalloc(reinterpret_cast<void**>(&output),batch*kOutput*sizeof(float)),"output allocation");
  cudaCheck(cudaMallocHost(reinterpret_cast<void**>(&hostOutput),batch*kOutput*sizeof(float)),"pinned output allocation");
  require(context->setTensorAddress("images",input)&&context->setTensorAddress("output0",output),"Tensor address rejected");
 }
 ~Slot(){
  if(stream)cudaStreamSynchronize(stream);
  context.reset();
  if(hostOutput)cudaFreeHost(hostOutput);if(output)cudaFree(output);if(input)cudaFree(input);
  if(end)cudaEventDestroy(end);if(start)cudaEventDestroy(start);if(stream)cudaStreamDestroy(stream);
 }
 void submit(std::uint64_t id){
  require(!busy,"Reused busy execution context");job=id;submitted=monoNs();
  cudaCheck(cudaEventRecord(start,stream),"start record");
  require(context->enqueueV3(stream),"enqueueV3 failed");
  cudaCheck(cudaEventRecord(end,stream),"end record");busy=true;
 }
 bool ready(){auto s=cudaEventQuery(end);if(s==cudaErrorNotReady)return false;cudaCheck(s,"completion query");return true;}
};
struct Engine {
 Logger logger;std::unique_ptr<nvinfer1::IRuntime> runtime;std::unique_ptr<nvinfer1::ICudaEngine> engine;
 Engine(const fs::path& path,int batch){
  cudaCheck(cudaSetDevice(0),"set GPU0");require(initLibNvInferPlugins(&logger,""),"Plugin registry init failed");
  runtime.reset(nvinfer1::createInferRuntime(logger));require(bool(runtime),"Runtime creation failed");
  auto data=bytes(path);engine.reset(runtime->deserializeCudaEngine(data.data(),data.size()));require(bool(engine),"Deserialization failed");
  require(engine->getNbIOTensors()==2,"Exactly two IO bindings required");
  for(auto name:{"images","output0"}){
   require(engine->getTensorDataType(name)==nvinfer1::DataType::kFLOAT&&engine->getTensorFormat(name)==nvinfer1::TensorFormat::kLINEAR,
      "Linear FP32 IO required");
   require(engine->getTensorLocation(name)==nvinfer1::TensorLocation::kDEVICE,"Device binding required");
  }
  auto a=engine->getTensorShape("images"),b=engine->getTensorShape("output0");
  require(a.nbDims==4&&a.d[0]==batch&&a.d[1]==3&&a.d[2]==640&&a.d[3]==640,"Wrong fixed input shape");
  require(b.nbDims==3&&b.d[0]==batch&&b.d[1]==15&&b.d[2]==8400,"Wrong raw O2M output shape");
  std::cout<<"Engine auxiliary streams per context: "<<engine->getNbAuxStreams()
   <<", context device-memory requirement bytes: "<<engine->getDeviceMemorySizeV2()<<'\n';
 }
};
struct Options {
 fs::path engine,out,input,imageList;std::string mode="benchmark",nvtx="none";
 int batch=1,contexts=1,duration=10000,minimum=400,warmup=2000,dump=8;
};
Options parse(int argc,char**argv){
 require(argc>=3,"capacity_runner ENGINE OUTPUT [options]");Options o;o.engine=argv[1];o.out=argv[2];
 std::map<std::string,bool> seen;
 for(int i=3;i<argc;i+=2){
  std::string k=argv[i];require(i+1<argc&&!seen[k],"Missing/duplicate option "+k);seen[k]=true;std::string v=argv[i+1];
  if(k=="--mode")o.mode=v;else if(k=="--input")o.input=v;else if(k=="--image-list")o.imageList=v;else if(k=="--nvtx")o.nvtx=v;
  else if(k=="--batch")o.batch=std::stoi(v);else if(k=="--contexts")o.contexts=std::stoi(v);
  else if(k=="--duration-ms")o.duration=std::stoi(v);else if(k=="--min-jobs")o.minimum=std::stoi(v);
  else if(k=="--warmup-ms")o.warmup=std::stoi(v);else if(k=="--dump-input-count")o.dump=std::stoi(v);
  else throw std::runtime_error("Unknown option "+k);
 }
 require((o.batch==1||o.batch==2||o.batch==4)&&(o.contexts==1||o.contexts==2),"Unsupported batch/context");
 require(o.duration>=1000&&o.minimum>=100&&o.warmup>=1000,"Insufficient experimental duration/count/warmup");
 require(o.mode=="benchmark"||o.mode=="quality","Unknown mode");
 require(o.nvtx=="none"||o.nvtx=="detailed","Unknown NVTX verbosity");
 require(!fs::exists(o.out),"Choose a new output directory");return o;
}
struct Row {std::uint64_t job;int context;long long submitted,completed;float gpu;};
nvinfer1::ProfilingVerbosity nvtx(const Options&o){return o.nvtx=="none"?nvinfer1::ProfilingVerbosity::kNONE:nvinfer1::ProfilingVerbosity::kDETAILED;}
void benchmark(const Options&o,Engine&e){
 auto data=bytes(o.input);require(data.size()==o.batch*kInput*sizeof(float),"Fixed input byte size differs");
 for(std::size_t i=0;i<data.size()/sizeof(float);++i){
  float value;std::memcpy(&value,data.data()+i*sizeof(float),sizeof(float));
  require(std::isfinite(value)&&value>=0&&value<=1,"Invalid normalized FP32 input");
 }
 std::vector<std::unique_ptr<Slot>> slots;
 for(int i=0;i<o.contexts;++i){
  slots.emplace_back(std::make_unique<Slot>(*e.engine,o.batch,nvtx(o)));
  cudaCheck(cudaMemcpy(slots.back()->input,data.data(),data.size(),cudaMemcpyHostToDevice),"Preload input");
 }
 data.clear();data.shrink_to_fit();
 std::size_t warmSubmitted=0,warmCompleted=0;auto warmStart=monoNs();
 bool running=true;
 while(running){
  running=false;bool progressed=false;
  for(auto&s:slots){
   if(s->busy&&s->ready()){s->busy=false;++warmCompleted;progressed=true;}
   if(!s->busy&&(monoNs()-warmStart<o.warmup*1000000LL||warmSubmitted<50)){s->submit(warmSubmitted++);progressed=true;}
   running=running||s->busy;
  }
  if(!progressed)std::this_thread::sleep_for(std::chrono::microseconds(50));
 }
 require(warmSubmitted==warmCompleted,"Warmup not drained");
 std::vector<Row> rows;rows.reserve(25000);std::uint64_t submitted=0,completed=0;
 auto startEpoch=epochNs(),start=monoNs();running=true;
 while(running){
  require(monoNs()-start<180000000000LL,"Capacity watchdog exceeded 180 seconds");
  running=false;bool progressed=false;
  for(int i=0;i<o.contexts;++i){auto&s=*slots[i];
   if(s.busy&&s.ready()){
    auto finished=monoNs();float gpu=0;cudaCheck(cudaEventElapsedTime(&gpu,s.start,s.end),"GPU elapsed");
    require(std::isfinite(gpu)&&gpu>0,"Invalid CUDA event duration");
    rows.push_back({s.job,i,s.submitted,finished,gpu});s.busy=false;++completed;progressed=true;
   }
   if(!s.busy&&(submitted<static_cast<std::uint64_t>(o.minimum)||monoNs()-start<o.duration*1000000LL)){
    s.submit(submitted++);progressed=true;
   }
   running=running||s.busy;
  }
  if(!progressed)std::this_thread::sleep_for(std::chrono::microseconds(50));
 }
 auto end=monoNs(),endEpoch=epochNs();require(submitted==completed&&rows.size()==completed,"Outstanding work at loop end");
 fs::create_directories(o.out);
 std::ofstream csv(o.out/"batches.csv");csv<<std::setprecision(17)<<"job,context,submit_monotonic_ns,complete_monotonic_ns,gpu_batch_ms,host_batch_ms\n";
 for(auto&r:rows)csv<<r.job<<','<<r.context<<','<<r.submitted<<','<<r.completed<<','<<r.gpu<<','<<(r.completed-r.submitted)/1e6<<'\n';
 csv.close();require(bool(csv),"CSV write failed");
 std::ofstream f(o.out/"summary.json");f<<std::setprecision(17)
  <<"{\"scope\":\"device_resident_capacity_not_video\",\"batch\":"<<o.batch<<",\"contexts\":"<<o.contexts
  <<",\"engine_load_count\":1,\"measured_batches\":"<<completed<<",\"measured_images\":"<<completed*o.batch
  <<",\"warmup_batches\":"<<warmCompleted<<",\"warmup_ms\":"<<(start-warmStart)/1e6
  <<",\"formal_start_monotonic_ns\":"<<start<<",\"formal_end_monotonic_ns\":"<<end
  <<",\"formal_start_unix_ns\":"<<startEpoch<<",\"formal_end_unix_ns\":"<<endEpoch
  <<",\"duration_ms\":"<<(end-start)/1e6<<",\"completed_images_per_second\":"<<completed*o.batch*1e9/double(end-start)
  <<",\"nvtx_verbosity\":\""<<o.nvtx<<"\",\"profiler_enabled\":false,\"cuda_graph\":false"
  <<",\"engine_aux_streams_per_context\":"<<e.engine->getNbAuxStreams()
  <<",\"engine_context_device_memory_requirement_bytes\":"<<e.engine->getDeviceMemorySizeV2()
  <<",\"poll_sleep_us\":50,\"allocator\":\"cudaMalloc device and pinned host output\",\"timing_scope\":\"preloaded device input; TensorRT enqueue to observed completion; excludes H2D/D2H, decode, preprocessing and NMS\",\"video_accepted\":false}\n";
 f.close();require(bool(f),"Summary write failed");std::cout<<"Capacity complete: batches "<<completed<<", images "<<completed*o.batch<<'\n';
}
void quality(const Options&o,Engine&e){
 std::ifstream list(o.imageList);require(bool(list),"Cannot read image list");
 std::vector<std::string> images;std::string line;std::size_t capacity=0;
 while(std::getline(list,line))if(!line.empty())images.push_back(line);
 require(!images.empty(),"No quality images");
 for(auto&path:images){auto image=cv::imread(path,cv::IMREAD_COLOR);require(!image.empty(),"Cannot read "+path);capacity=std::max(capacity,image.total()*3);}
 std::vector<std::unique_ptr<Slot>> slots;
 for(int i=0;i<o.contexts;++i)slots.emplace_back(std::make_unique<Slot>(*e.engine,o.batch,nvtx(o)));
 vision::CudaImagePreprocessor preprocessing(capacity);
 fs::create_directories(o.out);std::size_t written=0;
 for(std::size_t offset=0;offset<images.size();offset+=o.batch*o.contexts){
  std::vector<std::vector<vision::LetterboxGeometry>> geometries(o.contexts);
  for(int c=0;c<o.contexts;++c){
   auto first=offset+c*o.batch;if(first>=images.size())continue;auto&slot=*slots[c];
  for(int member=0;member<o.batch;++member){
   auto index=std::min(first+member,images.size()-1);auto image=cv::imread(images[index],cv::IMREAD_COLOR);
   require(!image.empty(),"Cannot decode quality image");auto g=vision::letterboxGeometry(image.cols,image.rows);geometries[c].push_back(g);
   preprocessing.prepare(image,g);preprocessing.enqueue(slot.input+member*kInput,kInput,slot.stream);
   cudaCheck(cudaStreamSynchronize(slot.stream),"Quality preprocessing completion");
  }
  slot.submit(first/o.batch);
  }
  for(int c=0;c<o.contexts;++c){
   auto first=offset+c*o.batch;if(first>=images.size())continue;auto&slot=*slots[c];
  cudaCheck(cudaStreamSynchronize(slot.stream),"Quality inference completion");slot.busy=false;
  cudaCheck(cudaMemcpy(slot.hostOutput,slot.output,o.batch*kOutput*sizeof(float),cudaMemcpyDeviceToHost),"Quality output copy");
  for(int member=0;member<o.batch&&first+member<images.size();++member){
   auto index=first+member;std::ostringstream name;name<<std::setw(4)<<std::setfill('0')<<index;auto d=o.out/name.str();fs::create_directory(d);
   vision::saveRawQualityOutput(d,geometries[c][member],slot.hostOutput+member*kOutput,kOutput);
   if(index<static_cast<std::size_t>(o.dump)){
    std::vector<float> input(kInput);cudaCheck(cudaMemcpy(input.data(),slot.input+member*kInput,kInput*sizeof(float),cudaMemcpyDeviceToHost),"Input dump");
    std::ofstream f(d/"input.bin",std::ios::binary);f.write(reinterpret_cast<const char*>(input.data()),kInput*sizeof(float));f.close();require(bool(f),"Input dump write failed");
   }
   ++written;
  }
  }
  if(written==images.size()||written%100<static_cast<std::size_t>(o.batch))std::cout<<"Quality raw: "<<written<<'/'<<images.size()<<'\n';
 }
 std::ofstream f(o.out/"summary.json");f<<"{\"scope\":\"native_fixed_batch_quality_not_performance\",\"image_count\":"<<written
  <<",\"batch\":"<<o.batch<<",\"contexts\":"<<o.contexts<<",\"nvtx_verbosity\":\""<<o.nvtx<<"\",\"input_dumped_count\":"<<std::min<std::size_t>(o.dump,written)
  <<",\"engine_aux_streams_per_context\":"<<e.engine->getNbAuxStreams()
  <<",\"engine_context_device_memory_requirement_bytes\":"<<e.engine->getDeviceMemorySizeV2()
  <<",\"padded_last_batch_slots\":"<<(o.batch-written%o.batch)%o.batch<<",\"opencv\":\""<<CV_VERSION<<"\",\"preprocess\":\"original CUDA implementation\"}\n";
 f.close();require(bool(f),"Quality summary write failed");
}
int main(int argc,char**argv){
 try{auto o=parse(argc,argv);auto begin=Clock::now();Engine engine(o.engine,o.batch);
  std::cout<<"Native Engine loaded, fixed batch "<<o.batch<<", contexts "<<o.contexts<<"\n";
  if(o.mode=="quality")quality(o,engine);else benchmark(o,engine);
  return 0;
 }catch(const std::exception&e){std::cerr<<"CAPACITY_ERROR: "<<e.what()<<'\n';return 1;}
}
