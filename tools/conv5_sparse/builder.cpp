// Independent native Builder5/cache evidence; never changes the application Runtime.
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <NvInferPlugin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace nvinfer1;
namespace fs = std::filesystem;
struct Logger final : ILogger {
 void log(Severity s, char const* text) noexcept override {
  std::cout << '[' << int(s) << "] " << text << '\n';
 }
};
void require(bool b,char const* m){if(!b)throw std::runtime_error(m);}
std::vector<char> load(std::string const& p){std::ifstream f(p,std::ios::binary);require(bool(f),"Input missing");return {(std::istreambuf_iterator<char>(f)),{}};}
void save(fs::path const& p,void const* data,size_t n){require(!fs::exists(p),"Refuse overwrite");std::ofstream f(p,std::ios::binary);f.write(static_cast<char const*>(data),n);require(bool(f),"Write failed");}
void formats(INetworkDefinition& n,std::string const& csv,bool inputs){
 std::stringstream ss(csv);std::string f;int i=0;int count=inputs?n.getNbInputs():n.getNbOutputs();
 while(std::getline(ss,f,',')){
  require(i<count,"Too many formats");auto* t=inputs?n.getInput(i):n.getOutput(i);TensorFormat fmt;
  if(f=="linear")fmt=TensorFormat::kLINEAR;else if(f=="chw32")fmt=TensorFormat::kCHW32;
  else if(f=="hwc8")fmt=TensorFormat::kHWC8;else if(f=="hwc16")fmt=TensorFormat::kHWC16;else throw std::runtime_error("Unsupported format");
  t->setAllowedFormats(1U<<uint32_t(fmt));++i;
 }require(i==count,"Format count differs");
}
std::string keyString(TimingCacheKey const& k){std::ostringstream o;o<<"0x"<<std::hex<<std::setfill('0');for(auto b:k.data)o<<std::setw(2)<<unsigned(b);return o.str();}
void dumpCache(ITimingCache const& c,fs::path const& p){
 auto count=c.queryKeys(nullptr,0);require(count>=0,"Cache query failed");std::vector<TimingCacheKey> keys(count);require(c.queryKeys(keys.data(),count)==count,"Cache keys changed");
 std::sort(keys.begin(),keys.end(),[](auto const& a,auto const& b){return std::memcmp(a.data,b.data,16)<0;});
 std::ostringstream o;o<<"{\"count\":"<<count<<",\"entries\":[";bool first=true;
 for(auto const& k:keys){auto v=c.query(k);require(v.tacticHash!=TimingCacheValue::kINVALID_TACTIC_HASH&&std::isfinite(v.timingMSec)&&v.timingMSec>=0,"Invalid cache value");if(!first)o<<',';first=false;o<<"{\"key\":\""<<keyString(k)<<"\",\"tactic\":\"0x"<<std::hex<<v.tacticHash<<std::dec<<"\",\"timing_ms\":"<<std::setprecision(9)<<v.timingMSec<<'}';}
 o<<"]}\n";auto s=o.str();save(p,s.data(),s.size());
}
int main(int argc,char** argv)try{
 require(argc==6,"Usage: sparse_builder graph.onnx new_output_dir input_formats output_formats dense|sparse");
 bool sparse=std::string(argv[5])=="sparse";require(sparse||std::string(argv[5])=="dense","Unknown sparse mode");
 
 fs::path out=argv[2];require(!fs::exists(out),"Output already exists");fs::create_directories(out);Logger logger;
 require(initLibNvInferPlugins(&logger,""),"Plugin init failed");
 std::unique_ptr<IBuilder> builder(createInferBuilder(logger));require(bool(builder),"Builder failed");
 std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(1U<<uint32_t(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED)));require(bool(network),"Network failed");
 std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network,logger));require(bool(parser),"Parser failed");
 require(parser->parseFromFile(argv[1],int(ILogger::Severity::kVERBOSE)),"ONNX parse failed");formats(*network,argv[3],true);formats(*network,argv[4],false);
 std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());require(bool(config),"Config failed");
 if(sparse)config->setFlag(BuilderFlag::kSPARSE_WEIGHTS);else config->clearFlag(BuilderFlag::kSPARSE_WEIGHTS);
 config->clearFlag(BuilderFlag::kTF32);config->setFlag(BuilderFlag::kEDITABLE_TIMING_CACHE);
 config->setProfilingVerbosity(ProfilingVerbosity::kDETAILED);config->setBuilderOptimizationLevel(5);
 require(config->setTilingOptimizationLevel(TilingOptimizationLevel::kNONE),"Tiling setting failed");
 config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE,2048ULL<<20);config->setAvgTimingIterations(8);config->setMaxAuxStreams(0);
 std::unique_ptr<ITimingCache> cache(config->createTimingCache(nullptr,0));require(bool(cache),"Cache failed");
 dumpCache(*cache,out/"cache_before.json");require(config->setTimingCache(*cache,false),"Cache failed");
 std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*network,*config));require(bool(plan),"Build failed");save(out/"model.engine",plan->data(),plan->size());
 std::unique_ptr<IHostMemory> bytes(cache->serialize());require(bool(bytes),"Cache serialize failed");save(out/"timing.cache",bytes->data(),bytes->size());dumpCache(*cache,out/"cache_after.json");
 std::unique_ptr<IRuntime> runtime(createInferRuntime(logger));require(bool(runtime),"Runtime failed");
 std::unique_ptr<ICudaEngine> engine(runtime->deserializeCudaEngine(plan->data(),plan->size()));require(bool(engine),"Engine deserialize failed");
 std::unique_ptr<IEngineInspector> inspector(engine->createEngineInspector());require(bool(inspector),"Inspector failed");auto const* text=inspector->getEngineInformation(LayerInformationFormat::kJSON);require(text,"Inspector export failed");save(out/"layers.json",text,std::strlen(text));
 auto settings=std::string("{\"strongly_typed\":true,\"tf32\":false,\"builder_level\":5,\"tiling_level\":0,\"workspace_mib\":2048,\"avg_timing\":8,\"max_aux_streams\":0,\"sparse_weights\":")+(sparse?"true":"false")+"}\n";
 save(out/"settings.json",settings.data(),settings.size());std::cout<<"P3_CACHE_BUILD_COMPLETED\n";return 0;
}catch(std::exception const& e){std::cerr<<e.what()<<'\n';return 1;}
