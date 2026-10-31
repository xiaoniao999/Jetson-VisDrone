// Correctness-only TensorRT INT8 CHW32 boundary probe; exports no performance.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cfenv>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>
using namespace nvinfer1;
struct Logger:ILogger {void log(Severity s,char const* x) noexcept override {if(s<=Severity::kWARNING)std::cerr<<x<<'\n';}};
void check(bool b,char const* m){if(!b)throw std::runtime_error(m);}
void cu(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
std::vector<int8_t> run(char const* path,std::vector<float> const& x){
 Logger logger;std::ifstream f(path,std::ios::binary);check(bool(f),"Engine missing");std::vector<char> b((std::istreambuf_iterator<char>(f)),{});
 std::unique_ptr<IRuntime> rt(createInferRuntime(logger));check(bool(rt),"Runtime creation failed");std::unique_ptr<ICudaEngine> e(rt->deserializeCudaEngine(b.data(),b.size()));check(bool(e),"Deserialize failed");
 check(e->getNbIOTensors()==2,"Expected images/out only");
 for(char const* n:{"images","out"}){auto d=e->getTensorShape(n);check(d.nbDims==4 && d.d[0]==4 && d.d[1]==3 && d.d[2]==640 && d.d[3]==640,"Shape differs");}
 check(e->getTensorDataType("images")==DataType::kFLOAT && e->getTensorFormat("images")==TensorFormat::kLINEAR,"Input contract differs");check(e->getTensorDataType("out")==DataType::kINT8 && e->getTensorFormat("out")==TensorFormat::kCHW32,"Output contract differs");
 std::unique_ptr<IExecutionContext> c(e->createExecutionContext());check(bool(c),"Context failed");void *dx{},*dy{};cudaStream_t s{};cu(cudaStreamCreate(&s));size_t count=size_t(4)*32*640*640;cu(cudaMalloc(&dx,x.size()*4));cu(cudaMalloc(&dy,count));cu(cudaMemcpyAsync(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice,s));cu(cudaMemsetAsync(dy,0x55,count,s));check(c->setTensorAddress("images",dx)&&c->setTensorAddress("out",dy),"Address failed");check(c->enqueueV3(s),"Enqueue failed");cu(cudaStreamSynchronize(s));std::vector<int8_t> y(count);cu(cudaMemcpy(y.data(),dy,count,cudaMemcpyDeviceToHost));cu(cudaFree(dx));cu(cudaFree(dy));cu(cudaStreamDestroy(s));return y;
}
int main(int argc,char** argv)try{
 check(argc==5,"Usage: check_quantize engine input.bin|generated scale output-prefix");std::fesetround(FE_TONEAREST);float scale=std::stof(argv[3]);constexpr size_t hw=640*640,logical=4*3*hw;std::vector<float>x(logical);
 if(std::strcmp(argv[2],"generated")==0){std::vector<float> cases;for(unsigned bits=0;bits<65536;++bits){if((bits&0x7c00)==0x7c00)continue;uint16_t b=bits;half h;std::memcpy(&h,&b,2);cases.push_back(__half2float(h));}for(int q=-128;q<128;++q){float v=(float(q)+.5f)*scale;cases.push_back(v);cases.push_back(std::nextafter(v,INFINITY));cases.push_back(std::nextafter(v,-INFINITY));float h=__half2float(__float2half_rn(v));cases.push_back(h);cases.push_back(std::nextafter(h,INFINITY));cases.push_back(std::nextafter(h,-INFINITY));}for(size_t i=0;i<logical;++i)x[i]=cases[i%cases.size()];}
 else{std::ifstream f(argv[2],std::ios::binary|std::ios::ate);check(bool(f)&&size_t(f.tellg())==logical*4,"Input size differs");f.seekg(0);f.read(reinterpret_cast<char*>(x.data()),logical*4);}
 for(float v:x)check(std::isfinite(v),"Nonfinite test input");auto y=run(argv[1],x);size_t halfDiff=0,floatDiff=0,halfDivisionDiff=0,pad=0;
 for(size_t n=0;n<4;++n)for(size_t i=0;i<hw;++i)for(size_t c=0;c<32;++c){int a=y[(n*hw+i)*32+c];if(c>=3){pad+=a!=0;continue;}float v=x[(n*3+c)*hw+i];float h=__half2float(__float2half_rn(v));auto quant=[](float v){return int(std::nearbyint(std::min(127.0f,std::max(-128.0f,v))));};halfDiff+=a!=quant(h/scale);floatDiff+=a!=quant(v/scale);halfDivisionDiff+=a!=quant(__half2float(__float2half_rn(h/scale)));}
 std::cout<<"{\"scope\":\"native_quantization_correctness_no_performance\",\"logical_elements\":"<<logical<<",\"half_cast_float_division_mismatches\":"<<halfDiff<<",\"no_half_cast_mismatches\":"<<floatDiff<<",\"half_cast_half_division_mismatches\":"<<halfDivisionDiff<<",\"padding_nonzero\":"<<pad<<"}\n";
 std::ofstream f(std::string(argv[4])+".bin",std::ios::binary);f.write(reinterpret_cast<char const*>(y.data()),y.size());return 0;
}catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 1;}
