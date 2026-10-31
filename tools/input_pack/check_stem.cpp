// Correctness only: includes the complete native input preparation + stem Conv.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>
using namespace nvinfer1;
struct Logger:ILogger {void log(Severity s,char const* m) noexcept override {if(s<=Severity::kWARNING)std::cerr<<m<<'\n';}};
void check(bool b,char const* m){if(!b)throw std::runtime_error(m);}
void cu(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
std::vector<int8_t> run(char const* path,std::vector<float> const& x){
 Logger log;std::ifstream f(path,std::ios::binary);check(bool(f),"Engine missing");std::vector<char>b((std::istreambuf_iterator<char>(f)),{});
 std::unique_ptr<IRuntime> rt(createInferRuntime(log));std::unique_ptr<ICudaEngine> e(rt->deserializeCudaEngine(b.data(),b.size()));check(bool(e),"Deserialize failed");check(e->getNbIOTensors()==2,"Expected two I/O");
 auto a=e->getTensorShape("images"),z=e->getTensorShape("out");check(a.nbDims==4&&a.d[0]==4&&a.d[1]==3&&a.d[2]==640&&a.d[3]==640,"Input shape differs");check(z.nbDims==4&&z.d[0]==4&&z.d[1]==96&&z.d[2]==320&&z.d[3]==320,"Output shape differs");
 check(e->getTensorDataType("images")==DataType::kFLOAT&&e->getTensorFormat("images")==TensorFormat::kLINEAR,"Input contract differs");check(e->getTensorDataType("out")==DataType::kINT8&&e->getTensorFormat("out")==TensorFormat::kCHW32,"Output contract differs");
 std::unique_ptr<IExecutionContext>c(e->createExecutionContext());check(bool(c),"Context failed");void *dx{},*dy{};cudaStream_t s{};cu(cudaStreamCreate(&s));size_t size=size_t(4)*96*320*320;cu(cudaMalloc(&dx,x.size()*4));cu(cudaMalloc(&dy,size));cu(cudaMemcpyAsync(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice,s));cu(cudaMemsetAsync(dy,0x55,size,s));check(c->setTensorAddress("images",dx)&&c->setTensorAddress("out",dy),"Address failed");check(c->enqueueV3(s),"Enqueue failed");cu(cudaStreamSynchronize(s));std::vector<int8_t>y(size);cu(cudaMemcpy(y.data(),dy,size,cudaMemcpyDeviceToHost));cu(cudaFree(dx));cu(cudaFree(dy));cu(cudaStreamDestroy(s));return y;
}
int main(int argc,char**argv)try{
 check(argc==5,"Usage: check_stem reference.engine packed.engine input.bin prefix");size_t count=size_t(4)*3*640*640;std::vector<float>x(count);std::ifstream f(argv[3],std::ios::binary|std::ios::ate);check(bool(f)&&size_t(f.tellg())==count*4,"Input size differs");f.seekg(0);f.read(reinterpret_cast<char*>(x.data()),count*4);auto a=run(argv[1],x),b=run(argv[2],x);size_t mismatch=0;int maxdiff=0;
 for(size_t i=0;i<a.size();++i){int d=std::abs(int(a[i])-int(b[i]));mismatch+=d!=0;if(d>maxdiff)maxdiff=d;}
 for(auto pair:{std::make_pair(".reference.bin",&a),std::make_pair(".packed.bin",&b)}){std::ofstream o(std::string(argv[4])+pair.first,std::ios::binary);o.write(reinterpret_cast<char const*>(pair.second->data()),pair.second->size());}
 std::cout<<"{\"scope\":\"native_stem_correctness_no_performance\",\"elements\":"<<a.size()<<",\"mismatches\":"<<mismatch<<",\"maximum_quantized_difference\":"<<maxdiff<<"}\n";return 0;
}catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 1;}
