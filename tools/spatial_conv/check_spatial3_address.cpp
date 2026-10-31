#include <cuda_runtime.h>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <vector>
#include <filesystem>
#include <stdexcept>
namespace fs=std::filesystem;
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
std::vector<char> read(fs::path const& p){std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("Missing "+p.string());return {(std::istreambuf_iterator<char>(f)),{}};}
void save(fs::path const& p,std::vector<char> const& bytes){if(fs::exists(p))throw std::runtime_error("Refuse overwrite");std::ofstream f(p,std::ios::binary);f.write(bytes.data(),bytes.size());if(!f)throw std::runtime_error("write failed");}
int main(int argc,char** argv)try{
 if(argc==3 && std::string(argv[2])=="--resource-only"){
  void* h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!h)throw std::runtime_error(dlerror());auto setup=reinterpret_cast<int(*)(int*,int*,int*)>(dlsym(h,"spatial3_address_setup"));if(!setup)throw std::runtime_error("Missing setup");int regs,local,blocks;check(cudaError_t(setup(&regs,&local,&blocks)));std::cout<<"{\"registers\":"<<regs<<",\"local_bytes\":"<<local<<",\"occupancy_API_max_blocks\":"<<blocks<<",\"user_shared_bytes\":81280,\"no_inference\":true}\n";dlclose(h);return 0;}
 if(argc!=6){std::cerr<<"Usage: spatial_probe library input_folder oracle_folder output_prefix debug0or1\n";return 1;}
 fs::path lib=argv[1],input=argv[2],oracle=argv[3],dest=argv[4];bool debug=std::stoi(argv[5])==1;
 void* handle=dlopen(lib.c_str(),RTLD_NOW|RTLD_LOCAL);if(!handle)throw std::runtime_error(dlerror());
 auto setup=reinterpret_cast<int(*)(int*,int*,int*)>(dlsym(handle,"spatial3_address_setup"));
 auto launch=reinterpret_cast<int(*)(int8_t const*,int8_t const*,float const*,float const*,float,int8_t*,int32_t*,cudaStream_t)>(dlsym(handle,"spatial3_address_launch"));if(!setup||!launch)throw std::runtime_error("Missing exact entry");
 int regs,local,blocks;check(cudaError_t(setup(&regs,&local,&blocks)));
 auto a=read(input/"a.bin"),w=read(oracle/"weight_cgroup_rs_oc_c32.bin"),al=read(oracle/"alpha.bin"),bi=read(oracle/"bias.bin");if(a.size()!=39321600||w.size()!=1327104||al.size()!=1536||bi.size()!=1536)throw std::runtime_error("Wrong input size");
 void *da,*dw,*dal,*db,*dout,*dacc=nullptr;check(cudaMalloc(&da,a.size()));check(cudaMalloc(&dw,w.size()));check(cudaMalloc(&dal,al.size()));check(cudaMalloc(&db,bi.size()));check(cudaMalloc(&dout,9830400));if(debug)check(cudaMalloc(&dacc,39321600));
 check(cudaMemcpy(da,a.data(),a.size(),cudaMemcpyHostToDevice));check(cudaMemcpy(dw,w.data(),w.size(),cudaMemcpyHostToDevice));check(cudaMemcpy(dal,al.data(),al.size(),cudaMemcpyHostToDevice));check(cudaMemcpy(db,bi.data(),bi.size(),cudaMemcpyHostToDevice));check(cudaMemset(dout,0xa5,9830400));if(debug)check(cudaMemset(dacc,0xa5,39321600));
 // Complete asynchronous default-stream device fills before the independent nonblocking stream.
 check(cudaDeviceSynchronize());
 cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));float inv=1.f/float(0.05718994140625);check(cudaError_t(launch((int8_t*)da,(int8_t*)dw,(float*)dal,(float*)db,inv,(int8_t*)dout,(int32_t*)dacc,stream)));check(cudaStreamSynchronize(stream));
 std::vector<char> y(9830400);check(cudaMemcpy(y.data(),dout,y.size(),cudaMemcpyDeviceToHost));save(dest.string()+".i8.bin",y);if(debug){std::vector<char> acc(39321600);check(cudaMemcpy(acc.data(),dacc,acc.size(),cudaMemcpyDeviceToHost));save(dest.string()+".s32.bin",acc);}
 std::cout<<"{\"status\":\"one_native_numerical_probe_not_performance\",\"registers\":"<<regs<<",\"local_bytes\":"<<local<<",\"occupancy_API_max_blocks\":"<<blocks<<",\"user_shared_bytes\":81280,\"debug\":"<<debug<<"}\n";
 cudaStreamDestroy(stream);cudaFree(da);cudaFree(dw);cudaFree(dal);cudaFree(db);cudaFree(dout);if(debug)cudaFree(dacc);dlclose(handle);return 0;
}catch(std::exception const& e){std::cerr<<e.what()<<'\n';return 1;}
