#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
extern "C" int launch_m4_linear96(void const*,void const*,void*,int,float,float,cudaStream_t,void*,void*);
void need(bool ok,char const* msg){if(!ok)throw std::runtime_error(msg);}
void cu(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct B {void* p{};explicit B(size_t n){cu(cudaMalloc(&p,n));}~B(){if(p)cudaFree(p);}};
void load(std::string const& p,void* dst,size_t n){std::ifstream f(p,std::ios::binary|std::ios::ate);need(f&&size_t(f.tellg())==n,"Input size mismatch");std::vector<char>x(n);f.seekg(0);f.read(x.data(),n);need(bool(f),"Read failed");cu(cudaMemcpy(dst,x.data(),n,cudaMemcpyHostToDevice));}
void save(std::string const&p,void const*src,size_t n){need(!std::ifstream(p),"Refuse overwrite");std::vector<char>x(n);cu(cudaMemcpy(x.data(),src,n,cudaMemcpyDeviceToHost));std::ofstream f(p,std::ios::binary);f.write(x.data(),n);need(bool(f),"Write failed");}
int main(int ac,char**av)try{
    need(ac==7,"Usage: numeric_probe directory output_prefix rs os batch debug(0|1)");
    int n=std::stoi(av[5]),debug=std::stoi(av[6]);need(n>=1&&n<=4&&(debug==0||debug==1),"Bad shape/debug");
    size_t count=size_t(n)*96*80*80;B a(count*2),b(count),o(count),s(count*2),d(count*2);
    load(std::string(av[1])+"/raw_chw32.bin",a.p,count*2);load(std::string(av[1])+"/b.bin",b.p,count);
    cu(cudaError_t(launch_m4_linear96(a.p,b.p,o.p,n,std::stof(av[3]),std::stof(av[4]),nullptr,debug?s.p:nullptr,debug?d.p:nullptr)));
    cu(cudaDeviceSynchronize());save(std::string(av[2])+".cls.bin",o.p,count);
    if(debug){save(std::string(av[2])+".reg.bin",s.p,count*2);save(std::string(av[2])+".neck.bin",d.p,count*2);}
    std::cout<<"{\"scope\":\"numeric_only\",\"batch\":"<<n<<",\"elements\":"<<count<<",\"debug\":"<<debug<<"}\n";
    return 0;
}catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 1;}
