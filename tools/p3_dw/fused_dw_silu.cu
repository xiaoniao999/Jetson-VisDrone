// One numerical candidate. Fixed B4/C384/H80/W80, native Half boundary before SiLU.
// No performance claim; native 10Conv and full-model gates remain mandatory.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace visdrone_p3_dw {
constexpr int C=384,H=80,W=80,N=4,COUNT=N*H*W*C;
__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__device__ __forceinline__ float rcp(float x){float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
// Reconstructed from actual Myelin232-instruction SASS, then independently
// checked against the native oracle. Do not substitute expf/tanhf/fast-math.
__device__ __forceinline__ float nativeSilu(float x){
    float t=__fmul_rn(x,0.5f),a=fabsf(t),s=__fmul_rn(t,t);
    float p=__fmaf_rn(s,__int_as_float(0x3c80f082),-0.052303962409496307373f);
    p=__fmaf_rn(s,p,0.1331529766321182251f);
    p=__fmaf_rn(s,p,-0.33332768082618713379f);
    p=__fmaf_rn(s,p,0.0f);
    float u=__fmaf_rn(rcp(__fadd_rn(ex2(__fmul_rn(a,2.8853900432586669922f)),1.0f)),-2.0f,1.0f);
    if(a>=9.010913848876953125f)u=1.0f;
    u=__int_as_float((__float_as_int(u)&0x7fffffff)|(__float_as_int(t)&0x80000000));
    if(a<0.60000002384185791016f)u=__fmaf_rn(t,p,t);
    return __fmul_rn(x,__fmaf_rn(u,0.5f,0.5f));
}
__global__ void siluNativeFormula(__half const* in,__half* out){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*8;
    if(i>=COUNT)return;
    uint4 bits=*reinterpret_cast<uint4 const*>(in+i);
    __half const* x=reinterpret_cast<__half const*>(&bits);uint4 result;
    __half* y=reinterpret_cast<__half*>(&result);
    #pragma unroll
    for(int k=0;k<8;++k)y[k]=__float2half_rn(nativeSilu(__half2float(x[k])));
    *reinterpret_cast<uint4*>(out+i)=result;
}
__global__ void depthwiseSilu8x8C32(int8_t const* input,int8_t const* weights,
        float const* scale,float const* bias,__half* output,__half* raw){
    __shared__ __align__(16) int8_t tile[3200];
    __shared__ __align__(16) int8_t filter[288];
    int tid=threadIdx.x,tx=blockIdx.x%10,ty=(blockIdx.x/10)%10,cb=((blockIdx.x/100)%12)*32,n=blockIdx.x/1200;
    if(tid<200){
        int p=tid/2,c=(tid%2)*16,iy=ty*8+p/10-1,ix=tx*8+p%10-1;
        uint4 x=make_uint4(0,0,0,0);
        if(iy>=0&&iy<H&&ix>=0&&ix<W)x=*reinterpret_cast<uint4 const*>(input+((n*H+iy)*W+ix)*C+cb+c);
        *reinterpret_cast<uint4*>(tile+tid*16)=x;
    }
    if(tid<18){int k=tid/2,c=(tid%2)*16;*reinterpret_cast<uint4*>(filter+tid*16)=*reinterpret_cast<uint4 const*>(weights+k*C+cb+c);}
    __syncthreads();
    int pixel=tid/4,cy=pixel/8,cx=pixel%8,ch=(tid%4)*8;
    int acc[8]={};
    #pragma unroll
    for(int k=0;k<9;++k){
        uint2 x=*reinterpret_cast<uint2 const*>(tile+((cy+k/3)*10+cx+k%3)*32+ch);
        uint2 w=*reinterpret_cast<uint2 const*>(filter+k*32+ch);
        #pragma unroll
        for(int v=0;v<8;++v){
            uint32_t xb=v<4?x.x:x.y,wb=v<4?w.x:w.y;
            int a=int(int8_t(xb>>((v%4)*8))),b=int(int8_t(wb>>((v%4)*8)));
            acc[v]+=a*b;
        }
    }
    uint4 result,rounded;__half* y=reinterpret_cast<__half*>(&result);__half* d=reinterpret_cast<__half*>(&rounded);
    #pragma unroll
    for(int v=0;v<8;++v){
        float f=__fmul_rn(__int2float_rn(acc[v]),0.0732421875f);
        f=__fmul_rn(f,scale[cb+ch+v]);f=__fadd_rn(f,bias[cb+ch+v]);
        d[v]=__float2half_rn(f);y[v]=__float2half_rn(nativeSilu(__half2float(d[v])));
    }
    int offset=((n*H+ty*8+cy)*W+tx*8+cx)*C+cb+ch;
    *reinterpret_cast<uint4*>(output+offset)=result;
    if(raw)*reinterpret_cast<uint4*>(raw+offset)=rounded;
}
}

#ifndef VISDRONE_P3_DW_LIBRARY_ONLY
void cu(cudaError_t x){if(x!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(x));}
void require(bool v,char const* msg){if(!v)throw std::runtime_error(msg);}
std::vector<char> load(char const* path,size_t bytes){std::ifstream f(path,std::ios::binary|std::ios::ate);require(bool(f)&&size_t(f.tellg())==bytes,"Input size differs");std::vector<char> x(bytes);f.seekg(0);f.read(x.data(),bytes);require(bool(f),"Read failed");return x;}
void save(std::string const& path,void const* ptr,size_t bytes){std::ifstream old(path);require(!old,"Refuse overwrite");std::vector<char> x(bytes);cu(cudaMemcpy(x.data(),ptr,bytes,cudaMemcpyDeviceToHost));std::ofstream f(path,std::ios::binary);f.write(x.data(),bytes);require(bool(f),"Write failed");}
struct Buf{void* p{};explicit Buf(size_t n){cu(cudaMalloc(&p,n));}~Buf(){if(p)cudaFree(p);}};
int main(int argc,char**argv)try{
    require(argc>=2,"Usage: numeric_probe silu input output_prefix | dw input weights scale bias output_prefix");
    std::string mode=argv[1];bool silu=mode=="silu";require((silu&&argc==4)||(mode=="dw"&&argc==7),"Wrong probe mode/argc");
    using namespace visdrone_p3_dw;cudaStream_t s{};cu(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    auto input=load(argv[2],COUNT*(silu?2:1));Buf a(input.size()),out(COUNT*2),raw(COUNT*2);cu(cudaMemcpyAsync(a.p,input.data(),input.size(),cudaMemcpyHostToDevice,s));
    if(silu){siluNativeFormula<<<(COUNT/8+255)/256,256,0,s>>>(static_cast<__half*>(a.p),static_cast<__half*>(out.p));cu(cudaGetLastError());cu(cudaStreamSynchronize(s));save(std::string(argv[3])+".out.bin",out.p,COUNT*2);}
    else{
        auto original=load(argv[3],C*9);std::vector<char> weight(C*9);for(int c=0;c<C;++c)for(int k=0;k<9;++k)weight[k*C+c]=original[c*9+k];
        auto scale=load(argv[4],C*4),bias=load(argv[5],C*4);Buf w(C*9),sc(C*4),bi(C*4);
        cu(cudaMemcpyAsync(w.p,weight.data(),weight.size(),cudaMemcpyHostToDevice,s));cu(cudaMemcpyAsync(sc.p,scale.data(),scale.size(),cudaMemcpyHostToDevice,s));cu(cudaMemcpyAsync(bi.p,bias.data(),bias.size(),cudaMemcpyHostToDevice,s));
        depthwiseSilu8x8C32<<<4800,256,0,s>>>(static_cast<int8_t*>(a.p),static_cast<int8_t*>(w.p),static_cast<float*>(sc.p),static_cast<float*>(bi.p),static_cast<__half*>(out.p),static_cast<__half*>(raw.p));cu(cudaGetLastError());cu(cudaStreamSynchronize(s));save(std::string(argv[6])+".raw.bin",raw.p,COUNT*2);save(std::string(argv[6])+".out.bin",out.p,COUNT*2);
    }
    cu(cudaStreamDestroy(s));std::cout<<"{\"scope\":\"numerical_only_no_timing\",\"elements\":"<<COUNT<<",\"mode\":\""<<mode<<"\"}\n";return 0;
}catch(std::exception const&e){std::cerr<<e.what()<<'\n';return 1;}
#endif
