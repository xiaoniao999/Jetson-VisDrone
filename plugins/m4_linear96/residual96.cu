// One fixed vector4 C96 candidate. Native gate/FMA/Half boundaries are explicit.
// Numeric probe and future V3 enqueue use this same device function/object.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace visdrone_m4_linear {
__device__ __forceinline__ float ex2(float x) {float y;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__device__ __forceinline__ float rcp(float x) {float y;asm("rcp.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__device__ __forceinline__ float gate(float x) {
    float t=__fmul_rn(x,0.5f), a=fabsf(t), s=__fmul_rn(t,t);
    float p=__fmaf_rn(s,__int_as_float(0x3c80f082),-0.052303962409496307373f);
    p=__fmaf_rn(s,p,0.1331529766321182251f);
    p=__fmaf_rn(s,p,-0.33332768082618713379f);
    p=__fmaf_rn(s,p,0.0f);
    float u=__fmaf_rn(rcp(__fadd_rn(ex2(__fmul_rn(a,2.8853900432586669922f)),1.0f)),-2.0f,1.0f);
    if(a>=9.010913848876953125f)u=1.0f;
    u=__int_as_float((__float_as_int(u)&0x7fffffff)|(__float_as_int(t)&0x80000000));
    if(a<0.60000002384185791016f)u=__fmaf_rn(t,p,t);
    return __fmaf_rn(u,0.5f,0.5f);
}
__global__ void residualLinear96(__half const* x, int8_t const* skip, int8_t* out,
        int count, float residualScale, float inverseOutputScale, __half* debugSum, __half* debugSkip) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*4;
    if(i>=count)return;
    uint2 xb=*reinterpret_cast<uint2 const*>(x+i);
    uint32_t sb=*reinterpret_cast<uint32_t const*>(skip+i), result=0;
    __half const* v=reinterpret_cast<__half const*>(&xb);
    uint2 sums, skips;__half* sh=reinterpret_cast<__half*>(&sums);__half* dh=reinterpret_cast<__half*>(&skips);
    #pragma unroll
    for(int k=0;k<4;++k) {
        float raw=__half2float(v[k]);
        dh[k]=__float2half_rn(__fmul_rn(float(int8_t(sb>>(k*8))),residualScale));
        sh[k]=__float2half_rn(__fmaf_rn(raw,gate(raw),__half2float(dh[k])));
        float scaled=__fmul_rn(__half2float(sh[k]),inverseOutputScale);
        int q=__float2int_rn(fminf(127.0f,fmaxf(-128.0f,scaled)));
        result|=uint32_t(uint8_t(int8_t(q)))<<(k*8);
    }
    *reinterpret_cast<uint32_t*>(out+i)=result;
    if(debugSum)*reinterpret_cast<uint2*>(debugSum+i)=sums;
    if(debugSkip)*reinterpret_cast<uint2*>(debugSkip+i)=skips;
}
}

extern "C" int launch_m4_linear96(void const* x, void const* skip, void* out, int n,
        float rs, float os, cudaStream_t stream, void* sum, void* dq) {
    if(n<1||n>4||!(rs>0)||!(os>0))return int(cudaErrorInvalidValue);
    int count=n*96*80*80;
    visdrone_m4_linear::residualLinear96<<<(count/4+255)/256,256,0,stream>>>(
        static_cast<__half const*>(x),static_cast<int8_t const*>(skip),static_cast<int8_t*>(out),
        count,rs,1.0f/os,static_cast<__half*>(sum),static_cast<__half*>(dq));
    return int(cudaPeekAtLastError());
}
