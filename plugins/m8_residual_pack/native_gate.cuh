// Native gate arithmetic reused verbatim from the qualified C96 implementation.
// C192 equivalence requires its own native oracle; reuse is not proof.
#pragma once
namespace native_gate {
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
}
