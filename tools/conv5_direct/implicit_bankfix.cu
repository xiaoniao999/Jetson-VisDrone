// Fixed model.5: B4 C768 H80 -> C768 H40, INT8 CHW32. No global im2col.
// One M128 N128 K64 / 3-stage design, cp.async gather into shared memory.
#include <cuda_runtime.h>
#include <cstdint>
namespace direct5bf {
constexpr int STAGE=16384, SHARED=3*STAGE;
__device__ __forceinline__ unsigned addr(void const* p){return unsigned(__cvta_generic_to_shared(p));}
__device__ __forceinline__ void copy16(char* d,char const* s,bool valid){
 int bytes=valid?16:0;asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"::"r"(addr(d)),"l"(s),"r"(bytes):"memory");
}
__device__ __forceinline__ void commit(){asm volatile("cp.async.commit_group;":::"memory");}
__device__ __forceinline__ void wait2(){asm volatile("cp.async.wait_group 2;":::"memory");}
__device__ __forceinline__ void lda(unsigned a,unsigned(&r)[4]){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(a));}
__device__ __forceinline__ void ldb(unsigned a,unsigned(&r)[2]){asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(r[0]),"=r"(r[1]):"r"(a));}
__device__ __forceinline__ void mma(unsigned const(&a)[4],unsigned const(&b)[2],int(&c)[4]){
 asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
__device__ __forceinline__ float fmaftz(float a,float b,float c){float d;asm("fma.rn.ftz.f32 %0,%1,%2,%3;":"=f"(d):"f"(a),"f"(b),"f"(c));return d;}
__device__ __forceinline__ float mulftz(float a,float b){float d;asm("mul.rn.ftz.f32 %0,%1,%2;":"=f"(d):"f"(a),"f"(b));return d;}
__device__ __forceinline__ unsigned quant(int acc,float alpha,float bias,float inv){
 float x=fmaftz(float(acc),alpha,bias),t,h=mulftz(x,.5f);asm("tanh.approx.f32 %0,%1;":"=f"(t):"f"(h));
 float y=mulftz(mulftz(x,fmaftz(t,.5f,.5f)),inv);int q;asm("cvt.rni.sat.s8.f32 %0,%1;":"=r"(q):"f"(y));return unsigned(q)&255U;
}
__device__ __forceinline__ void load(char* sm,char const* input,char const* weight,int batch,int p0,int n0,int k,int slot){
 if(k<108){int cg=k/9,tap=k%9,dy=tap/3-1,dx=tap%3-1;
  #pragma unroll
  for(int it=0;it<4;it++){
   int v=threadIdx.x+128*it,row=v>>2,vec=v&3,p=p0+row,y=2*(p/40)+dy,x=2*(p%40)+dx;
   bool valid=p<1600&&y>=0&&y<80&&x>=0&&x<80;
   int offset=valid?(((batch*24+cg*2+vec/2)*6400+y*80+x)*32+(vec&1)*16):0;
   copy16(sm+slot*STAGE+row*64+((vec^((row>>1)&3))*16),input+offset,valid);
   copy16(sm+slot*STAGE+8192+row*64+((vec^((row>>1)&3))*16),weight+(k*768+n0+row)*64+vec*16,true);
  }
 }
 commit();
}
__global__ __launch_bounds__(128,2) void implicit5(int8_t const* input,int8_t const* weights,float const* alpha,float const* bias,float inv,int8_t* output,int32_t* debug){
 extern __shared__ __align__(128) char sm[];
 int tid=threadIdx.x,lane=tid&31,warp=tid>>5,ng=warp&1,mg=warp>>1;
 int batch=blockIdx.y/13,p0=(blockIdx.y%13)*128,n0=blockIdx.x*128;
 #pragma unroll
 for(int k=0;k<3;k++)load(sm,(char const*)input,(char const*)weights,batch,p0,n0,k,k);
 int acc[4][8][4]={};int slot=0;
 #pragma unroll 1
 for(int k=0;k<108;k++){
  wait2();__syncthreads();
  #pragma unroll
  for(int kh=0;kh<2;kh++){
   unsigned wb[8][2];
   #pragma unroll
   for(int ni=0;ni<8;ni++){int row=ng*64+ni*8+(lane&7),vec=kh*2+((lane>>3)&1);ldb(addr(sm+slot*STAGE+8192+row*64+(vec^((row>>1)&3))*16),wb[ni]);}
   #pragma unroll
   for(int mi=0;mi<4;mi++){
    unsigned wa[4];int row=mg*64+mi*16+(lane&15),vec=kh*2+(lane>>4);lda(addr(sm+slot*STAGE+row*64+(vec^((row>>1)&3))*16),wa);
    #pragma unroll
    for(int ni=0;ni<8;ni++)mma(wa,wb[ni],acc[mi][ni]);
   }
  }
  __syncthreads();load(sm,(char const*)input,(char const*)weights,batch,p0,n0,k+3,slot);slot=(slot+1)%3;
 }
 asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();
 #pragma unroll
 for(int mi=0;mi<4;mi++){
  #pragma unroll
  for(int ni=0;ni<8;ni++){
   int col=ng*64+ni*8+(lane&3)*2,oc=n0+col;
   #pragma unroll
   for(int z=0;z<2;z++){
    int row=mg*64+mi*16+(lane>>2)+z*8;
    unsigned pair=quant(acc[mi][ni][z*2],alpha[oc],bias[oc],inv)|(quant(acc[mi][ni][z*2+1],alpha[oc+1],bias[oc+1],inv)<<8);
    unsigned other=__shfl_xor_sync(0xffffffff,pair,1);
    if((lane&1)==0)*reinterpret_cast<unsigned*>(sm+row*128+(col^((row&3)*32)))=pair|(other<<16);
    if(debug && p0+row<1600){int offset=((batch*24+oc/32)*1600+p0+row)*32+oc%32;debug[offset]=acc[mi][ni][z*2];debug[offset+1]=acc[mi][ni][z*2+1];}
   }
  }
 }
 __syncthreads();
 for(int v=tid;v<1024;v+=128){int g=v/256,row=(v%256)/2,half=v&1,col=g*32+half*16;
  if(p0+row<1600){uint4 data=*reinterpret_cast<uint4*>(sm+row*128+(col^((row&3)*32)));int offset=((batch*24+n0/32+g)*1600+p0+row)*32+half*16;*reinterpret_cast<uint4*>(reinterpret_cast<char*>(output)+offset)=data;}
 }
}
}
extern "C" int direct5bf_setup(int* regs,int* local,int* blocks){
 auto e=cudaFuncSetAttribute(direct5bf::implicit5,cudaFuncAttributeMaxDynamicSharedMemorySize,direct5bf::SHARED);if(e)return int(e);
 cudaFuncAttributes a{};e=cudaFuncGetAttributes(&a,direct5bf::implicit5);if(e)return int(e);*regs=a.numRegs;*local=int(a.localSizeBytes);
 return int(cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,direct5bf::implicit5,128,direct5bf::SHARED));
}
extern "C" int direct5bf_launch(int8_t const* a,int8_t const* w,float const* al,float const* b,float inv,int8_t* out,int32_t* debug,cudaStream_t s){
 direct5bf::implicit5<<<dim3(6,52),128,direct5bf::SHARED,s>>>(a,w,al,b,inv,out,debug);return int(cudaGetLastError());
}
