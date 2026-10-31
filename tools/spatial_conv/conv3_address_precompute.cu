// One fixed-shape INT8 3x3/s2 candidate. No alternate tiles or parameter search.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
namespace spatial3addr {
constexpr int A_SLOT=32352, B_BASE=64768, META=81152, ZERO=81264, SHARED=81280;
struct Meta {int y0,rows,total;int xmin[8],length[8],offset[8];};
static_assert(sizeof(Meta)<=112);
__device__ __forceinline__ unsigned addr(void const* p){return static_cast<unsigned>(__cvta_generic_to_shared(p));}
__device__ __forceinline__ void cp16(char* dst,char const* src){asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(addr(dst)),"l"(src):"memory");}
__device__ __forceinline__ void commit(){asm volatile("cp.async.commit_group;":::"memory");}
__device__ __forceinline__ void wait3(){asm volatile("cp.async.wait_group 3;":::"memory");}
__device__ __forceinline__ void waitall(){asm volatile("cp.async.wait_group 0;":::"memory");}
__device__ __forceinline__ void joinN(int id){asm volatile("bar.sync %0, 64;"::"r"(id):"memory");}
__device__ __forceinline__ void lda(unsigned a,unsigned (&r)[4]){asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(a));}
__device__ __forceinline__ void ldb(unsigned a,unsigned (&r)[2]){asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(r[0]),"=r"(r[1]):"r"(a));}
__device__ __forceinline__ void mma(unsigned const (&a)[4],unsigned const (&b)[2],int (&c)[4]){asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+r"(c[0]),"+r"(c[1]),"+r"(c[2]),"+r"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));}
__device__ __forceinline__ float ffma(float a,float b,float c){float d;asm("fma.rn.ftz.f32 %0,%1,%2,%3;":"=f"(d):"f"(a),"f"(b),"f"(c));return d;}
__device__ __forceinline__ float fmul(float a,float b){float d;asm("mul.rn.ftz.f32 %0,%1,%2;":"=f"(d):"f"(a),"f"(b));return d;}
__device__ __forceinline__ unsigned char quant(int acc,float alpha,float bias,float inv){float x=ffma(float(acc),alpha,bias),t;
 float h=fmul(x,.5f);asm("tanh.approx.f32 %0,%1;":"=f"(t):"f"(h));float y=fmul(fmul(x,ffma(t,.5f,.5f)),inv);int q;
 asm("cvt.rni.sat.s8.f32 %0,%1;":"=r"(q):"f"(y));return static_cast<unsigned char>(q);
}
// Invariant spatial geometry, computed once in the same production kernel.
// All array indices in the hot path are compile-time constants; no local lookup table.
struct CopyPlan {int offset[11];unsigned active;int destination;};
struct FragmentPlan {unsigned base[4][3];unsigned left;};
__device__ __forceinline__ void prepareCopy(CopyPlan& plan,Meta const* m,int batch){
 int tid=threadIdx.x;plan.active=0;
 plan.destination=(tid>>1)*48+(((tid&1)^((tid>>4)&1))*16);
 int total=m->total;
 #pragma unroll
 for(int i=0;i<11;i++){
  int v=tid+i*128;plan.offset[i]=0;
  if(v<total*2){int pix=v>>1,half=v&1,row=0;
   #pragma unroll
   for(int j=1;j<7;j++)if(j<m->rows && pix>=m->offset[j])row=j;
   int x=m->xmin[row]+pix-m->offset[row],y=m->y0+row;
   plan.offset[i]=(batch*12*25600+y*160+x)*32+half*16;
   plan.active|=1U<<i;
  }
 }
}
__device__ __forceinline__ void prepareFragments(FragmentPlan& plan,Meta const* m,int p0,int mg,int lane){
 plan.left=0;
 #pragma unroll
 for(int mi=0;mi<4;mi++){
  int pos=p0+mg*64+mi*16+(lane&15),oy=pos/80,ox=pos%80;
  if(ox==0)plan.left|=1U<<mi;
  #pragma unroll
  for(int rr=0;rr<3;rr++){
   int yy=oy*2+rr-1,row=max(0,yy-m->y0);
   int pix=m->offset[row]+ox*2-1-m->xmin[row];
   plan.base[mi][rr]=unsigned(pix+1)|(yy<0?0x80000000U:0U);
  }
 }
}
__device__ __forceinline__ void loadA(char* sm,char const* in,CopyPlan const& plan,int cg,int slot){
 // Same ordered16B copies and cp.async group; only row/address geometry is reused.
 #pragma unroll
 for(int i=0;i<11;i++)if(plan.active&(1U<<i))
  cp16(sm+slot*A_SLOT+plan.destination+i*3072,in+cg*819200+plan.offset[i]);
}
__device__ __forceinline__ void loadB(char* sm,char const* weight,int k,int slot,int nx,int ng,int groupLane){
 if(k<108){
  #pragma unroll
  for(int t=0;t<2;t++){int v=groupLane+t*64,oc=ng*64+(v>>1),half=v&1;
   int offset=(k*384+nx*128+oc)*32+half*16;
   cp16(sm+B_BASE+slot*4096+oc*32+((half^((oc>>2)&1))*16),weight+offset);
  }
 }
}
__global__ __launch_bounds__(128,2) void conv3AddressPrecomputed(
 int8_t const* input,int8_t const* weights,float const* alpha,float const* bias,float inv,
 int8_t* output,int32_t* debugAcc){
 extern __shared__ __align__(128) char sm[];auto* meta=reinterpret_cast<Meta*>(sm+META);
 int tid=threadIdx.x,lane=tid&31,warp=tid>>5,ng=warp&1,mg=warp>>1,groupLane=mg*32+lane;
 int batch=blockIdx.y/50,p0=(blockIdx.y%50)*128,nx=blockIdx.x;
 if(tid==0){int oy0=p0/80,oy1=(p0+127)/80;meta->y0=max(0,2*oy0-1);meta->rows=min(159,2*oy1+1)-meta->y0+1;int offset=0;
  for(int j=0;j<meta->rows;j++){int y=meta->y0+j,lo=max(oy0,y/2),hi=min(oy1,(y+1)/2),xmin=160,xmax=-1;
   for(int oy=lo;oy<=hi;oy++){int a=oy==oy0?p0%80:0,b=oy==oy1?(p0+127)%80:79;xmin=min(xmin,max(0,2*a-1));xmax=max(xmax,min(159,2*b+1));}
   meta->xmin[j]=xmin;meta->length[j]=xmax-xmin+1;meta->offset[j]=offset;offset+=meta->length[j];}
  meta->total=offset;*reinterpret_cast<uint4*>(sm+ZERO)=make_uint4(0,0,0,0);
 }
 __syncthreads();
 CopyPlan copyPlan;FragmentPlan fragmentPlan;
 prepareCopy(copyPlan,meta,batch);prepareFragments(fragmentPlan,meta,p0,mg,lane);
 loadA(sm,reinterpret_cast<char const*>(input),copyPlan,0,0);commit();
 #pragma unroll
 for(int k=0;k<4;k++){loadB(sm,reinterpret_cast<char const*>(weights),k,k,nx,ng,groupLane);commit();}
 int accum[4][8][4]={};
 for(int cg=0;cg<12;cg++){
  #pragma unroll 1
  for(int tap=0;tap<9;tap++){
   int k=cg*9+tap,rr=tap/3,ss=tap%3;
   wait3();if(tap==0)__syncthreads();joinN(ng+1);
   unsigned wb[8][2];
   #pragma unroll
   for(int ni=0;ni<8;ni++){int oc=ng*64+ni*8+(lane&7),half=(lane>>3)&1;
    ldb(addr(sm+B_BASE+(k&3)*4096+oc*32+((half^((oc>>2)&1))*16)),wb[ni]);}
   // All consumers of this N64 weight region read before its producer warps
   // overwrite the same4-slot ring. Groups share only read-only A this step.
   joinN(ng+1);
   loadB(sm,reinterpret_cast<char const*>(weights),k+4,k&3,nx,ng,groupLane);
   if(tap==0 && cg<11)loadA(sm,reinterpret_cast<char const*>(input),copyPlan,cg+1,(cg+1)&1);
   commit();
   #pragma unroll
   for(int mi=0;mi<4;mi++){unsigned wa[4];
    unsigned enc=rr==0?fragmentPlan.base[mi][0]:(rr==1?fragmentPlan.base[mi][1]:fragmentPlan.base[mi][2]);
    int pix=int(enc&0x3ffU)+ss-1;
    bool good=(enc&0x80000000U)==0 && !((fragmentPlan.left&(1U<<mi)) && ss==0);
    unsigned address=good?addr(sm+(cg&1)*A_SLOT+pix*48+((((lane>>4)^((pix>>3)&1))&1)*16)):addr(sm+ZERO);
    lda(address,wa);
    #pragma unroll
    for(int ni=0;ni<8;ni++)mma(wa,wb[ni],accum[mi][ni]);
   }
  }
 }
 waitall();__syncthreads();
 float al[8][2],bs[8][2];
 #pragma unroll
 for(int ni=0;ni<8;ni++){
  #pragma unroll
  for(int z=0;z<2;z++){int oc=nx*128+ng*64+ni*8+(lane&3)*2+z;al[ni][z]=alpha[oc];bs[ni][z]=bias[oc];}
 }
 // Reuse staging memory for coalesced CHW32 output. Shared-only output XOR
 // keeps4pixel x2vector lds128 transactions conflict-free in the CPU model.
 #pragma unroll
 for(int mi=0;mi<4;mi++){
  #pragma unroll
  for(int ni=0;ni<8;ni++){
   int col=ng*64+ni*8+(lane&3)*2;
   #pragma unroll
   for(int z=0;z<2;z++){int row=mg*64+mi*16+(lane>>2)+z*8;
    unsigned pair=unsigned(quant(accum[mi][ni][z*2],al[ni][0],bs[ni][0],inv)) | (unsigned(quant(accum[mi][ni][z*2+1],al[ni][1],bs[ni][1],inv))<<8);
    unsigned other=__shfl_xor_sync(0xffffffff,pair,1);
    if((lane&1)==0)*reinterpret_cast<unsigned*>(sm+row*128+(col^((row&3)*32)))=pair|(other<<16);
    if(debugAcc){
     int oc=nx*128+col,offset=((batch*12+oc/32)*6400+p0+row)*32+oc%32;
     debugAcc[offset]=accum[mi][ni][z*2];debugAcc[offset+1]=accum[mi][ni][z*2+1];
    }
   }
  }
 }
 __syncthreads();
 for(int v=tid;v<1024;v+=128){int g=v/256,pos=(v%256)/2,half=v&1,col=g*32+half*16;
  uint4 data=*reinterpret_cast<uint4*>(sm+pos*128+(col^((pos&3)*32)));
  int offset=((batch*12+nx*4+g)*6400+p0+pos)*32+half*16;
  *reinterpret_cast<uint4*>(reinterpret_cast<char*>(output)+offset)=data;
 }
}
} // namespace spatial3addr
extern "C" int spatial3_address_setup(int* regs,int* local,int* blocks){
 cudaError_t e=cudaFuncSetAttribute(spatial3addr::conv3AddressPrecomputed,cudaFuncAttributeMaxDynamicSharedMemorySize,spatial3addr::SHARED);if(e)return int(e);
 e=cudaFuncSetAttribute(spatial3addr::conv3AddressPrecomputed,cudaFuncAttributePreferredSharedMemoryCarveout,100);if(e)return int(e);
 cudaFuncAttributes a{};e=cudaFuncGetAttributes(&a,spatial3addr::conv3AddressPrecomputed);if(e)return int(e);*regs=a.numRegs;*local=int(a.localSizeBytes);
 e=cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,spatial3addr::conv3AddressPrecomputed,128,spatial3addr::SHARED);return int(e);
}
extern "C" int spatial3_address_launch(int8_t const* a,int8_t const* w,float const* alpha,float const* bias,float inv,int8_t* out,int32_t* debug,cudaStream_t stream){
 spatial3addr::conv3AddressPrecomputed<<<dim3(3,200,1),128,spatial3addr::SHARED,stream>>>(a,w,alpha,bias,inv,out,debug);return int(cudaGetLastError());
}
