#include "lr.h"
#include "model/glp.h"
#include <cuda_fp8.h>
#include <unordered_map>
#include <fstream>
#include <cmath>
#include <stdexcept>
namespace lr1214 {
// Only the pinned 1214 GGUF is supported. The GGUF alpha field is 0 (unscaled A/B).
struct Slice{const float *a, *b;int rank,k;};
static std::unordered_map<const uint8_t*,Slice> views;
static float *dev=nullptr;
static int hits[3]={};
bool load(const std::string& path,std::string* err){
 constexpr size_t len=6647584,offset=12064;
 static_assert(offset+40*165888==len);
 std::vector<uint8_t> buf(len);
 std::ifstream f(path,std::ios::binary);
 if(dev||!f.read((char*)buf.data(),len)||f.peek()!=EOF||model::glp_sha256_hex(buf.data(),len)!="88c27fb384bacc4040f795d7bcff7c72003203004922e30eaf883951db879b33"){
  *err="adapter size or SHA256 mismatch";return false;
 }
 if(cudaMalloc(&dev,len-offset)!=cudaSuccess||cudaMemcpy(dev,buf.data()+offset,len-offset,cudaMemcpyHostToDevice)!=cudaSuccess){
  *err="LoRA upload failed";return false;
 }
 fprintf(stderr,"[lr1214] GGUF 88c27fb384bacc40 loaded, 40 layers x 2 linear maps, rank 2, FP32\n");
 return true;
}
void bind(const uint8_t* w,int L,int rank,int k){
 if(!dev)return;
 if(!w||L<0||L>=40||rank<0||rank>3||(k!=2048&&k!=576))throw std::runtime_error("bad LoRA mapping");
 const float* a=dev+L*41472+(k==2048?0:26624);
 if(!views.emplace(w,Slice{a,a+8*k,rank,k}).second)throw std::runtime_error("duplicate LoRA pointer");
 if(views.size()==80||views.size()==240)fprintf(stderr,"[lr1214] registered %zu tensor slices\n",views.size());
}
template<class Y,int K,int NR>
__global__ void residual(const uint8_t* q,const uint8_t* scales,Y* out,const float* a,const float* b,int rank,size_t qs,size_t ss){
 const int r=blockIdx.x,t=threadIdx.x;
 float x=0,y=0;
 #pragma unroll 1
 for(int i=0;i<NR;i++){
   auto* p=q+i*qs+size_t(r)*K;
   auto* e=scales+i*ss+size_t(r)*(K/32);
   const float* aa=a+(rank+i)*K;
   for(int j=t;j<K;j+=256){
     __nv_fp8_e4m3 h; h.__x=p[j];
     float v=float(h)*__uint_as_float(uint32_t(e[j/32])<<23);
     x=fmaf(v,aa[j],x);y=fmaf(v,aa[4*K+j],y);
   }
 }
 __shared__ float sx[8],sy[8];
 for(int d=16;d;d>>=1){x+=__shfl_down_sync(0xffffffff,x,d);y+=__shfl_down_sync(0xffffffff,y,d);}
 if(t%32==0){sx[t/32]=x;sy[t/32]=y;}
 __syncthreads();
 if(t<32){
   x=t<8?sx[t]:0;y=t<8?sy[t]:0;
   for(int d=4;d;d>>=1){x+=__shfl_down_sync(0xffffffff,x,d);y+=__shfl_down_sync(0xffffffff,y,d);}
   if(!t){sx[0]=x;sy[0]=y;}
 }
 __syncthreads();
 x=sx[0];y=sy[0];
 for(int j=t;j<5120;j+=256){
   size_t idx=size_t(r)*5120+j;
   out[idx]=Y(float(out[idx])+fmaf(x,b[2*j],y*b[2*j+1]));
 }
}
void add(const uint8_t* w,const uint8_t* q,const uint8_t* s,int rows,int k,void* dst,bool out32,cudaStream_t st,size_t qs,size_t ss){
 if(!dev||rows<=0)return;
 auto it=views.find(w);
 if(it==views.end())return; // DSpark's separate draft layers never use this adapter
 Slice sl=it->second;
 if(k!=sl.k||!dst||!q||!s||(qs&&(k!=2048||sl.rank||!ss||out32)))throw std::runtime_error("adapter shape mismatch");
 if(qs)residual<__nv_bfloat16,2048,4><<<rows,256,0,st>>>(q,s,(__nv_bfloat16*)dst,sl.a,sl.b,0,qs,ss);
 else if(k==2048)residual<__nv_bfloat16,2048,1><<<rows,256,0,st>>>(q,s,(__nv_bfloat16*)dst,sl.a,sl.b,sl.rank,0,0);
 else if(out32)residual<float,576,1><<<rows,256,0,st>>>(q,s,(float*)dst,sl.a,sl.b,sl.rank,0,0);
 else residual<__nv_bfloat16,576,1><<<rows,256,0,st>>>(q,s,(__nv_bfloat16*)dst,sl.a,sl.b,sl.rank,0,0);
 static bool shown[4]={};
 int key=qs?0:k==2048?1:out32?2:3;
 if(!shown[key]){shown[key]=true;fprintf(stderr,"[lr1214] hook=%d width=%d rows=%d parts=%d\n",key,k,rows,qs?4:1);}
}
}
