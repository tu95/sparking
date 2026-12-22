#include "lr.cu"
#include <vector>
#include <cstdio>
#include <cmath>
template<class T>T* unified(int n){T* ptr; if(cudaMallocManaged(&ptr,n*sizeof(T))!=cudaSuccess)std::abort();return ptr;}
int main(){
 std::string why;
 if(lr1214::load("lr.h",&why)||!lr1214::load("adapter.gguf",&why))return 1;
 std::ifstream f("adapter.gguf",std::ios::binary);f.seekg(12064);std::vector<float> data(41472*40);f.read((char*)data.data(),data.size()*4);
 float err=0;int tested=0;
 auto q=unified<uint8_t>(8192*4),s=unified<uint8_t>(8192/32*4);
 auto y=unified<__nv_bfloat16>(5120*3);auto z=unified<float>(5120*3);
 uint8_t keys[400];
 for(int layer:{0,15,39})for(int k:{2048,576})for(int rank=0;rank<4;rank++)
 for(int mode=0;mode<2;mode++){
   bool quad=mode&&k==2048;if(quad&&rank)continue;
   bool fp32=mode&&k==576;
   int parts=quad?4:1;
   for(int i=0;i<k*4*parts;i++)q[i]=uint8_t(24+(i*17+layer)%56+((i/13)%2)*128);
   for(int i=0;i<k*4*parts/32;i++)s[i]=120+i%5;
   for(int i=0;i<5120*3;i++){y[i]=__float2bfloat16(0.0625f);z[i]=0.0625f;}
   auto w=keys+tested++;
   lr1214::bind(w,layer,rank,k);
   lr1214::add(w,q,s,3,k,fp32?(void*)z:(void*)y,fp32,0,quad?4*k:0,quad?k/8:0);
   if(cudaDeviceSynchronize()!=cudaSuccess)return 3;
   const float* A=data.data()+41472*layer+(k==2048?0:26624);const float* B=A+8*k;
   for(int row=0;row<3;row++){
     double ax[2]={};
     for(int r=0;r<parts;r++)for(int j=0;j<k;j++){
       int i=(r*4+row)*k+j;auto b=q[i];double x=ldexp(1+(b&7)/8.,int((b>>3)&15)-7+int(s[i/32])-127)*(b>=128?-1:1);
       for(int t=0;t<2;t++)ax[t]+=A[(4*t+rank+r)*k+j]*x;
     }
     for(int j=0;j<5120;j++){
       double want=.0625+ax[0]*B[2*j]+ax[1]*B[2*j+1];
       int i=row*5120+j;
       float diff=fabs(want-(fp32?z[i]:__bfloat162float(y[i])));
       float norm=diff/(fp32?1e-5:0.004*fabs(want)+1e-6);
       if(!std::isfinite(norm)||norm>1.)return 4;
       err=std::max(err,norm);
     }
   }
 }
 printf("PASS %d shapes %d outputs max_error/tol=%g\n",tested,tested*5120*3,err);
}
