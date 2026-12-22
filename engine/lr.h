#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace lr1214 {
void bind(const uint8_t* address,int layer,int rank,int width);
void add(const uint8_t* w,const uint8_t* q,const uint8_t* s,int rows,int width,
         void* y,bool out32,cudaStream_t st,size_t qs=0,size_t ss=0);
}
