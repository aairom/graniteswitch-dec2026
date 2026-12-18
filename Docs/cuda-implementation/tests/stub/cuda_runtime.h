// Minimal stand-in for <cuda_runtime.h>, used ONLY for a host-side syntax check of the .cu files on
// machines without the CUDA toolkit (see tests/syntax_check.sh). It declares just what this project uses.
// It is not a CUDA implementation: nothing here can run a kernel.
#pragma once

#include <cstddef>

#ifndef __global__
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#endif

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct uint3 { unsigned x, y, z; };

extern "C" {
typedef int cudaError_t;
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st* cudaEvent_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };

struct cudaDeviceProp {
    char name[256];
    std::size_t totalGlobalMem;
    int major, minor, multiProcessorCount;
};

cudaError_t cudaMalloc(void** p, std::size_t n);
cudaError_t cudaFree(void* p);
cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t n, cudaMemcpyKind k);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaGetLastError();
const char* cudaGetErrorString(cudaError_t e);
cudaError_t cudaGetDeviceCount(int* n);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int dev);
cudaError_t cudaRuntimeGetVersion(int* v);
cudaError_t cudaDriverGetVersion(int* v);
cudaError_t cudaEventCreate(cudaEvent_t* e);
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t e);
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b);
// Launch plumbing that clang lowers <<<...>>> to when it finds no real CUDA install.
cudaError_t cudaConfigureCall(dim3 grid, dim3 block, std::size_t shared, cudaStream_t s);
cudaError_t cudaSetupArgument(const void* arg, std::size_t size, std::size_t offset);
cudaError_t cudaLaunch(const void* func);
}

extern const uint3 threadIdx, blockIdx;
extern const dim3 blockDim, gridDim;
