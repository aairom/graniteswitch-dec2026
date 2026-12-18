// CUDA implementation of the switched expand declared in gs/switched_expand.hpp.
// Educational: one thread per output element, no tiling or tensor cores (see the header for scope).
#include "gs/switched_expand_cuda.cuh"

#include <cstdio>

namespace gs {

namespace {

__global__ void switched_expand_kernel(ExpandArgs args) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int token = blockIdx.y;
    if (token >= args.num_tokens || col >= args.out_dim) return;
    expand_one(args, token, col);  // same function the CPU reference calls
}

}  // namespace

cudaError_t launch_switched_expand(const ExpandArgs& device_args, cudaStream_t stream) {
    constexpr int kThreads = 128;
    const dim3 block(kThreads);
    const dim3 grid((device_args.out_dim + kThreads - 1) / kThreads, device_args.num_tokens);
    switched_expand_kernel<<<grid, block, 0, stream>>>(device_args);
    return cudaGetLastError();
}

const char* describe(cudaError_t err) { return cudaGetErrorString(err); }

}  // namespace gs
