// Host-side API of the CUDA switched expand. Include from .cu / .cpp files compiled with the CUDA toolkit.
#pragma once

#include <cstdio>

#include <cuda_runtime.h>

#include "gs/switched_expand.hpp"

namespace gs {

// Launch the kernel. Every pointer inside `device_args` must already be a device pointer.
// Asynchronous on `stream`; returns the launch status (cudaGetLastError), not the completion status.
cudaError_t launch_switched_expand(const ExpandArgs& device_args, cudaStream_t stream = nullptr);

// Human-readable text for a CUDA status.
const char* describe(cudaError_t err);

}  // namespace gs

// Abort-with-message helper for the command-line tools in this folder.
#define GS_CUDA_CHECK(call)                                                                  \
    do {                                                                                     \
        const cudaError_t gs_err_ = (call);                                                  \
        if (gs_err_ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__,  \
                         cudaGetErrorString(gs_err_));                                       \
            return 2;                                                                        \
        }                                                                                    \
    } while (0)
