// Switched, in-place LoRA "expand" with heterogeneous ranks.
//
// This header is the single source of truth for the math. It compiles as plain C++17 (CPU reference,
// unit-tested without a GPU) and as CUDA (device code calls the very same function).
//
// Scope: an EDUCATIONAL re-statement of one idea from the Granite Switch SWITCH kernels
// (docs/SWITCH_KERNELS.md upstream): every token selects one adapter, the expand runs at that
// adapter's OWN rank, the result is added in place into the base output, and tokens without an
// adapter are skipped. It is NOT the upstream kernel (upstream uses fused GEMM + Triton, tiling and
// tensor cores) and vLLM does not call it. Use it to learn, test and benchmark the idea.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__CUDA__)
#define GS_HOST_DEVICE __host__ __device__
#else
#define GS_HOST_DEVICE
#endif

namespace gs {

// Per-adapter metadata. All arrays have `num_adapters` entries and live in the same memory space
// (host for the CPU reference, device for the kernel).
struct AdapterTable {
    int num_adapters;
    const int* rank;                // LoRA rank r of each adapter (they may all differ)
    const int* shrink_col;          // first column of the adapter's slice in each token's shrink row
    const std::int64_t* b_offset;   // element offset of the adapter's B matrix in `b_data`
    const float* scale;             // alpha / r style scaling
};

// Arguments of one expand call.
//   shrink : [num_tokens, shrink_stride]  x.A for every adapter, side by side (output of the fused GEMM)
//   b_data : concatenated B matrices, adapter a stored row-major as [out_dim, rank[a]]
//   token_adapter : [num_tokens], adapter id per token, or -1 for "no adapter"
//   out    : [num_tokens, out_dim], already holds the base output; updated in place
struct ExpandArgs {
    int num_tokens;
    int out_dim;
    int shrink_stride;
    const float* shrink;
    const float* b_data;
    AdapterTable adapters;
    const int* token_adapter;
    float* out;
};

// One output element: out[token, col] += scale * dot(shrink slice, B row). Called per thread on GPU.
GS_HOST_DEVICE inline void expand_one(const ExpandArgs& a, int token, int col) {
    const int id = a.token_adapter[token];
    if (id < 0 || id >= a.adapters.num_adapters) return;  // conditional skip: no adapter, no work

    const int r = a.adapters.rank[id];
    const float* s = a.shrink + static_cast<std::int64_t>(token) * a.shrink_stride + a.adapters.shrink_col[id];
    const float* brow = a.b_data + a.adapters.b_offset[id] + static_cast<std::int64_t>(col) * r;

    float acc = 0.0f;
    for (int k = 0; k < r; ++k) acc += s[k] * brow[k];
    a.out[static_cast<std::int64_t>(token) * a.out_dim + col] += a.adapters.scale[id] * acc;
}

// CPU reference for the whole call. The CUDA kernel must match it.
inline void expand_reference(const ExpandArgs& a) {
    for (int t = 0; t < a.num_tokens; ++t)
        for (int c = 0; c < a.out_dim; ++c) expand_one(a, t, c);
}

// Multiply-accumulate count of the expand. `padded=true` models an engine that sizes every adapter to
// the largest rank (the behaviour the upstream doc describes for Punica's max_lora_rank).
inline std::int64_t count_macs(const ExpandArgs& a, bool padded) {
    int max_rank = 0;
    for (int i = 0; i < a.adapters.num_adapters; ++i)
        if (a.adapters.rank[i] > max_rank) max_rank = a.adapters.rank[i];

    std::int64_t total = 0;
    for (int t = 0; t < a.num_tokens; ++t) {
        const int id = a.token_adapter[t];
        if (id < 0 || id >= a.adapters.num_adapters) continue;
        total += static_cast<std::int64_t>(a.out_dim) * (padded ? max_rank : a.adapters.rank[id]);
    }
    return total;
}

}  // namespace gs
