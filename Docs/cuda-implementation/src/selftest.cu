// GPU self-test and micro-benchmark for the switched expand.
//   1. Runs the CUDA kernel on a random, mixed-rank problem and compares it with the CPU reference.
//   2. Times the kernel with CUDA events.
// Exit codes: 0 = GPU result matches the CPU reference, 1 = mismatch, 2 = CUDA error.
// Numbers printed here are measured on THIS machine; they are not the upstream SWITCH benchmark.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "gs/switched_expand_cuda.cuh"

namespace {

template <typename T>
int upload(T** dev, const std::vector<T>& host) {
    GS_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(dev), host.size() * sizeof(T)));
    GS_CUDA_CHECK(cudaMemcpy(*dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const int tokens = argc > 1 ? std::atoi(argv[1]) : 256;
    const int out_dim = argc > 2 ? std::atoi(argv[2]) : 2048;
    const int iters = argc > 3 ? std::atoi(argv[3]) : 50;
    if (tokens <= 0 || out_dim <= 0 || iters <= 0) {
        std::fprintf(stderr, "usage: gs_selftest [tokens] [out_dim] [iters]\n");
        return 2;
    }

    // Mixed ranks on purpose: this is the case the upstream doc says matters.
    const std::vector<int> rank = {32, 32, 32, 128, 512};
    const int n = static_cast<int>(rank.size());
    std::vector<int> shrink_col(n);
    std::vector<std::int64_t> b_offset(n);
    std::vector<float> scale(n, 0.5f);
    int stride = 0;
    std::int64_t b_total = 0;
    for (int i = 0; i < n; ++i) {
        shrink_col[i] = stride;
        b_offset[i] = b_total;
        stride += rank[i];
        b_total += static_cast<std::int64_t>(out_dim) * rank[i];
    }

    std::mt19937 rng(1234);  // fixed seed: reproducible
    std::uniform_real_distribution<float> val(-1.f, 1.f);
    std::uniform_int_distribution<int> pick(-1, n - 1);
    std::vector<float> shrink(static_cast<std::size_t>(tokens) * stride), b(b_total), out0(static_cast<std::size_t>(tokens) * out_dim);
    std::vector<int> token_adapter(tokens);
    for (auto& v : shrink) v = val(rng);
    for (auto& v : b) v = val(rng) * 0.1f;
    for (auto& v : out0) v = val(rng);
    for (auto& v : token_adapter) v = pick(rng);

    // CPU reference
    std::vector<float> ref = out0;
    gs::AdapterTable host_table{n, rank.data(), shrink_col.data(), b_offset.data(), scale.data()};
    gs::expand_reference({tokens, out_dim, stride, shrink.data(), b.data(), host_table, token_adapter.data(), ref.data()});

    // Device copy
    int *d_rank = nullptr, *d_col = nullptr, *d_tok = nullptr;
    std::int64_t* d_off = nullptr;
    float *d_scale = nullptr, *d_shrink = nullptr, *d_b = nullptr, *d_out = nullptr;
    if (upload(&d_rank, rank) || upload(&d_col, shrink_col) || upload(&d_tok, token_adapter) ||
        upload(&d_off, b_offset) || upload(&d_scale, scale) || upload(&d_shrink, shrink) ||
        upload(&d_b, b) || upload(&d_out, out0))
        return 2;

    gs::AdapterTable dev_table{n, d_rank, d_col, d_off, d_scale};
    const gs::ExpandArgs dev_args{tokens, out_dim, stride, d_shrink, d_b, dev_table, d_tok, d_out};

    GS_CUDA_CHECK(gs::launch_switched_expand(dev_args));
    GS_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> got(out0.size());
    GS_CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) max_err = std::fmax(max_err, std::fabs(got[i] - ref[i]));
    const bool ok = max_err < 1e-3;  // fp32 accumulation order differs only by rounding on these sizes

    // Timing: re-uploading `out` each run is unnecessary for timing, the kernel adds in place.
    cudaEvent_t t0, t1;
    GS_CUDA_CHECK(cudaEventCreate(&t0));
    GS_CUDA_CHECK(cudaEventCreate(&t1));
    GS_CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) GS_CUDA_CHECK(gs::launch_switched_expand(dev_args));
    GS_CUDA_CHECK(cudaEventRecord(t1));
    GS_CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.f;
    GS_CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

    const double useful = static_cast<double>(gs::count_macs(gs::ExpandArgs{tokens, out_dim, stride, nullptr, nullptr, host_table, token_adapter.data(), nullptr}, false));
    const double padded = static_cast<double>(gs::count_macs(gs::ExpandArgs{tokens, out_dim, stride, nullptr, nullptr, host_table, token_adapter.data(), nullptr}, true));
    const double per_call_ms = ms / iters;

    std::printf("{\"match_cpu_reference\": %s, \"max_abs_error\": %.3g, \"tokens\": %d, \"out_dim\": %d, "
                "\"ms_per_call\": %.4f, \"useful_gmacs\": %.3f, \"padded_gmacs\": %.3f, "
                "\"padding_overhead_x\": %.2f}\n",
                ok ? "true" : "false", max_err, tokens, out_dim, per_call_ms, useful / 1e9, padded / 1e9,
                useful > 0 ? padded / useful : 0.0);

    cudaFree(d_rank); cudaFree(d_col); cudaFree(d_tok); cudaFree(d_off);
    cudaFree(d_scale); cudaFree(d_shrink); cudaFree(d_b); cudaFree(d_out);
    return ok ? 0 : 1;
}
