// Prints the CUDA devices visible to this process as JSON on stdout (the Python preflight can use it).
// Exit codes: 0 = at least one device, 1 = no device, 2 = CUDA runtime error.
#include <cstdio>

#include <cuda_runtime.h>

int main() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(err));
        return 2;
    }

    int runtime = 0, driver = 0;
    cudaRuntimeGetVersion(&runtime);
    cudaDriverGetVersion(&driver);

    std::printf("{\n  \"cuda_runtime\": %d,\n  \"cuda_driver\": %d,\n  \"devices\": [", runtime, driver);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) return 2;
        std::printf("%s\n    {\"index\": %d, \"name\": \"%s\", \"compute_capability\": \"%d.%d\", "
                    "\"vram_gb\": %.1f, \"sm_count\": %d}",
                    i ? "," : "", i, p.name, p.major, p.minor,
                    static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0), p.multiProcessorCount);
    }
    std::printf("\n  ]\n}\n");
    return count > 0 ? 0 : 1;
}
