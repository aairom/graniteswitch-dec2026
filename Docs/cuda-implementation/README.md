# CUDA package for Granite Switch

Everything needed to run Granite Switch on an NVIDIA GPU host and to point the demo app at it.

## Read this first: what is and is not here

Granite Switch already ships its own GPU code upstream: Triton kernels, FlashAttention-3 scheduling and a vLLM plugin that registers itself through the `vllm.general_plugins` entry point. **You do not write CUDA to run Granite Switch.** You install it on a CUDA host and serve it with vLLM.

So this package contains four things, each honest about its scope:

| Part | What it is | Tested here |
|---|---|---|
| `gs_cuda/` Python | GPU preflight, vLLM command builder, latency benchmark client | Unit tests, no GPU needed |
| `Containerfile` | NVIDIA-ready serving image (multi-stage, non-root, healthcheck) | Lint only; not built here |
| `src/` + `include/` C++/CUDA | An **educational** switched-expand kernel (one idea from the upstream SWITCH kernels), a device probe and a GPU self-test | CPU reference compiled and run; `.cu` files syntax-checked only |
| `CMakeLists.txt`, `CMakePresets.json` | Build for several GPU architectures, with a CPU-only preset | CPU-only preset built and run via CMake and CTest |

The kernel here is **not** the upstream SWITCH kernel and vLLM does not call it. It exists so you can read, test and benchmark the idea (per-adapter rank, in-place add, skip tokens without an adapter). No `.cu` file has been compiled with `nvcc` or run on a GPU by the author; the first run on your GPU host is the real test.

## Requirements

| Item | Requirement | Source |
|---|---|---|
| GPU | NVIDIA, compute capability 8.0 or newer (bfloat16) | Granite models are served in bf16 |
| VRAM | 16 GB (3B), 24 GB (8B), 2 x 48 GB (30B), planning estimates | `profiles.json` |
| Driver | 580 or newer for CUDA 13 builds of vLLM | NVIDIA minor-version compatibility |
| vLLM | `>=0.26,<0.33` (the `/v1/systemone` route needs 0.32) | Granite Switch `pyproject.toml` and docs |
| Python | 3.10 or newer | Granite Switch tutorials |
| Build | CMake 3.24+, a C++17 compiler, CUDA toolkit for `.cu` targets | `CMakeLists.txt` |

## Quick start (on the CUDA host)

```bash
# 1. Install Granite Switch with the vLLM extra (also installs vLLM)
pip install "granite-switch[vllm]"

# 2. From the project root: check the GPU, then print the serve command
scripts/cuda-serve.sh --profile 8b-single-gpu

# 3. Start it
scripts/cuda-serve.sh --profile 8b-single-gpu --run

# 4. Point the demo app at it (in .env on the machine running the app)
#    MODE=live
#    SWITCH_BASE_URL=<this host's /v1 URL>
#    SWITCH_MODEL=<served model name>
```

## Build and test the C++/CUDA code

```bash
scripts/cuda-build.sh --cpu-only   # CPU reference test, works anywhere
scripts/cuda-build.sh              # CUDA targets too, when nvcc is found
build=Docs/cuda-implementation/_build/cuda-release
$build/gs_device_probe             # lists GPUs as JSON
$build/gs_selftest 256 2048 50     # GPU vs CPU check + timing (tokens, out_dim, iterations)
```

`gs_selftest` exits 0 only if the GPU result matches the CPU reference. Its timings are measured on your GPU and are not comparable to the upstream benchmark.

## Container

```bash
podman build --format docker -t granite-switch-cuda -f Containerfile .
podman run --rm --device nvidia.com/gpu=all -p 8000:8000 \
  -v "$PWD/models:/models:ro" granite-switch-cuda --model /models/my-granite-switch
```

Docker users replace `--device nvidia.com/gpu=all` with `--gpus all`. The container needs the NVIDIA Container Toolkit on the host. Verify the pinned `vllm/vllm-openai` tag exists for your driver before building.

## Benchmark a running server

```bash
python -m gs_cuda.bench_client --base-url "$SWITCH_BASE_URL" --model "$SWITCH_MODEL" --requests 50
```

Prints mean, p50, p95 and max latency of `/v1/systemone` calls. All values are measured on the server you point it at.

## Layout

```text
cuda-implementation/
  CMakeLists.txt, CMakePresets.json, Containerfile, profiles.json
  gs_cuda/        preflight.py  serve_plan.py  bench_client.py
  include/gs/     switched_expand.hpp (math, CPU+GPU)  switched_expand_cuda.cuh (launch API)
  src/            switched_expand.cu  device_probe.cu  selftest.cu
  tests/          reference_test.cpp  stub/cuda_runtime.h (syntax-check helper only)
```

Python tests live in the project's `tests/` folder (`test_preflight.py`, `test_serve_plan.py`, `test_bench_client.py`, `test_cuda_cpp.py`).

## License

Apache License 2.0, like the project and upstream Granite Switch.
