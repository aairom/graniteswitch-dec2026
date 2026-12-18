#!/usr/bin/env bash
# Build and test the CUDA package in Docs/cuda-implementation.
#   scripts/cuda-build.sh            CPU reference test always; CUDA targets when nvcc is found
#   scripts/cuda-build.sh --cpu-only force the CPU-only preset (works on macOS/Linux, no GPU)
#   scripts/cuda-build.sh --native   build CUDA for the local GPU only (faster compile)
# Build output goes to Docs/cuda-implementation/_build/ (git-ignored: folders starting with _).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PKG="$ROOT/Docs/cuda-implementation"
cd "$PKG"

command -v cmake >/dev/null 2>&1 || { echo "error: cmake >= 3.24 is required" >&2; exit 2; }

PRESET="cuda-release"
case "${1:-}" in
  --cpu-only) PRESET="cpu-only" ;;
  --native)   PRESET="cuda-native" ;;
  "")         command -v nvcc >/dev/null 2>&1 || { echo "note: nvcc not found, using the cpu-only preset"; PRESET="cpu-only"; } ;;
  *)          echo "usage: $0 [--cpu-only|--native]" >&2; exit 2 ;;
esac

cmake --preset "$PRESET"
cmake --build --preset "$PRESET"
# GPU-labelled tests are skipped automatically when no GPU preset is used; on a GPU host they run too.
ctest --preset "$PRESET"
echo "OK: preset $PRESET built and tested (binaries in $PKG/_build/$PRESET)"
