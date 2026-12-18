#!/usr/bin/env bash
# Hardware capability check for running Granite Switch in live mode.
# Granite Switch is served with vLLM, which needs an NVIDIA CUDA GPU.
# Prints a JSON report followed by a plain-English recommendation.
# Optional: MIN_VRAM_GB (default 24) sets the VRAM threshold.
set -u

MIN_VRAM_GB="${MIN_VRAM_GB:-24}"
OS="$(uname -s)"
ARCH="$(uname -m)"

# --- CPU, RAM, disk -------------------------------------------------------
if [ "$OS" = "Darwin" ]; then
  CPU_MODEL="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo unknown)"
  CPU_CORES="$(sysctl -n hw.ncpu 2>/dev/null || echo 0)"
  RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
else
  CPU_MODEL="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//')"
  CPU_MODEL="${CPU_MODEL:-unknown}"
  CPU_CORES="$(nproc 2>/dev/null || echo 0)"
  RAM_KB="$(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
  RAM_BYTES=$((RAM_KB * 1024))
fi
RAM_GB=$((RAM_BYTES / 1024 / 1024 / 1024))
DISK_FREE_GB="$(df -k . 2>/dev/null | awk 'NR==2 {printf "%d", $4/1024/1024}')"
DISK_FREE_GB="${DISK_FREE_GB:-0}"

# --- GPU / CUDA -----------------------------------------------------------
NVIDIA_PRESENT=false
GPU_NAME="none"
GPU_DRIVER="none"
VRAM_GB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  LINE="$(nvidia-smi --query-gpu=name,driver_version,memory.total \
    --format=csv,noheader,nounits 2>/dev/null | head -n1)"
  if [ -n "$LINE" ]; then
    NVIDIA_PRESENT=true
    GPU_NAME="$(echo "$LINE" | cut -d, -f1 | sed 's/^ *//;s/ *$//')"
    GPU_DRIVER="$(echo "$LINE" | cut -d, -f2 | sed 's/^ *//;s/ *$//')"
    VRAM_MB="$(echo "$LINE" | cut -d, -f3 | tr -d ' ')"
    VRAM_GB=$((VRAM_MB / 1024))
  fi
fi

if [ "$NVIDIA_PRESENT" = false ] && [ "$OS" = "Darwin" ]; then
  # Report the integrated GPU for information only (not usable by vLLM CUDA).
  GPU_NAME="$(system_profiler SPDisplaysDataType 2>/dev/null \
    | awk -F': ' '/Chipset Model/ {print $2; exit}')"
  GPU_NAME="${GPU_NAME:-none} (non-CUDA)"
fi

CUDA_TOOLKIT=false
command -v nvcc >/dev/null 2>&1 && CUDA_TOOLKIT=true

# --- Verdict --------------------------------------------------------------
if [ "$NVIDIA_PRESENT" = false ]; then
  VERDICT="not_capable"
  MSG="No NVIDIA CUDA GPU detected on this $OS/$ARCH machine. vLLM Granite Switch cannot run locally. Keep MODE=simulated, or point SWITCH_BASE_URL at a remote vLLM server (see Docs/Quickstart.md)."
elif [ "$VRAM_GB" -lt "$MIN_VRAM_GB" ]; then
  VERDICT="limited"
  MSG="NVIDIA GPU found but only ${VRAM_GB} GB VRAM (< ${MIN_VRAM_GB} GB). Try a quantized model with a reduced context length, or use a remote server."
else
  VERDICT="capable"
  MSG="NVIDIA GPU with ${VRAM_GB} GB VRAM detected. Local vLLM Granite Switch is feasible."
  [ "$CUDA_TOOLKIT" = false ] && MSG="$MSG Install the CUDA toolkit if vLLM needs to build kernels."
fi

cat <<EOF
{
  "os": "$OS",
  "arch": "$ARCH",
  "cpu_model": "$CPU_MODEL",
  "cpu_cores": $CPU_CORES,
  "ram_gb": $RAM_GB,
  "disk_free_gb": $DISK_FREE_GB,
  "nvidia_gpu": $NVIDIA_PRESENT,
  "gpu_name": "$GPU_NAME",
  "gpu_driver": "$GPU_DRIVER",
  "vram_gb": $VRAM_GB,
  "cuda_toolkit": $CUDA_TOOLKIT,
  "min_vram_gb": $MIN_VRAM_GB,
  "verdict": "$VERDICT"
}
EOF
echo
echo "Recommendation: $MSG"
[ "$VERDICT" = "capable" ]
