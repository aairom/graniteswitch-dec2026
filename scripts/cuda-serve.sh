#!/usr/bin/env bash
# Check the GPU, then print (default) or run the vLLM command that serves Granite Switch.
#   scripts/cuda-serve.sh --profile 8b-single-gpu                  preflight + print the command
#   scripts/cuda-serve.sh --profile 8b-single-gpu --run            preflight + start the server
#   scripts/cuda-serve.sh --profile 30b-multi-gpu --model ./my-granite-switch --port 8001
# Run this ON the CUDA host. Extra arguments are passed to gs_cuda.serve_plan (see its --help).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PKG="$ROOT/Docs/cuda-implementation"
cd "$PKG"

if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY="python3"; fi

# Pull out --profile so the preflight and the plan agree on it.
PROFILE="8b-single-gpu"
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
  if [ "${ARGS[$i]}" = "--profile" ] && [ $((i + 1)) -lt ${#ARGS[@]} ]; then PROFILE="${ARGS[$((i + 1))]}"; fi
done

echo "== GPU preflight (profile: $PROFILE)"
if ! "$PY" -m gs_cuda.preflight --profile "$PROFILE"; then
  echo "Preflight failed: this host cannot serve profile '$PROFILE'. See the reasons above." >&2
  echo "Tip: run scripts/hardware-check.sh, or point SWITCH_BASE_URL at a remote CUDA server." >&2
  exit 1
fi

echo "== vLLM command"
exec "$PY" -m gs_cuda.serve_plan "$@"
