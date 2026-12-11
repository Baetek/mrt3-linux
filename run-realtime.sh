#!/usr/bin/env bash
set -euo pipefail

# Resolve symlinks so ~/.local/bin/mrt3-linux works from any directory
SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"

export MLX_PTX_CACHE_DIR="${MLX_PTX_CACHE_DIR:-$HOME/.cache/magenta-rt/mlx-ptx}"
export MLX_USE_CUDA_GRAPHS="${MLX_USE_CUDA_GRAPHS:-1}"
export MLX_MAX_OPS_PER_BUFFER="${MLX_MAX_OPS_PER_BUFFER:-250}"
export MLX_CUDA_GRAPH_CACHE_SIZE="${MLX_CUDA_GRAPH_CACHE_SIZE:-4096}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/magenta-rt/jax-xla-cache-v3}"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="${JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS:-1}"
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,DYNAMIC_SLICE_FUSION,WHILE,CONDITIONAL --xla_gpu_graph_min_graph_size=1 --xla_gpu_experimental_enable_conv_fusion=true"
mkdir -p "$MLX_PTX_CACHE_DIR" "$JAX_COMPILATION_CACHE_DIR"

exec "$SCRIPT_DIR/.venv/bin/python" -m linux_rt.cli "$@"
