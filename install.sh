#!/usr/bin/env bash
# Copyright 2026 MRT3 Linux contributors (Apache-2.0, derived from Google LLC's magenta-realtime).
# One-line installer for MRT3 Linux (Real-Time Audio-to-Audio on NVIDIA CUDA + PipeWire).
#
# Usage (from anywhere):
#   curl -fsSL https://raw.githubusercontent.com/Baetek/mrt3-linux/main/install.sh | bash
#
# Or inside a local clone:
#   ./install.sh

set -euo pipefail

REPO_URL="${MRT3_REPO_URL:-https://github.com/Baetek/mrt3-linux.git}"
INSTALL_DIR="${MRT3_INSTALL_DIR:-$HOME/mrt3-linux}"
SKIP_DOWNLOAD="${MRT3_SKIP_DOWNLOAD:-0}"

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
info() { printf '\033[36m▸\033[0m %s\n' "$*"; }
warn() { printf '\033[33m!\033[0m %s\n' "$*"; }
ok()   { printf '\033[32m✓\033[0m %s\n' "$*"; }

bold "=== MRT3 Linux — Real-Time Audio-to-Audio Installer ==="

# 1. Verify Linux + NVIDIA GPU
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Error: MRT3 Linux is built for Linux with an NVIDIA CUDA GPU." >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "Error: nvidia-smi not found. Please install NVIDIA proprietary drivers first." >&2
  exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)"
CUDA_VER="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1.\2/p' | head -n 1)"
CUDA_MAJOR="${CUDA_VER%%.*}"
if [[ -z "$CUDA_MAJOR" ]]; then
  CUDA_MAJOR="12"
fi
if (( CUDA_MAJOR >= 13 )); then
  CUDA_EXTRA="cuda13"
else
  CUDA_EXTRA="cuda12"
fi
ok "Detected GPU: ${GPU_NAME} (Driver CUDA ${CUDA_VER:-unknown} -> ${CUDA_EXTRA})"

# 2. Check PortAudio shared library (needed by sounddevice)
if ! ldconfig -p 2>/dev/null | grep -q "libportaudio\.so\.2"; then
  warn "libportaudio.so.2 was not found on your system."
  echo "  Install PortAudio before running audio:"
  echo "    Ubuntu/Debian: sudo apt update && sudo apt install -y libportaudio2 portaudio19-dev"
  echo "    Fedora:        sudo dnf install -y portaudio portaudio-devel"
  echo "    Arch:          sudo pacman -S --needed portaudio"
fi

# 3. Resolve install directory (in-place if already inside repo, else clone)
if [[ -f "./pyproject.toml" && -d "./linux_rt" ]]; then
  INSTALL_DIR="$(pwd)"
  info "Installing in current repository: ${INSTALL_DIR}"
else
  if [[ -d "${INSTALL_DIR}/.git" ]]; then
    info "Updating existing checkout at ${INSTALL_DIR}..."
    git -C "${INSTALL_DIR}" pull --ff-only || true
  else
    info "Cloning ${REPO_URL} -> ${INSTALL_DIR}..."
    git clone "${REPO_URL}" "${INSTALL_DIR}"
  fi
fi
cd "${INSTALL_DIR}"

# 4. Ensure uv is installed
if ! command -v uv >/dev/null 2>&1; then
  info "Installing uv (fast Python package manager)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
ok "Using uv: $(uv --version)"

# 5. Create Python 3.12 virtualenv & install JAX CUDA + MLX CUDA + studio server deps
if [[ ! -d ".venv" ]]; then
  info "Creating Python 3.12 virtual environment (.venv)..."
  uv venv --python 3.12 .venv
fi

info "Installing MRT3 Linux dependencies (${CUDA_EXTRA})..."
uv pip install --python .venv/bin/python \
  -e ".[jax,mlx]" \
  "jax[${CUDA_EXTRA}]" \
  "mlx[${CUDA_EXTRA}]==0.32.1" \
  sounddevice soundfile fastapi "uvicorn[standard]" python-multipart python-rtmidi
ok "Python environment ready."

# 6. Download official MRT3 weights & resources from Google's HuggingFace repo (CC-BY-4.0)
MAGENTA_HOME="$HOME/Documents/Magenta/magenta-rt-v3"
if [[ "${SKIP_DOWNLOAD}" != "1" ]]; then
  if [[ ! -f "${MAGENTA_HOME}/resources/spectrostream/encoder.safetensors" || ! -d "${MAGENTA_HOME}/resources/musiccoca" ]]; then
    info "Downloading MRT3 shared resources (MusicCoCa + SpectroStream encoder)..."
    .venv/bin/mrt models init --a2a
  else
    ok "MRT3 shared resources already present."
  fi

  if [[ ! -f "${MAGENTA_HOME}/checkpoints/mrt3_base.safetensors" ]]; then
    info "Downloading mrt3_base.safetensors checkpoint (~9.5 GB, one-time)..."
    .venv/bin/mrt checkpoints download mrt3_base --a2a
  else
    ok "mrt3_base.safetensors checkpoint already present."
  fi
fi

# 7. Install convenient one-word launcher in ~/.local/bin/mrt3-linux
chmod +x "${INSTALL_DIR}/run-realtime.sh" "${INSTALL_DIR}/install.sh"
mkdir -p "$HOME/.local/bin"
ln -sf "${INSTALL_DIR}/run-realtime.sh" "$HOME/.local/bin/mrt3-linux"
ok "Installed command: ~/.local/bin/mrt3-linux"

echo ""
bold "✓ Installation complete!"
echo ""
echo "Run MRT3 Live Audio-to-Audio with:"
echo "  ${INSTALL_DIR}/run-realtime.sh --open"
echo "Or from anywhere (if ~/.local/bin is in your PATH):"
echo "  mrt3-linux --open"
echo ""
echo "Tip: The first launch compiles a single-graph CUDA kernel (~20s) and caches it"
echo "     on disk (~/.cache/magenta-rt/jax-xla-cache-v3) for ~3s startups afterwards."
