# MRT3 Linux — Real-Time Audio-to-Audio on NVIDIA CUDA

> **Unofficial Linux CUDA real-time port** built on top of Google DeepMind's Apache-2.0 [`magenta/magenta-realtime`](https://github.com/magenta/magenta-realtime) codebase (not affiliated with or endorsed by Google). All upstream `magenta_rt/` files remain unmodified; the original upstream documentation is preserved in [`UPSTREAM_README.md`](UPSTREAM_README.md).

Run **Magenta RealTime 3 (MRT3)** — a 2.3B-parameter streaming audio-to-audio accompaniment model — **live at 25 Hz (40 ms frames) with low latency and zero dropouts on Linux + NVIDIA GPUs** via PipeWire and a browser-based studio UI.

![MRT3 Linux Live Audio-to-Audio Studio UI](docs/studio-ui.png)
*Browser-based studio UI running MRT3 live on Linux + NVIDIA CUDA via PipeWire, with live style/role steering, guidance & self-memory controls, precision switching, and real-time latency telemetry.*

---

## Quick Start

### Prerequisites
- **Linux** (x86_64) with an **NVIDIA GPU** (Ampere / Ada Lovelace / Hopper recommended; 8+ GB VRAM for INT8/INT4, 12+ GB for BF16) and NVIDIA proprietary drivers (`nvidia-smi` working)
- **PipeWire** (standard on modern Ubuntu/Fedora/Arch) and **PortAudio**:
  ```bash
  # Ubuntu / Debian
  sudo apt update && sudo apt install -y libportaudio2 portaudio19-dev

  # Fedora
  sudo dnf install -y portaudio portaudio-devel

  # Arch
  sudo pacman -S --needed portaudio
  ```

### One-Line Install
Clones this repository to `~/mrt3-linux`, creates a Python 3.12 virtualenv via `uv`, installs JAX CUDA + audio/web dependencies, downloads the official MRT3 weights (~9.5 GB one-time from Google's HuggingFace repo), and links `mrt3-linux` into `~/.local/bin`:

```bash
curl -fsSL https://raw.githubusercontent.com/Baetek/mrt3-linux/main/install.sh | bash
```

*(Already cloned the repo? Just run `./install.sh` inside it.)*

### One-Line Run
```bash
mrt3-linux --open
```
*(Or `./run-realtime.sh --open` inside the repo directory.)*

The web UI opens immediately at **`http://127.0.0.1:7860/`** with a live compiling spinner while weights load and XLA builds the single-graph CUDA kernel (~20s on first run; cached on disk in `~/.cache/magenta-rt/jax-xla-cache-v3` for **~3s** startups afterwards).

---

## Performance Benchmarks

Measured on an **ASUS ROG Strix G18** (Intel i9-13980HX, **RTX 4090 Laptop GPU 16 GB**, Ubuntu Linux, PipeWire, Focusrite Scarlett 4i4 USB → Bluetooth A2DP headphones) streaming live 48 kHz stereo audio at 25 fps (40 ms frame budget):

| Metric | Baseline JAX BF16 (Linux) | **MRT3 Linux Single-Graph INT8** | Improvement |
|---|---|---|---|
| **Frame Latency (median / max)** | 25.1 ms → **71–82 ms** spikes | **13.9 ms** (max **15.2 ms**) | **~2× faster**, zero spikes > 40 ms |
| **Live Server CPU Usage** | ~78% (CUDA spin-wait) | **~6.4%** | **12× lower CPU** |
| **GPU Power Draw & Temp** | 100.4 W · 87 °C (SW thermal throttle) | **~60 W · 66–69 °C** (no throttle) | **-40 W**, stays cool indefinitely |
| **GPU Utilization (at 25 fps)** | 63% | **26–37%** | Plenty of thermal headroom |
| **CUDA Launches / Frame** | 157 launches + per-step graph updates | **1 single CUDA Graph** · **0 updates** | Immune to CPU clock throttling |
| **BF16 Numerical Fidelity** | Reference | `0.999995` logit cosine sim · `40/40` enc tokens | Exact math preserved |

### Selectable Precision Modes (Live in UI)
Switch right inside **Engine & Latency → Precision** (each precision compiles once in ~20s and caches on disk):

| Mode | Speed (RTX 4090 Laptop) | VRAM | Power | Notes |
|---|---|---|---|---|
| **INT8** *(default)* | ~13.9 ms / frame | ~2.8 GB | ~60 W | Best balance — near-lossless, cool, rock-solid |
| **FP8** | ~14.0 ms / frame | ~2.8 GB | ~60 W | Native Ada/Hopper `e4m3fn` with safe clamping |
| **INT4** *(Group-64)* | ~10 ms / frame | ~1.7 GB | ~45 W | Fastest & coolest — great for smaller GPUs / laptops |
| **BF16** | ~19 ms / frame | ~5.0 GB | ~80 W | Full 16-bit unquantized weights |

You can also set the startup precision via environment variable:
```bash
MRT3_QUANT=int4 mrt3-linux --open
```

![Engine & Latency Controls and Live Telemetry](docs/engine-latency-detail.png)
*Live buffer cushion, optional 5 ms PipeWire I/O mode, on-the-fly precision picker (`INT8 / FP8 / INT4 / BF16`), and real-time frame latency / dropout meters.*

---

## Summary of Changes vs. Upstream `magenta/magenta-realtime`

Upstream `magenta-realtime` targets Apple Silicon (macOS C++ / MLX) for real-time streaming. Rather than modifying any upstream files under `magenta_rt/`, all Linux real-time infrastructure lives cleanly in [`linux_rt/`](linux_rt/), [`install.sh`](install.sh), and [`run-realtime.sh`](run-realtime.sh):

### 1. Single-CUDA-Graph JAX Engine ([`linux_rt/fast_mrt3_jax.py`](linux_rt/fast_mrt3_jax.py), [`linux_rt/jax_a2a_backend.py`](linux_rt/jax_a2a_backend.py))
- **Eliminated all 157 CUDA Graph breaks → 1 single `kCommandBuffer`**:
  - Replaced `cuFFT` STFT/ISTFT with `sl.STFT(..., use_dft_matrix=True)` and an exact float64-derived COLA `MatrixInverseSTFT` (eliminating `kFft` graph breaks).
  - Enabled `--xla_gpu_experimental_enable_conv_fusion=true` so all 80 SpectroStream `Conv2D`/`Conv2DTranspose` layers lower into cuDNN Graph API calls inside the same single CUDA Graph.
- **Zero per-frame CUDA Graph updates**:
  - All mutable inputs, outputs, and KV-caches use fixed donated GPU buffers updated in-place via `cuMemcpyHtoD_v2` / `cuMemcpyDtoH_v2`. Buffer pointers stay invariant across every step, preventing XLA from re-recording the ~2,000-node graph each frame (which previously stretched latency to 70+ ms whenever laptop CPUs thermally clocked down).
- **Persistent `CU_CTX_SCHED_BLOCKING_SYNC`**:
  - Calls `cuDevicePrimaryCtxSetFlags(0, 0x04)` **and** `cuDevicePrimaryCtxRetain` before JAX/MLX initialize, preventing XLA from silently resetting the context back to 100% CPU spin-wait. Cuts live server CPU usage from ~78% to ~6.4%.
- **Algorithmic & kernel speedups (exact MRT3 math preserved)**:
  - Fused self-attention QKV and cross-attention KV projections.
  - Pre-multiplied depth-decoder token embeddings (`decoder_embedding * sqrt(3072) @ depth_input_adapter`), removing 11 matmuls/frame.
  - Per-codebook sliced `to_logits` (`1024` logits instead of `12,294` — 12× smaller) and 1024-way top-k sampling.
  - Scale-after-matmul weight-only quantization (`(x @ w_q.astype(bf16)) * scale` for INT8/FP8, group-64 einsum for INT4) that triggers XLA's fused Triton dequant-GEMV (~470 GB/s).
  - Exact `bfloat16` Distance-Aware Dropout (`dad_alpha`), eliminating fp32 attention dtype promotion.

### 2. Low-Latency PipeWire Audio Engine ([`linux_rt/a2a_engine.py`](linux_rt/a2a_engine.py), [`linux_rt/audio_io.py`](linux_rt/audio_io.py), [`linux_rt/mlx_worker.py`](linux_rt/mlx_worker.py))
- **Decoupled PipeWire Input/Output streams** (`blocksize=240` = 5 ms, `latency=10 ms` by default — 0 xruns on USB & Bluetooth — plus an optional **Ultra-Low 5 ms / 2.5 ms block** toggle for wired USB interfaces) with a self-recovering `StereoRingBuffer`, instant live trim, click-free 5 ms fade-in recovery, and fine-grained buffer cushion presets (`+0 ms / 40 ms`, `+2.5 ms / 42.5 ms`, `+5 ms / 45 ms`, `+10 ms / 50 ms`, `+15 ms / 55 ms`, `+20 ms / 60 ms`, `+40 ms / 80 ms`, up to `240 ms`).
- **Native PipeWire device discovery (`pw-dump` / `wpctl`)** so USB audio interfaces and Bluetooth A2DP headphones appear and switch cleanly without restarting the server.
- **Automatic mono/stereo channel routing (`auto`)** — detects single-channel USB interfaces (e.g. Focusrite Scarlett Ch 1 mic/guitar with silent Ch 2) and mirrors the active channel to stereo automatically.
- **Hybrid Intel P-core / E-core thread pinning & bounded MusicCoCa TFLite** (`num_threads=2` on E-cores) so typing a new style prompt never causes 32-thread XNNPACK CPU storms or audio glitches.

### 3. Focused MRT3 Live Web UI ([`linux_rt/server.py`](linux_rt/server.py), [`linux_rt/web_assets.py`](linux_rt/web_assets.py), [`linux_rt/cli.py`](linux_rt/cli.py))
- **Instant-start UI**: Port `7860` opens in ~2 seconds while weights load/compile on a background thread, displaying a live compiling spinner with stage updates.
- **Streamlined for MRT3 Live Audio-to-Audio**: Style prompt steering, Target Role pills (`Auto`, `Bass`, `Drums`, `Other`, combos, `Full Band`), Live Mic / Looping File modes, Input/Output/Channel/Buffer/Precision pickers, inline descriptions for every control, **↺ Reset Defaults** button (plus double-click any slider/label to reset individually), live dBFS meters, latency/drop stats, and stereo WAV recording.

---

## Controls & Jamming Tips

- **Use headphones** when jamming with a microphone so MRT3 doesn't hear and feedback on its own output.
- **DAW / App routing on PipeWire**: Use `qpwgraph` or `helvum` to route any DAW track, synth, or browser audio straight into `alsa_capture.python3.12`.
- **Buffer guide** (extra jitter cushion on top of MRT3's 40 ms / 25 Hz codec frame):
  - `+0 ms` (`40 ms`) – `+5 ms` (`45 ms`) + **5 ms PipeWire I/O**: Tightest possible latency on wired headphones / USB interfaces (especially with `INT4` or `INT8`)
  - `+10 ms` (`50 ms`) – `+20 ms` (`60 ms`, *default*): Ultra-responsive low latency with jitter headroom
  - `+40 ms` (`80 ms`) – `+80 ms` (`120 ms`): Extra safety margin for Bluetooth A2DP headphones
- **Guidance tips**:
  - **Style CFG** (`1.4`): Raise to push harder toward your text prompt; lower to `0` to ignore the prompt.
  - **Audio CFG** (`0.60`): Raise to lock more tightly to your live rhythm/harmony.
  - **Role CFG** (`3.6`): Raise to keep MRT3 strictly inside the chosen instrument stem.
  - **Self-Memory (α)** (`0.90`): Lower for faster reaction to sudden chord/tempo changes; raise for a steadier groove.

---

## License, Attribution & Citation

- **Code License**: [Apache License 2.0](LICENSE) (upstream codebase Copyright 2026 Google LLC; Linux real-time modifications distributed under Apache License 2.0 with all upstream copyright notices retained).
- **Model Weights**: Downloaded directly from Google's official [`google/magenta-realtime-3`](https://huggingface.co/google/magenta-realtime-3) HuggingFace repository at install time (not stored in this repository) under [Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/legalcode) and Google's [MRT3 Terms of Use](MODEL-MRT3.md#terms-of-use).

If you use Magenta RealTime in your work, please cite Google DeepMind's technical report:

```bibtex
@inproceedings{gdmlyria2025live,
    title={Live Music Models},
    author={Caillon, Antoine and McWilliams, Brian and Tarakajian, Cassie and Simon, Ian and Manco, Ilaria and Engel, Jesse and Constant, Noah and Li, Pen and Denk, Timo I. and Lalama, Alberto and Agostinelli, Andrea and Huang, Anna and Manilow, Ethan and Brower, George and Erdogan, Hakan and Lei, Heidi and Rolnick, Itai and Grishchenko, Ivan and Orsini, Manu and Kastelic, Matej and Zuluaga, Mauricio and Verzetti, Mauro and Dooley, Michael and Skopek, Ondrej and Ferrer, Rafael and Borsos, Zal{\'a}n and van den Oord, {\"A}aron and Eck, Douglas and Collins, Eli and Baldridge, Jason and Hume, Tom and Donahue, Chris and Han, Kehang and Roberts, Adam},
    booktitle={NeurIPS Creative AI},
    year={2025}
}
```
