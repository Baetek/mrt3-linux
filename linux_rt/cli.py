"""CLI entry point for Magenta RealTime Linux Studio & headless terminal real-time playback."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

# Lock CU_CTX_SCHED_BLOCKING_SYNC (via primary ctx retain) & single-graph XLA tuning BEFORE importing GPU libs:
_PRIMARY_CUDA_CTX = None
try:
    import ctypes as _ctypes
    _cu = _ctypes.CDLL("libcuda.so.1")
    if _cu.cuInit(0) == 0:
        _cu.cuDevicePrimaryCtxSetFlags(0, 0x04)  # CU_CTX_SCHED_BLOCKING_SYNC
        _ctx = _ctypes.c_void_p()
        if _cu.cuDevicePrimaryCtxRetain(_ctypes.byref(_ctx), 0) == 0:
            _PRIMARY_CUDA_CTX = _ctx
except Exception:
    pass

_DEFAULT_PTX_CACHE = str(Path.home() / ".cache" / "magenta-rt" / "mlx-ptx")
_DEFAULT_JAX_CACHE = str(Path.home() / ".cache" / "magenta-rt" / "jax-xla-cache-v3")
os.environ.setdefault("MLX_PTX_CACHE_DIR", _DEFAULT_PTX_CACHE)
os.environ.setdefault("MLX_USE_CUDA_GRAPHS", "1")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "250")
os.environ.setdefault("MLX_CUDA_GRAPH_CACHE_SIZE", "4096")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", _DEFAULT_JAX_CACHE)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
if "--xla_gpu_enable_command_buffer" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "")
        + " --xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,DYNAMIC_SLICE_FUSION,WHILE,CONDITIONAL"
        + " --xla_gpu_graph_min_graph_size=1"
        + " --xla_gpu_experimental_enable_conv_fusion=true"
    ).strip()
Path(os.environ["MLX_PTX_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["JAX_COMPILATION_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)


def _run_headless_cli(args: argparse.Namespace) -> None:
    import soundfile as sf
    from .audio_io import SAMPLE_RATE
    from .mrt2_engine import LinuxMRT2RealtimeEngine

    engine = LinuxMRT2RealtimeEngine(output_device=args.output_device)
    print(f"Loading {args.model} on MLX CUDA...")
    if not engine.load_model(args.model):
        print(f"Error: failed to load model {args.model}", file=sys.stderr)
        sys.exit(1)

    engine.temperature = args.temperature
    engine.top_k = args.top_k
    engine.cfg_musiccoca = args.cfg_musiccoca
    engine.drumless = args.drumless
    engine.set_text_prompts([args.prompt], [1.0])
    # Give MusicCoCa ~0.5s to encode the initial prompt before starting
    time.sleep(0.5)

    engine.start()
    print(
        f"\n▶ Streaming live with model={args.model}, prompt={args.prompt!r}\n"
        "Interactive commands:\n"
        "  p <text>      Change style prompt live (e.g. 'p jazz piano trio')\n"
        "  b <p1> | <p2> Blend two prompts 50/50\n"
        "  t <float>     Set temperature (0.1–3.0)\n"
        "  k <int>       Set top-k (1–1024)\n"
        "  c <float>     Set prompt CFG strength (0–5)\n"
        "  d             Toggle No Drums\n"
        "  r             Reset musical context\n"
        "  rec [file]    Start / stop recording to WAV\n"
        "  s             Show frame latency & buffer stats\n"
        "  q             Quit\n"
    )

    rec_path: Path | None = None
    try:
        while True:
            try:
                line = input("mrt> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line in ("q", "quit", "exit"):
                break
            elif line == "s":
                m = engine.get_metrics()
                print(
                    f"  frame={m['frameMs']:.1f}ms ({m['frameMs']/40*100:.0f}% budget) | "
                    f"buf={m['bufferAvail']}/{m['bufferCap']} | dropped={m['droppedFrames']} | "
                    f"temp={engine.temperature:.2f} top_k={engine.top_k} cfg={engine.cfg_musiccoca:.1f} "
                    f"drumless={engine.drumless}"
                )
            elif line == "r":
                engine.trigger_reset()
                print("  Reset triggered.")
            elif line == "d":
                engine.drumless = not engine.drumless
                print(f"  Drumless: {engine.drumless}")
            elif line.startswith("p "):
                prompt = line[2:].strip()
                engine.set_text_prompts([prompt], [1.0])
                print(f"  Prompt -> {prompt!r}")
            elif line.startswith("b "):
                parts = [p.strip() for p in line[2:].split("|") if p.strip()]
                if parts:
                    engine.set_text_prompts(parts, [1.0] * len(parts))
                    print(f"  Blending prompts -> {parts}")
            elif line.startswith("t "):
                engine.temperature = float(line[2:].strip())
                print(f"  Temperature -> {engine.temperature:.2f}")
            elif line.startswith("k "):
                engine.top_k = int(line[2:].strip())
                print(f"  Top-K -> {engine.top_k}")
            elif line.startswith("c "):
                engine.cfg_musiccoca = float(line[2:].strip())
                print(f"  Prompt CFG -> {engine.cfg_musiccoca:.2f}")
            elif line.startswith("rec"):
                if not engine.player.is_recording():
                    parts = line.split(maxsplit=1)
                    rec_path = Path(parts[1]) if len(parts) > 1 else Path("magenta_live.wav")
                    engine.player.start_recording()
                    print(f"  ● Recording to {rec_path} (type 'rec' again to stop)")
                else:
                    engine.player.stop_recording()
                    data = engine.player.get_recorded_audio()
                    out = rec_path or Path("magenta_live.wav")
                    sf.write(str(out), data, SAMPLE_RATE, subtype="PCM_16")
                    print(f"  ■ Saved {len(data)/SAMPLE_RATE:.1f}s to {out}")
            else:
                print("  Unknown command. Type 'p <prompt>', 's', 'r', 'd', 'rec', or 'q'.")
    except KeyboardInterrupt:
        pass
    finally:
        engine.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Magenta RealTime Linux Studio (MLX CUDA + PipeWire + ALSA MIDI)"
    )
    parser.add_argument(
        "--model",
        default="mrt2_base",
        help="Initial MRT2 model to load (default: mrt2_base; use mrt2_small for lowest latency).",
    )
    parser.add_argument(
        "--app",
        default="a2a",
        choices=["a2a", "mrt2", "jam", "collider"],
        help="Initial UI mode (default: a2a — MRT3 Live Audio-to-Audio).",
    )
    parser.add_argument(
        "--preload-a2a",
        action="store_true",
        help="Preload mrt3_base A2A model on startup (enabled automatically for --app a2a).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Web UI bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Web UI port (default: 7860).")
    parser.add_argument("--open", action="store_true", help="Open web UI in default browser.")
    parser.add_argument("--output-device", default=None, help="Output audio device index or name.")
    parser.add_argument("--input-device", default=None, help="Input audio device index or name (A2A).")
    parser.add_argument("--cli", action="store_true", help="Run interactive headless terminal realtime player.")
    parser.add_argument("--prompt", default="funky disco bass and warm Rhodes piano", help="Initial prompt (--cli).")
    parser.add_argument("--temperature", type=float, default=1.1, help="Sampling temperature (--cli).")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k sampling (--cli).")
    parser.add_argument("--cfg-musiccoca", type=float, default=1.6, help="Style CFG strength (--cli).")
    parser.add_argument("--drumless", action="store_true", help="Start without drums (--cli).")
    parser.add_argument("--list-devices", action="store_true", help="List audio & MIDI devices and exit.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.output_device is not None and str(args.output_device).isdigit():
        args.output_device = int(args.output_device)
    if args.input_device is not None and str(args.input_device).isdigit():
        args.input_device = int(args.input_device)

    if args.list_devices:
        from .audio_io import list_audio_devices
        from .midi_io import LinuxMidiManager

        devs = list_audio_devices()
        print("Audio Outputs:")
        for d in devs["outputs"]:
            mark = "*" if d["default"] else " "
            print(f"  {mark} [{d['id']:2d}] {d['name']} ({d['channels']} ch)")
        print("\nAudio Inputs:")
        for d in devs["inputs"]:
            mark = "*" if d["default"] else " "
            print(f"  {mark} [{d['id']:2d}] {d['name']} ({d['channels']} ch)")
        mm = LinuxMidiManager(lambda _: None, lambda _: None)
        print("\nMIDI Inputs:")
        for s in mm.list_sources():
            print(f"    [{s['endpoint']:2d}] {s['name']}")
        mm.close()
        return

    if args.cli:
        _run_headless_cli(args)
        return

    import uvicorn
    from .server import create_app

    app = create_app(
        initial_model=args.model,
        preload_a2a=args.preload_a2a or args.app == "a2a",
        output_device=args.output_device,
        input_device=args.input_device,
    )
    url = f"http://{args.host}:{args.port}/" if args.app == "a2a" else f"http://{args.host}:{args.port}/?app={args.app}"
    print(f"\n🎹 MRT3 Linux (Live Audio-to-Audio) ready at: {url}\n")

    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
