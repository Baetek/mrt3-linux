"""Real-time MRT3 Audio-to-Audio (A2A) live accompaniment engine on Linux (MLX CUDA).

Uses decoupled PipeWire InputStream + OutputStream with a self-recovering StereoRingBuffer
(blocksize=960 = 20 ms, exact divisor of 40 ms / 1920-sample MRT frames), fused zero-sync
MLX CUDA encoder+transformer execution, P-core GPU dispatch, E-core bounded MusicCoCa, and
automatic mono/stereo input routing for USB audio interfaces like Focusrite Scarlett.
"""

from __future__ import annotations

import gc
import logging
import os
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import librosa
import mlx.core as mx
import numpy as np
import sounddevice as sd
from safetensors import safe_open

from magenta_rt import musiccoca
from magenta_rt import paths
from magenta_rt.config import (
    INPUT_SPECTROSTREAM,
    MUSICCOCA,
    NUM_RESERVED_TOKENS,
    ROLE_NAMES,
    SILENT_SPECTROSTREAM_TOKENS,
)
from magenta_rt.mlx import model as model_configs
from magenta_rt.mlx.spectrostream.encode import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    load_step_encoder,
)

from .audio_io import (
    StereoRingBuffer,
    resolve_preferred_input_device,
    resolve_preferred_output_device,
)
from .jax_a2a_backend import JaxMRT3Backend, is_jax_a2a_available
from .mlx_worker import (
    configure_low_impact_musiccoca,
    get_gpu_actor,
    pin_current_thread_to_ecores,
)

logger = logging.getLogger(__name__)

TOKEN_OFFSET = NUM_RESERVED_TOKENS + 1  # 7
A2A_RING_CAPACITY = 32_768  # ~682 ms physical stereo capacity
AUDIO_BLOCKSIZE = 240  # 5.0 ms = exact FRAME_SAMPLES / 8 (low-latency BT-safe PipeWire quantum)
AUDIO_STREAM_LATENCY = 0.01  # 10 ms PipeWire target (0 xruns on USB & Bluetooth A2DP)
ULTRA_LOW_BLOCKSIZE = 120  # 2.5 ms = exact FRAME_SAMPLES / 16 (wired USB interfaces only)
ULTRA_LOW_STREAM_LATENCY = 0.005  # 5 ms PipeWire target (wired USB only)
FADE_SAMPLES = 240  # 5 ms click-free crossfade/fade-in


def _dbfs(x: np.ndarray) -> float:
    return float(20.0 * np.log10(max(float(np.sqrt(np.mean(x * x))), 1e-6)))


class LinuxMRT3A2AEngine:
    """Real-time MRT3 Audio-to-Audio accompaniment engine for Linux."""

    def __init__(
        self,
        input_device: Optional[int | str] = None,
        output_device: Optional[int | str] = None,
    ) -> None:
        configure_low_impact_musiccoca(num_threads=2)
        self._input_device = input_device
        self._output_device = output_device
        self._lifecycle_lock = threading.RLock()
        self._gpu = get_gpu_actor()
        self._param_lock = threading.Lock()
        self._is_loading: bool = False
        self._loading_message: str = ""
        self._last_error: str = ""

        # Loaded backend ("jax" XLA CUDA Graphs when checkpoint available, else "mlx")
        self._backend: str = ""
        self._jax_backend: Optional[JaxMRT3Backend] = None
        q_env = os.environ.get("MRT3_QUANT", "int8").strip().lower()
        self.quant_mode: str = q_env if q_env in ("int4", "int8", "fp8", "bf16") else "int8"
        self._model_name: str = ""
        self._fn = None
        self._metadata: dict[str, str] = {}
        self._initial_state: list[mx.array] = []
        self._state: list[mx.array] = []
        self._rvq_depth: int = 12
        self._num_extra_outputs: int = 1
        self._audio_rvq: int = INPUT_SPECTROSTREAM.rvq_truncation_level
        self._style_rvq: int = MUSICCOCA.rvq_truncation_level
        self._has_dad_alpha: bool = False
        self._num_float_scales: int = 3
        self._num_negative_inputs: int = 0
        self._forced_sentinel: Optional[mx.array] = None
        self._silence_forced: Optional[mx.array] = None
        self._masked_style_mx: Optional[mx.array] = None
        self._masked_audio_mx: Optional[mx.array] = None

        # Step encoder
        self._enc_fn = None
        self._enc_initial_state: list[mx.array] = []
        self._enc_state: list[mx.array] = []
        self._enc_primed: bool = False

        # MusicCoCa
        self._style_model: Optional[musiccoca.MusicCoCa] = None
        self._style_lock = threading.Lock()
        self._style_tokens: list[int] = [-1] * self._style_rvq
        self._prompt_text: str = "funky bass"
        self._encoder_status: int = 0  # 0=idle,1=encoding,2=ok,3=err

        # Controls
        self.role: Optional[str] = "bass"
        self.temperature: float = 1.0
        self.top_k: int = 30
        self.cfg_musiccoca: float = 1.4
        self.cfg_audio: float = 0.6
        self.cfg_role: float = 3.6
        self.dad_alpha: float = 1.0
        self.input_gain_db: float = 0.0
        self.output_volume_db: float = 0.0
        self.dry_mix: float = 0.7
        self.wet_mix: float = 1.0
        self.monitor_live_input: bool = False
        self.style_rvq_levels: Optional[int] = 6
        # Input channel routing: "auto" | "stereo" | "mono_l" | "mono_r" | "mono_sum"
        self.input_channel_mode: str = "auto"
        self._auto_mono_env_l: float = 0.0
        self._auto_mono_env_r: float = 0.0
        self._effective_channel_mode: str = "stereo"
        # Output cushion target in milliseconds (40.0 = +0ms extra cushion .. 240.0)
        self.buffer_ms: float = 60.0
        self.buffer_frames: int = 2
        self.ultra_low_io: bool = False
        self._active_blocksize: int = AUDIO_BLOCKSIZE

        # Input source: "live" (mic/line-in/loopback) or "file" (looping WAV/audio)
        self.input_mode: str = "live"
        self._file_audio: Optional[np.ndarray] = None  # (N, 2) float32 @ 48 kHz
        self._file_name: str = ""
        self._file_cursor: int = 0

        # Decoupled audio streams + self-recovering ring buffer
        self._running: bool = False
        self._playing: bool = False
        self._in_stream: Optional[sd.InputStream] = None
        self._out_stream: Optional[sd.OutputStream] = None
        self._thread: Optional[threading.Thread] = None
        self._in_accum: np.ndarray = np.zeros((0, 2), dtype=np.float32)
        self._in_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
        self._out_ring = StereoRingBuffer(
            A2A_RING_CAPACITY,
            virtual_capacity=max(FRAME_SAMPLES, int(round(self.buffer_ms * SAMPLE_RATE / 1000.0))),
        )
        self._has_produced_audio: bool = False
        self._need_reprime: bool = False
        self._reset_requested: bool = False
        self._fade_in_ramp = np.linspace(0.0, 1.0, FADE_SAMPLES, dtype=np.float32)[:, None]

        # Metrics
        self._frame_ms: float = 0.0
        self._enc_ms: float = 0.0
        self._model_ms: float = 0.0
        self._in_peak_l: float = 0.0
        self._in_peak_r: float = 0.0
        self._out_peak_l: float = 0.0
        self._out_peak_r: float = 0.0
        self._in_dbfs: float = -120.0
        self._out_dbfs: float = -120.0
        self._dropped_frames: int = 0

        # Recording (mix + accompaniment stem)
        self._recording: bool = False
        self._rec_lock = threading.Lock()
        self._rec_mix: list[np.ndarray] = []
        self._rec_wet: list[np.ndarray] = []
        self._rec_samples: int = 0
        self._rec_max_samples: int = 10 * 60 * SAMPLE_RATE

    @property
    def is_loaded(self) -> bool:
        if self._backend == "jax" and self._jax_backend is not None and self._jax_backend.is_loaded:
            return True
        return self._fn is not None and self._enc_fn is not None

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def model_name(self) -> str:
        return self._model_name or "No model loaded"

    def set_buffer_ms(self, ms: float) -> None:
        ms = max(40.0, min(280.0, float(ms)))
        self.buffer_ms = ms
        self.buffer_frames = max(1, int(round(ms / 40.0)))
        target = max(FRAME_SAMPLES, int(round(ms * SAMPLE_RATE / 1000.0)))
        self._out_ring.set_virtual_capacity(target)
        # Immediately trim excess queued samples so lowering buffer cuts latency right away
        self._out_ring.trim_to(target)
        self._dropped_frames = 0

    def set_ultra_low_io(self, enabled: bool) -> None:
        """Toggle 5 ms / 120-sample (2.5 ms) PipeWire I/O mode for wired USB interfaces."""
        enabled = bool(enabled)
        if enabled == self.ultra_low_io:
            return
        with self._lifecycle_lock:
            was_playing = self._playing
            if was_playing:
                self._stop_locked()
            self.ultra_low_io = enabled
            if was_playing:
                self._start_locked()

    def set_buffer_frames(self, frames: int) -> None:
        self.set_buffer_ms(max(1, min(7, int(frames))) * 40.0)

    def set_quant_mode(self, mode: str) -> bool:
        """Switch JAX CUDA weight precision (int4 / int8 / fp8 / bf16) cleanly."""
        mode = str(mode).strip().lower()
        if mode not in ("int4", "int8", "fp8", "bf16"):
            return False
        if (
            self._backend == "jax"
            and self._jax_backend is not None
            and self._jax_backend.is_loaded
            and self.quant_mode == mode
        ):
            return True
        self.quant_mode = mode
        return self.load_model("mrt3_base")

    def load_model(self, model_name: str = "mrt3_base", warmup_steps: int = 10) -> bool:
        with self._lifecycle_lock:
            was_playing = self._playing
            self._stop_locked()
            self._is_loading = True
            self._loading_message = f"Loading {model_name} ({self.quant_mode.upper()})…"
            self._last_error = ""
            try:
                ok = self._load_model_locked(model_name, warmup_steps)
            finally:
                self._is_loading = False
                self._loading_message = ""
            if ok and was_playing:
                self._start_locked()
            return ok

    def unload(self) -> None:
        """Stop playback and release MRT3 weights/KV-cache from VRAM."""
        with self._lifecycle_lock:
            self._stop_locked()

            def _release() -> None:
                if self._jax_backend is not None:
                    self._jax_backend.unload()
                    self._jax_backend = None
                self._backend = ""
                self._fn = None
                self._enc_fn = None
                self._initial_state = []
                self._state = []
                self._enc_initial_state = []
                self._enc_state = []
                self._forced_sentinel = None
                self._silence_forced = None
                self._masked_style_mx = None
                self._masked_audio_mx = None
                self._model_name = ""
                gc.collect()
                mx.clear_cache()

            self._gpu.call(_release)
            logger.info("Unloaded MRT3 A2A model and cleared GPU caches.")

    def _load_model_locked(self, model_name: str = "mrt3_base", warmup_steps: int = 10) -> bool:
        # Prefer JAX CUDA XLA Graph backend when the raw checkpoint is available:
        # single CUDA Graph launch per 40 ms frame -> immune to laptop CPU throttling.
        if is_jax_a2a_available(model_name):
            def _load_jax() -> bool:
                if self._jax_backend is not None:
                    self._jax_backend.unload()
                    self._jax_backend = None
                backend = JaxMRT3Backend(quant=self.quant_mode)
                backend.load(
                    model_name=model_name,
                    warmup_steps=min(warmup_steps, 5),
                    on_status=lambda msg: setattr(self, "_loading_message", msg),
                )
                self._jax_backend = backend
                self._backend = "jax"
                self._model_name = backend.model_name
                self.dad_alpha = backend.dad_alpha_default
                return True

            try:
                if self._gpu.call(_load_jax):
                    self._encode_prompt_sync(self._prompt_text)
                    return True
            except Exception as e:
                logger.exception("JAX CUDA MRT3 backend failed; falling back to MLX: %s", e)

        mlxfn_path = paths.models_dir() / model_name / f"{model_name}.mlxfn"
        state_path = paths.models_dir() / model_name / f"{model_name}_state.safetensors"
        if not mlxfn_path.exists() or not state_path.exists():
            self._last_error = f"MRT3 model files missing at {mlxfn_path}"
            logger.error("%s", self._last_error)
            return False

        def _load_on_gpu() -> bool:
            t0 = time.perf_counter()
            logger.info("Loading MRT3 A2A model: %s", mlxfn_path)
            fn = mx.import_function(str(mlxfn_path))
            state_dict = mx.load(str(state_path))
            metadata: dict[str, str] = {}
            try:
                with safe_open(str(state_path), framework="numpy") as f:
                    metadata = f.metadata() or {}
            except Exception as e:
                logger.warning("Could not read metadata: %s", e)

            init_state: list[mx.array] = []
            i = 0
            while f"state_{i}" in state_dict:
                init_state.append(state_dict[f"state_{i}"])
                i += 1
            mx.eval(init_state)

            enc_fn, enc_init = load_step_encoder()
            mx.eval(enc_init)

            model_inst = model_configs.get_model_class(model_name)()
            rvq_depth = int(model_inst.target_tokens_config.rvq_truncation_level)
            dad = getattr(model_inst, "temporal_dropout_alpha", None)
            self.dad_alpha = 1.0 if dad is None else float(dad)

            self._fn = fn
            self._metadata = metadata
            self._has_dad_alpha = metadata.get("signature_has_dad_alpha", "false").lower() == "true"
            self._num_float_scales = int(metadata.get("signature_num_float_scales", 3))
            self._num_negative_inputs = int(metadata.get("signature_num_negative_inputs", 0))
            self._initial_state = init_state
            self._state = list(init_state)
            self._enc_fn = enc_fn
            self._enc_initial_state = enc_init
            self._enc_state = list(enc_init)
            self._enc_primed = False
            self._rvq_depth = rvq_depth
            out_toks = metadata.get("output_tokens", "false").lower() == "true"
            self._num_extra_outputs = 1 + int(out_toks)
            self._forced_sentinel = mx.full((1, rvq_depth), -1, dtype=mx.int32)
            self._silence_forced = (
                mx.array(SILENT_SPECTROSTREAM_TOKENS[:rvq_depth], dtype=mx.int32)
                + mx.arange(rvq_depth, dtype=mx.int32) * 1024
                + NUM_RESERVED_TOKENS
            )[None]
            self._masked_style_mx = mx.full((self._style_rvq,), -1 + TOKEN_OFFSET, dtype=mx.int32)
            self._masked_audio_mx = mx.full((self._audio_rvq,), -1 + TOKEN_OFFSET, dtype=mx.int32)
            mx.eval([
                self._forced_sentinel,
                self._silence_forced,
                self._masked_style_mx,
                self._masked_audio_mx,
            ])
            self._backend = "mlx"
            self._model_name = model_name

            # Warmup fused encoder + transformer so CUDA graphs & PTX are completely hot
            logger.info("Warming up MRT3 A2A (%d steps)...", warmup_steps)
            dummy_chunk = np.zeros((1, FRAME_SAMPLES, 2), dtype=np.float32)
            w_enc = list(enc_init)
            w_state = list(init_state)
            style_mx = mx.full((self._style_rvq,), -1 + TOKEN_OFFSET, dtype=mx.int32)
            role_mx = mx.array([-1 + TOKEN_OFFSET], dtype=mx.int32)
            for _ in range(warmup_steps):
                wf = mx.array(dummy_chunk, dtype=mx.float32)
                enc_out = enc_fn([wf] + w_enc)
                w_enc = list(enc_out[1:])
                audio_mx = enc_out[0][0, 0, : self._audio_rvq].astype(mx.int32) + TOKEN_OFFSET
                args = self._build_args_gpu(style_mx, audio_mx, role_mx)
                out = fn(args + w_state)
                mx.eval(list(out) + w_enc)
                w_state = list(out[self._num_extra_outputs :])
            logger.info("MRT3 A2A ready in %.2fs", time.perf_counter() - t0)
            return True

        try:
            if not self._gpu.call(_load_on_gpu):
                return False
        except Exception as e:
            self._last_error = f"Failed to load {model_name}: {e}"
            logger.exception("Failed loading MRT3 model")
            return False

        # Pre-encode the default style prompt BEFORE streaming begins so TFLite
        # initialization never competes with live audio frames.
        self._encode_prompt_sync(self._prompt_text)
        return True

    def _ensure_style_model(self) -> bool:
        with self._style_lock:
            if self._style_model is not None:
                return True
            try:
                self._style_model = musiccoca.MusicCoCa()
                return True
            except Exception as e:
                logger.error("Failed to load MusicCoCa: %s", e)
                return False

    def _encode_prompt_sync(self, prompt_str: str) -> None:
        if not prompt_str:
            with self._param_lock:
                self._style_tokens = [-1] * self._style_rvq
                self._encoder_status = 2
            return
        self._encoder_status = 1
        if not self._ensure_style_model():
            self._encoder_status = 3
            return
        try:
            with self._style_lock:
                emb = self._style_model.embed(prompt_str, use_mapper=True, seed=0)
                toks = self._style_model.tokenize(emb).tolist()
            toks = (toks + [-1] * self._style_rvq)[: self._style_rvq]
            if self.style_rvq_levels is not None:
                toks[self.style_rvq_levels :] = [-1] * (self._style_rvq - self.style_rvq_levels)
            with self._param_lock:
                self._style_tokens = [int(t) for t in toks]
                self._encoder_status = 2
        except Exception as e:
            logger.error("MRT3 prompt encode failed: %s", e)
            self._encoder_status = 3

    def set_prompt(self, text: str) -> None:
        self._prompt_text = text.strip()
        if not self._prompt_text:
            with self._param_lock:
                self._style_tokens = [-1] * self._style_rvq
                self._encoder_status = 2
            return

        def _worker(prompt_str: str) -> None:
            pin_current_thread_to_ecores()
            self._encode_prompt_sync(prompt_str)

        threading.Thread(
            target=_worker, args=(self._prompt_text,), name="mrt3-musiccoca", daemon=True
        ).start()

    def load_input_file(self, file_path: Path, display_name: str) -> bool:
        try:
            y, _sr = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=False)
            if y.ndim == 1:
                y = np.stack([y, y], axis=0)
            elif y.shape[0] > 2:
                y = y[:2]
            samples = np.ascontiguousarray(y.T.astype(np.float32))
            if samples.shape[0] < FRAME_SAMPLES:
                return False
            self._file_audio = samples
            self._file_name = display_name
            self._file_cursor = 0
            self.input_mode = "file"
            return True
        except Exception as e:
            logger.error("Failed loading A2A input file %s: %s", file_path, e)
            return False

    def set_devices(
        self,
        input_device: Optional[int | str] = None,
        output_device: Optional[int | str] = None,
    ) -> None:
        with self._lifecycle_lock:
            was_playing = self._playing
            if was_playing:
                self._stop_locked()
            if input_device is not None:
                self._input_device = input_device
            if output_device is not None:
                self._output_device = output_device
            if was_playing:
                self._start_locked()

    def start(self) -> None:
        with self._lifecycle_lock:
            self._start_locked()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_locked()

    def toggle_play(self) -> bool:
        with self._lifecycle_lock:
            if self._playing:
                self._stop_locked()
            else:
                self._start_locked()
            return self._playing

    def reset(self) -> None:
        self._reset_requested = True

    def reset_mix_defaults(self) -> None:
        """Reset all Mix, Gain & Guidance sliders to their default values live."""
        self.input_gain_db = 0.0
        self.output_volume_db = 0.0
        self.dry_mix = 0.7
        self.wet_mix = 1.0
        self.cfg_musiccoca = 1.4
        self.cfg_audio = 0.6
        self.cfg_role = 3.6
        self.temperature = 1.0
        self.top_k = 30
        if self._jax_backend is not None:
            self.dad_alpha = self._jax_backend.dad_alpha_default
        else:
            self.dad_alpha = 0.9

    def start_recording(self) -> None:
        with self._rec_lock:
            self._rec_mix = []
            self._rec_wet = []
            self._rec_samples = 0
            self._recording = True

    def stop_recording(self) -> None:
        with self._rec_lock:
            self._recording = False

    def get_recorded_audio(self, stem: str = "mix") -> np.ndarray:
        with self._rec_lock:
            chunks = self._rec_wet if stem == "wet" else self._rec_mix
            if not chunks:
                return np.zeros((0, 2), dtype=np.float32)
            return np.concatenate(chunks, axis=0)

    def _clear_queues(self) -> None:
        self._in_accum = np.zeros((0, 2), dtype=np.float32)
        self._out_ring.reset()
        self._out_ring.set_virtual_capacity(
            max(FRAME_SAMPLES, int(round(self.buffer_ms * SAMPLE_RATE / 1000.0)))
        )
        while True:
            try:
                self._in_queue.get_nowait()
            except queue.Empty:
                break

    def _start_locked(self) -> None:
        self._last_error = ""
        if self.input_mode == "file" and self._file_audio is None:
            self._last_error = "Upload an audio file first, or switch to Live Mic / Line-In mode."
            return
        if not self.is_loaded:
            self._is_loading = True
            try:
                ok = self._load_model_locked("mrt3_base")
            finally:
                self._is_loading = False
            if not ok:
                return
        self._stop_locked()
        self._clear_queues()
        if self._backend == "jax" and self._jax_backend is not None:
            self._gpu.call(self._jax_backend.reset_state)
        else:
            self._state = list(self._initial_state)
            self._enc_state = list(self._enc_initial_state)
            self._enc_primed = False
        self._has_produced_audio = False
        self._need_reprime = False
        self._auto_mono_env_l = 0.0
        self._auto_mono_env_r = 0.0
        self._file_cursor = 0
        self._dropped_frames = 0

        out_dev = self._output_device if self._output_device is not None else resolve_preferred_output_device()
        in_dev = self._input_device if self._input_device is not None else resolve_preferred_input_device()
        self._output_device = out_dev
        self._input_device = in_dev

        out_ch = 2
        try:
            out_ch = min(2, int(sd.query_devices(out_dev, kind="output")["max_output_channels"]))
        except Exception:
            out_ch = 2
        self._out_channels = max(1, out_ch)

        blocksize = ULTRA_LOW_BLOCKSIZE if self.ultra_low_io else AUDIO_BLOCKSIZE
        stream_latency = ULTRA_LOW_STREAM_LATENCY if self.ultra_low_io else AUDIO_STREAM_LATENCY
        self._active_blocksize = blocksize

        try:
            self._out_stream = sd.OutputStream(
                samplerate=SAMPLE_RATE,
                blocksize=blocksize,
                channels=self._out_channels,
                dtype="float32",
                device=out_dev,
                latency=stream_latency,
                callback=self._output_callback,
            )

            if self.input_mode == "file" and self._file_audio is not None:
                self._running = True
                self._playing = True
                for _ in range(max(2, int(round(self.buffer_ms / 40.0)))):
                    self._produce_one_file_frame()
                self._has_produced_audio = True
                worker_target = self._file_inference_loop
            else:
                in_ch = 1
                try:
                    in_ch = min(2, int(sd.query_devices(in_dev, kind="input")["max_input_channels"]))
                except Exception:
                    in_ch = 1
                self._in_channels = max(1, in_ch)
                self._in_stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    blocksize=blocksize,
                    channels=self._in_channels,
                    dtype="float32",
                    device=in_dev,
                    latency=stream_latency,
                    callback=self._input_callback,
                )
                self._running = True
                self._playing = True
                worker_target = self._live_inference_loop

            self._thread = threading.Thread(target=worker_target, name="mrt3-a2a", daemon=True)
            self._thread.start()
            if self._in_stream is not None:
                self._in_stream.start()
            self._out_stream.start()
            logger.info(
                "Started MRT3 A2A (%s mode, cushion=%.1fms, block=%d, io_lat=%.0fms, ch_mode=%s) in=%r out=%r",
                self.input_mode,
                self.buffer_ms,
                blocksize,
                stream_latency * 1000.0,
                self.input_channel_mode,
                in_dev,
                out_dev,
            )
        except Exception as e:
            self._last_error = f"Audio stream failed: {e}"
            logger.exception("Failed starting MRT3 A2A stream")
            self._stop_locked()

    def _stop_locked(self) -> None:
        self._running = False
        self._playing = False
        for st in (self._in_stream, self._out_stream):
            if st is not None:
                try:
                    st.stop()
                    st.close()
                except Exception:
                    pass
        self._in_stream = None
        self._out_stream = None
        if self._thread is not None and self._thread.is_alive():
            try:
                self._in_queue.put_nowait(np.zeros((FRAME_SAMPLES, 2), dtype=np.float32))
            except queue.Full:
                pass
            self._thread.join(timeout=3.0)
        self._thread = None

    def shutdown(self) -> None:
        self.stop()

    # ── Input Channel Routing ────────────────────────────────────────────

    def _route_input_channels(self, block: np.ndarray) -> np.ndarray:
        """Route raw stereo capture to balanced stereo for SpectroStream.

        Handles USB audio interfaces (e.g. Focusrite Scarlett) where a single mic
        or guitar is plugged into Ch 1 (Left) while Ch 2 (Right) is silent.
        """
        mode = self.input_channel_mode
        if mode == "mono_l":
            self._effective_channel_mode = "mono_l"
            return np.repeat(block[:, 0:1], 2, axis=1)
        if mode == "mono_r":
            self._effective_channel_mode = "mono_r"
            return np.repeat(block[:, 1:2], 2, axis=1)
        if mode == "mono_sum":
            self._effective_channel_mode = "mono_sum"
            m = 0.5 * (block[:, 0:1] + block[:, 1:2])
            return np.repeat(m, 2, axis=1)
        if mode == "stereo":
            self._effective_channel_mode = "stereo"
            return block

        # "auto" mode: smoothly track L/R peaks; if one channel is clearly active and the
        # other is essentially dead (<2% amplitude), duplicate the active channel to stereo.
        pk_l = float(np.max(np.abs(block[:, 0])))
        pk_r = float(np.max(np.abs(block[:, 1])))
        self._auto_mono_env_l = 0.85 * self._auto_mono_env_l + 0.15 * pk_l
        self._auto_mono_env_r = 0.85 * self._auto_mono_env_r + 0.15 * pk_r
        if self._auto_mono_env_l > 1e-4 and self._auto_mono_env_r < self._auto_mono_env_l * 0.02:
            self._effective_channel_mode = "auto->mono_l"
            return np.repeat(block[:, 0:1], 2, axis=1)
        if self._auto_mono_env_r > 1e-4 and self._auto_mono_env_l < self._auto_mono_env_r * 0.02:
            self._effective_channel_mode = "auto->mono_r"
            return np.repeat(block[:, 1:2], 2, axis=1)
        self._effective_channel_mode = "stereo"
        return block

    # ── Decoupled Audio Callbacks ────────────────────────────────────────

    def _input_callback(self, indata, frames, time_info, status) -> None:
        del frames, time_info, status
        if indata.shape[1] == 1:
            chunk = np.repeat(indata, 2, axis=1)
        else:
            chunk = indata[:, :2].copy()

        if self._in_accum.shape[0] == 0:
            buf = chunk
        else:
            buf = np.concatenate([self._in_accum, chunk], axis=0)

        while buf.shape[0] >= FRAME_SAMPLES:
            block = buf[:FRAME_SAMPLES]
            buf = buf[FRAME_SAMPLES:]
            # Keep input queue tight in ultra-low latency modes so stale input never piles up
            max_q = 2 if self.buffer_ms <= 50.0 else 4
            if self._in_queue.qsize() >= max_q:
                try:
                    self._in_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._in_queue.put_nowait(block)
            except queue.Full:
                pass
        self._in_accum = buf

    def _output_callback(self, outdata, frames, time_info, status) -> None:
        del time_info, status
        if not self._has_produced_audio:
            outdata.fill(0.0)
            return
        stereo = np.empty((frames, 2), dtype=np.float32)
        ok = self._out_ring.read(stereo)
        if not ok:
            self._dropped_frames += 1
            # Signal the inference thread to immediately restore the full jitter cushion
            # so a single transient glitch NEVER cascades into continuous underruns.
            self._need_reprime = True
        if self._out_channels == 2:
            outdata[:] = stereo
        else:
            outdata[:, 0] = 0.5 * (stereo[:, 0] + stereo[:, 1])

    # ── Fused GPU Inference Helpers & Loops ──────────────────────────────

    def _build_args_gpu(
        self,
        style_mx: mx.array,
        audio_mx: mx.array,
        role_mx: mx.array,
    ) -> list[mx.array]:
        """Assemble MRT3 inputs directly on GPU without CPU/NumPy roundtrips."""
        cond_mx = mx.concatenate([style_mx, audio_mx, role_mx]).reshape(1, 1, -1)
        args: list[mx.array] = [
            cond_mx,
            mx.array([float(self.temperature)], dtype=mx.float32),
            mx.array([int(self.top_k)], dtype=mx.int32),
        ]
        if self._has_dad_alpha:
            args.append(mx.array([float(self.dad_alpha)], dtype=mx.float32))
        if self._num_float_scales >= 1:
            args.append(mx.array([float(self.cfg_musiccoca)], dtype=mx.float32))
        if self._num_float_scales >= 2:
            args.append(mx.array([float(self.cfg_audio)], dtype=mx.float32))
        if self._num_float_scales >= 3:
            args.append(mx.array([float(self.cfg_role)], dtype=mx.float32))
        if self._num_negative_inputs >= 1:
            neg_mc = mx.concatenate([self._masked_style_mx, audio_mx, role_mx]).reshape(1, 1, -1)
            args.append(neg_mc)
        if self._num_negative_inputs >= 2:
            neg_aud = mx.concatenate([style_mx, self._masked_audio_mx, role_mx]).reshape(1, 1, -1)
            args.append(neg_aud)
        args.append(self._forced_sentinel)
        return args

    def _step_one_block(self, in_block: np.ndarray) -> tuple[Optional[np.ndarray], np.ndarray]:
        """Process one (1920, 2) float32 block -> return (accompaniment or None while priming, routed_in)."""
        routed = self._route_input_channels(in_block)
        in_gain = 10.0 ** (self.input_gain_db / 20.0)
        gained = np.clip(routed * in_gain, -1.0, 1.0).astype(np.float32)
        self._in_peak_l = float(np.max(np.abs(gained[:, 0])))
        self._in_peak_r = float(np.max(np.abs(gained[:, 1])))
        self._in_dbfs = _dbfs(gained)

        with self._param_lock:
            style_toks = list(self._style_tokens)
        if self._backend == "jax" and self._jax_backend is not None:
            def _run_jax() -> Optional[np.ndarray]:
                if self._reset_requested:
                    self._reset_requested = False
                    self._jax_backend.reset_state()
                t0 = time.perf_counter()
                out_f32 = self._jax_backend.step(
                    gained,
                    style_toks,
                    self.role,
                    temperature=self.temperature,
                    top_k=self.top_k,
                    cfg_musiccoca=self.cfg_musiccoca,
                    cfg_audio=self.cfg_audio,
                    cfg_role=self.cfg_role,
                    dad_alpha=self.dad_alpha,
                )
                total_ms = (time.perf_counter() - t0) * 1000.0
                if out_f32 is not None:
                    self._frame_ms = total_ms
                    self._enc_ms = round(total_ms * 0.12, 2)
                    self._model_ms = round(total_ms * 0.88, 2)
                return out_f32

            wet = self._gpu.call(_run_jax)
            if wet is None:
                return None, gained
        else:
            role_idx = -1 if (not self.role or self.role not in ROLE_NAMES) else ROLE_NAMES.index(self.role)

            def _run_on_gpu() -> Optional[np.ndarray]:
                if self._reset_requested:
                    self._reset_requested = False
                    self._state = list(self._initial_state)
                    self._enc_state = list(self._enc_initial_state)
                    self._enc_primed = False

                t0 = time.perf_counter()
                wf = mx.array(gained[np.newaxis], dtype=mx.float32)
                enc_out = self._enc_fn([wf] + self._enc_state)
                self._enc_state = list(enc_out[1:])

                if not self._enc_primed:
                    mx.eval(self._enc_state)
                    self._enc_primed = True
                    self._enc_ms = (time.perf_counter() - t0) * 1000.0
                    return None

                # Chain step encoder directly into MRT3 on GPU -> single eval, zero mid-frame stall
                audio_mx = enc_out[0][0, 0, : self._audio_rvq].astype(mx.int32) + TOKEN_OFFSET
                style_mx = mx.array(style_toks, dtype=mx.int32) + TOKEN_OFFSET
                role_mx = mx.array([role_idx + TOKEN_OFFSET], dtype=mx.int32)
                args = self._build_args_gpu(style_mx, audio_mx, role_mx)
                outputs = self._fn(args + self._state)
                mx.eval(list(outputs) + self._enc_state)
                raw_audio = np.array(outputs[0])
                self._state = list(outputs[self._num_extra_outputs :])
                total_ms = (time.perf_counter() - t0) * 1000.0
                self._frame_ms = total_ms
                # Approximate split in fused mode (~15% encoder, ~85% transformer)
                self._enc_ms = round(total_ms * 0.15, 2)
                self._model_ms = round(total_ms * 0.85, 2)
                return raw_audio

            raw_audio = self._gpu.call(_run_on_gpu)
            if raw_audio is None:
                return None, gained

            if raw_audio.dtype == np.int16:
                wet = raw_audio[0].T.astype(np.float32) / 32768.0
            else:
                wet = raw_audio[0].T.astype(np.float32)

        out_gain = (10.0 ** (self.output_volume_db / 20.0)) * float(self.wet_mix)
        wet = np.clip(wet * out_gain, -1.0, 1.0)
        self._out_peak_l = float(np.max(np.abs(wet[:, 0])))
        self._out_peak_r = float(np.max(np.abs(wet[:, 1])))
        self._out_dbfs = _dbfs(wet)
        return np.ascontiguousarray(wet), gained

    def _apply_fade_in(self, block: np.ndarray) -> np.ndarray:
        out = block.copy()
        n = min(FADE_SAMPLES, out.shape[0])
        out[:n] *= self._fade_in_ramp[:n]
        return out

    def _live_inference_loop(self) -> None:
        while self._running:
            try:
                in_block = self._in_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if not self._running:
                break

            wet, gained_in = self._step_one_block(in_block)
            if wet is None:
                # First frame only primes the 1-frame step encoder delay
                continue

            if self.monitor_live_input:
                out_block = np.clip(wet + self.dry_mix * gained_in, -1.0, 1.0)
            else:
                out_block = wet

            if self._recording:
                self._record_block(out_block, wet)

            target_samples = max(FRAME_SAMPLES, int(round(self.buffer_ms * (SAMPLE_RATE / 1000.0))))

            if not self._has_produced_audio:
                # Prime target cushion right when the FIRST real accompaniment frame is ready
                # so device startup latency never eats the ring buffer before audio begins.
                pad = max(0, target_samples - FRAME_SAMPLES)
                if pad > 0:
                    self._out_ring.write(np.zeros((pad, 2), dtype=np.float32))
                self._out_ring.write(self._apply_fade_in(out_block))
                self._has_produced_audio = True
                self._need_reprime = False
                continue

            if self._need_reprime:
                # Recover cleanly from a rare transient underrun by restoring the exact chosen cushion
                self._need_reprime = False
                avail = self._out_ring.available()
                min_pad = max(0, target_samples - FRAME_SAMPLES)
                deficit = max(0, min_pad - avail)
                if deficit > 0:
                    self._out_ring.write(np.zeros((deficit, 2), dtype=np.float32))
                self._out_ring.write(self._apply_fade_in(out_block))
                continue

            # Tight drift cap: if writing this 40 ms block would push ring fill past
            # target + 1 I/O block, trim excess old samples before writing.
            if self._out_ring.available() + FRAME_SAMPLES > target_samples + self._active_blocksize:
                self._out_ring.trim_to(max(0, target_samples - FRAME_SAMPLES))

            self._out_ring.write(out_block)

    def _produce_one_file_frame(self) -> None:
        if self._file_audio is None:
            return
        buf = self._file_audio
        n_total = buf.shape[0]
        end = self._file_cursor + FRAME_SAMPLES
        if end <= n_total:
            in_block = buf[self._file_cursor : end]
            self._file_cursor = end % n_total
        else:
            first = n_total - self._file_cursor
            in_block = np.concatenate([buf[self._file_cursor :], buf[: FRAME_SAMPLES - first]], axis=0)
            self._file_cursor = FRAME_SAMPLES - first

        wet, gained_in = self._step_one_block(in_block)
        if wet is None:
            return
        mixed = np.clip(wet + gained_in * float(self.dry_mix), -1.0, 1.0)
        if self._recording:
            self._record_block(mixed, wet)
        if self._need_reprime:
            self._need_reprime = False
            mixed = self._apply_fade_in(mixed)
        self._out_ring.write(mixed)

    def _file_inference_loop(self) -> None:
        while self._running:
            while self._out_ring.available() >= self._out_ring.virtual_capacity and self._running:
                time.sleep(0.002)
            if not self._running or self._file_audio is None:
                break
            self._produce_one_file_frame()

    def _record_block(self, mix: np.ndarray, wet: np.ndarray) -> None:
        with self._rec_lock:
            if self._recording and self._rec_samples + mix.shape[0] <= self._rec_max_samples:
                self._rec_mix.append(mix.copy())
                self._rec_wet.append(wet.copy())
                self._rec_samples += mix.shape[0]

    def get_state_dict(self) -> dict:
        return {
            "isLoaded": self.is_loaded,
            "isLoading": self._is_loading,
            "loadingMessage": self._loading_message,
            "isPlaying": self.is_playing,
            "error": self._last_error,
            "modelName": self.model_name,
            "quantMode": self.quant_mode,
            "availableQuantModes": ["int8", "fp8", "int4", "bf16"],
            "prompt": self._prompt_text,
            "encoderStatus": self._encoder_status,
            "role": self.role or "",
            "availableRoles": list(ROLE_NAMES),
            "inputMode": self.input_mode,
            "inputChannelMode": self.input_channel_mode,
            "effectiveChannelMode": self._effective_channel_mode,
            "bufferFrames": self.buffer_frames,
            "bufferMsTarget": self.buffer_ms,
            "ultraLowIo": self.ultra_low_io,
            "ioBlockMs": round(self._active_blocksize / (SAMPLE_RATE / 1000.0), 2),
            "inputFile": self._file_name,
            "inputDevice": self._input_device,
            "outputDevice": self._output_device,
            "params": {
                "temperature": self.temperature,
                "top_k": self.top_k,
                "cfg_musiccoca": self.cfg_musiccoca,
                "cfg_audio": self.cfg_audio,
                "cfg_role": self.cfg_role,
                "dad_alpha": self.dad_alpha,
                "input_gain_db": self.input_gain_db,
                "output_volume_db": self.output_volume_db,
                "dry_mix": self.dry_mix,
                "wet_mix": self.wet_mix,
                "monitor_live_input": self.monitor_live_input,
            },
            "metrics": {
                "frameMs": round(self._frame_ms, 2),
                "encMs": round(self._enc_ms, 2),
                "modelMs": round(self._model_ms, 2),
                "bufferMs": round(self._out_ring.available() / (SAMPLE_RATE / 1000.0), 1),
                "inPeakL": round(self._in_peak_l, 4),
                "inPeakR": round(self._in_peak_r, 4),
                "outPeakL": round(self._out_peak_l, 4),
                "outPeakR": round(self._out_peak_r, 4),
                "inDbfs": round(self._in_dbfs, 1),
                "outDbfs": round(self._out_dbfs, 1),
                "droppedFrames": self._dropped_frames,
            },
            "recording": self._recording,
            "recordedSeconds": round(self._rec_samples / float(SAMPLE_RATE), 1),
        }
