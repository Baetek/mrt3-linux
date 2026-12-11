"""Real-time MRT2 inference engine on Linux using MLX CUDA.

1:1 feature port of `core/src/mlx_engine.cpp` + `core/src/realtime_runner.cpp`
targeting NVIDIA GPUs on Linux via `mlx[cuda13]` and PipeWire/ALSA audio I/O.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import librosa
import mlx.core as mx
import numpy as np
import soundfile as sf
from safetensors import safe_open

from magenta_rt import audio as mrt_audio
from magenta_rt import musiccoca
from magenta_rt import paths
from magenta_rt.config import SILENT_SPECTROSTREAM_TOKENS
from magenta_rt.mlx import model as model_configs

from .audio_io import AudioOutputPlayer, FRAME_SAMPLES, SAMPLE_RATE
from .midi_io import (
    LinuxMidiManager,
    MidiNoteTracker,
    NOTE_IDLE,
    NOTE_ONSET,
    NOTE_ONSET_RELEASED,
)
from .mlx_worker import (
    configure_low_impact_musiccoca,
    get_gpu_actor,
    pin_current_thread_to_ecores,
)

logger = logging.getLogger(__name__)

# Constants matching core/include/magentart/mlx_engine.h
K_VOCAB_SIZE = 1024
K_NUM_RESERVED_TOKENS = 7  # 6 reserved + 1 dropout/mask token (mask id = 6)
K_MASK_TOKEN_ID = K_NUM_RESERVED_TOKENS - 1
K_MUSICCOCA_RVQ_LEVELS = 12
K_MUSICCOCA_MASKED_TAIL_LEVELS = 6
K_NUM_PIANO_PITCHES = 128
K_COND_LEN = K_MUSICCOCA_RVQ_LEVELS + K_NUM_PIANO_PITCHES + 1  # 141
K_MAX_PROMPTS = 6
K_DEFAULT_PIANO_TOKENS = [325, 98, 979, 657, 802, 453, 475, 622, 729, 934, 567, 782]
K_ENCODER_INPUT_SAMPLES = 48_000 * 28  # 1,344,000 samples (28 s)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 0.0 else vec.astype(np.float32)


def _calculate_note_token(state: int, onset_mode: int) -> int:
    """Map MidiNoteTracker state + onset_mode to pianoroll token value (0..3)."""
    if state == NOTE_IDLE:
        return 0
    if onset_mode == 1:
        is_onset = state in (NOTE_ONSET, NOTE_ONSET_RELEASED)
        return 2 if is_onset else 1
    return 3


def discover_local_mrt2_models() -> list[str]:
    """List local MRT2-compatible exported .mlxfn models in ~/Documents/Magenta/magenta-rt-v3/models."""
    models_root = paths.models_dir()
    if not models_root.exists():
        return []
    found: list[str] = []
    for entry in sorted(models_root.iterdir()):
        if not entry.is_dir():
            continue
        # Exclude A2A models (mrt3_*) from MRT2 selector
        if entry.name.startswith("mrt3"):
            continue
        mlxfns = list(entry.glob("*.mlxfn"))
        if mlxfns:
            found.append(entry.name)
    return found


def find_mlxfn_in_dir(model_dir: Path) -> Optional[Path]:
    if model_dir.is_file() and model_dir.suffix == ".mlxfn":
        return model_dir
    if model_dir.is_dir():
        preferred = model_dir / f"{model_dir.name}.mlxfn"
        if preferred.exists():
            return preferred
        matches = sorted(model_dir.glob("*.mlxfn"))
        if matches:
            return matches[0]
    return None


class LinuxMRT2RealtimeEngine:
    """Real-time streaming MRT2 engine (MLX CUDA + MusicCoCa + PipeWire + ALSA MIDI)."""

    def __init__(
        self,
        output_device: Optional[int | str] = None,
        banks_dir: Optional[Path] = None,
    ) -> None:
        configure_low_impact_musiccoca(num_threads=2)
        self.player = AudioOutputPlayer(device=output_device, virtual_capacity=4096)
        self.note_tracker = MidiNoteTracker()
        self.midi = LinuxMidiManager(
            on_note_on=self.set_note_on,
            on_note_off=self.set_note_off,
        )
        self.banks_dir = banks_dir or (Path.home() / ".local" / "share" / "MagentaRT" / "banks")
        self.banks_dir.mkdir(parents=True, exist_ok=True)

        # Locks
        self._lifecycle_lock = threading.RLock()
        self._mlx_lock = threading.RLock()
        self._prompt_lock = threading.Lock()

        # Loaded MLX model state
        self._model_name: str = ""
        self._mlxfn_path: Optional[Path] = None
        self._fn = None
        self._metadata: dict[str, str] = {}
        self._num_negative_inputs: int = 0
        self._output_tokens: bool = False
        self._num_extra_outputs: int = 1
        self._rvq_depth: int = 12
        self._seed_tensor_idx: int = -1
        self._previous_frame_state_idx: int = -1
        self._factory_state: list[mx.array] = []
        self._initial_state: list[mx.array] = []
        self._state: list[mx.array] = []
        self._forced_sentinel: Optional[mx.array] = None

        # Optional SpectroStream layer encoder for audio prefill
        self._ss_encoder_fn = None

        # MusicCoCa style encoder
        self._style_model: Optional[musiccoca.MusicCoCa] = None
        self._style_model_lock = threading.Lock()
        self._text_embedding_cache: dict[str, np.ndarray] = {}
        self._slot_embeddings: list[Optional[np.ndarray]] = [None] * K_MAX_PROMPTS
        self._slot_texts: list[str] = [""] * K_MAX_PROMPTS
        self._slot_is_audio: list[bool] = [False] * K_MAX_PROMPTS
        self._slot_weights: list[float] = [0.0] * K_MAX_PROMPTS
        self._prompt_statuses: list[int] = [0] * K_MAX_PROMPTS  # 0=idle,1=fetching,2=ok,3=err
        self._text_encoder_status: int = 0
        self._quantizer_status: int = 0
        self._musiccoca_tokens: list[int] = list(K_DEFAULT_PIANO_TOKENS)
        self._pending_prompts: Optional[tuple[list[str], list[float]]] = None
        self._prompt_worker_active: bool = False
        self._prompt_completion_cb: Optional[Callable[[int], None]] = None
        self._blend_dirty: bool = False
        self._last_prompt_transform: Callable[[str], str] = lambda s: s

        # Sampling / control parameters (matching constants.ts defaults)
        self.temperature: float = 1.1
        self.top_k: int = 50
        self.cfg_musiccoca: float = 1.6
        self.cfg_notes: float = 2.4
        self.cfg_drums: float = 4.0
        self.unmask_width: int = 0
        self.onset_mode: int = 0  # 0 = Auto-Strum (mask onsets), 1 = Unmask onsets
        self.drumless: bool = False
        self.seed_rotation: int = 0
        self.latency_comp: bool = False
        self.solo_mode: bool = False  # Used by Jam app

        # Playback / inference thread state
        self._gpu = get_gpu_actor()
        self._playing: bool = False
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self._reset_requested: bool = False
        self._frame_ms: float = 0.0
        self._gpu_keepalive_zero: Optional[mx.array] = None

        # Ensure MusicCoCa is initialized if resources exist
        self._init_style_model_if_available()

    # ── Lifecycle & Model Loading ────────────────────────────────────────

    def _init_style_model_if_available(self) -> bool:
        with self._style_model_lock:
            if self._style_model is not None:
                return True
            mc_dir = paths.musiccoca_dir()
            if (mc_dir / "text_encoder.tflite").exists() and (mc_dir / "spm.model").exists():
                try:
                    self._style_model = musiccoca.MusicCoCa()
                    logger.info("Initialized MusicCoCa from %s", mc_dir)
                    return True
                except Exception as e:
                    logger.error("Failed to initialize MusicCoCa: %s", e)
            return False

    @property
    def resources_missing(self) -> bool:
        mc_dir = paths.musiccoca_dir()
        return not ((mc_dir / "text_encoder.tflite").exists() and (mc_dir / "spm.model").exists())

    @property
    def is_loaded(self) -> bool:
        return self._fn is not None and len(self._factory_state) > 0

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def model_name(self) -> str:
        return self._model_name or "No model loaded"

    def set_prompt_completion_callback(self, cb: Optional[Callable[[int], None]]) -> None:
        self._prompt_completion_cb = cb

    def set_prompt_transform(self, fn: Callable[[str], str]) -> None:
        self._last_prompt_transform = fn

    def load_model(self, model_name_or_path: str, warmup_steps: int = 12) -> bool:
        """Load an exported MRT2 .mlxfn model, warm up CUDA kernels, and prepare state."""
        with self._lifecycle_lock:
            was_playing = self._playing
            self._stop_locked()

            candidate = Path(model_name_or_path)
            if not candidate.exists():
                candidate = paths.models_dir() / model_name_or_path
            mlxfn_path = find_mlxfn_in_dir(candidate)
            if mlxfn_path is None:
                logger.error("Could not find .mlxfn for %r", model_name_or_path)
                return False

            state_path = Path(str(mlxfn_path).replace(".mlxfn", "_state.safetensors"))
            if not state_path.exists():
                logger.error("Missing state safetensors: %s", state_path)
                return False

            self._init_style_model_if_available()

            def _load_on_gpu() -> bool:
                with self._mlx_lock:
                    t0 = time.perf_counter()
                    logger.info("Loading MRT2 model: %s", mlxfn_path)
                    fn = mx.import_function(str(mlxfn_path))
                    state_dict = mx.load(str(state_path))
                    metadata: dict[str, str] = {}
                    try:
                        with safe_open(str(state_path), framework="numpy") as f:
                            metadata = f.metadata() or {}
                    except Exception as e:
                        logger.warning("Could not read metadata from %s: %s", state_path, e)

                    initial_state: list[mx.array] = []
                    i = 0
                    while f"state_{i}" in state_dict:
                        initial_state.append(state_dict[f"state_{i}"])
                        i += 1
                    if not initial_state:
                        logger.error("No state_* arrays in %s", state_path)
                        return False
                    mx.eval(initial_state)

                    # Deduce model properties dynamically (matching mlx_engine.cpp)
                    num_neg = int(metadata.get("signature_num_negative_inputs", 2))
                    output_tokens = metadata.get("output_tokens", "false").lower() == "true"

                    # Deduce RVQ depth & previous_frame_state_idx
                    rvq_depth = 12
                    model_key = mlxfn_path.stem
                    try:
                        inst = model_configs.get_model_class(model_key)()
                        rvq_depth = int(inst.target_tokens_config.rvq_truncation_level)
                    except Exception:
                        pass

                    prev_frame_idx = -1
                    seed_idx = -1
                    seed_matches = 0
                    for idx, arr in enumerate(initial_state):
                        if arr.dtype == mx.uint32 and len(arr.shape) >= 1 and arr.shape[-1] == 2:
                            seed_idx = idx
                            seed_matches += 1
                        sh = arr.shape
                        if (
                            (len(sh) == 3 and sh[0] == 1 and sh[1] == 1 and sh[2] in (12, 16))
                            or (len(sh) == 4 and sh[0] == 1 and sh[2] == 1 and sh[3] in (12, 16))
                        ):
                            prev_frame_idx = idx
                            rvq_depth = int(sh[-1])

                    self._fn = fn
                    self._metadata = metadata
                    self._num_negative_inputs = num_neg
                    self._output_tokens = output_tokens
                    self._num_extra_outputs = 1 + int(output_tokens)
                    self._rvq_depth = rvq_depth
                    self._seed_tensor_idx = seed_idx if seed_matches == 1 else -1
                    self._previous_frame_state_idx = prev_frame_idx
                    self._factory_state = list(initial_state)
                    self._initial_state = list(initial_state)
                    self._state = list(initial_state)
                    self._forced_sentinel = mx.full((1, rvq_depth), -1, dtype=mx.int32)
                    self._gpu_keepalive_zero = mx.array([0.0], dtype=mx.float32)
                    mx.eval([self._forced_sentinel, self._gpu_keepalive_zero])
                    self._model_name = mlxfn_path.parent.name
                    self._mlxfn_path = mlxfn_path

                    # Warm up CUDA kernels + boost RTX clocks to P0
                    logger.info(
                        "Loaded %s (%d state arrays, rvq=%d, num_neg=%d) in %.2fs. Warming up (%d steps)...",
                        self._model_name,
                        len(initial_state),
                        rvq_depth,
                        num_neg,
                        time.perf_counter() - t0,
                        warmup_steps,
                    )
                    tw = time.perf_counter()
                    w_state = list(self._factory_state)
                    dummy_cond = np.full((1, 1, K_COND_LEN), K_MASK_TOKEN_ID, dtype=np.int32)
                    w_args = self._build_call_args(dummy_cond)
                    for _ in range(warmup_steps):
                        out = self._fn(w_args + w_state)
                        mx.eval(out)
                        w_state = list(out[self._num_extra_outputs:])
                    logger.info("Warmup complete in %.2fs.", time.perf_counter() - tw)
                    self._reset_state_locked()
                    return True

            if not self._gpu.call(_load_on_gpu):
                return False

            if was_playing:
                self._start_locked(skip_reset=True)
            return True

    def start(self) -> None:
        with self._lifecycle_lock:
            self._start_locked(skip_reset=False)

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_locked()

    def set_playing(self, playing: bool) -> None:
        if playing:
            self.start()
        else:
            self.stop()

    def toggle_play(self) -> bool:
        with self._lifecycle_lock:
            if self._playing:
                self._stop_locked()
            else:
                self._start_locked(skip_reset=False)
            return self._playing

    def _start_locked(self, skip_reset: bool = False) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._running = False
            self._thread.join(timeout=2.0)
        if not self.is_loaded:
            return
        if not skip_reset:
            self._gpu.call(self._reset_state_locked)

        self._reblend_embeddings_if_ready()
        self.player.ring.reset()
        self.player.reset_dropped_frames()
        self.player.trigger_reset_fade()

        # Prime ring buffer (2 frames = 80ms) before starting audio playback
        # so playback begins smoothly with zero initial underrun.
        prime_frames = min(3, max(1, self.player.ring.virtual_capacity // FRAME_SAMPLES))
        for _ in range(prime_frames):
            stereo = self._generate_frame()
            if stereo is not None:
                self.player.ring.write(stereo)

        self.player.start()
        self._running = True
        self._playing = True
        self._thread = threading.Thread(
            target=self._inference_loop, name="mrt2-inference", daemon=True
        )
        self._thread.start()

    def _stop_locked(self) -> None:
        self._running = False
        self._playing = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self.player.stop()
        self.player.ring.reset()

    def shutdown(self) -> None:
        self.stop()
        self.midi.close()

    def unload(self) -> None:
        """Stop playback and release MLX CUDA model weights/KV-cache from VRAM."""
        with self._lifecycle_lock:
            self._stop_locked()
            def _release() -> None:
                self._fn = None
                self._ss_encoder_fn = None
                self._factory_state = []
                self._initial_state = []
                self._state = []
                self._forced_sentinel = None
                self._gpu_keepalive_zero = None
                self._model_name = ""
                self._mlxfn_path = None
                gc.collect()
                mx.clear_cache()
            self._gpu.call(_release)
            logger.info("Unloaded MRT2 model and cleared MLX CUDA cache.")

    # ── State Reset, Banks, and Prefill ──────────────────────────────────

    def _reset_state_locked(self) -> None:
        if not self._initial_state:
            return
        self._state = list(self._initial_state)
        rot = int(self.seed_rotation)
        if rot != 0 and 0 <= self._seed_tensor_idx < len(self._state):
            seed_tensor = self._state[self._seed_tensor_idx]
            batch_size = max(1, seed_tensor.size // 2)
            keys = [mx.random.key(42 + i + rot) for i in range(batch_size)]
            self._state[self._seed_tensor_idx] = mx.reshape(mx.stack(keys), seed_tensor.shape)
            mx.eval(self._state[self._seed_tensor_idx])

    def trigger_reset(self) -> None:
        """Non-blocking reset requested from UI/transport."""
        self._reset_requested = True
        self.player.trigger_reset_fade()

    def reset(self) -> None:
        with self._lifecycle_lock:
            was_playing = self._playing
            if was_playing:
                self._stop_locked()
            self._gpu.call(self._reset_state_locked)
            self.player.ring.reset()
            if was_playing:
                self._start_locked(skip_reset=True)

    def reset_to_factory(self) -> None:
        with self._lifecycle_lock:
            was_playing = self._playing
            if was_playing:
                self._stop_locked()
            def _do_factory() -> None:
                self._initial_state = list(self._factory_state)
                self._reset_state_locked()
            self._gpu.call(_do_factory)
            self.player.ring.reset()
            if was_playing:
                self._start_locked(skip_reset=True)

    def bank_path(self, index: int) -> Path:
        return self.banks_dir / f"bank_{index + 1}.safetensors"

    def bank_status(self) -> list[bool]:
        return [self.bank_path(i).exists() for i in range(3)]

    def save_bank(self, index: int) -> bool:
        with self._lifecycle_lock:
            was_playing = self._playing
            if was_playing:
                self._stop_locked()
            def _save() -> bool:
                if not self._state:
                    return False
                try:
                    p = self.bank_path(index)
                    state_map = {f"state_{i}": arr for i, arr in enumerate(self._state)}
                    mx.save_safetensors(str(p), state_map)
                    self._initial_state = list(self._state)
                    return True
                except Exception as e:
                    logger.error("Failed to save bank %d: %s", index, e)
                    return False
            ok = self._gpu.call(_save)
            if was_playing:
                self._start_locked(skip_reset=True)
            return ok

    def load_bank(self, index: int) -> bool:
        p = self.bank_path(index)
        if not p.exists():
            return False
        with self._lifecycle_lock:
            was_playing = self._playing
            if was_playing:
                self._stop_locked()
            def _load() -> bool:
                try:
                    loaded = mx.load(str(p))
                    new_state = []
                    i = 0
                    while f"state_{i}" in loaded:
                        new_state.append(loaded[f"state_{i}"])
                        i += 1
                    if len(new_state) == len(self._factory_state) and all(
                        a.shape == b.shape for a, b in zip(new_state, self._factory_state)
                    ):
                        mx.eval(new_state)
                        self._initial_state = new_state
                        self._reset_state_locked()
                        return True
                    logger.warning("Bank %d shape mismatch with current model %s", index, self._model_name)
                    return False
                except Exception as e:
                    logger.error("Failed to load bank %d: %s", index, e)
                    return False
            ok = self._gpu.call(_load)
            if was_playing:
                self._start_locked(skip_reset=True)
            return ok

    def prefill_silence(self, duration_frames: int = 125) -> bool:
        """Prefill KV cache with silent SpectroStream tokens (default 5s = 125 frames for fast response)."""
        tokens = np.tile(
            np.asarray(SILENT_SPECTROSTREAM_TOKENS[: self._rvq_depth], dtype=np.int32),
            (duration_frames, 1),
        )
        return self._prefill_from_tokens(tokens, mask_musiccoca=True)

    def prefill_audio_file(self, file_path: Path) -> bool:
        """Encode up to 28s of an audio file via SpectroStream and prefill KV cache."""
        enc_path = paths.spectrostream_dir() / "spectrostream_encoder.mlxfn"
        if not enc_path.exists():
            logger.error("SpectroStream encoder not found at %s", enc_path)
            return False
        try:
            y, sr = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=False)
            if y.ndim == 1:
                y = np.stack([y, y], axis=0)
            elif y.shape[0] > 2:
                y = y[:2]
            samples = y.T.astype(np.float32)  # (T, 2)
            valid_frames = min(samples.shape[0] // FRAME_SAMPLES, K_ENCODER_INPUT_SAMPLES // FRAME_SAMPLES)
            if valid_frames < 5:
                return False
            padded = np.zeros((1, K_ENCODER_INPUT_SAMPLES, 2), dtype=np.float32)
            n = min(samples.shape[0], K_ENCODER_INPUT_SAMPLES)
            padded[0, :n, :] = samples[:n]

            def _encode_audio() -> np.ndarray:
                if self._ss_encoder_fn is None:
                    self._ss_encoder_fn = mx.import_function(str(enc_path))
                codes_mx = self._ss_encoder_fn(mx.array(padded))[0]
                mx.eval(codes_mx)
                return np.array(codes_mx)[0, :valid_frames, : self._rvq_depth].astype(np.int32)

            codes = self._gpu.call(_encode_audio)

            # Trim 25 frames (1s) from head/tail if clip is long enough (matches mlx_engine.cpp)
            if codes.shape[0] > 75:
                codes = codes[25:-25]
            return self._prefill_from_tokens(codes, mask_musiccoca=False)
        except Exception as e:
            logger.error("Audio prefill failed: %s", e)
            return False

    def _prefill_from_tokens(self, tokens: np.ndarray, mask_musiccoca: bool) -> bool:
        """Teacher-force RVQ tokens [N, rvq_depth] into KV cache and checkpoint into initial_state."""
        if not self.is_loaded or self._previous_frame_state_idx < 0:
            return False
        n_frames = int(tokens.shape[0])
        if n_frames <= 0:
            return False
        with self._lifecycle_lock:
            was_playing = self._playing
            if was_playing:
                self._stop_locked()
            def _do_prefill() -> None:
                self._state = list(self._factory_state)
                offsets = (
                    np.arange(self._rvq_depth, dtype=np.int32) * K_VOCAB_SIZE
                    + (K_NUM_RESERVED_TOKENS - 1)
                )
                unique_tokens = tokens.astype(np.int32) + offsets[None, :]

                cond = np.full((1, 1, K_COND_LEN), K_MASK_TOKEN_ID, dtype=np.int32)
                if not mask_musiccoca:
                    with self._prompt_lock:
                        mc = list(self._musiccoca_tokens)
                    kept = K_MUSICCOCA_RVQ_LEVELS - K_MUSICCOCA_MASKED_TAIL_LEVELS
                    for i in range(kept):
                        if mc[i] >= 0:
                            cond[0, 0, i] = mc[i] + K_NUM_RESERVED_TOKENS

                def seed_prev(tok_1d: np.ndarray) -> None:
                    slot = self._state[self._previous_frame_state_idx]
                    arr = mx.array(tok_1d.reshape(1, 1, self._rvq_depth), dtype=slot.dtype)
                    if len(slot.shape) == 4:
                        arr = mx.broadcast_to(mx.expand_dims(arr, 2), slot.shape)
                    self._state[self._previous_frame_state_idx] = arr

                for step in range(max(0, n_frames - 1)):
                    tok = unique_tokens[step]
                    seed_prev(tok)
                    forced = mx.array(tok.reshape(1, self._rvq_depth), dtype=mx.int32)
                    args = self._build_call_args(cond, forced_tokens=forced)
                    out = self._fn(args + self._state)
                    mx.eval(out)
                    self._state = list(out[self._num_extra_outputs:])

                seed_prev(unique_tokens[-1])
                mx.eval(self._state)
                self._initial_state = list(self._state)

            self._gpu.call(_do_prefill)

            if was_playing:
                self._start_locked(skip_reset=True)
            return True

    # ── Prompts (Async MusicCoCa Encoding + Embedding Blending) ──────────

    def set_text_prompts(self, texts: list[str], weights: list[float]) -> None:
        """Queue async MusicCoCa encoding + weighted embedding blend for up to 6 slots."""
        padded_texts = [self._last_prompt_transform(t) for t in texts[:K_MAX_PROMPTS]]
        padded_weights = [float(w) for w in weights[:K_MAX_PROMPTS]]
        while len(padded_texts) < K_MAX_PROMPTS:
            padded_texts.append("")
            padded_weights.append(0.0)

        with self._prompt_lock:
            self._slot_weights = list(padded_weights)
            texts_changed = any(
                (not self._slot_is_audio[i]) and (padded_texts[i] != self._slot_texts[i])
                for i in range(K_MAX_PROMPTS)
            )
            if not texts_changed:
                self._blend_dirty = True
                if self._text_encoder_status != 1 and self._prompt_completion_cb:
                    self._prompt_completion_cb(self._text_encoder_status or 2)
                return

            self._pending_prompts = (padded_texts, padded_weights)
            if not self._prompt_worker_active:
                self._prompt_worker_active = True
                self._text_encoder_status = 1
                self._quantizer_status = 0
                threading.Thread(
                    target=self._prompt_worker_loop, name="mrt2-musiccoca", daemon=True
                ).start()

    def set_blend_weight(self, index: int, weight: float) -> None:
        if 0 <= index < K_MAX_PROMPTS:
            with self._prompt_lock:
                self._slot_weights[index] = float(weight)
                self._blend_dirty = True

    def set_audio_prompt_file(self, index: int, file_path: Path, display_name: str) -> bool:
        """Load an audio file, encode via MusicCoCa audio tower, and blend into prompt slot."""
        if not (0 <= index < K_MAX_PROMPTS):
            return False
        if not self._init_style_model_if_available():
            return False
        try:
            with self._prompt_lock:
                self._prompt_statuses[index] = 1
                self._text_encoder_status = 1
            y, _sr = librosa.load(str(file_path), sr=16_000, mono=True)
            wav = mrt_audio.Waveform(y.astype(np.float32), sample_rate=16_000)
            with self._style_model_lock:
                emb = self._style_model.embed(wav, pool_across_time=True)
            emb = _l2_normalize(np.asarray(emb, dtype=np.float32).reshape(-1))
            with self._prompt_lock:
                self._slot_embeddings[index] = emb
                self._slot_texts[index] = display_name
                self._slot_is_audio[index] = True
                self._prompt_statuses[index] = 2
                if self._slot_weights[index] <= 0.0:
                    self._slot_weights[index] = 1.0
                self._blend_dirty = True
                self._text_encoder_status = 2
            self._reblend_embeddings_if_ready()
            return True
        except Exception as e:
            logger.error("Failed to encode audio prompt slot %d: %s", index, e)
            with self._prompt_lock:
                self._prompt_statuses[index] = 3
                self._text_encoder_status = 3
            return False

    def clear_audio_prompt(self, index: int) -> None:
        if 0 <= index < K_MAX_PROMPTS:
            with self._prompt_lock:
                self._slot_is_audio[index] = False
                self._slot_embeddings[index] = None
                self._slot_texts[index] = ""
                self._prompt_statuses[index] = 0
                self._blend_dirty = True

    def _prompt_worker_loop(self) -> None:
        pin_current_thread_to_ecores()
        try:
            while True:
                with self._prompt_lock:
                    if self._pending_prompts is None:
                        self._prompt_worker_active = False
                        break
                    texts, weights = self._pending_prompts
                    self._pending_prompts = None

                self._encode_text_prompts(texts, weights)
        except Exception as e:
            logger.error("MusicCoCa prompt worker error: %s", e)
            with self._prompt_lock:
                self._text_encoder_status = 3
                self._quantizer_status = 3
                self._prompt_worker_active = False
        finally:
            if self._prompt_completion_cb:
                self._prompt_completion_cb(self._text_encoder_status)

    def _encode_text_prompts(self, texts: list[str], weights: list[float]) -> None:
        if not self._init_style_model_if_available():
            with self._prompt_lock:
                self._text_encoder_status = 3
                self._quantizer_status = 3
            return

        # Support raw "musiccoca: t0,t1,...,t11" override
        non_empty = [t.strip() for t in texts if t.strip()]
        if len(non_empty) == 1 and non_empty[0].startswith("musiccoca:"):
            raw = non_empty[0][len("musiccoca:"):]
            try:
                toks = [int(x.strip()) for x in raw.split(",") if x.strip()]
                if len(toks) == K_MUSICCOCA_RVQ_LEVELS:
                    with self._prompt_lock:
                        self._musiccoca_tokens = toks
                        self._text_encoder_status = 2
                        self._quantizer_status = 2
                    return
            except ValueError:
                pass

        for idx in range(K_MAX_PROMPTS):
            with self._prompt_lock:
                if self._slot_is_audio[idx]:
                    continue
                text = texts[idx].strip()
                self._slot_texts[idx] = text
                if not text:
                    self._slot_embeddings[idx] = None
                    self._prompt_statuses[idx] = 0
                    continue
                cached = self._text_embedding_cache.get(text)
                if cached is not None:
                    self._slot_embeddings[idx] = cached
                    self._prompt_statuses[idx] = 2
                    continue
                self._prompt_statuses[idx] = 1

            try:
                with self._style_model_lock:
                    emb = self._style_model.embed(text, use_mapper=True, seed=0)
                emb_arr = _l2_normalize(np.asarray(emb, dtype=np.float32).reshape(-1))
                with self._prompt_lock:
                    self._text_embedding_cache[text] = emb_arr
                    self._slot_embeddings[idx] = emb_arr
                    self._prompt_statuses[idx] = 2
            except Exception as e:
                logger.error("Failed encoding prompt %r: %s", text, e)
                with self._prompt_lock:
                    self._prompt_statuses[idx] = 3

        with self._prompt_lock:
            self._slot_weights = list(weights)
            self._blend_dirty = True
            self._text_encoder_status = 2

        self._reblend_embeddings_if_ready()

    def _reblend_embeddings_if_ready(self) -> bool:
        with self._prompt_lock:
            if not self._blend_dirty:
                return False
            blended = np.zeros((768,), dtype=np.float32)
            total_w = 0.0
            for i in range(K_MAX_PROMPTS):
                emb = self._slot_embeddings[i]
                w = float(self._slot_weights[i])
                if emb is not None and w > 0.0:
                    blended += w * emb
                    total_w += w
            self._blend_dirty = False

        if total_w <= 0.0:
            # All prompts empty or zero weight -> mask MusicCoCa
            with self._prompt_lock:
                self._musiccoca_tokens = [-1] * K_MUSICCOCA_RVQ_LEVELS
                self._quantizer_status = 2
            return True

        blended = _l2_normalize(blended)
        if not self._init_style_model_if_available():
            return False
        try:
            with self._style_model_lock:
                tokens = self._style_model.tokenize(blended).tolist()
            with self._prompt_lock:
                self._musiccoca_tokens = [int(t) for t in tokens[:K_MUSICCOCA_RVQ_LEVELS]]
                self._quantizer_status = 2
            return True
        except Exception as e:
            logger.error("MusicCoCa quantize failed: %s", e)
            with self._prompt_lock:
                self._quantizer_status = 3
            return False

    # ── MIDI Notes ───────────────────────────────────────────────────────

    def set_note_on(self, note: int) -> None:
        note = max(0, min(127, int(note)))
        self.note_tracker.note_on(note)
        self.player.active_note_count = self.note_tracker.active_note_count()

    def set_note_off(self, note: int) -> None:
        note = max(0, min(127, int(note)))
        self.note_tracker.note_off(note)
        self.player.active_note_count = self.note_tracker.active_note_count()

    # ── Core Frame Generation ────────────────────────────────────────────

    def _populate_cond_array(self) -> np.ndarray:
        cond = np.full((1, 1, K_COND_LEN), K_MASK_TOKEN_ID, dtype=np.int32)

        # 1) MusicCoCa tokens (keep coarsest 6 levels, mask finer 6 tail levels)
        with self._prompt_lock:
            mc = list(self._musiccoca_tokens)
        kept = K_MUSICCOCA_RVQ_LEVELS - K_MUSICCOCA_MASKED_TAIL_LEVELS
        for i in range(kept):
            if mc[i] >= 0:
                cond[0, 0, i] = mc[i] + K_NUM_RESERVED_TOKENS

        # 2) Piano notes (128 pitches)
        states = self.note_tracker.evaluate_and_update_all()
        onset_mode = int(self.onset_mode)
        u_width = int(self.unmask_width)
        base = K_MUSICCOCA_RVQ_LEVELS

        if u_width >= 127:
            for i in range(K_NUM_PIANO_PITCHES):
                tok = _calculate_note_token(states[i], onset_mode)
                cond[0, 0, base + i] = K_NUM_RESERVED_TOKENS + tok
        else:
            active_indices = [i for i, st in enumerate(states) if st != NOTE_IDLE]
            for i in active_indices:
                lo = max(0, i - u_width)
                hi = min(K_NUM_PIANO_PITCHES, i + u_width + 1)
                cond[0, 0, base + lo : base + hi] = K_NUM_RESERVED_TOKENS
            for i in active_indices:
                tok = _calculate_note_token(states[i], onset_mode)
                cond[0, 0, base + i] = K_NUM_RESERVED_TOKENS + tok

        # 3) Drum slot (index 140)
        cond[0, 0, base + K_NUM_PIANO_PITCHES] = (
            K_NUM_RESERVED_TOKENS if self.drumless else K_MASK_TOKEN_ID
        )
        return cond

    def _build_call_args(
        self, cond_np: np.ndarray, forced_tokens: Optional[mx.array] = None
    ) -> list[mx.array]:
        cond_mx = mx.array(cond_np, dtype=mx.int32)
        args: list[mx.array] = [
            cond_mx,
            mx.array([float(self.temperature)], dtype=mx.float32),
            mx.array([int(self.top_k)], dtype=mx.int32),
            mx.array([float(self.cfg_musiccoca)], dtype=mx.float32),
            mx.array([float(self.cfg_notes)], dtype=mx.float32),
            mx.array([float(self.cfg_drums)], dtype=mx.float32),
        ]
        if self._num_negative_inputs >= 1:
            neg_mc = cond_np.copy()
            neg_mc[0, 0, :K_MUSICCOCA_RVQ_LEVELS] = K_MASK_TOKEN_ID
            args.append(mx.array(neg_mc, dtype=mx.int32))
        if self._num_negative_inputs >= 2:
            neg_notes = cond_np.copy()
            neg_notes[0, 0, K_MUSICCOCA_RVQ_LEVELS : K_MUSICCOCA_RVQ_LEVELS + K_NUM_PIANO_PITCHES] = K_MASK_TOKEN_ID
            args.append(mx.array(neg_notes, dtype=mx.int32))
        args.append(forced_tokens if forced_tokens is not None else self._forced_sentinel)
        return args

    def _generate_frame(self) -> Optional[np.ndarray]:
        cond_np = self._populate_cond_array()

        def _step_on_gpu() -> Optional[np.ndarray]:
            if self._fn is None or not self._state:
                return None
            t0 = time.perf_counter()
            args = self._build_call_args(cond_np)
            outputs = self._fn(args + self._state)
            mx.eval(outputs)
            audio_arr = np.array(outputs[0])  # (1, 2, 1920)
            self._state = list(outputs[self._num_extra_outputs:])
            self._frame_ms = (time.perf_counter() - t0) * 1000.0
            return audio_arr

        audio_arr = self._gpu.call(_step_on_gpu)
        if audio_arr is None:
            return None

        # Convert (1, 2, 1920) -> (1920, 2) float32 in [-1, 1]
        if audio_arr.dtype == np.int16:
            stereo = audio_arr[0].T.astype(np.float32) / 32768.0
        else:
            stereo = audio_arr[0].T.astype(np.float32)
        return np.ascontiguousarray(stereo)

    def _gpu_keepalive(self) -> None:
        if self._gpu_keepalive_zero is not None:
            mx.eval(self._gpu_keepalive_zero + self._gpu_keepalive_zero)

    def _inference_loop(self) -> None:
        while self._running:
            if self.player.bypass:
                time.sleep(0.01)
                continue

            if self._reset_requested:
                self._reset_requested = False
                self._gpu.call(self._reset_state_locked)
                self.player.ring.reset()
                prime_frames = min(3, max(1, self.player.ring.virtual_capacity // FRAME_SAMPLES))
                for _ in range(prime_frames):
                    if not self._running:
                        break
                    stereo = self._generate_frame()
                    if stereo is not None:
                        self.player.ring.write(stereo)
                continue

            if self._blend_dirty:
                self._reblend_embeddings_if_ready()

            stereo = self._generate_frame()
            if stereo is None:
                time.sleep(0.01)
                continue

            # Wait until buffered audio falls below target virtual_capacity before writing
            # the already-generated next frame (prevents PipeWire period-boundary underruns
            # even at the lowest 43ms / 2048-sample buffer setting).
            # Periodically run a tiny GPU op so RTX laptop GPUs do not downclock to P8.
            keepalive_counter = 0
            while (
                self.player.ring.available() >= self.player.ring.virtual_capacity
                and self._running
            ):
                keepalive_counter += 1
                if keepalive_counter % 8 == 0:
                    self._gpu.call(self._gpu_keepalive)
                time.sleep(0.0005)

            if self._running:
                self.player.ring.write(stereo)

    # ── Metrics & Snapshot ───────────────────────────────────────────────

    def get_metrics(self) -> dict:
        p_l, p_r = self.player.read_and_reset_peaks()
        with self._prompt_lock:
            statuses = list(self._prompt_statuses)
            te_status = self._text_encoder_status
            q_status = self._quantizer_status
        return {
            "frameMs": round(self._frame_ms, 2),
            "bufferAvail": self.player.ring.available(),
            "bufferCap": self.player.ring.virtual_capacity,
            "droppedFrames": self.player.dropped_frames,
            "textEncoderStatus": te_status,
            "textEncoderStatusColors": statuses,
            "quantizerStatusColor": q_status,
            "leftLevel": round(p_l, 4),
            "rightLevel": round(p_r, 4),
            "audioLevels": {"left": round(p_l, 4), "right": round(p_r, 4)},
            "activeNotes": self.note_tracker.active_notes(),
        }

    def get_params_dict(self) -> dict:
        cap = self.player.ring.virtual_capacity
        buf_idx = 0 if cap <= 2048 else (1 if cap <= 4096 else 2)
        return {
            "temperature": float(self.temperature),
            "topk": int(self.top_k),
            "cfgmusiccoca": float(self.cfg_musiccoca),
            "cfgnotes": float(self.cfg_notes),
            "cfgdrums": float(self.cfg_drums),
            "volume": float(self.player.volume_db),
            "mute": bool(self.player.mute),
            "unmaskwidth": int(self.unmask_width),
            "buffersize": buf_idx,
            "latencycomp": bool(self.latency_comp),
            "resetstate": False,
            "bypass": bool(self.player.bypass),
            "drumless": bool(self.drumless),
            "midigate": bool(self.player.midi_gate_enabled),
            "onsetmode": bool(self.onset_mode > 0),
            "seedrotation": int(self.seed_rotation),
        }

    def apply_param(self, index: int, value: float) -> None:
        """Apply a ParamIndex value matching examples/common/objc/MagentaSettings.mm."""
        if index == 0:
            self.temperature = max(0.01, float(value))
        elif index == 1:
            self.top_k = max(1, int(round(value)))
        elif index == 3:
            self.cfg_musiccoca = float(value)
        elif index == 4:
            self.cfg_notes = float(value)
        elif index == 5:
            self.player.volume_db = float(value)
        elif index == 6:
            self.player.mute = value > 0.5
        elif index == 7:
            self.unmask_width = int(round(value))
        elif index == 8:
            cap = 2048 if value < 0.5 else (4096 if value < 1.5 else 8192)
            self.player.ring.set_virtual_capacity(cap)
        elif index == 9:
            self.latency_comp = value > 0.5
        elif 10 <= index <= 15:
            self.set_blend_weight(index - 10, float(value))
        elif index == 31:
            if value > 0.5:
                self.trigger_reset()
        elif index == 32:
            self.player.bypass = value > 0.5
        elif index == 39:
            self.drumless = value > 0.5
        elif index == 45:
            self.player.midi_gate_enabled = value > 0.5
        elif index == 46:
            self.onset_mode = 1 if value > 0.5 else 0
        elif index == 47:
            self.seed_rotation = int(round(value))
        elif index == 48:
            self.cfg_drums = float(value)
