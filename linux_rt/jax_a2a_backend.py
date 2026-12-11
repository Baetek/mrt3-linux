"""High-performance single-CUDA-Graph JAX/XLA backend for MRT3 Live Audio-to-Audio.

Compiles Stereo SpectroStream step encoder + fast fused 2.3B MRT3 Depthformer +
Stereo SpectroStream decoder into ONE SINGLE donated-state XLA CUDA Graph
(`top_thunks = 1`, zero `kConvolution` / `kFft` graph breaks) with fixed donated
GPU I/O buffers so XLA never re-records or updates the CUDA Graph after warmup.

Key Linux laptop optimizations:
  - Persistent `CU_CTX_SCHED_BLOCKING_SYNC` via `cuDevicePrimaryCtxRetain` so
    GPU synchronization sleeps the CPU instead of spinning a P-core at 100%.
  - Zero per-frame CUDA Graph updates (fixed GPU pointers + `cuMemcpyHtoD`/`DtoH`),
    keeping CPU dispatch under ~0.2 ms even if laptop EC throttles to 200 MHz.
  - Scale-after-matmul fused weight-only quantization (`int8` / `fp8` / `int4` /
    `bf16`), fused QKV/KV, pre-multiplied depth embeddings, and 12x smaller
    per-codebook `to_logits` + top-k over 1024 entries.
"""

from __future__ import annotations

import ctypes
import functools
import gc
import logging
import os
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from magenta_rt import paths
from magenta_rt.config import (
    CFG_CONDITIONING_A2A_AUDIO_0TO2,
    CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4,
    CFG_CONDITIONING_A2A_ROLE_M1TO4,
    INPUT_SPECTROSTREAM,
    MUSICCOCA,
    ROLE,
    ROLE_NAMES,
)

logger = logging.getLogger(__name__)

_JAX_CACHE_DIR = str(Path.home() / ".cache" / "magenta-rt" / "jax-xla-cache-v3")
_XLA_FULL_GRAPH_FLAGS = (
    "--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,"
    "DYNAMIC_SLICE_FUSION,WHILE,CONDITIONAL "
    "--xla_gpu_graph_min_graph_size=1 "
    "--xla_gpu_experimental_enable_conv_fusion=true"
)

_CUDA_DRIVER = None
_PRIMARY_CTX: Optional[ctypes.c_void_p] = None


def enable_cuda_blocking_sync() -> None:
    """Lock `CU_CTX_SCHED_BLOCKING_SYNC` on device 0 BEFORE JAX/MLX initialize.

    Retaining the primary context immediately after setting `0x04` prevents XLA
    from silently resetting the primary context flags back to `0x00` (spin-wait).
    """
    global _CUDA_DRIVER, _PRIMARY_CTX
    if _PRIMARY_CTX is not None:
        return
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        if cu.cuInit(0) == 0:
            cu.cuDevicePrimaryCtxSetFlags(0, 0x04)  # CU_CTX_SCHED_BLOCKING_SYNC
            ctx = ctypes.c_void_p()
            if cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), 0) == 0:
                _CUDA_DRIVER = cu
                _PRIMARY_CTX = ctx
    except Exception:
        pass


def _ensure_cuda_ctx_on_thread() -> Optional[ctypes.CDLL]:
    """Ensure the retained CUDA primary context is bound to the calling thread."""
    if _CUDA_DRIVER is None or _PRIMARY_CTX is None:
        enable_cuda_blocking_sync()
    if _CUDA_DRIVER is None or _PRIMARY_CTX is None:
        return None
    cur = ctypes.c_void_p()
    if _CUDA_DRIVER.cuCtxGetCurrent(ctypes.byref(cur)) != 0 or not cur.value:
        _CUDA_DRIVER.cuCtxSetCurrent(_PRIMARY_CTX)
    return _CUDA_DRIVER


def configure_jax_cuda_env() -> None:
    """Configure JAX/XLA environment before importing jax."""
    enable_cuda_blocking_sync()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    Path(_JAX_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", _JAX_CACHE_DIR)
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
    xla_flags = os.environ.get("XLA_FLAGS", "")
    if "--xla_gpu_enable_command_buffer" not in xla_flags:
        xla_flags = f"{xla_flags} {_XLA_FULL_GRAPH_FLAGS}".strip()
    elif "--xla_gpu_experimental_enable_conv_fusion" not in xla_flags:
        xla_flags = f"{xla_flags} --xla_gpu_experimental_enable_conv_fusion=true".strip()
    os.environ["XLA_FLAGS"] = xla_flags


def is_jax_a2a_available(model_name: str = "mrt3_base") -> bool:
    """Return True if JAX CUDA + raw safetensors checkpoint + encoder weights are ready."""
    try:
        ckpt = paths.checkpoints_dir() / f"{model_name}.safetensors"
        enc = paths.spectrostream_dir() / "encoder.safetensors"
        if not ckpt.exists() or not enc.exists():
            return False
        configure_jax_cuda_env()
        import jax
        return any(d.platform == "gpu" for d in jax.devices())
    except Exception:
        return False


def _discretize_cfg(value: float, step: float, max_bin: int, min_value: float) -> int:
    max_value = min_value + step * max_bin
    clamped = max(min_value, min(max_value, float(value)))
    bin_index = int(round((clamped - min_value) / step))
    return max(0, min(max_bin, bin_index))


class JaxMRT3Backend:
    """Compiled single-CUDA-Graph XLA backend for MRT3 Live A2A."""

    def __init__(self, quant: Optional[str] = None) -> None:
        self._loaded: bool = False
        self._model_name: str = ""
        self._quant: str = (quant or os.environ.get("MRT3_QUANT", "int8")).strip().lower()
        if self._quant not in ("bf16", "int8", "fp8", "int4"):
            self._quant = "int8"
        depth_env = None if quant is not None else os.environ.get("MRT3_DEPTH_QUANT")
        self._depth_quant: str = (depth_env or self._quant).strip().lower()
        if self._depth_quant not in ("bf16", "int8", "fp8", "int4"):
            self._depth_quant = self._quant
        self._gpu = None
        self._ss_mod = None
        self._df_params = None
        self._ss_dec_params = None
        self._ss_enc_params = None
        self._mrt_state = None
        self._enc_state = None
        self._dec_state = None
        self._wav_buf = None
        self._ctrl_i_buf = None
        self._ctrl_f_buf = None
        self._out_buf = None
        self._host_out = np.empty((1, 1920, 2), dtype=np.int16)
        self._host_ci = np.zeros((17,), dtype=np.int32)
        self._host_cf = np.zeros((2,), dtype=np.float32)
        self._enc_primed: bool = False
        self._init_enc_state_fn = None
        self._init_dec_state_fn = None
        self._compiled_prime = None
        self._compiled_step = None
        self._audio_rvq: int = INPUT_SPECTROSTREAM.rvq_truncation_level
        self._style_rvq: int = MUSICCOCA.rvq_truncation_level
        self.dad_alpha_default: float = 0.9

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def model_name(self) -> str:
        if not self._loaded:
            return ""
        q_tag = self._quant.upper()
        if self._depth_quant != self._quant:
            q_tag = f"{self._quant.upper()}/{self._depth_quant.upper()}"
        return f"{self._model_name} (JAX CUDA {q_tag})"

    def load(
        self,
        model_name: str = "mrt3_base",
        warmup_steps: int = 5,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> None:
        def _status(msg: str) -> None:
            if on_status is not None:
                try:
                    on_status(msg)
                except Exception:
                    pass

        q_label = self._quant.upper()
        _status(f"Initializing JAX CUDA ({q_label})…")
        configure_jax_cuda_env()
        import jax
        import jax.numpy as jnp
        import sequence_layers.jax as sl
        from magenta_rt.jax import model as jax_models
        from magenta_rt.jax.system import _float_samples_to_int16

        from .fast_mrt3_jax import (
            NUM_CODEBOOKS,
            fast_depthformer_step,
            init_fast_mrt_state,
            load_fast_mrt3_weights,
            make_single_graph_stereo_spectrostream_config,
        )

        t0 = time.perf_counter()
        gpus = [d for d in jax.devices() if d.platform == "gpu"]
        if not gpus:
            raise RuntimeError("No JAX CUDA GPU device available")
        gpu = gpus[0]
        self._gpu = gpu

        ckpt_path = paths.checkpoints_dir() / f"{model_name}.safetensors"
        enc_path = paths.spectrostream_dir() / "encoder.safetensors"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing JAX checkpoint: {ckpt_path}")
        if not enc_path.exists():
            raise FileNotFoundError(f"Missing SpectroStream encoder weights: {enc_path}")

        model_inst = jax_models.get_model_class(model_name)()
        dad = getattr(model_inst, "temporal_dropout_alpha", None)
        self.dad_alpha_default = 0.9 if dad is None else float(dad)

        logger.info(
            "Loading %s weights to %s (single-graph fast MRT3, quant=%s, depth_quant=%s)...",
            ckpt_path.name,
            gpu,
            self._quant,
            self._depth_quant,
        )
        _status(f"Loading {model_name} ({q_label}) weights to GPU…")
        df_params, ss_dec_params, ss_enc_params = load_fast_mrt3_weights(
            ckpt_path,
            enc_path,
            quant=self._quant,
            depth_quant=self._depth_quant,
            device=gpu,
        )

        rvq = int(model_inst.spectrostream.rvq_truncation_level)
        audio_rvq = self._audio_rvq
        audio_offset = int(INPUT_SPECTROSTREAM.token_offset)
        ss_cfg = make_single_graph_stereo_spectrostream_config(
            rvq_truncation_level=rvq,
            encoded_truncation_level=audio_rvq,
        )
        ss_mod = ss_cfg.make()

        wav_spec = jax.ShapeDtypeStruct([2], jnp.float32)
        codes_spec = jax.ShapeDtypeStruct([NUM_CODEBOOKS], jnp.int32)

        @jax.jit
        def init_enc_state(ss_ep):
            return ss_mod.apply(
                ss_ep,
                1,
                wav_spec,
                training=False,
                method=lambda mod, b, s, training: mod.waveform_to_codes_layer.get_initial_state(
                    b, s, training=training
                ),
            )

        @jax.jit
        def init_dec_state(ss_dp):
            return ss_mod.apply(
                ss_dp,
                1,
                codes_spec,
                training=False,
                method=lambda mod, b, s, training: mod.codes_to_waveform_layer.get_initial_state(
                    b, s, training=training
                ),
            )

        @functools.partial(jax.jit, donate_argnums=(2,))
        def enc_prime_step(ss_ep, wav_chunk, enc_st):
            wf_seq = sl.Sequence.from_values(wav_chunk)
            _codes, new_enc_st = ss_mod.apply(
                ss_ep,
                wf_seq,
                enc_st,
                training=False,
                method=lambda mod, x, st, training: mod.waveform_to_codes_layer.step(
                    x, st, training=training
                ),
            )
            return new_enc_st

        # Donate ALL mutable buffers (wav_buf, ctrl_i, ctrl_f, out_buf, mrt_st, enc_st, dec_st)
        # so every GPU pointer stays 100% invariant across steps -> ZERO CUDA Graph updates!
        @functools.partial(jax.jit, donate_argnums=(3, 4, 5, 6, 7, 8, 9))
        def single_graph_a2a_step(
            df_p, ss_dp, ss_ep, wav_buf, ctrl_i, ctrl_f, out_buf, mrt_st, enc_st, dec_st
        ):
            wf_seq = sl.Sequence.from_values(wav_buf)
            codes_seq, new_enc_st = ss_mod.apply(
                ss_ep,
                wf_seq,
                enc_st,
                training=False,
                method=lambda mod, x, st, training: mod.waveform_to_codes_layer.step(
                    x, st, training=training
                ),
            )
            audio_toks = codes_seq.values[0, 0, :audio_rvq].astype(jnp.int32) + audio_offset
            # ctrl_i layout: [0:12]=style_toks, [12:16]=role_and_cfg, [16]=top_k
            cond = jnp.concatenate([ctrl_i[:12], audio_toks, ctrl_i[12:16]], axis=0)
            raw_codes, new_mrt_st = fast_depthformer_step(
                df_p,
                cond,
                temperature=ctrl_f[0],
                top_k=ctrl_i[16],
                dad_alpha=ctrl_f[1],
                state=mrt_st,
            )
            wav_out_seq, new_dec_st = ss_mod.apply(
                ss_dp,
                sl.Sequence.from_values(raw_codes[None, None, :]),
                dec_st,
                training=False,
                method=lambda mod, x, st, training: mod.codes_to_waveform_layer.step(
                    x, st, training=training
                ),
            )
            pcm16 = _float_samples_to_int16(wav_out_seq.values)  # (1, 1920, 2) int16
            out_buf = out_buf.at[:].set(pcm16)
            return wav_buf, ctrl_i, ctrl_f, out_buf, new_mrt_st, new_enc_st, new_dec_st

        logger.info("Compiling single-graph JAX/XLA CUDA step (disk-cached in %s)...", _JAX_CACHE_DIR)
        _status(f"Compiling {q_label} single-graph CUDA kernel (cached on disk after 1st run)…")
        tc = time.perf_counter()
        mrt_st = init_fast_mrt_state(jax.random.PRNGKey(0), device=gpu)
        enc_st = init_enc_state(ss_enc_params)
        dec_st = init_dec_state(ss_dec_params)

        wav_buf = jax.device_put(jnp.zeros((1, 1920, 2), dtype=jnp.float32), gpu)
        ctrl_i = jax.device_put(
            jnp.array([6] * 12 + [6, 18, 12, 29, 30], dtype=jnp.int32), gpu
        )
        ctrl_f = jax.device_put(
            jnp.array([1.0, self.dad_alpha_default], dtype=jnp.float32), gpu
        )
        out_buf = jax.device_put(jnp.zeros((1, 1920, 2), dtype=jnp.int16), gpu)

        compiled_prime = enc_prime_step.lower(ss_enc_params, wav_buf, enc_st).compile()
        compiled_step = single_graph_a2a_step.lower(
            df_params, ss_dec_params, ss_enc_params,
            wav_buf, ctrl_i, ctrl_f, out_buf,
            mrt_st, enc_st, dec_st,
        ).compile()
        logger.info("XLA compile/cache load finished in %.2fs", time.perf_counter() - tc)

        # Warmup single CUDA Graph & lock in static pointers
        _status(f"Warming up {q_label} CUDA Graph…")
        for _ in range(max(3, warmup_steps)):
            wav_buf, ctrl_i, ctrl_f, out_buf, mrt_st, enc_st, dec_st = compiled_step(
                df_params, ss_dec_params, ss_enc_params,
                wav_buf, ctrl_i, ctrl_f, out_buf,
                mrt_st, enc_st, dec_st,
            )
            out_buf.block_until_ready()

        self._ss_mod = ss_mod
        self._df_params = df_params
        self._ss_dec_params = ss_dec_params
        self._ss_enc_params = ss_enc_params
        self._init_enc_state_fn = init_enc_state
        self._init_dec_state_fn = init_dec_state
        self._compiled_prime = compiled_prime
        self._compiled_step = compiled_step
        self._wav_buf = wav_buf
        self._ctrl_i_buf = ctrl_i
        self._ctrl_f_buf = ctrl_f
        self._out_buf = out_buf
        self._mrt_state = mrt_st
        self._enc_state = enc_st
        self._dec_state = dec_st
        self._model_name = model_name
        self._loaded = True
        self.reset_state()
        logger.info("JAX CUDA single-graph MRT3 A2A ready in %.2fs", time.perf_counter() - t0)

    def reset_state(self) -> None:
        if not self._loaded:
            return
        import jax
        from .fast_mrt3_jax import init_fast_mrt_state

        seed = int(time.time_ns() & 0x7FFFFFFF)
        self._mrt_state = init_fast_mrt_state(jax.random.PRNGKey(seed), device=self._gpu)
        self._enc_state = self._init_enc_state_fn(self._ss_enc_params)
        self._dec_state = self._init_dec_state_fn(self._ss_dec_params)
        self._enc_primed = False

    def _copy_inputs_in_place(self, wav_in: np.ndarray, ci: np.ndarray, cf: np.ndarray) -> bool:
        """Copy small host inputs directly into fixed donated GPU buffers (0 graph updates)."""
        cu = _ensure_cuda_ctx_on_thread()
        if cu is None:
            return False
        rc1 = cu.cuMemcpyHtoD_v2(
            ctypes.c_uint64(self._wav_buf.unsafe_buffer_pointer()),
            ctypes.c_void_p(wav_in.ctypes.data),
            ctypes.c_size_t(wav_in.nbytes),
        )
        rc2 = cu.cuMemcpyHtoD_v2(
            ctypes.c_uint64(self._ctrl_i_buf.unsafe_buffer_pointer()),
            ctypes.c_void_p(ci.ctypes.data),
            ctypes.c_size_t(ci.nbytes),
        )
        rc3 = cu.cuMemcpyHtoD_v2(
            ctypes.c_uint64(self._ctrl_f_buf.unsafe_buffer_pointer()),
            ctypes.c_void_p(cf.ctypes.data),
            ctypes.c_size_t(cf.nbytes),
        )
        return rc1 == 0 and rc2 == 0 and rc3 == 0

    def _copy_output_to_host(self) -> np.ndarray:
        """Copy (1, 1920, 2) int16 output directly from fixed GPU buffer after sync."""
        self._out_buf.block_until_ready()
        cu = _ensure_cuda_ctx_on_thread()
        if cu is not None:
            rc = cu.cuMemcpyDtoH_v2(
                ctypes.c_void_p(self._host_out.ctypes.data),
                ctypes.c_uint64(self._out_buf.unsafe_buffer_pointer()),
                ctypes.c_size_t(self._host_out.nbytes),
            )
            if rc == 0:
                return self._host_out
        return np.asarray(self._out_buf)

    def step(
        self,
        gained_chunk: np.ndarray,
        style_tokens: list[int],
        role: Optional[str],
        *,
        temperature: float,
        top_k: int,
        cfg_musiccoca: float,
        cfg_audio: float,
        cfg_role: float,
        dad_alpha: float,
    ) -> Optional[np.ndarray]:
        """Run one fused single-graph 40 ms step -> returns (1920, 2) float32 accompaniment."""
        wav_in = np.ascontiguousarray(gained_chunk[np.newaxis], dtype=np.float32)

        if not self._enc_primed:
            self._enc_state = self._compiled_prime(self._ss_enc_params, wav_in, self._enc_state)
            self._enc_primed = True
            return None

        style_offset = int(MUSICCOCA.token_offset)
        for i in range(12):
            self._host_ci[i] = int(style_tokens[i]) + style_offset

        role_idx = -1 if (not role or role not in ROLE_NAMES) else ROLE_NAMES.index(role)
        self._host_ci[12] = role_idx + int(ROLE.token_offset)
        self._host_ci[13] = _discretize_cfg(
            cfg_musiccoca,
            CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4.step,
            CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4.codebook_size - 1,
            CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4.cfg_min,
        ) + int(CFG_CONDITIONING_A2A_MUSICCOCA_M1TO4.token_offset)
        self._host_ci[14] = _discretize_cfg(
            cfg_audio,
            CFG_CONDITIONING_A2A_AUDIO_0TO2.step,
            CFG_CONDITIONING_A2A_AUDIO_0TO2.codebook_size - 1,
            CFG_CONDITIONING_A2A_AUDIO_0TO2.cfg_min,
        ) + int(CFG_CONDITIONING_A2A_AUDIO_0TO2.token_offset)
        self._host_ci[15] = _discretize_cfg(
            cfg_role,
            CFG_CONDITIONING_A2A_ROLE_M1TO4.step,
            CFG_CONDITIONING_A2A_ROLE_M1TO4.codebook_size - 1,
            CFG_CONDITIONING_A2A_ROLE_M1TO4.cfg_min,
        ) + int(CFG_CONDITIONING_A2A_ROLE_M1TO4.token_offset)
        self._host_ci[16] = max(1, int(top_k))

        self._host_cf[0] = float(temperature)
        self._host_cf[1] = float(dad_alpha)

        if self._copy_inputs_in_place(wav_in, self._host_ci, self._host_cf):
            wav_arg, ci_arg, cf_arg = self._wav_buf, self._ctrl_i_buf, self._ctrl_f_buf
        else:
            import jax
            wav_arg = jax.device_put(wav_in, self._gpu)
            ci_arg = jax.device_put(self._host_ci, self._gpu)
            cf_arg = jax.device_put(self._host_cf, self._gpu)

        (
            self._wav_buf,
            self._ctrl_i_buf,
            self._ctrl_f_buf,
            self._out_buf,
            self._mrt_state,
            self._enc_state,
            self._dec_state,
        ) = self._compiled_step(
            self._df_params,
            self._ss_dec_params,
            self._ss_enc_params,
            wav_arg,
            ci_arg,
            cf_arg,
            self._out_buf,
            self._mrt_state,
            self._enc_state,
            self._dec_state,
        )
        raw = self._copy_output_to_host()
        if raw.dtype == np.int16:
            return raw[0].astype(np.float32) * (1.0 / 32768.0)
        return raw[0].astype(np.float32)

    def unload(self) -> None:
        self._loaded = False
        self._df_params = None
        self._ss_dec_params = None
        self._ss_enc_params = None
        self._mrt_state = None
        self._enc_state = None
        self._dec_state = None
        self._wav_buf = None
        self._ctrl_i_buf = None
        self._ctrl_f_buf = None
        self._out_buf = None
        self._compiled_prime = None
        self._compiled_step = None
        self._init_enc_state_fn = None
        self._init_dec_state_fn = None
        self._ss_mod = None
        self._model_name = ""
        gc.collect()
        try:
            import jax
            jax.clear_caches()
        except Exception:
            pass
