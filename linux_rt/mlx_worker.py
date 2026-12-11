"""Dedicated single-thread MLX CUDA actor + Linux hybrid-CPU scheduling helpers.

MLX binds its default CUDA stream to the OS thread that creates/evaluates arrays.
Routing all MLX operations (model loading, warmup, state I/O, prefill, and live
frame generation) through a single persistent worker thread guarantees:
  1. Zero cross-thread stream errors (`There is no Stream(gpu, N) in current thread`).
  2. Zero custom CUDA stream teardown crashes on process exit.
  3. Automatic serialization of GPU work across MRT2 and MRT3 engines.
  4. Pinning MLX CUDA dispatch to Performance cores (P-cores) on hybrid Intel/AMD
     Linux CPUs so E-core scheduling or thermal throttling cannot stall 40 ms frames.
"""

from __future__ import annotations

import atexit
import glob
import logging
import os
import queue
import re
import threading
from typing import Any, Callable, TypeVar

T = TypeVar("T")
logger = logging.getLogger(__name__)

_PCORES: set[int] | None = None
_ECORES: set[int] | None = None
_TFLITE_PATCHED = False


def detect_hybrid_cpu_sets() -> tuple[set[int], set[int]]:
    """Detect Performance vs Efficiency CPU core IDs via sysfs max frequency."""
    global _PCORES, _ECORES
    if _PCORES is not None and _ECORES is not None:
        return _PCORES, _ECORES
    freqs: dict[int, int] = {}
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq"):
        m = re.search(r"/cpu(\d+)/", p)
        if not m:
            continue
        try:
            freqs[int(m.group(1))] = int(open(p, "r", encoding="utf-8").read().strip())
        except Exception:
            pass
    if freqs:
        max_f = max(freqs.values())
        pcores = {c for c, f in freqs.items() if f >= 0.9 * max_f}
        ecores = {c for c, f in freqs.items() if f < 0.9 * max_f}
    else:
        pcores, ecores = set(), set()
    _PCORES, _ECORES = pcores, ecores
    return pcores, ecores


def pin_current_thread_to_pcores() -> None:
    """Pin the calling OS thread to P-cores if running on a hybrid Linux CPU."""
    pcores, ecores = detect_hybrid_cpu_sets()
    if pcores and ecores and hasattr(os, "sched_setaffinity"):
        try:
            tid = threading.get_native_id()
            os.sched_setaffinity(tid, pcores)
            logger.info("Pinned thread %s (tid=%d) to %d P-cores", threading.current_thread().name, tid, len(pcores))
        except Exception as e:
            logger.debug("Could not pin thread to P-cores: %s", e)


def pin_current_thread_to_ecores() -> None:
    """Pin background CPU work (e.g. MusicCoCa TFLite) to E-cores when available."""
    _pcores, ecores = detect_hybrid_cpu_sets()
    if ecores and hasattr(os, "sched_setaffinity"):
        try:
            tid = threading.get_native_id()
            os.sched_setaffinity(tid, ecores)
        except Exception:
            pass


def configure_low_impact_musiccoca(num_threads: int = 2) -> None:
    """Limit MusicCoCa TFLite XNNPACK threads so live prompt updates never spike frame time."""
    global _TFLITE_PATCHED
    if _TFLITE_PATCHED:
        return
    try:
        from ai_edge_litert.interpreter import Interpreter
        from magenta_rt import musiccoca

        def _bounded_make_interpreter(model_path: str):
            interp = Interpreter(model_path=model_path, num_threads=num_threads)
            interp.allocate_tensors()
            return interp

        musiccoca._make_interpreter = _bounded_make_interpreter
        _TFLITE_PATCHED = True
        logger.info("Configured MusicCoCa TFLite XNNPACK with num_threads=%d", num_threads)
    except Exception as e:
        logger.debug("Could not configure bounded MusicCoCa TFLite threads: %s", e)


class MlxGpuActor:
    """Runs all MLX CUDA operations on a single dedicated P-core-pinned OS thread."""

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue()
        self._stopped = False
        self._thread = threading.Thread(
            target=self._loop, name="mlx-cuda-actor", daemon=True
        )
        self._thread.start()
        atexit.register(self.shutdown)

    def _loop(self) -> None:
        pin_current_thread_to_pcores()
        while True:
            item = self._queue.get()
            if item is None:
                break
            fn, done_ev, box = item
            try:
                box["result"] = fn()
            except BaseException as exc:
                box["error"] = exc
            finally:
                done_ev.set()

    def call(self, fn: Callable[[], T]) -> T:
        if threading.current_thread() is self._thread:
            return fn()
        if self._stopped:
            raise RuntimeError("MlxGpuActor has been shut down")
        done_ev = threading.Event()
        box: dict[str, Any] = {}
        self._queue.put((fn, done_ev, box))
        done_ev.wait()
        if "error" in box:
            raise box["error"]
        return box["result"]

    def shutdown(self) -> None:
        if not self._stopped:
            self._stopped = True
            self._queue.put(None)
            if self._thread.is_alive() and threading.current_thread() is not self._thread:
                self._thread.join(timeout=2.0)


_GLOBAL_ACTOR: MlxGpuActor | None = None
_ACTOR_LOCK = threading.Lock()


def get_gpu_actor() -> MlxGpuActor:
    global _GLOBAL_ACTOR
    with _ACTOR_LOCK:
        if _GLOBAL_ACTOR is None or _GLOBAL_ACTOR._stopped:
            _GLOBAL_ACTOR = MlxGpuActor()
        return _GLOBAL_ACTOR
