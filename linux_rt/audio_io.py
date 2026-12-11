"""Low-latency PipeWire/ALSA audio I/O, lock-free-style ring buffer, envelopes, and metering.

Mirrors the audio-thread semantics of `core/include/magentart/ring_buffer.h` and
`core/src/realtime_runner.cpp` for Python/sounddevice on Linux.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import threading
import time
from typing import Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

SAMPLE_RATE = 48_000
FRAME_SAMPLES = 1920  # 40 ms @ 48 kHz
RING_CAPACITY = 16_384  # Physical stereo capacity (~341 ms)


class StereoRingBuffer:
    """Thread-safe stereo float32 ring buffer with configurable virtual capacity."""

    def __init__(self, capacity: int = RING_CAPACITY, virtual_capacity: int = 2048):
        self._capacity = capacity
        self._virtual_capacity = min(max(FRAME_SAMPLES, virtual_capacity), capacity)
        self._buf = np.zeros((capacity, 2), dtype=np.float32)
        self._read_pos = 0
        self._write_pos = 0
        self._available = 0
        self._lock = threading.Lock()

    @property
    def virtual_capacity(self) -> int:
        return self._virtual_capacity

    def set_virtual_capacity(self, cap: int) -> None:
        with self._lock:
            self._virtual_capacity = min(max(FRAME_SAMPLES, int(cap)), self._capacity)

    def available(self) -> int:
        with self._lock:
            return self._available

    def free_space(self) -> int:
        with self._lock:
            return max(0, self._virtual_capacity - self._available)

    def reset(self) -> None:
        with self._lock:
            self._read_pos = 0
            self._write_pos = 0
            self._available = 0

    def drain(self) -> None:
        with self._lock:
            self._read_pos = self._write_pos
            self._available = 0

    def trim_to(self, max_samples: int) -> int:
        """Discard oldest buffered samples above `max_samples` to shrink latency immediately."""
        keep = max(0, int(max_samples))
        with self._lock:
            excess = self._available - keep
            if excess <= 0:
                return 0
            self._read_pos = (self._read_pos + excess) % self._capacity
            self._available -= excess
            return excess

    def write(self, frames: np.ndarray) -> bool:
        """Write shape (N, 2) float32 audio frames into the ring buffer."""
        n = frames.shape[0]
        if n == 0:
            return True
        with self._lock:
            if n > self._capacity - self._available:
                return False
            end = self._write_pos + n
            if end <= self._capacity:
                self._buf[self._write_pos:end] = frames
            else:
                first = self._capacity - self._write_pos
                self._buf[self._write_pos:] = frames[:first]
                self._buf[: n - first] = frames[first:]
            self._write_pos = end % self._capacity
            self._available += n
            return True

    def read(self, out: np.ndarray) -> bool:
        """Read `len(out)` stereo frames into `out`. Zero-pads on underrun and returns False."""
        n = out.shape[0]
        with self._lock:
            if self._available < n:
                avail = self._available
                if avail > 0:
                    self._copy_out_locked(out[:avail], avail)
                out[avail:] = 0.0
                return False
            self._copy_out_locked(out, n)
            return True

    def _copy_out_locked(self, dest: np.ndarray, n: int) -> None:
        end = self._read_pos + n
        if end <= self._capacity:
            dest[:] = self._buf[self._read_pos:end]
        else:
            first = self._capacity - self._read_pos
            dest[:first] = self._buf[self._read_pos:]
            dest[first:] = self._buf[: n - first]
        self._read_pos = end % self._capacity
        self._available -= n


class AudioOutputPlayer:
    """Real-time 48 kHz stereo output stream backed by a ring buffer.

    Applies click-free gain smoothing, reset fade-in, MIDI gate envelope, peak metering,
    and optional audio recording.
    """

    def __init__(self, device: Optional[int | str] = None, virtual_capacity: int = 4096):
        self.ring = StereoRingBuffer(RING_CAPACITY, virtual_capacity=virtual_capacity)
        self._device = device
        self._stream: Optional[sd.OutputStream] = None
        self._lock = threading.Lock()

        # Audio-thread parameters
        self.volume_db: float = 0.0
        self.mute: bool = False
        self.bypass: bool = False
        self.midi_gate_enabled: bool = False
        self.active_note_count: int = 0

        # Envelopes & gain smoothing
        self._smoothed_gain: float = 1.0
        self._gain_alpha: float = 1.0 - math.exp(-1.0 / (0.01 * SAMPLE_RATE))  # 10 ms
        self._reset_env: float = 1.0
        self._reset_attack_alpha: float = 1.0 - math.exp(-4.60517 / 1920.0)
        self._midi_env: float = 0.0
        self._midi_attack_alpha: float = 1.0 - math.exp(-4.60517 / 1920.0)
        self._midi_release_alpha: float = 1.0 - math.exp(-4.60517 / 48000.0)

        # Metering & stats
        self._peak_l: float = 0.0
        self._peak_r: float = 0.0
        self._peak_lock = threading.Lock()
        self.dropped_frames: int = 0
        self._is_open: bool = False

        # Recording buffer (chunk list, up to 10 min @ 48 kHz)
        self._recording = False
        self._rec_lock = threading.Lock()
        self._rec_chunks: list[np.ndarray] = []
        self._rec_samples: int = 0
        self._rec_max_samples: int = 10 * 60 * SAMPLE_RATE

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def device(self) -> Optional[int | str]:
        return self._device

    def trigger_reset_fade(self) -> None:
        self._reset_env = 0.0

    def reset_dropped_frames(self) -> None:
        self.dropped_frames = 0

    def read_and_reset_peaks(self) -> tuple[float, float]:
        with self._peak_lock:
            p_l, p_r = self._peak_l, self._peak_r
            self._peak_l = 0.0
            self._peak_r = 0.0
            return p_l, p_r

    def start_recording(self) -> None:
        with self._rec_lock:
            self._rec_chunks = []
            self._rec_samples = 0
            self._recording = True

    def stop_recording(self) -> None:
        with self._rec_lock:
            self._recording = False

    def is_recording(self) -> bool:
        return self._recording

    def recorded_seconds(self) -> float:
        return self._rec_samples / float(SAMPLE_RATE)

    def get_recorded_audio(self) -> np.ndarray:
        with self._rec_lock:
            if not self._rec_chunks:
                return np.zeros((0, 2), dtype=np.float32)
            return np.concatenate(self._rec_chunks, axis=0)

    def start(self, device: Optional[int | str] = None) -> None:
        with self._lock:
            if device is not None:
                self._device = device
            if self._stream is not None:
                return
            out_dev = self._device
            if out_dev is None:
                out_dev = resolve_preferred_output_device()
            self._device = out_dev
            out_ch = 2
            try:
                info = sd.query_devices(out_dev, kind="output")
                out_ch = min(2, int(info["max_output_channels"]))
            except Exception:
                out_ch = 2
            self._out_channels = max(1, out_ch)
            self._stream = sd.OutputStream(
                samplerate=SAMPLE_RATE,
                blocksize=480,  # 10 ms = exact FRAME_SAMPLES / 4
                channels=self._out_channels,
                dtype="float32",
                device=out_dev,
                latency=0.02,
                callback=self._audio_callback,
            )
            self._stream.start()
            self._is_open = True
            logger.info(
                "Started audio output stream on device=%r (%d ch, %d Hz)",
                out_dev,
                self._out_channels,
                SAMPLE_RATE,
            )

    def stop(self) -> None:
        with self._lock:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception as e:
                    logger.warning("Error closing audio stream: %s", e)
                self._stream = None
            self._is_open = False

    def set_device(self, device: Optional[int | str]) -> None:
        was_open = self._is_open
        self.stop()
        self._device = device
        if was_open:
            self.start(device)

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        del time_info, status
        if self.bypass:
            outdata.fill(0.0)
            return

        stereo = np.empty((frames, 2), dtype=np.float32)
        ok = self.ring.read(stereo)
        if not ok:
            self.dropped_frames += 1

        target_gain = 0.0 if self.mute else (10.0 ** (self.volume_db / 20.0))

        # Vectorized block-level envelope approximation for tiny blocks (usually 256-1024 samples)
        # while staying completely click-free.
        g0 = self._smoothed_gain
        g1 = g0 + (target_gain - g0) * (1.0 - (1.0 - self._gain_alpha) ** frames)
        self._smoothed_gain = g1

        r0 = self._reset_env
        r1 = r0 + (1.0 - r0) * (1.0 - (1.0 - self._reset_attack_alpha) ** frames)
        self._reset_env = r1

        if self.midi_gate_enabled:
            midi_target = 1.0 if self.active_note_count > 0 else 0.0
            m0 = self._midi_env
            alpha = self._midi_attack_alpha if midi_target > m0 else self._midi_release_alpha
            m1 = m0 + (midi_target - m0) * (1.0 - (1.0 - alpha) ** frames)
            self._midi_env = m1
            env0, env1 = g0 * r0 * m0, g1 * r1 * m1
        else:
            env0, env1 = g0 * r0, g1 * r1

        if abs(env1 - env0) < 1e-5:
            if env1 != 1.0:
                stereo *= env1
        else:
            ramp = np.linspace(env0, env1, frames, dtype=np.float32)[:, None]
            stereo *= ramp

        np.clip(stereo, -1.0, 1.0, out=stereo)

        # Peak levels
        p_l = float(np.max(np.abs(stereo[:, 0]))) if frames else 0.0
        p_r = float(np.max(np.abs(stereo[:, 1]))) if frames else 0.0
        with self._peak_lock:
            if p_l > self._peak_l:
                self._peak_l = p_l
            if p_r > self._peak_r:
                self._peak_r = p_r

        # Recording
        if self._recording:
            with self._rec_lock:
                if self._recording and self._rec_samples + frames <= self._rec_max_samples:
                    self._rec_chunks.append(stereo.copy())
                    self._rec_samples += frames

        if self._out_channels == 2:
            outdata[:] = stereo
        else:
            outdata[:, 0] = 0.5 * (stereo[:, 0] + stereo[:, 1])


_PW_CACHE_LOCK = threading.Lock()
_PW_CACHE_DATA: Optional[dict] = None
_PW_CACHE_TS: float = 0.0


def invalidate_pipewire_cache() -> None:
    global _PW_CACHE_TS
    with _PW_CACHE_LOCK:
        _PW_CACHE_TS = 0.0


def _list_pipewire_devices() -> Optional[dict]:
    """Query live PipeWire sinks and sources (including Bluetooth) via pw-dump (short TTL cache)."""
    global _PW_CACHE_DATA, _PW_CACHE_TS
    if not shutil.which("pw-dump"):
        return None
    now = time.monotonic()
    with _PW_CACHE_LOCK:
        if _PW_CACHE_DATA is not None and (now - _PW_CACHE_TS) < 2.0:
            return _PW_CACHE_DATA
    try:
        raw = subprocess.check_output(["pw-dump"], text=True, timeout=2.0, stderr=subprocess.DEVNULL)
        objs = json.loads(raw)
    except Exception:
        return None

    default_sink_name = ""
    default_source_name = ""
    for obj in objs:
        if obj.get("type") == "PipeWire:Interface:Metadata":
            props = obj.get("props", {})
            if props.get("metadata.name") == "default":
                for item in obj.get("metadata", []):
                    key = item.get("key")
                    val = item.get("value")
                    if isinstance(val, dict):
                        name = val.get("name", "")
                        if key == "default.audio.sink":
                            default_sink_name = name
                        elif key == "default.audio.source":
                            default_source_name = name

    inputs: list[dict] = []
    outputs: list[dict] = []
    selected_in: Optional[int] = None
    selected_out: Optional[int] = None

    for obj in objs:
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        props = obj.get("info", {}).get("props", {})
        media_class = props.get("media.class", "")
        if media_class not in ("Audio/Sink", "Audio/Source"):
            continue
        node_id = int(obj["id"])
        node_name = str(props.get("node.name", ""))
        desc = str(props.get("node.description") or props.get("node.nick") or node_name)
        is_bt = "bluez" in node_name.lower() or "bluetooth" in str(props.get("device.api", "")).lower()
        label = f"{desc} [Bluetooth]" if is_bt and "bluetooth" not in desc.lower() else desc
        entry = {
            "id": node_id,
            "name": label,
            "nodeName": node_name,
            "channels": 2,
            "sample_rate": float(SAMPLE_RATE),
            "backend": "pipewire",
            "default": False,
        }
        if media_class == "Audio/Sink":
            if node_name and node_name == default_sink_name:
                entry["default"] = True
                selected_out = node_id
            outputs.append(entry)
        else:
            if node_name and node_name == default_source_name:
                entry["default"] = True
                selected_in = node_id
            inputs.append(entry)

    if not outputs and not inputs:
        return None

    # Sort defaults first, then alphabetical
    outputs.sort(key=lambda d: (not d["default"], d["name"].lower()))
    inputs.sort(key=lambda d: (not d["default"], d["name"].lower()))
    result = {
        "backend": "pipewire",
        "inputs": inputs,
        "outputs": outputs,
        "selectedInput": selected_in if selected_in is not None else (inputs[0]["id"] if inputs else None),
        "selectedOutput": selected_out if selected_out is not None else (outputs[0]["id"] if outputs else None),
    }
    with _PW_CACHE_LOCK:
        _PW_CACHE_DATA = result
        _PW_CACHE_TS = time.monotonic()
    return result


def set_pipewire_default_node(node_id: int) -> bool:
    """Switch PipeWire's default audio sink or source live via wpctl."""
    if not shutil.which("wpctl"):
        return False
    try:
        subprocess.run(
            ["wpctl", "set-default", str(int(node_id))],
            check=True,
            timeout=2.0,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        invalidate_pipewire_cache()
        logger.info("Set PipeWire default audio node -> %d", node_id)
        return True
    except Exception as e:
        logger.warning("wpctl set-default %d failed: %s", node_id, e)
        return False


def list_audio_devices() -> dict:
    """Return live Linux input and output audio devices (PipeWire first, PortAudio fallback)."""
    pw = _list_pipewire_devices()
    if pw is not None:
        return pw

    devices = sd.query_devices()
    default_in, default_out = sd.default.device
    inputs: list[dict] = []
    outputs: list[dict] = []
    for idx, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            inputs.append({
                "id": idx,
                "name": d["name"],
                "channels": int(d["max_input_channels"]),
                "sample_rate": float(d["default_samplerate"]),
                "backend": "portaudio",
                "default": idx == default_in,
            })
        if d["max_output_channels"] > 0:
            outputs.append({
                "id": idx,
                "name": d["name"],
                "channels": int(d["max_output_channels"]),
                "sample_rate": float(d["default_samplerate"]),
                "backend": "portaudio",
                "default": idx == default_out,
            })
    return {
        "backend": "portaudio",
        "inputs": inputs,
        "outputs": outputs,
        "selectedInput": int(default_in) if default_in is not None and default_in >= 0 else None,
        "selectedOutput": int(default_out) if default_out is not None and default_out >= 0 else None,
    }


def resolve_preferred_output_device() -> Optional[int]:
    """Prefer PipeWire/default on Linux so audio routes cleanly through the desktop mixer."""
    try:
        devices = sd.query_devices()
        for name_pref in ("pipewire", "default", "pulse"):
            for idx, d in enumerate(devices):
                if d["name"].lower() == name_pref and d["max_output_channels"] >= 2:
                    return idx
        default_out = sd.default.device[1]
        if default_out is not None and default_out >= 0:
            return int(default_out)
    except Exception:
        pass
    return None


def resolve_preferred_input_device() -> Optional[int]:
    """Prefer PipeWire/default input device on Linux."""
    try:
        devices = sd.query_devices()
        for name_pref in ("pipewire", "default", "pulse"):
            for idx, d in enumerate(devices):
                if d["name"].lower() == name_pref and d["max_input_channels"] >= 1:
                    return idx
        default_in = sd.default.device[0]
        if default_in is not None and default_in >= 0:
            return int(default_in)
    except Exception:
        pass
    return None
