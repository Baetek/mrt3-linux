"""FastAPI + WebSocket host bridging Google's official React UIs & MRT3 A2A UI to Linux MLX CUDA."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import tempfile
import threading
from pathlib import Path
from typing import Optional

import mlx.core as mx
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response

from magenta_rt import paths

from .a2a_engine import LinuxMRT3A2AEngine
from .audio_io import (
    SAMPLE_RATE,
    list_audio_devices,
    resolve_preferred_input_device,
    resolve_preferred_output_device,
    set_pipewire_default_node,
)
from .mrt2_engine import LinuxMRT2RealtimeEngine, discover_local_mrt2_models
from .web_assets import A2A_UI_HTML, LAUNCHER_SHELL_HTML, make_webkit_bridge_shim

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_DIST_PATHS = {
    "mrt2": REPO_ROOT / "examples" / "mrt2" / "ui" / "dist" / "index.html",
    "jam": REPO_ROOT / "examples" / "jam" / "ui" / "dist" / "index.html",
    "collider": REPO_ROOT / "examples" / "collider" / "ui" / "dist" / "index.html",
}


class LinuxStudioState:
    """Shared controller holding the MRT2 and MRT3 engines + active WebSocket clients."""

    def __init__(
        self,
        initial_model: Optional[str] = "mrt2_base",
        preload_a2a: bool = False,
        output_device: Optional[int | str] = None,
        input_device: Optional[int | str] = None,
    ) -> None:
        self.mrt2 = LinuxMRT2RealtimeEngine(output_device=output_device)
        self.a2a = LinuxMRT3A2AEngine(input_device=input_device, output_device=output_device)
        self.mrt2_clients: dict[WebSocket, str] = {}  # ws -> app_name ('mrt2'|'jam'|'collider')
        self.a2a_clients: set[WebSocket] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._last_prompt_seq: Optional[int] = None
        self._saved_prompts: list[dict] = []
        self._prompt_surface: Optional[dict] = None
        self._jam_rocker_index: int = 0
        self._jam_prompt_history: list = []
        self._collider_palette_index: int = 0

        self._last_mrt2_model: str = initial_model or "mrt2_base"
        self._initial_model: Optional[str] = initial_model
        self._preload_a2a: bool = preload_a2a
        self._preload_started: bool = False

        # Mark A2A loading immediately so the UI renders a live spinner right away
        # while the server binds port 7860 without blocking startup.
        if preload_a2a:
            self.a2a._is_loading = True
            self.a2a._loading_message = f"Loading mrt3_base ({self.a2a.quant_mode.upper()})…"

        self.mrt2.set_prompt_completion_callback(self._on_prompt_completed)

    def start_background_preload(self) -> None:
        """Load/compile the initial model on a background thread so UI starts immediately."""
        if self._preload_started:
            return
        self._preload_started = True

        def _worker() -> None:
            # Single-model VRAM residency: keep only ONE 2.4B model loaded at a time so
            # it stays 100% inside dedicated RTX VRAM with zero PCIe spillover.
            if self._preload_a2a:
                self.a2a.load_model("mrt3_base")
            else:
                local_models = discover_local_mrt2_models()
                target = self._initial_model
                if target and target not in local_models and local_models:
                    target = "mrt2_base" if "mrt2_base" in local_models else local_models[0]
                if target and (target in local_models or Path(target).exists()):
                    self._last_mrt2_model = target
                    self.mrt2.load_model(target)
                elif local_models:
                    self._last_mrt2_model = local_models[0]
                    self.mrt2.load_model(local_models[0])

        threading.Thread(target=_worker, name="studio-preload", daemon=True).start()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def _on_prompt_completed(self, status: int) -> None:
        del status
        if self._loop is None:
            return
        seq = self._last_prompt_seq
        if seq is not None:
            asyncio.run_coroutine_threadsafe(
                self.broadcast_mrt2({"__event": "promptsApplied", "value": seq}),
                self._loop,
            )

    async def broadcast_mrt2(self, payload: dict) -> None:
        dead: list[WebSocket] = []
        text = json.dumps(payload)
        for ws in list(self.mrt2_clients.keys()):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.mrt2_clients.pop(ws, None)

    async def broadcast_a2a(self, payload: dict) -> None:
        dead: list[WebSocket] = []
        text = json.dumps(payload)
        for ws in list(self.a2a_clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.a2a_clients.discard(ws)

    def build_mrt2_initial_state(self, app_name: str) -> dict:
        local = discover_local_mrt2_models()
        params = self.mrt2.get_params_dict()
        state: dict = {
            "params": params,
            "isPlaying": self.mrt2.is_playing,
            "modelName": self.mrt2.model_name,
            "localModels": local,
            "remoteModels": ["mrt2_base", "mrt2_small"],
            "newModels": [],
            "downloadPath": str(paths.models_dir()),
            "resourcesMissing": self.mrt2.resources_missing,
            "midiSources": self.mrt2.midi.list_sources(),
            "computerKeyboardMidi": self.mrt2.midi.keyboard_midi_enabled,
            "activeNotes": self.mrt2.note_tracker.active_notes(),
            "bankStatus": self.mrt2.bank_status(),
            "metrics": self.mrt2.get_metrics(),
        }
        if self._saved_prompts:
            state["textPrompts"] = self._saved_prompts
        if self._prompt_surface:
            state["prompt_surface"] = self._prompt_surface
        if app_name == "jam":
            state["solomode"] = self.mrt2.solo_mode
            state["params"]["cfgnotesuser"] = self.mrt2.cfg_notes
            state["savedRockerIndex"] = self._jam_rocker_index
            if self._jam_prompt_history:
                state["savedPromptHistory"] = self._jam_prompt_history
        elif app_name == "collider":
            state["savedPaletteIndex"] = self._collider_palette_index
        return state

    def apply_app_defaults(self, app_name: str) -> None:
        """Apply per-app prompt transform & defaults when switching UI modes."""
        if app_name == "jam":
            def _jam_transform(text: str) -> str:
                clean = text.strip()
                if not clean:
                    return "silence"
                return f"SOLO {clean}" if self.mrt2.solo_mode else clean
            self.mrt2.set_prompt_transform(_jam_transform)
        else:
            self.mrt2.set_prompt_transform(lambda s: s)
            if app_name == "collider":
                self.mrt2.cfg_notes = 0.0
                self.mrt2.cfg_musiccoca = 5.0
                self.mrt2.player.ring.set_virtual_capacity(8192)

    async def handle_mrt2_message(self, ws: WebSocket, app_name: str, msg: dict) -> None:
        mtype = msg.get("type", "")

        if mtype == "uiReady":
            if self.a2a.is_playing:
                self.a2a.stop()
            self.apply_app_defaults(app_name)
            await ws.send_text(json.dumps(self.build_mrt2_initial_state(app_name)))
            return

        if mtype == "listLocalModels" or mtype == "listRemoteModels":
            await ws.send_text(json.dumps({
                "localModels": discover_local_mrt2_models(),
                "remoteModels": ["mrt2_base", "mrt2_small"],
                "newModels": [],
            }))
            return

        if mtype == "param":
            idx = int(msg.get("index", -1))
            val = float(msg.get("value", 0.0))
            self.mrt2.apply_param(idx, val)
            await self.broadcast_mrt2({"params": self.mrt2.get_params_dict()})
            return

        if mtype == "textPrompts":
            items = msg.get("value") or []
            self._saved_prompts = items
            texts = [str(p.get("text", "")) for p in items]
            weights = [float(p.get("weight", 0.0)) for p in items]
            seq = msg.get("seq")
            self._last_prompt_seq = int(seq) if isinstance(seq, (int, float)) else None
            self.mrt2.set_text_prompts(texts, weights)
            return

        if mtype == "kbdNote":
            note = int(msg.get("note", 60))
            on = bool(msg.get("on", False))
            if on:
                self.mrt2.set_note_on(note)
            else:
                self.mrt2.set_note_off(note)
            return

        if mtype == "togglePlay":
            if self.a2a.is_loaded:
                await asyncio.to_thread(self.a2a.unload)
            if not self.mrt2.is_loaded:
                await self.broadcast_mrt2({"modelName": f"Loading {self._last_mrt2_model}…"})
                await asyncio.to_thread(self.mrt2.load_model, self._last_mrt2_model)
                await self.broadcast_mrt2({"modelName": self.mrt2.model_name})
            val = msg.get("value")
            if val is None:
                playing = self.mrt2.toggle_play()
            else:
                self.mrt2.set_playing(bool(val))
                playing = self.mrt2.is_playing
            await self.broadcast_mrt2({"isPlaying": playing})
            return

        if mtype == "selectModel":
            name = str(msg.get("name", ""))
            if name:
                if self.a2a.is_loaded:
                    await asyncio.to_thread(self.a2a.unload)
                self._last_mrt2_model = name
                await self.broadcast_mrt2({"modelName": f"Loading {name}…"})
                ok = await asyncio.to_thread(self.mrt2.load_model, name)
                await self.broadcast_mrt2({
                    "modelName": self.mrt2.model_name if ok else f"Failed: {name}",
                    "params": self.mrt2.get_params_dict(),
                    "isPlaying": self.mrt2.is_playing,
                    "localModels": discover_local_mrt2_models(),
                })
            return

        if mtype == "downloadModel":
            name = str(msg.get("name", ""))
            if name:
                asyncio.create_task(self._download_model_async(name))
            return

        if mtype == "selectMidiSource":
            ep = int(msg.get("endpoint", 0))
            self.mrt2.midi.select_source(ep)
            await self.broadcast_mrt2({
                "midiSources": self.mrt2.midi.list_sources(),
                "computerKeyboardMidi": self.mrt2.midi.keyboard_midi_enabled,
            })
            return

        if mtype == "clearAudioPrompt":
            idx = int(msg.get("index", 0))
            self.mrt2.clear_audio_prompt(idx)
            if 0 <= idx < len(self._saved_prompts):
                self._saved_prompts[idx]["text"] = ""
                self._saved_prompts[idx]["isAudio"] = False
                await self.broadcast_mrt2({"textPrompts": self._saved_prompts})
            return

        if mtype == "resetModel":
            self.mrt2.trigger_reset()
            return

        if mtype == "resetToFactory":
            await asyncio.to_thread(self.mrt2.reset_to_factory)
            return

        if mtype == "silentPrefill":
            await asyncio.to_thread(self.mrt2.prefill_silence)
            await self.broadcast_mrt2({"prefillReady": True})
            return

        if mtype == "saveBank":
            idx = int(msg.get("index", 0))
            await asyncio.to_thread(self.mrt2.save_bank, idx)
            await self.broadcast_mrt2({"bankStatus": self.mrt2.bank_status()})
            return

        if mtype == "loadBank":
            idx = int(msg.get("index", 0))
            await asyncio.to_thread(self.mrt2.load_bank, idx)
            await self.broadcast_mrt2({"bankStatus": self.mrt2.bank_status()})
            return

        if mtype == "checkBanks":
            await ws.send_text(json.dumps({"bankStatus": self.mrt2.bank_status()}))
            return

        if mtype == "promptSurfaceState":
            self._prompt_surface = msg.get("value")
            return

        if mtype == "setSoloMode":
            self.mrt2.solo_mode = bool(msg.get("value", False))
            self.apply_app_defaults("jam")
            return

        if mtype == "saveRockerIndex":
            self._jam_rocker_index = int(msg.get("value", 0))
            return

        if mtype == "savePromptHistory":
            hist = msg.get("history")
            if isinstance(hist, list):
                self._jam_prompt_history = hist
            return

        if mtype == "savePaletteIndex":
            self._collider_palette_index = int(msg.get("value", 0))
            return

    async def _download_model_async(self, name: str) -> None:
        await self.broadcast_mrt2({
            "downloadProgress": {
                "status": "downloading",
                "percent": 15,
                "text": f"Downloading {name} from HuggingFace…",
                "modelName": name,
            }
        })
        try:
            from magenta_rt.cli.models_commands import _download
            dst = paths.models_dir() / name
            await asyncio.to_thread(_download, "hf", f"models/{name}", dst)
            await self.broadcast_mrt2({
                "localModels": discover_local_mrt2_models(),
                "downloadProgress": {
                    "status": "success",
                    "percent": 100,
                    "text": f"Downloaded {name}",
                    "modelName": name,
                },
            })
        except Exception as e:
            await self.broadcast_mrt2({
                "downloadProgress": {
                    "status": "error",
                    "percent": 0,
                    "text": f"Download failed: {e}",
                    "modelName": name,
                    "command": f"mrt models download {name}",
                }
            })

    async def handle_a2a_message(self, ws: WebSocket, msg: dict) -> None:
        mtype = msg.get("type", "")
        if mtype == "togglePlay":
            if not self.a2a.is_playing and self.mrt2.is_loaded:
                await asyncio.to_thread(self.mrt2.unload)
                await self.broadcast_mrt2({"isPlaying": False, "modelName": "Unloaded (A2A active)"})
            await asyncio.to_thread(self.a2a.toggle_play)
            await self.broadcast_a2a(self.a2a.get_state_dict())
            return
        if mtype == "reset":
            self.a2a.reset()
            return
        if mtype == "resetMixDefaults":
            self.a2a.reset_mix_defaults()
            await self.broadcast_a2a(self.a2a.get_state_dict())
            return
        if mtype == "setPrompt":
            self.a2a.set_prompt(str(msg.get("value", "")))
            return
        if mtype == "setRole":
            val = msg.get("value")
            self.a2a.role = str(val) if val else None
            return
        if mtype == "setInputMode":
            mode = str(msg.get("value", "live"))
            if mode in ("live", "file"):
                was_playing = self.a2a.is_playing
                if was_playing:
                    await asyncio.to_thread(self.a2a.stop)
                self.a2a.input_mode = mode
                if was_playing and (mode == "live" or self.a2a._file_audio is not None):
                    await asyncio.to_thread(self.a2a.start)
            return
        if mtype == "setInputChannelMode":
            mode = str(msg.get("value", "auto"))
            if mode in ("auto", "stereo", "mono_l", "mono_r", "mono_sum"):
                self.a2a.input_channel_mode = mode
            return
        if mtype == "setBufferMs":
            val = msg.get("value", 60.0)
            self.a2a.set_buffer_ms(float(val))
            return
        if mtype == "setUltraLowIo":
            val = bool(msg.get("value", False))
            await asyncio.to_thread(self.a2a.set_ultra_low_io, val)
            await self.broadcast_a2a(self.a2a.get_state_dict())
            return
        if mtype == "setBufferFrames":
            val = msg.get("value", 2)
            self.a2a.set_buffer_frames(int(val))
            return
        if mtype == "setQuantMode":
            mode = str(msg.get("value", "int8")).strip().lower()
            if mode in ("int4", "int8", "fp8", "bf16"):
                if self.mrt2.is_loaded:
                    await asyncio.to_thread(self.mrt2.unload)
                    await self.broadcast_mrt2({"isPlaying": False, "modelName": "Unloaded (A2A active)"})
                await asyncio.to_thread(self.a2a.set_quant_mode, mode)
                await self.broadcast_a2a(self.a2a.get_state_dict())
            return
        if mtype == "setDevices":
            in_dev = msg.get("inputDevice")
            out_dev = msg.get("outputDevice")
            devs = await asyncio.to_thread(list_audio_devices)
            if devs.get("backend") == "pipewire":
                if in_dev is not None:
                    await asyncio.to_thread(set_pipewire_default_node, int(in_dev))
                if out_dev is not None:
                    await asyncio.to_thread(set_pipewire_default_node, int(out_dev))
                # Re-bind PortAudio stream cleanly to PipeWire default if active
                await asyncio.to_thread(
                    self.a2a.set_devices,
                    resolve_preferred_input_device(),
                    resolve_preferred_output_device(),
                )
            else:
                await asyncio.to_thread(self.a2a.set_devices, in_dev, out_dev)
            return
        if mtype == "param":
            key = str(msg.get("key", ""))
            val = msg.get("value")
            if hasattr(self.a2a, key):
                if isinstance(getattr(self.a2a, key), bool):
                    setattr(self.a2a, key, bool(val))
                elif isinstance(getattr(self.a2a, key), int):
                    setattr(self.a2a, key, int(round(float(val))))
                else:
                    setattr(self.a2a, key, float(val))
            return


def _encode_wav_bytes(samples: np.ndarray) -> bytes:
    buf = io.BytesIO()
    if samples.shape[0] == 0:
        samples = np.zeros((SAMPLE_RATE // 10, 2), dtype=np.float32)
    sf.write(buf, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def create_app(
    initial_model: Optional[str] = "mrt2_base",
    preload_a2a: bool = False,
    output_device: Optional[int | str] = None,
    input_device: Optional[int | str] = None,
) -> FastAPI:
    app = FastAPI(title="Magenta RealTime Linux CUDA Studio")
    studio = LinuxStudioState(
        initial_model=initial_model,
        preload_a2a=preload_a2a,
        output_device=output_device,
        input_device=input_device,
    )
    app.state.studio = studio

    @app.on_event("startup")
    async def _on_startup() -> None:
        loop = asyncio.get_running_loop()
        studio.bind_loop(loop)
        app.state.metrics_task = asyncio.create_task(_metrics_loop(studio))
        studio.start_background_preload()

    @app.on_event("shutdown")
    async def _on_shutdown() -> None:
        task = getattr(app.state, "metrics_task", None)
        if task:
            task.cancel()
        studio.mrt2.shutdown()
        studio.a2a.shutdown()

    async def _metrics_loop(st: LinuxStudioState) -> None:
        tick = 0
        while True:
            await asyncio.sleep(0.05)  # 20 Hz UI updates (meters + MIDI notes + frame timing)
            tick += 1
            if st.mrt2_clients:
                m = st.mrt2.get_metrics()
                base_update = {
                    "activeNotes": m["activeNotes"],
                    "audioLevels": m["audioLevels"],
                    "audioLevel": max(m["leftLevel"], m["rightLevel"]),
                    "isPlaying": st.mrt2.is_playing,
                    "metrics": {
                        "frameMs": m["frameMs"],
                        "bufferAvail": m["bufferAvail"],
                        "bufferCap": m["bufferCap"],
                        "droppedFrames": m["droppedFrames"],
                        "textEncoderStatus": m["textEncoderStatus"],
                        "textEncoderStatusColors": m["textEncoderStatusColors"],
                        "quantizerStatusColor": m["quantizerStatusColor"],
                        "leftLevel": m["leftLevel"],
                        "rightLevel": m["rightLevel"],
                    },
                }
                if tick % 40 == 0:  # Refresh MIDI ports every ~2s
                    base_update["midiSources"] = st.mrt2.midi.list_sources()
                await st.broadcast_mrt2(base_update)

            if st.a2a_clients:
                await st.broadcast_a2a(st.a2a.get_state_dict())

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(LAUNCHER_SHELL_HTML)

    @app.get("/ui/{app_name}", response_class=HTMLResponse)
    async def serve_ui(app_name: str) -> HTMLResponse:
        if app_name == "a2a":
            return HTMLResponse(A2A_UI_HTML)
        if app_name not in UI_DIST_PATHS:
            return HTMLResponse(f"Unknown app: {app_name}", status_code=404)
        html_path = UI_DIST_PATHS[app_name]
        if not html_path.exists():
            return HTMLResponse(
                f"UI bundle not built at {html_path}. Run npm run build in examples/{app_name}/ui.",
                status_code=503,
            )
        html = html_path.read_text(encoding="utf-8")
        shim = make_webkit_bridge_shim(app_name)
        if "<head>" in html:
            html = html.replace("<head>", "<head>" + shim, 1)
        else:
            html = shim + html
        return HTMLResponse(html)

    @app.websocket("/ws/a2a")
    async def ws_a2a(ws: WebSocket) -> None:
        await ws.accept()
        studio.a2a_clients.add(ws)
        try:
            await ws.send_text(json.dumps(studio.a2a.get_state_dict()))
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                await studio.handle_a2a_message(ws, msg)
        except WebSocketDisconnect:
            pass
        finally:
            studio.a2a_clients.discard(ws)

    @app.websocket("/ws/{app_name}")
    async def ws_mrt2(ws: WebSocket, app_name: str) -> None:
        await ws.accept()
        studio.mrt2_clients[ws] = app_name
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                await studio.handle_mrt2_message(ws, app_name, msg)
        except WebSocketDisconnect:
            pass
        finally:
            studio.mrt2_clients.pop(ws, None)

    @app.get("/api/status")
    async def api_status() -> JSONResponse:
        return JSONResponse({
            "device": str(mx.default_device()),
            "cuda": bool(mx.cuda.is_available()),
            "mrt2Model": studio.mrt2.model_name,
            "mrt2Playing": studio.mrt2.is_playing,
            "mrt2FrameMs": round(studio.mrt2._frame_ms, 2),
            "a2aModel": studio.a2a.model_name,
            "a2aLoading": studio.a2a._is_loading,
            "a2aLoadingMessage": studio.a2a._loading_message,
            "a2aPlaying": studio.a2a.is_playing,
            "a2aFrameMs": round(studio.a2a._frame_ms, 2),
        })

    @app.get("/api/audio-devices")
    async def api_audio_devices() -> JSONResponse:
        devs = await asyncio.to_thread(list_audio_devices)
        if devs.get("backend") != "pipewire":
            devs["selectedOutput"] = studio.mrt2.player.device
            devs["selectedInput"] = studio.a2a._input_device
        return JSONResponse(devs)

    @app.post("/api/audio-output")
    async def api_set_audio_output(body: dict) -> JSONResponse:
        dev = body.get("device")
        devs = await asyncio.to_thread(list_audio_devices)
        if devs.get("backend") == "pipewire" and dev is not None:
            ok = await asyncio.to_thread(set_pipewire_default_node, int(dev))
            pw_out = resolve_preferred_output_device()
            await asyncio.to_thread(studio.mrt2.player.set_device, pw_out)
            await asyncio.to_thread(studio.a2a.set_devices, None, pw_out)
            return JSONResponse({"ok": ok, "device": dev, "backend": "pipewire"})
        await asyncio.to_thread(studio.mrt2.player.set_device, dev)
        await asyncio.to_thread(studio.a2a.set_devices, None, dev)
        return JSONResponse({"ok": True, "device": dev, "backend": "portaudio"})

    @app.post("/api/mrt2/audio-prompt/{slot}")
    async def api_mrt2_audio_prompt(slot: int, file: UploadFile = File(...)) -> JSONResponse:
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        data = await file.read()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(data)
            tmp_path = Path(tf.name)
        try:
            ok = await asyncio.to_thread(
                studio.mrt2.set_audio_prompt_file, slot, tmp_path, file.filename or "audio"
            )
            if ok:
                while len(studio._saved_prompts) <= slot:
                    studio._saved_prompts.append({"text": "", "weight": 1.0, "isAudio": False})
                studio._saved_prompts[slot] = {
                    "text": file.filename or "audio",
                    "weight": studio._saved_prompts[slot].get("weight", 1.0) or 1.0,
                    "isAudio": True,
                }
                await studio.broadcast_mrt2({"textPrompts": studio._saved_prompts})
            return JSONResponse({"ok": ok})
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/api/mrt2/audio-prefill")
    async def api_mrt2_audio_prefill(file: UploadFile = File(...)) -> JSONResponse:
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        data = await file.read()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(data)
            tmp_path = Path(tf.name)
        try:
            ok = await asyncio.to_thread(studio.mrt2.prefill_audio_file, tmp_path)
            if ok:
                await studio.broadcast_mrt2({"audioPrefillStatus": "Success", "prefillReady": True})
            return JSONResponse({"ok": ok})
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/api/a2a/input-file")
    async def api_a2a_input_file(file: UploadFile = File(...)) -> JSONResponse:
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        data = await file.read()
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(data)
            tmp_path = Path(tf.name)
        try:
            ok = await asyncio.to_thread(
                studio.a2a.load_input_file, tmp_path, file.filename or "input.wav"
            )
            await studio.broadcast_a2a(studio.a2a.get_state_dict())
            return JSONResponse({"ok": ok})
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/api/mrt2/record/start")
    async def api_mrt2_rec_start() -> JSONResponse:
        studio.mrt2.player.start_recording()
        return JSONResponse({"ok": True})

    @app.post("/api/mrt2/record/stop")
    async def api_mrt2_rec_stop() -> JSONResponse:
        studio.mrt2.player.stop_recording()
        return JSONResponse({"ok": True, "seconds": studio.mrt2.player.recorded_seconds()})

    @app.get("/api/mrt2/recording.wav")
    async def api_mrt2_rec_wav() -> Response:
        wav = _encode_wav_bytes(studio.mrt2.player.get_recorded_audio())
        return Response(
            content=wav,
            media_type="audio/wav",
            headers={"Content-Disposition": 'attachment; filename="magenta_mrt2_live.wav"'},
        )

    @app.post("/api/a2a/record/start")
    async def api_a2a_rec_start() -> JSONResponse:
        studio.a2a.start_recording()
        return JSONResponse({"ok": True})

    @app.post("/api/a2a/record/stop")
    async def api_a2a_rec_stop() -> JSONResponse:
        studio.a2a.stop_recording()
        return JSONResponse({"ok": True})

    @app.get("/api/a2a/recording.wav")
    async def api_a2a_rec_wav(stem: str = "mix") -> Response:
        wav = _encode_wav_bytes(studio.a2a.get_recorded_audio(stem=stem))
        return Response(
            content=wav,
            media_type="audio/wav",
            headers={"Content-Disposition": f'attachment; filename="magenta_mrt3_{stem}.wav"'},
        )

    return app
