"""Linux ALSA/PipeWire hardware MIDI input manager and note-onset latch tracker.

1:1 port of `core/src/midi_note_tracker.cpp` plus `python-rtmidi` input handling.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)

NOTE_IDLE = 0
NOTE_ONSET = 1
NOTE_SUSTAIN = 2
NOTE_ONSET_RELEASED = 3

NUM_STANDARD_MIDI_NOTES = 128
NUM_DRUM_TRIGGERS = 4
TOTAL_PITCHES = NUM_STANDARD_MIDI_NOTES + NUM_DRUM_TRIGGERS


class MidiNoteTracker:
    """Thread-safe latch state machine so brief taps between 40 ms frames are never lost."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states = [NOTE_IDLE] * TOTAL_PITCHES
        self._held = [False] * NUM_STANDARD_MIDI_NOTES

    def note_on(self, pitch: int) -> None:
        if 0 <= pitch < TOTAL_PITCHES:
            with self._lock:
                self._states[pitch] = NOTE_ONSET
                if pitch < NUM_STANDARD_MIDI_NOTES:
                    self._held[pitch] = True

    def note_off(self, pitch: int) -> None:
        if 0 <= pitch < TOTAL_PITCHES:
            with self._lock:
                st = self._states[pitch]
                if st == NOTE_ONSET:
                    self._states[pitch] = NOTE_ONSET_RELEASED
                elif st == NOTE_SUSTAIN:
                    self._states[pitch] = NOTE_IDLE
                if pitch < NUM_STANDARD_MIDI_NOTES:
                    self._held[pitch] = False

    def clear_all(self) -> None:
        with self._lock:
            self._states = [NOTE_IDLE] * TOTAL_PITCHES
            self._held = [False] * NUM_STANDARD_MIDI_NOTES

    def active_notes(self) -> list[int]:
        with self._lock:
            return [i for i, h in enumerate(self._held) if h]

    def active_note_count(self) -> int:
        with self._lock:
            return sum(1 for h in self._held if h)

    def evaluate_and_update_all(self) -> list[int]:
        """Advance state machine once per inference frame for all 128 pitches."""
        with self._lock:
            observed = self._states[:NUM_STANDARD_MIDI_NOTES]
            for p in range(NUM_STANDARD_MIDI_NOTES):
                st = self._states[p]
                if st == NOTE_ONSET:
                    self._states[p] = NOTE_SUSTAIN
                elif st == NOTE_ONSET_RELEASED:
                    self._states[p] = NOTE_IDLE
            return observed


class LinuxMidiManager:
    """Enumerates ALSA/PipeWire MIDI inputs via python-rtmidi and routes Note On/Off."""

    def __init__(
        self,
        on_note_on: Callable[[int], None],
        on_note_off: Callable[[int], None],
    ) -> None:
        self._on_note_on = on_note_on
        self._on_note_off = on_note_off
        self._lock = threading.Lock()
        self._midi_in = None
        self._selected_endpoint: int = 0  # 0 = Computer Keyboard
        self._connected_port_name: Optional[str] = None
        self._rtmidi_available = False
        try:
            import rtmidi  # type: ignore
            self._rtmidi = rtmidi
            self._rtmidi_available = True
        except Exception as e:
            self._rtmidi = None
            logger.warning("python-rtmidi unavailable (%s); using computer keyboard MIDI only.", e)

    @property
    def keyboard_midi_enabled(self) -> bool:
        return self._selected_endpoint == 0

    def list_sources(self) -> list[dict]:
        """Return MIDI sources formatted for the official MidiSelector component."""
        if not self._rtmidi_available:
            return []
        try:
            probe = self._rtmidi.MidiIn()
            ports = probe.get_ports()
            probe.delete()
        except Exception as e:
            logger.debug("Failed to probe MIDI ports: %s", e)
            return []

        sources: list[dict] = []
        for idx, name in enumerate(ports):
            endpoint = idx + 1  # endpoint 0 is reserved for Computer Keyboard
            sources.append({
                "name": name,
                "endpoint": endpoint,
                "connected": (self._selected_endpoint == endpoint and self._connected_port_name == name),
            })
        return sources

    def select_source(self, endpoint: int) -> None:
        with self._lock:
            self._close_locked()
            self._selected_endpoint = int(endpoint)
            if endpoint <= 0 or not self._rtmidi_available:
                self._selected_endpoint = 0
                return
            try:
                mi = self._rtmidi.MidiIn()
                ports = mi.get_ports()
                port_idx = endpoint - 1
                if 0 <= port_idx < len(ports):
                    mi.open_port(port_idx)
                    mi.set_callback(self._midi_callback)
                    self._midi_in = mi
                    self._connected_port_name = ports[port_idx]
                    logger.info("Connected MIDI input: %s", self._connected_port_name)
                else:
                    mi.delete()
                    self._selected_endpoint = 0
            except Exception as e:
                logger.warning("Could not open MIDI port %d: %s", endpoint, e)
                self._selected_endpoint = 0

    def _midi_callback(self, event, data=None) -> None:
        del data
        msg, _delta = event
        if not msg:
            return
        status = msg[0] & 0xF0
        if len(msg) >= 3:
            note = int(msg[1]) & 0x7F
            vel = int(msg[2]) & 0x7F
            if status == 0x90 and vel > 0:
                self._on_note_on(note)
            elif status == 0x80 or (status == 0x90 and vel == 0):
                self._on_note_off(note)

    def _close_locked(self) -> None:
        if self._midi_in is not None:
            try:
                self._midi_in.close_port()
                self._midi_in.delete()
            except Exception:
                pass
            self._midi_in = None
        self._connected_port_name = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()
