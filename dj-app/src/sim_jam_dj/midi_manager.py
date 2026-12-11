"""CoreMIDI input port manager with live port discovery, selection, and state-preserving reconnection."""

from __future__ import annotations

import threading
import time
from typing import Any

import rtmidi

from .config import DEFAULT_MIDI_PORT_NAME
from .engine import DJEngine


class CoreMidiManager:
    """Manages CoreMIDI input port enumeration, selection, and auto-reconnection."""

    def __init__(
        self,
        engine: DJEngine,
        initial_port_name: str | None = DEFAULT_MIDI_PORT_NAME,
        poll_interval_sec: float = 0.25,
    ) -> None:
        self.engine = engine
        self.poll_interval_sec = poll_interval_sec
        self._lock = threading.RLock()
        self._probe = rtmidi.MidiIn()
        self._midi_in: rtmidi.MidiIn | None = None
        self._selected_port_name: str | None = initial_port_name
        self._selected_port_index: int | None = None
        self._connected: bool = False
        self._had_connected_once: bool = False
        self._reconnect_count: int = 0
        self._status: str = "no_port_selected" if initial_port_name is None else "waiting_reconnect"
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def list_ports(self) -> list[dict[str, Any]]:
        try:
            ports = self._probe.get_ports()
            return [
                {"index": i, "name": str(name)}
                for i, name in enumerate(ports)
                if name is not None and str(name).strip()
            ]
        except Exception:
            return []

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._try_connect_locked(emit_event=True)
            t = threading.Thread(target=self._monitor_loop, name="coremidi-monitor", daemon=True)
            self._thread = t
            t.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            self._close_current_locked()
            try:
                self._probe.delete()
            except Exception:
                pass

    def _close_current_locked(self) -> None:
        if self._midi_in is not None:
            try:
                self._midi_in.cancel_callback()
                self._midi_in.close_port()
                self._midi_in.delete()
            except Exception:
                pass
            self._midi_in = None
        self._connected = False
        self._selected_port_index = None

    def _find_matching_index(self, ports: list[dict[str, Any]], port_name: str | None, preferred_index: int | None = None) -> int | None:
        if not port_name:
            return None
        # Exact match at preferred index first
        if preferred_index is not None:
            for p in ports:
                if p["index"] == preferred_index and p["name"] == port_name:
                    return int(p["index"])
        # Exact name match
        for p in ports:
            if p["name"] == port_name:
                return int(p["index"])
        # Substring fallback (e.g. macOS driver prefixes)
        for p in ports:
            if p["name"] and port_name in p["name"]:
                return int(p["index"])
        return None

    def _midi_callback(self, event: tuple[list[int], float], data: Any = None) -> None:
        message, _delta_t = event
        ts = time.monotonic()
        try:
            self.engine.handle_raw_midi_message(message, source="coremidi", monotonic_ts=ts)
        except Exception:
            pass

    def _publish_status_locked(self, ports: list[dict[str, Any]], emit_event: bool = True) -> None:
        self.engine.update_midi_connection_status(
            selected_port=self._selected_port_name,
            connected=self._connected,
            status=self._status,
            reconnect_count=self._reconnect_count,
            available_ports=ports,
            emit_event=emit_event,
        )

    def _try_connect_locked(self, *, preferred_index: int | None = None, is_reconnect: bool = False, emit_event: bool = True) -> bool:
        ports = self.list_ports()
        if self._selected_port_name is None:
            self._close_current_locked()
            self._status = "no_port_selected"
            self._publish_status_locked(ports, emit_event=emit_event)
            return False

        idx = self._find_matching_index(ports, self._selected_port_name, preferred_index=preferred_index)
        if idx is None:
            self._close_current_locked()
            self._status = "waiting_reconnect"
            self._publish_status_locked(ports, emit_event=emit_event)
            return False

        self._close_current_locked()
        # Preserve library highlight, transport, and mixer state; only clear half-pairs/button-held flags!
        self.engine.on_midi_port_reset_transient()

        midi_in = rtmidi.MidiIn()
        midi_in.ignore_types(sysex=True, timing=True, active_sense=True)
        midi_in.set_callback(self._midi_callback)
        try:
            midi_in.open_port(idx)
        except Exception:
            try:
                midi_in.delete()
            except Exception:
                pass
            self._status = "waiting_reconnect"
            self._publish_status_locked(ports, emit_event=emit_event)
            return False

        self._midi_in = midi_in
        self._selected_port_index = idx
        self._connected = True
        self._status = "connected"
        if is_reconnect or self._had_connected_once:
            self._reconnect_count += 1
        self._had_connected_once = True
        self._publish_status_locked(ports, emit_event=emit_event)
        return True

    def select_port(self, port_name: str | None, port_index: int | None = None) -> dict[str, Any]:
        """Select a CoreMIDI source by name (and optional index) or disconnect (port_name=None)."""
        with self._lock:
            changed_target = port_name != self._selected_port_name
            self._selected_port_name = port_name
            if changed_target:
                self._had_connected_once = False
            self._try_connect_locked(preferred_index=port_index, is_reconnect=False, emit_event=True)
            return self.status()

    def reconnect(self) -> dict[str, Any]:
        """Force reconnect to the currently selected CoreMIDI source without inventing scroll or press events."""
        with self._lock:
            self._close_current_locked()
            self.engine.on_midi_port_reset_transient()
            self._try_connect_locked(is_reconnect=True, emit_event=True)
            return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            ports = self.list_ports()
            self._publish_status_locked(ports, emit_event=False)
            return {
                "selected_port": self._selected_port_name,
                "connected": self._connected,
                "status": self._status,
                "reconnect_count": self._reconnect_count,
                "available_ports": ports,
            }

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_sec):
            try:
                with self._lock:
                    ports = self.list_ports()
                    if self._selected_port_name is None:
                        self._publish_status_locked(ports, emit_event=False)
                        continue

                    idx = self._find_matching_index(
                        ports, self._selected_port_name, preferred_index=self._selected_port_index
                    )
                    if self._connected:
                        if idx is None:
                            # Selected CoreMIDI source vanished -> cleanly disconnect and wait for reconnect
                            self._close_current_locked()
                            self.engine.on_midi_port_reset_transient()
                            self._status = "waiting_reconnect"
                            self._publish_status_locked(ports, emit_event=True)
                        else:
                            self._publish_status_locked(ports, emit_event=False)
                    else:
                        if idx is not None:
                            # Target CoreMIDI source appeared/reappeared -> auto-connect cleanly!
                            self._try_connect_locked(
                                preferred_index=idx,
                                is_reconnect=self._had_connected_once,
                                emit_event=True,
                            )
                        else:
                            self._publish_status_locked(ports, emit_event=False)
            except Exception:
                # Never allow a transient CoreMIDI enumeration glitch to kill the monitor thread
                pass
