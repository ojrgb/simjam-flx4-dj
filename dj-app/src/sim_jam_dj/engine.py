"""Two-deck DJ audio & state engine with shared beat grid, tempo sync, play quantization, and observation stream."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import sounddevice as sd

from .capture import MoveCaptureRecorder
from .config import (
    BLOCK_SIZE,
    CHANNELS,
    DEFAULT_MASTER_BPM,
    DEFAULT_QUANTIZE_MODE,
    MASTER_HEADROOM_DB,
    MASTER_HEADROOM_GAIN,
    MIDI_14BIT_CENTER,
    MIDI_14BIT_MAX,
    QUANTIZE_LATE_GRACE_MS,
    SAMPLE_RATE,
)
from .dsp import (
    NEG_INF_DB,
    AsyncWavRecorder,
    GainSmoother,
    ThreeBandIsolatorEQ,
    apply_master_headroom_and_limiter,
    block_rms_peak,
    channel_fader_gain,
    crossfader_gains,
    eq_band_gain,
    linear_to_dbfs,
    trim_gain,
)
from .midi_decoder import DecodedMidiControl, PioneerFLX4Decoder
from .tracks import Track, TrackLibrary

TransportState = Literal["empty", "paused", "armed", "playing"]
QuantizeMode = Literal["none", "beat", "bar", "phrase"]


@dataclass
class MidiControlValue:
    raw: int
    from_midi: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": int(self.raw),
            "norm": round(self.raw / float(MIDI_14BIT_MAX), 6),
            "from_midi": bool(self.from_midi),
        }


@dataclass
class SlidingRmsWindow:
    """256 ms sliding-window RMS meter (24 blocks @ 512 frames / 48 kHz).

    Smooths over percussion/chord gaps so band meters read steady musical RMS,
    while dropping cleanly to exact 0.0 (-120 dBFS) 256 ms after kill or pause.
    """

    window_blocks: int = 24
    _sq_buf: deque[float] = field(default_factory=lambda: deque([0.0] * 24, maxlen=24))
    _peak_buf: deque[float] = field(default_factory=lambda: deque([0.0] * 24, maxlen=24))

    def push(self, rms_linear: float, peak_linear: float = 0.0) -> tuple[float, float]:
        self._sq_buf.append(rms_linear * rms_linear)
        self._peak_buf.append(peak_linear)
        mean_sq = sum(self._sq_buf) / float(len(self._sq_buf))
        return math.sqrt(max(0.0, mean_sq)), max(self._peak_buf)

    def reset(self) -> None:
        self._sq_buf = deque([0.0] * self.window_blocks, maxlen=self.window_blocks)
        self._peak_buf = deque([0.0] * self.window_blocks, maxlen=self.window_blocks)


@dataclass
class DeckMeters:
    pre_fader_rms_linear: float = 0.0
    pre_fader_peak_linear: float = 0.0
    post_fader_rms_linear: float = 0.0
    post_fader_peak_linear: float = 0.0
    band_rms_linear: dict[str, float] = field(default_factory=lambda: {"low": 0.0, "mid": 0.0, "high": 0.0})
    _w_pre: SlidingRmsWindow = field(default_factory=SlidingRmsWindow, repr=False)
    _w_post: SlidingRmsWindow = field(default_factory=SlidingRmsWindow, repr=False)
    _w_low: SlidingRmsWindow = field(default_factory=SlidingRmsWindow, repr=False)
    _w_mid: SlidingRmsWindow = field(default_factory=SlidingRmsWindow, repr=False)
    _w_high: SlidingRmsWindow = field(default_factory=SlidingRmsWindow, repr=False)

    def update(
        self,
        pre_rms: float,
        pre_peak: float,
        post_rms: float,
        post_peak: float,
        lo_rms: float,
        mi_rms: float,
        hi_rms: float,
    ) -> None:
        self.pre_fader_rms_linear, self.pre_fader_peak_linear = self._w_pre.push(pre_rms, pre_peak)
        self.post_fader_rms_linear, self.post_fader_peak_linear = self._w_post.push(post_rms, post_peak)
        self.band_rms_linear = {
            "low": self._w_low.push(lo_rms)[0],
            "mid": self._w_mid.push(mi_rms)[0],
            "high": self._w_high.push(hi_rms)[0],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "pre_fader_rms_linear": round(self.pre_fader_rms_linear, 6),
            "pre_fader_peak_linear": round(self.pre_fader_peak_linear, 6),
            "pre_fader_rms_dbfs": round(linear_to_dbfs(self.pre_fader_rms_linear), 2),
            "pre_fader_peak_dbfs": round(linear_to_dbfs(self.pre_fader_peak_linear), 2),
            "post_fader_rms_linear": round(self.post_fader_rms_linear, 6),
            "post_fader_peak_linear": round(self.post_fader_peak_linear, 6),
            "post_fader_rms_dbfs": round(linear_to_dbfs(self.post_fader_rms_linear), 2),
            "post_fader_peak_dbfs": round(linear_to_dbfs(self.post_fader_peak_linear), 2),
            "band_rms_linear": {k: round(v, 6) for k, v in self.band_rms_linear.items()},
            "band_rms_dbfs": {k: round(linear_to_dbfs(v), 2) for k, v in self.band_rms_linear.items()},
        }


@dataclass
class MasterMeters:
    rms_linear: float = 0.0
    peak_linear: float = 0.0
    band_rms_linear: dict[str, float] = field(default_factory=lambda: {"low": 0.0, "mid": 0.0, "high": 0.0})
    clipped_samples: int = 0
    _w_total: SlidingRmsWindow = field(default_factory=SlidingRmsWindow, repr=False)
    _w_low: SlidingRmsWindow = field(default_factory=SlidingRmsWindow, repr=False)
    _w_mid: SlidingRmsWindow = field(default_factory=SlidingRmsWindow, repr=False)
    _w_high: SlidingRmsWindow = field(default_factory=SlidingRmsWindow, repr=False)

    def update(
        self,
        rms: float,
        peak: float,
        lo_rms: float,
        mi_rms: float,
        hi_rms: float,
        clipped: int,
    ) -> None:
        self.rms_linear, self.peak_linear = self._w_total.push(rms, peak)
        self.band_rms_linear = {
            "low": self._w_low.push(lo_rms)[0],
            "mid": self._w_mid.push(mi_rms)[0],
            "high": self._w_high.push(hi_rms)[0],
        }
        self.clipped_samples += clipped

    def to_dict(self) -> dict[str, Any]:
        return {
            "rms_linear": round(self.rms_linear, 6),
            "peak_linear": round(self.peak_linear, 6),
            "rms_dbfs": round(linear_to_dbfs(self.rms_linear), 2),
            "peak_dbfs": round(linear_to_dbfs(self.peak_linear), 2),
            "band_rms_linear": {k: round(v, 6) for k, v in self.band_rms_linear.items()},
            "band_rms_dbfs": {k: round(linear_to_dbfs(v), 2) for k, v in self.band_rms_linear.items()},
            "clipped_samples": int(self.clipped_samples),
        }


class DeckState:
    """State and DSP filters for a single DJ deck (A or B)."""

    def __init__(self, deck_id: str, initial_fader: int = 0) -> None:
        self.deck_id = deck_id
        self.track: Track | None = None
        self._audio_ref: np.ndarray | None = None
        self.transport: TransportState = "empty"
        self.playhead_samples: float = 0.0

        # Armed quantized launch tracking
        self.armed_start_sample: int | None = None
        self.armed_press_audio_time: float | None = None
        self.armed_target_beat: float | None = None
        self.last_start_metrics: dict[str, Any] | None = None
        self.load_rejected_count: int = 0

        # Click-free micro-fade on play/pause edges
        self._fade_in_remaining: int = 0
        self._fade_in_total: int = 96  # 2 ms
        self._fade_out_buf: np.ndarray | None = None

        # Measured MIDI values (persisted across track loads)
        self.channel_fader = MidiControlValue(initial_fader, False)
        self.eq_low = MidiControlValue(MIDI_14BIT_CENTER, False)
        self.eq_mid = MidiControlValue(MIDI_14BIT_CENTER, False)
        self.eq_high = MidiControlValue(MIDI_14BIT_CENTER, False)
        self.trim = MidiControlValue(MIDI_14BIT_CENTER, False)

        # Stateful DSP
        self.eq_dsp = ThreeBandIsolatorEQ()
        self.fader_smoother = GainSmoother(channel_fader_gain(initial_fader))
        self.eq_low_smoother = GainSmoother(eq_band_gain(MIDI_14BIT_CENTER))
        self.eq_mid_smoother = GainSmoother(eq_band_gain(MIDI_14BIT_CENTER))
        self.eq_high_smoother = GainSmoother(eq_band_gain(MIDI_14BIT_CENTER))
        self.trim_smoother = GainSmoother(trim_gain(MIDI_14BIT_CENTER))
        self.xfade_smoother = GainSmoother(1.0)

        self.meters = DeckMeters()

    def sync_smoothers_immediate(self, xfade_gain: float) -> None:
        self.fader_smoother.set_immediate(channel_fader_gain(self.channel_fader.raw))
        self.eq_low_smoother.set_immediate(eq_band_gain(self.eq_low.raw))
        self.eq_mid_smoother.set_immediate(eq_band_gain(self.eq_mid.raw))
        self.eq_high_smoother.set_immediate(eq_band_gain(self.eq_high.raw))
        self.trim_smoother.set_immediate(trim_gain(self.trim.raw))
        self.xfade_smoother.set_immediate(xfade_gain)


EventSubscriber = Callable[[dict[str, Any]], None]


class DJEngine:
    """Authoritative two-deck DJ playback, mixer, beat grid, and observation state engine."""

    def __init__(self, library: TrackLibrary | None = None) -> None:
        self.library = library or TrackLibrary()
        self._lock = threading.RLock()

        # Shared Pioneer FLX4 decoder (used by CoreMIDI AND manual test mode)
        self.decoder = PioneerFLX4Decoder()
        self._audio_io_lock = threading.RLock()

        # Decks & Crossfader (standalone startup defaults: A fader up, B down, EQs flat, xfade center)
        self.decks: dict[str, DeckState] = {
            "A": DeckState("A", initial_fader=MIDI_14BIT_MAX),
            "B": DeckState("B", initial_fader=0),
        }
        self.crossfader = MidiControlValue(MIDI_14BIT_CENTER, False)
        self.master_eq_analyzer = ThreeBandIsolatorEQ()
        self.master_meters = MasterMeters()

        # Active Playlist & Library selection (stable track ID)
        self.active_playlist_id: str = self.library.default_standalone_playlist_id()
        active_tracks = self.library.get_playlist_tracks(self.active_playlist_id)
        self.highlighted_index: int = 0
        self.highlighted_track_id: str | None = (
            active_tracks[0].id if active_tracks else None
        )

        # Authoritative Audio Clock
        self.sample_rate: int = SAMPLE_RATE
        self.block_size: int = BLOCK_SIZE
        self.audio_sample_index: int = 0
        now_mono = time.monotonic()
        self.anchor_audio_time_sec: float = 0.0
        self.anchor_monotonic_sec: float = now_mono

        # Shared Master Beat Grid (Tempo Sync FIXED ON)
        self.sync_enabled: bool = True
        self.master_bpm: float = DEFAULT_MASTER_BPM
        self.master_deck: str | None = None
        self.grid_active: bool = False
        self.grid_origin_sample: int | None = None
        self.quantize_mode: QuantizeMode = DEFAULT_QUANTIZE_MODE
        self._last_emitted_beat_index: int | None = None

        # Judged mode blocks non-MIDI performance mutations (manual UI test buttons)
        self.judged_mode: bool = False

        # MIDI telemetry (managed externally by MidiManager, stored here for unified /state)
        self.midi_status_info: dict[str, Any] = {
            "selected_port": None,
            "connected": False,
            "status": "no_port_selected",
            "reconnect_count": 0,
            "available_ports": [],
        }
        self.last_midi_event: dict[str, Any] | None = None
        self._midi_seq: int = 0

        # Audio Output, WAV Recorder & JSON Move Capture
        self.recorder = AsyncWavRecorder(sample_rate=self.sample_rate, channels=CHANNELS)
        self.move_capture = MoveCaptureRecorder()
        self._stream: sd.OutputStream | None = None
        self._audio_enabled: bool = False
        self._audio_backend: str = "coreaudio"
        self._output_device_id: int | None = self._default_output_device_id()
        self._underrun_count: int = 0
        self._offline_thread: threading.Thread | None = None
        self._offline_stop = threading.Event()

        # Ordered Event Stream
        self._event_seq: int = 0
        self._event_history: deque[dict[str, Any]] = deque(maxlen=5000)
        self._subscribers_lock = threading.Lock()
        self._subscribers: set[EventSubscriber] = set()

    # ------------------------------------------------------------------
    # Audio Device & Clock Management
    # ------------------------------------------------------------------

    @staticmethod
    def list_audio_outputs() -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []
        try:
            default_out = sd.default.device[1]
            devices = sd.query_devices()
            for idx, dev in enumerate(devices):
                if int(dev.get("max_output_channels", 0)) > 0:
                    outputs.append(
                        {
                            "id": idx,
                            "name": str(dev["name"]),
                            "channels": int(dev["max_output_channels"]),
                            "default_samplerate": float(dev["default_samplerate"]),
                            "is_default": (idx == default_out),
                        }
                    )
        except Exception:
            pass
        return outputs

    @staticmethod
    def _default_output_device_id() -> int | None:
        try:
            out_idx = sd.default.device[1]
            if out_idx is not None and int(out_idx) >= 0:
                return int(out_idx)
        except Exception:
            pass
        outputs = DJEngine.list_audio_outputs()
        return outputs[0]["id"] if outputs else None

    def _get_output_device_name(self, device_id: int | None) -> str | None:
        if device_id is None:
            return None
        for d in self.list_audio_outputs():
            if d["id"] == device_id:
                return d["name"]
        return None

    def enable_audio(self, device_id: int | None = None, *, offline_realtime: bool = False) -> dict[str, Any]:
        """Explicitly start the audio engine (CoreAudio OutputStream or offline real-time clock)."""
        pending_events: list[dict[str, Any]] = []
        with self._audio_io_lock:
            self._stop_audio()
            with self._lock:
                if device_id is not None:
                    self._output_device_id = int(device_id)
                self._audio_backend = "offline" if offline_realtime else "coreaudio"
                self.anchor_audio_time_sec = self.audio_sample_index / float(self.sample_rate)
                self.anchor_monotonic_sec = time.monotonic()

            if offline_realtime:
                self._offline_stop.clear()

                def _offline_loop() -> None:
                    block_dur = self.block_size / float(self.sample_rate)
                    next_t = time.monotonic()
                    while not self._offline_stop.is_set():
                        self.render_block(self.block_size)
                        next_t += block_dur
                        self._offline_stop.wait(max(0.0, next_t - time.monotonic()))

                self._offline_thread = threading.Thread(target=_offline_loop, name="offline-audio-clock", daemon=True)
                self._offline_thread.start()
            else:
                def _callback(outdata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
                    if status.output_underflow:
                        self._underrun_count += 1
                    outdata[:] = self.render_block(frames)

                stream = sd.OutputStream(
                    samplerate=self.sample_rate, blocksize=self.block_size,
                    device=self._output_device_id, channels=CHANNELS, dtype="float32",
                    callback=_callback,
                )
                try:
                    stream.start()
                except Exception:
                    stream.close()
                    raise
                self._stream = stream

            with self._lock:
                self._audio_enabled = True
                pending_events.append(
                    self._make_event_locked(
                        "audio_status",
                        {
                            "enabled": True,
                            "backend": self._audio_backend,
                            "output_device_id": self._output_device_id,
                            "output_device_name": self._get_output_device_name(self._output_device_id),
                        },
                    )
                )
                status_dict = self._audio_status_locked()

        self._dispatch_events(pending_events)
        return status_dict

    def _stop_audio(self) -> None:
        # The caller holds _audio_io_lock. Stopping a stream waits for its last
        # callback, which must be able to acquire the render lock.
        with self._lock:
            self._audio_enabled = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._offline_thread is not None:
            self._offline_stop.set()
            self._offline_thread.join()
            self._offline_thread = None

    def disable_audio(self) -> dict[str, Any]:
        pending_events: list[dict[str, Any]] = []
        with self._audio_io_lock:
            self._stop_audio()
            with self._lock:
                pending_events.append(
                    self._make_event_locked(
                        "audio_status",
                        {
                            "enabled": False,
                            "backend": self._audio_backend,
                            "output_device_id": self._output_device_id,
                            "output_device_name": self._get_output_device_name(self._output_device_id),
                        },
                    )
                )
                status_dict = self._audio_status_locked()
        self._dispatch_events(pending_events)
        return status_dict

    def select_audio_output(self, device_id: int) -> dict[str, Any]:
        with self._audio_io_lock:
            with self._lock:
                was_enabled = self._audio_enabled
                was_offline = self._audio_backend == "offline"
                self._output_device_id = int(device_id)
                if not was_enabled:
                    return self._audio_status_locked()
            return self.enable_audio(device_id=device_id, offline_realtime=was_offline)

    def estimate_audio_time_sec(self, monotonic_ts: float | None = None) -> float:
        """Map a host monotonic timestamp onto the authoritative audio clock."""
        with self._lock:
            if not self._audio_enabled:
                return self.audio_sample_index / float(self.sample_rate)
            t = time.monotonic() if monotonic_ts is None else monotonic_ts
            return max(0.0, self.anchor_audio_time_sec + (t - self.anchor_monotonic_sec))

    # ------------------------------------------------------------------
    # Event Stream & Subscribers
    # ------------------------------------------------------------------

    def subscribe(self, fn: EventSubscriber) -> None:
        with self._subscribers_lock:
            self._subscribers.add(fn)

    def unsubscribe(self, fn: EventSubscriber) -> None:
        with self._subscribers_lock:
            self._subscribers.discard(fn)

    def _make_event_locked(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        monotonic_ts: float | None = None,
        audio_time_sec: float | None = None,
    ) -> dict[str, Any]:
        self._event_seq += 1
        m_ts = time.monotonic() if monotonic_ts is None else monotonic_ts
        a_ts = (
            self.audio_sample_index / float(self.sample_rate)
            if audio_time_sec is None
            else audio_time_sec
        )
        ev = {
            "seq": self._event_seq,
            "type": event_type,
            "monotonic_ts": round(m_ts, 6),
            "audio_time_sec": round(a_ts, 6),
            "data": data,
        }
        self._event_history.append(ev)
        return ev

    def _dispatch_events(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        with self._subscribers_lock:
            subs = list(self._subscribers)
        for ev in events:
            for fn in subs:
                try:
                    fn(ev)
                except Exception:
                    pass

    def get_events_since(self, after_seq: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return [e for e in self._event_history if e["seq"] > after_seq]

    def update_midi_connection_status(
        self,
        *,
        selected_port: str | None,
        connected: bool,
        status: str,
        reconnect_count: int,
        available_ports: list[dict[str, Any]],
        emit_event: bool = True,
    ) -> None:
        pending: list[dict[str, Any]] = []
        with self._lock:
            prev_connected = self.midi_status_info.get("connected")
            prev_port = self.midi_status_info.get("selected_port")
            prev_status = self.midi_status_info.get("status")
            self.midi_status_info = {
                "selected_port": selected_port,
                "connected": connected,
                "status": status,
                "reconnect_count": reconnect_count,
                "available_ports": available_ports,
            }
            if emit_event and (
                prev_connected != connected or prev_port != selected_port or prev_status != status
            ):
                pending.append(
                    self._make_event_locked("midi_connection", dict(self.midi_status_info))
                )
        self._dispatch_events(pending)

    def on_midi_port_reset_transient(self) -> None:
        """Called on CoreMIDI disconnect/reconnect: clear transient half-pairs and held buttons ONLY."""
        with self._lock:
            self.decoder.clear_transient_state()

    # ------------------------------------------------------------------
    # Test Harness Reset & Recording
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        judged_mode: bool = False,
        quantize_mode: QuantizeMode = DEFAULT_QUANTIZE_MODE,
        reset_clock: bool = True,
        preset: Literal["test", "standalone"] = "test",
    ) -> dict[str, Any]:
        """Reset decks, library highlight, mixer defaults, and event history for deterministic runs.

        In 'test' preset: crossfader centered (8192), trim matched (8192), sync ON,
        EQ flat (8192), channel faders at 0 (from_midi=False) so the robot/fixture must
        physically initialize channels & EQs via MIDI.
        """
        pending: list[dict[str, Any]] = []
        with self._lock:
            self.decoder.clear_transient_state()
            self.judged_mode = bool(judged_mode)
            self.quantize_mode = quantize_mode
            self.sync_enabled = True
            self.master_bpm = DEFAULT_MASTER_BPM
            self.master_deck = None
            self.grid_active = False
            self.grid_origin_sample = None
            self._last_emitted_beat_index = None

            if reset_clock:
                self.audio_sample_index = 0
                self.anchor_audio_time_sec = 0.0
                self.anchor_monotonic_sec = time.monotonic()

            fader_a = MIDI_14BIT_MAX if preset == "standalone" else 0
            self.decks["A"] = DeckState("A", initial_fader=fader_a)
            self.decks["B"] = DeckState("B", initial_fader=0)
            self.crossfader = MidiControlValue(MIDI_14BIT_CENTER, False)
            ga, gb, _ = crossfader_gains(self.crossfader.raw)
            self.decks["A"].sync_smoothers_immediate(ga)
            self.decks["B"].sync_smoothers_immediate(gb)
            self.master_eq_analyzer.reset()
            self.master_meters = MasterMeters()

            self.active_playlist_id = (
                "all" if preset == "test" else self.library.default_standalone_playlist_id()
            )
            active_tracks = self.library.get_playlist_tracks(self.active_playlist_id)
            self.highlighted_index = 0
            self.highlighted_track_id = active_tracks[0].id if active_tracks else None
            self.last_midi_event = None
            self._midi_seq = 0
            self._underrun_count = 0

            pending.append(
                self._make_event_locked(
                    "reset",
                    {
                        "judged_mode": self.judged_mode,
                        "quantize_mode": self.quantize_mode,
                        "preset": preset,
                        "reset_clock": reset_clock,
                    },
                )
            )
            snapshot = self.get_state_locked()
        self._dispatch_events(pending)
        return snapshot

    def start_move_capture(self, path: str | Path | None = None, *, include_unchanged: bool = False) -> dict[str, Any]:
        out_path = self.move_capture.resolve_output_path(path)
        pending: list[dict[str, Any]] = []
        with self._lock:
            st = self.get_state_locked(include_waveforms=False)
            status = self.move_capture.start_from_state(st, out_path, include_unchanged=include_unchanged)
            pending.append(self._make_event_locked("capture_status", status))
        self._dispatch_events(pending)
        return status

    def stop_move_capture(self) -> dict[str, Any]:
        pending: list[dict[str, Any]] = []
        with self._lock:
            now_mono = time.monotonic()
            now_audio = (
                self.anchor_audio_time_sec + (now_mono - self.anchor_monotonic_sec)
                if self._audio_enabled
                else self.audio_sample_index / float(self.sample_rate)
            )
            out_path, doc, status = self.move_capture.finalize_stop(now_mono, max(0.0, now_audio))
        if out_path is not None and doc is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        with self._lock:
            pending.append(self._make_event_locked("capture_status", status))
        self._dispatch_events(pending)
        return status

    def start_recording(self, path: str | Path) -> dict[str, Any]:
        p = self.recorder.start(path)
        pending: list[dict[str, Any]] = []
        with self._lock:
            status = self.recorder.status()
            pending.append(self._make_event_locked("recording_status", status))
        self._dispatch_events(pending)
        return status

    def stop_recording(self) -> dict[str, Any]:
        status = self.recorder.stop()
        pending: list[dict[str, Any]] = []
        with self._lock:
            pending.append(self._make_event_locked("recording_status", status))
        self._dispatch_events(pending)
        return status

    # ------------------------------------------------------------------
    # MIDI Ingestion (Single Shared Path for CoreMIDI & Manual Test Mode)
    # ------------------------------------------------------------------

    def handle_raw_midi_message(
        self,
        message: list[int] | tuple[int, ...],
        *,
        source: Literal["coremidi", "manual_ui"] = "coremidi",
        monotonic_ts: float | None = None,
    ) -> DecodedMidiControl | None:
        """Feed one raw MIDI byte packet into the shared Pioneer FLX4 decoder and enact state."""
        m_ts = time.monotonic() if monotonic_ts is None else monotonic_ts
        pending_events: list[dict[str, Any]] = []

        # Pre-check if this MIDI packet is a LOAD button press so we can decode any lazy MP3
        # completely OUTSIDE self._lock (zero real-time audio interruption on the playing deck!).
        if len(message) >= 3 and (int(message[0]) & 0xFF) == 0x96 and (int(message[1]) & 0x7F) in (0x46, 0x47) and (int(message[2]) & 0x7F) > 0:
            with self._lock:
                candidate = self.library.get(self.highlighted_track_id)
            if candidate is not None:
                try:
                    candidate.get_audio()
                except Exception:
                    pass

        with self._lock:
            if source != "coremidi" and self.judged_mode:
                raise PermissionError("Judged mode active: only CoreMIDI commands may change performance")

            decoded = self.decoder.feed(message)
            if decoded is None:
                return None

            audio_t = (
                self.anchor_audio_time_sec + (m_ts - self.anchor_monotonic_sec)
                if self._audio_enabled
                else self.audio_sample_index / float(self.sample_rate)
            )
            audio_t = max(0.0, audio_t)

            self._midi_seq += 1
            midi_summary: dict[str, Any] = {
                "seq": self._midi_seq,
                "monotonic_ts": round(m_ts, 6),
                "audio_time_sec": round(audio_t, 6),
                "source": source,
                "control": decoded.control,
                "qualified_name": decoded.qualified_name,
                "deck": decoded.deck,
                "kind": decoded.kind,
                "raw_value": decoded.raw_value,
                "normalized": round(decoded.normalized, 6) if decoded.normalized is not None else None,
                "delta": decoded.delta,
                "edge": decoded.edge,
                "triggered": decoded.triggered,
                "changed": False,
                "raw_bytes": [list(b) for b in decoded.raw_bytes],
                "raw_hex": decoded.raw_hex,
            }
            # Emit midi_control BEFORE any state events it causes so seq is strictly causal & monotonic!
            pending_events.append(
                self._make_event_locked(
                    "midi_control", midi_summary, monotonic_ts=m_ts, audio_time_sec=audio_t
                )
            )
            changed = self._apply_decoded_control_locked(
                decoded, m_ts, audio_t, source, pending_events
            )
            midi_summary["changed"] = changed
            self.last_midi_event = midi_summary
            self.move_capture.record_midi_control(
                midi_summary=midi_summary,
                monotonic_ts=m_ts,
                audio_time_sec=audio_t,
            )

        self._dispatch_events(pending_events)
        return decoded

    def select_playlist(self, playlist_id: str) -> dict[str, Any]:
        """Switch the active browsing playlist while preserving decks, transport, and mixer state."""
        pending: list[dict[str, Any]] = []
        with self._lock:
            if self.judged_mode:
                raise PermissionError("Judged mode active: playlist switch disabled")
            if playlist_id != "all" and playlist_id not in self.library.playlists:
                raise KeyError(f"Unknown playlist: {playlist_id}")
            self.active_playlist_id = playlist_id
            tracks = self.library.get_playlist_tracks(playlist_id)
            ids = [t.id for t in tracks]
            if self.highlighted_track_id in ids:
                self.highlighted_index = ids.index(self.highlighted_track_id)
            elif tracks:
                self.highlighted_index = 0
                self.highlighted_track_id = tracks[0].id
            else:
                self.highlighted_index = 0
                self.highlighted_track_id = None
            pending.append(
                self._make_event_locked(
                    "playlist_selected",
                    {
                        "playlist_id": playlist_id,
                        "playlist_name": self.library.get_playlist_name(playlist_id),
                        "track_count": len(tracks),
                        "highlighted_track_id": self.highlighted_track_id,
                    },
                )
            )
            self.move_capture.record_action(
                "playlist_select",
                {"playlist_id": playlist_id},
                audio_time_sec=self.audio_sample_index / float(self.sample_rate),
            )
            state = self.get_state_locked()
        self._dispatch_events(pending)
        return state

    def sync_highlight_with_active_playlist(self) -> None:
        with self._lock:
            if self.active_playlist_id != "all" and self.active_playlist_id not in self.library.playlists:
                self.active_playlist_id = self.library.default_standalone_playlist_id()
            tracks = self.library.get_playlist_tracks(self.active_playlist_id)
            ids = [t.id for t in tracks]
            if self.highlighted_track_id in ids:
                self.highlighted_index = ids.index(self.highlighted_track_id)
            elif tracks:
                self.highlighted_index = 0
                self.highlighted_track_id = tracks[0].id
            else:
                self.highlighted_index = 0
                self.highlighted_track_id = None

    def _apply_decoded_control_locked(
        self,
        decoded: DecodedMidiControl,
        m_ts: float,
        audio_t: float,
        source: str,
        pending_events: list[dict[str, Any]],
    ) -> bool:
        ctrl = decoded.control

        # 1. 14-bit continuous mixer controls (idempotent on repeated values)
        if decoded.kind == "cc14":
            if ctrl == "crossfader":
                changed = (self.crossfader.raw != decoded.raw_value) or (not self.crossfader.from_midi)
                self.crossfader.raw = decoded.raw_value
                self.crossfader.from_midi = True
                return changed

            if decoded.deck in self.decks:
                deck = self.decks[decoded.deck]
                attr_map = {
                    "channel_fader": "channel_fader",
                    "eq_low": "eq_low",
                    "eq_mid": "eq_mid",
                    "eq_high": "eq_high",
                    "trim": "trim",
                }
                attr = attr_map.get(ctrl)
                if attr:
                    cur: MidiControlValue = getattr(deck, attr)
                    changed = (cur.raw != decoded.raw_value) or (not cur.from_midi)
                    cur.raw = decoded.raw_value
                    cur.from_midi = True
                    return changed
            return False

        # 2. Browse rotation (relative signed detents within the active playlist)
        if ctrl == "browse" and decoded.delta is not None and decoded.delta != 0:
            active_tracks = self.library.get_playlist_tracks(self.active_playlist_id)
            n = len(active_tracks)
            if n == 0:
                return False
            ids = [t.id for t in active_tracks]
            prev_idx = ids.index(self.highlighted_track_id) if self.highlighted_track_id in ids else min(self.highlighted_index, n - 1)
            new_idx = max(0, min(n - 1, prev_idx + decoded.delta))
            self.highlighted_index = new_idx
            self.highlighted_track_id = active_tracks[new_idx].id
            changed = new_idx != prev_idx
            pending_events.append(
                self._make_event_locked(
                    "library_highlight",
                    {
                        "playlist_id": self.active_playlist_id,
                        "delta": decoded.delta,
                        "previous_index": prev_idx,
                        "highlighted_index": new_idx,
                        "highlighted_track_id": self.highlighted_track_id,
                        "track_title": active_tracks[new_idx].title,
                    },
                    monotonic_ts=m_ts,
                    audio_time_sec=audio_t,
                )
            )
            return changed

        # 3. Edge-triggered buttons
        if decoded.kind == "button":
            if not decoded.triggered:
                return False  # Ignore releases and repeated held-down messages

            if ctrl == "load" and decoded.deck in self.decks:
                return self._handle_load_locked(decoded.deck, m_ts, audio_t, pending_events)

            if ctrl == "play_pause" and decoded.deck in self.decks:
                return self._handle_play_pause_locked(decoded.deck, m_ts, audio_t, pending_events)

            if ctrl == "cue" and decoded.deck in self.decks:
                return self._handle_cue_locked(decoded.deck, m_ts, audio_t, pending_events)

            if ctrl == "sync" and decoded.deck in self.decks:
                # Tempo sync is fixed ON; pressing sync cleanly confirms sync state.
                self.sync_enabled = True
                return False

        return False

    def _handle_load_locked(
        self,
        deck_id: str,
        m_ts: float,
        audio_t: float,
        pending_events: list[dict[str, Any]],
    ) -> bool:
        deck = self.decks[deck_id]
        track = self.library.get(self.highlighted_track_id)
        if track is None:
            return False

        # Protect the playing (or armed) deck from accidental loads!
        if deck.transport in ("playing", "armed"):
            deck.load_rejected_count += 1
            pending_events.append(
                self._make_event_locked(
                    "load_rejected",
                    {
                        "deck": deck_id,
                        "reason": f"deck_{deck.transport}",
                        "current_track_id": deck.track.id if deck.track else None,
                        "attempted_track_id": track.id,
                        "load_rejected_count": deck.load_rejected_count,
                    },
                    monotonic_ts=m_ts,
                    audio_time_sec=audio_t,
                )
            )
            return False

        # Load track; persist ALL mixer controls (faders, EQs, trim, crossfader, sync) untouched!
        audio_arr = track.get_audio()
        deck.track = track
        deck._audio_ref = audio_arr
        deck.transport = "paused"
        deck.playhead_samples = float(track.entry_cue_sec * self.sample_rate)
        deck.armed_start_sample = None
        deck.armed_press_audio_time = None
        deck.armed_target_beat = None
        deck.eq_dsp.reset()

        pending_events.append(
            self._make_event_locked(
                "deck_loaded",
                {
                    "deck": deck_id,
                    "track_id": track.id,
                    "title": track.title,
                    "native_bpm": track.bpm,
                    "entry_cue_sec": track.entry_cue_sec,
                    "first_downbeat_sec": track.first_downbeat_sec,
                },
                monotonic_ts=m_ts,
                audio_time_sec=audio_t,
            )
        )
        return True

    def _handle_cue_locked(
        self,
        deck_id: str,
        m_ts: float,
        audio_t: float,
        pending_events: list[dict[str, Any]],
    ) -> bool:
        deck = self.decks[deck_id]
        if deck.track is None:
            return False
        if deck.transport in ("playing", "armed"):
            self._pause_deck_locked(deck, m_ts, audio_t, pending_events, reason="cue")
        deck.playhead_samples = float(deck.track.entry_cue_sec * self.sample_rate)
        deck.eq_dsp.reset()
        return True

    def _pause_deck_locked(
        self,
        deck: DeckState,
        m_ts: float,
        audio_t: float,
        pending_events: list[dict[str, Any]],
        *,
        reason: str = "play_pause",
    ) -> None:
        was_state = deck.transport
        if was_state == "playing" and deck.track is not None:
            # Render tiny 3 ms fade-out tail to avoid clicks
            n_fade = 144
            raw_tail = self._read_deck_samples_locked(deck, n_fade, advance=False)
            ramp = np.linspace(1.0, 0.0, n_fade, dtype=np.float32)[:, None]
            deck._fade_out_buf = raw_tail * ramp

        deck.transport = "paused"
        deck.armed_start_sample = None
        deck.armed_press_audio_time = None
        deck.armed_target_beat = None

        other_id = "B" if deck.deck_id == "A" else "A"
        other = self.decks[other_id]
        if other.transport == "playing":
            self.master_deck = other_id
        elif other.transport != "armed":
            # Both decks stopped: release active beat grid so next start is immediate
            self.grid_active = False
            self.grid_origin_sample = None
            self.master_deck = None
            self._last_emitted_beat_index = None

        pending_events.append(
            self._make_event_locked(
                "deck_transport",
                {
                    "deck": deck.deck_id,
                    "action": "pause",
                    "previous_state": was_state,
                    "reason": reason,
                    "track_id": deck.track.id if deck.track else None,
                    "playhead_sec": round(deck.playhead_samples / float(self.sample_rate), 6),
                },
                monotonic_ts=m_ts,
                audio_time_sec=audio_t,
            )
        )

    def _handle_play_pause_locked(
        self,
        deck_id: str,
        m_ts: float,
        audio_t: float,
        pending_events: list[dict[str, Any]],
    ) -> bool:
        deck = self.decks[deck_id]
        if deck.track is None:
            return False

        # Playing or armed -> Pause / Cancel arm
        if deck.transport in ("playing", "armed"):
            self._pause_deck_locked(deck, m_ts, audio_t, pending_events)
            return True

        # Paused -> Start (immediate if solo or quantize=none; else quantized onto shared beat grid)
        other_id = "B" if deck_id == "A" else "A"
        other = self.decks[other_id]
        now_sample = self.audio_sample_index

        if not self.grid_active or other.transport != "playing":
            # Start immediately & anchor shared beat grid to this deck
            self.master_bpm = deck.track.bpm
            self.master_deck = deck_id
            self.grid_active = True
            playback_rate = self.master_bpm / deck.track.bpm  # 1.0
            cue_offset_from_downbeat_sec = (
                (deck.playhead_samples / float(self.sample_rate)) - deck.track.first_downbeat_sec
            ) / playback_rate
            self.grid_origin_sample = now_sample - int(round(cue_offset_from_downbeat_sec * self.sample_rate))
            self._last_emitted_beat_index = None

            deck.transport = "playing"
            deck._fade_in_remaining = deck._fade_in_total
            deck.armed_start_sample = None
            actual_t = now_sample / float(self.sample_rate)
            metrics = self._compute_start_metrics_locked(
                deck=deck,
                midi_press_audio_t=audio_t,
                scheduled_start_sample=now_sample,
                actual_start_sample=now_sample,
            )
            deck.last_start_metrics = metrics
            pending_events.append(
                self._make_event_locked(
                    "deck_transport",
                    {
                        "deck": deck_id,
                        "action": "play",
                        "quantized": False,
                        "track_id": deck.track.id,
                        "master_bpm": self.master_bpm,
                        "start_metrics": metrics,
                    },
                    monotonic_ts=m_ts,
                    audio_time_sec=actual_t,
                )
            )
            return True

        # Other deck IS playing on the shared beat grid!
        assert self.grid_origin_sample is not None
        beat_dur_samples = (60.0 / self.master_bpm) * self.sample_rate
        beats_per_bar = deck.track.beats_per_bar
        phrase_beats = beats_per_bar * deck.track.phrase_bars

        q_beats = {
            "none": 0,
            "beat": 1,
            "bar": beats_per_bar,
            "phrase": phrase_beats,
        }.get(self.quantize_mode, 1)

        if q_beats == 0:
            # Unquantized immediate start
            deck.transport = "playing"
            deck._fade_in_remaining = deck._fade_in_total
            actual_t = now_sample / float(self.sample_rate)
            metrics = self._compute_start_metrics_locked(
                deck=deck,
                midi_press_audio_t=audio_t,
                scheduled_start_sample=now_sample,
                actual_start_sample=now_sample,
            )
            deck.last_start_metrics = metrics
            pending_events.append(
                self._make_event_locked(
                    "deck_transport",
                    {
                        "deck": deck_id,
                        "action": "play",
                        "quantized": False,
                        "track_id": deck.track.id,
                        "master_bpm": self.master_bpm,
                        "start_metrics": metrics,
                    },
                    monotonic_ts=m_ts,
                    audio_time_sec=actual_t,
                )
            )
            return True

        # Quantized start onto shared beat grid
        elapsed_beats = (now_sample - self.grid_origin_sample) / beat_dur_samples
        prev_q_beat = math.floor(elapsed_beats / q_beats) * q_beats
        next_q_beat = prev_q_beat + q_beats
        prev_boundary_sample = self.grid_origin_sample + int(round(prev_q_beat * beat_dur_samples))
        next_boundary_sample = self.grid_origin_sample + int(round(next_q_beat * beat_dur_samples))

        late_samples = now_sample - prev_boundary_sample
        grace_samples = int(round((QUANTIZE_LATE_GRACE_MS / 1000.0) * self.sample_rate))

        if 0 <= late_samples <= grace_samples:
            # Late-catch slip-in: start immediately with playhead slipped forward to lock phase to prev boundary!
            playback_rate = self.master_bpm / deck.track.bpm
            n_samples = len(deck._audio_ref) if deck._audio_ref is not None else len(deck.track.audio)
            deck.playhead_samples = (
                deck.playhead_samples + late_samples * playback_rate
            ) % max(1, n_samples)
            deck.transport = "playing"
            deck._fade_in_remaining = deck._fade_in_total
            deck.armed_start_sample = None
            actual_t = now_sample / float(self.sample_rate)
            metrics = self._compute_start_metrics_locked(
                deck=deck,
                midi_press_audio_t=audio_t,
                scheduled_start_sample=prev_boundary_sample,
                actual_start_sample=now_sample,
                late_slip_samples=late_samples,
            )
            deck.last_start_metrics = metrics
            pending_events.append(
                self._make_event_locked(
                    "deck_transport",
                    {
                        "deck": deck_id,
                        "action": "play",
                        "quantized": True,
                        "quantize_strategy": "late_slip_catch",
                        "track_id": deck.track.id,
                        "master_bpm": self.master_bpm,
                        "start_metrics": metrics,
                    },
                    monotonic_ts=m_ts,
                    audio_time_sec=actual_t,
                )
            )
            return True

        # Arm for exact sample-accurate start at next_boundary_sample!
        deck.transport = "armed"
        deck.armed_start_sample = next_boundary_sample
        deck.armed_press_audio_time = audio_t
        deck.armed_target_beat = float(next_q_beat)
        scheduled_t = next_boundary_sample / float(self.sample_rate)
        pending_events.append(
            self._make_event_locked(
                "deck_armed",
                {
                    "deck": deck_id,
                    "track_id": deck.track.id,
                    "quantize_mode": self.quantize_mode,
                    "target_master_beat": float(next_q_beat),
                    "scheduled_start_audio_time_sec": round(scheduled_t, 6),
                    "wait_ms": round((scheduled_t - audio_t) * 1000.0, 2),
                },
                monotonic_ts=m_ts,
                audio_time_sec=audio_t,
            )
        )
        return True

    def _compute_start_metrics_locked(
        self,
        *,
        deck: DeckState,
        midi_press_audio_t: float,
        scheduled_start_sample: int,
        actual_start_sample: int,
        late_slip_samples: int = 0,
    ) -> dict[str, Any]:
        assert deck.track is not None
        beat_dur_sec = 60.0 / self.master_bpm
        bpb = deck.track.beats_per_bar
        phrase_beats = bpb * deck.track.phrase_bars
        origin_sec = (
            self.grid_origin_sample / float(self.sample_rate)
            if self.grid_origin_sample is not None
            else actual_start_sample / float(self.sample_rate)
        )
        # Effective grid launch time (accounts for late-slip catch so beat-grid alignment is exact)
        effective_grid_sample = actual_start_sample - late_slip_samples
        effective_grid_t = effective_grid_sample / float(self.sample_rate)
        actual_t = actual_start_sample / float(self.sample_rate)
        scheduled_t = scheduled_start_sample / float(self.sample_rate)

        master_beat = (effective_grid_t - origin_sec) / beat_dur_sec
        nearest_beat = round(master_beat)
        beat_grid_error_ms = (master_beat - nearest_beat) * beat_dur_sec * 1000.0

        nearest_phrase_beat = round(master_beat / phrase_beats) * phrase_beats
        phrase_error_beats = master_beat - nearest_phrase_beat
        phrase_alignment_error_ms = phrase_error_beats * beat_dur_sec * 1000.0

        beat_idx = max(0, int(round(master_beat)))
        bar_idx = beat_idx // bpb
        beat_in_bar = (beat_idx % bpb) + 1
        bar_in_phrase = (bar_idx % deck.track.phrase_bars) + 1
        phrase_idx = (bar_idx // deck.track.phrase_bars) + 1

        return {
            "midi_press_audio_time_sec": round(midi_press_audio_t, 6),
            "scheduled_start_audio_time_sec": round(scheduled_t, 6),
            "actual_start_audio_time_sec": round(actual_t, 6),
            "onset_error_ms": round((actual_t - scheduled_t) * 1000.0, 3),
            "beat_grid_phase_error_ms": round(beat_grid_error_ms, 3),
            "phrase_alignment_error_ms": round(phrase_alignment_error_ms, 3),
            "press_to_start_ms": round((actual_t - midi_press_audio_t) * 1000.0, 3),
            "master_beat_at_start": round(master_beat, 4),
            "master_phrase_at_start": phrase_idx,
            "master_bar_in_phrase_at_start": bar_in_phrase,
            "master_beat_in_bar_at_start": beat_in_bar,
        }

    # ------------------------------------------------------------------
    # Real-Time Audio Rendering (Called by CoreAudio or Offline Tests)
    # ------------------------------------------------------------------

    def seek_deck(self, deck_id: str, position_sec: float) -> dict[str, Any]:
        """Seek a deck playhead to position_sec (standalone/manual scrub only; disabled in judged_mode)."""
        with self._lock:
            if self.judged_mode:
                raise PermissionError("Judged mode active: seek disabled")
            if deck_id not in self.decks:
                raise KeyError(f"Unknown deck: {deck_id}")
            deck = self.decks[deck_id]
            if deck.track is None:
                raise ValueError(f"Deck {deck_id} has no track loaded")
            pos = max(0.0, min(float(position_sec), max(0.0, deck.track.duration_sec - 0.01)))
            deck.playhead_samples = pos * float(self.sample_rate)
            if self.grid_active and self.master_deck == deck_id and deck.transport == "playing":
                # Keep future quantized starts on the audible master after a seek.
                rate = self.master_bpm / deck.track.bpm if self.sync_enabled else 1.0
                beat_zero = deck.track.first_downbeat_sec * self.sample_rate
                self.grid_origin_sample = self.audio_sample_index - round((deck.playhead_samples - beat_zero) / rate)
                self._last_emitted_beat_index = None
            deck.eq_dsp.reset()
            self.move_capture.record_action(
                "seek",
                {"deck": deck_id, "position_sec": round(pos, 6)},
                audio_time_sec=self.audio_sample_index / float(self.sample_rate),
            )
            return self._deck_state_locked(deck, self._sync_state_locked())

    def _read_deck_samples_locked(self, deck: DeckState, frames: int, advance: bool = True) -> np.ndarray:
        """Read `frames` stereo samples from `deck.track` resampled at `master_bpm / native_bpm`."""
        track = deck.track
        audio = deck._audio_ref
        if track is None or audio is None or frames <= 0:
            return np.zeros((frames, CHANNELS), dtype=np.float32)

        n = len(audio)
        rate = self.master_bpm / track.bpm if self.sync_enabled else 1.0
        pos = (deck.playhead_samples + np.arange(frames, dtype=np.float64) * rate) % n
        idx0 = pos.astype(np.int64)
        idx1 = (idx0 + 1) % n
        frac = (pos - idx0).astype(np.float32)[:, None]
        out = audio[idx0] * (1.0 - frac) + audio[idx1] * frac

        if advance:
            deck.playhead_samples = float((deck.playhead_samples + frames * rate) % n)
        return out

    def render_block(self, frames: int = BLOCK_SIZE) -> np.ndarray:
        """Render one stereo float32 audio block, advance clock/beat grid, update meters, record WAV."""
        pending_events: list[dict[str, Any]] = []
        now_mono = time.monotonic()

        with self._lock:
            block_start = self.audio_sample_index
            block_end = block_start + frames
            self.anchor_audio_time_sec = block_start / float(self.sample_rate)
            self.anchor_monotonic_sec = now_mono

            xf_a, xf_b, _ = crossfader_gains(self.crossfader.raw)
            xf_gains = {"A": xf_a, "B": xf_b}

            deck_outputs: dict[str, np.ndarray] = {}
            for deck_id in ("A", "B"):
                deck = self.decks[deck_id]
                raw = np.zeros((frames, CHANNELS), dtype=np.float32)

                # Check sample-accurate armed quantized launch inside this block!
                if (
                    deck.transport == "armed"
                    and deck.armed_start_sample is not None
                    and deck.track is not None
                    and deck.armed_start_sample < block_end
                ):
                    offset = max(0, deck.armed_start_sample - block_start)
                    actual_start_sample = block_start + offset
                    deck.transport = "playing"
                    deck._fade_in_remaining = deck._fade_in_total
                    press_t = (
                        deck.armed_press_audio_time
                        if deck.armed_press_audio_time is not None
                        else actual_start_sample / float(self.sample_rate)
                    )
                    metrics = self._compute_start_metrics_locked(
                        deck=deck,
                        midi_press_audio_t=press_t,
                        scheduled_start_sample=deck.armed_start_sample,
                        actual_start_sample=actual_start_sample,
                    )
                    deck.last_start_metrics = metrics
                    deck.armed_start_sample = None
                    deck.armed_press_audio_time = None
                    deck.armed_target_beat = None

                    rem = frames - offset
                    if rem > 0:
                        chunk = self._read_deck_samples_locked(deck, rem, advance=True)
                        if deck._fade_in_remaining > 0:
                            n_f = min(rem, deck._fade_in_remaining)
                            start_frac = (deck._fade_in_total - deck._fade_in_remaining) / float(deck._fade_in_total)
                            end_frac = (deck._fade_in_total - deck._fade_in_remaining + n_f) / float(deck._fade_in_total)
                            ramp = np.linspace(start_frac, end_frac, n_f, dtype=np.float32)[:, None]
                            chunk[:n_f] *= ramp
                            deck._fade_in_remaining -= n_f
                        raw[offset:] = chunk

                    pending_events.append(
                        self._make_event_locked(
                            "deck_transport",
                            {
                                "deck": deck_id,
                                "action": "play",
                                "quantized": True,
                                "quantize_strategy": "armed_sample_accurate",
                                "track_id": deck.track.id,
                                "master_bpm": self.master_bpm,
                                "start_metrics": metrics,
                            },
                            monotonic_ts=now_mono,
                            audio_time_sec=actual_start_sample / float(self.sample_rate),
                        )
                    )

                elif deck.transport == "playing" and deck.track is not None:
                    raw = self._read_deck_samples_locked(deck, frames, advance=True)
                    if deck._fade_in_remaining > 0:
                        n_f = min(frames, deck._fade_in_remaining)
                        start_frac = (deck._fade_in_total - deck._fade_in_remaining) / float(deck._fade_in_total)
                        end_frac = (deck._fade_in_total - deck._fade_in_remaining + n_f) / float(deck._fade_in_total)
                        ramp = np.linspace(start_frac, end_frac, n_f, dtype=np.float32)[:, None]
                        raw[:n_f] *= ramp
                        deck._fade_in_remaining -= n_f

                elif deck._fade_out_buf is not None:
                    buf = deck._fade_out_buf
                    n_f = min(frames, len(buf))
                    raw[:n_f] = buf[:n_f]
                    deck._fade_out_buf = buf[n_f:] if len(buf) > n_f else None

                # Per-sample smoothed gains (trim, 3-band EQ, channel fader, crossfader)
                g_trim = deck.trim_smoother.next_block(trim_gain(deck.trim.raw), frames)
                g_low = deck.eq_low_smoother.next_block(eq_band_gain(deck.eq_low.raw), frames)
                g_mid = deck.eq_mid_smoother.next_block(eq_band_gain(deck.eq_mid.raw), frames)
                g_high = deck.eq_high_smoother.next_block(eq_band_gain(deck.eq_high.raw), frames)
                g_fader = deck.fader_smoother.next_block(channel_fader_gain(deck.channel_fader.raw), frames)
                g_xf = deck.xfade_smoother.next_block(xf_gains[deck_id], frames)

                trimmed = raw.astype(np.float64) * g_trim
                eq_sum, low_out, mid_out, high_out = deck.eq_dsp.process(trimmed, g_low, g_mid, g_high)

                # Pre-fader meter (post-trim, post-EQ, pre-fader — like real DDJ-FLX4 channel LEDs)
                pre_rms, pre_peak = block_rms_peak(eq_sum)

                post_scale = g_fader * g_xf
                post = eq_sum * post_scale
                post_rms, post_peak = block_rms_peak(post)

                lo_rms, _ = block_rms_peak(low_out * post_scale)
                mi_rms, _ = block_rms_peak(mid_out * post_scale)
                hi_rms, _ = block_rms_peak(high_out * post_scale)

                deck.meters.update(pre_rms, pre_peak, post_rms, post_peak, lo_rms, mi_rms, hi_rms)

                deck_outputs[deck_id] = post

            summed = deck_outputs["A"] + deck_outputs["B"]
            master_out, clipped = apply_master_headroom_and_limiter(summed)

            # Master metering (overall + 3-band spectral energy on actual master output)
            m_rms, m_peak = block_rms_peak(master_out)
            m_lo, m_mi, m_hi = self.master_eq_analyzer.split_bands(master_out)
            m_lo_rms, _ = block_rms_peak(m_lo)
            m_mi_rms, _ = block_rms_peak(m_mi)
            m_hi_rms, _ = block_rms_peak(m_hi)

            self.master_meters.update(m_rms, m_peak, m_lo_rms, m_mi_rms, m_hi_rms, clipped)

            # Feed non-blocking WAV recorder
            self.recorder.push_audio_block(master_out)

            # Advance authoritative audio sample clock
            self.audio_sample_index = block_end

            # Emit beat_tick event whenever shared beat grid crosses an integer beat
            if self.grid_active and self.grid_origin_sample is not None:
                beat_dur_samples = (60.0 / self.master_bpm) * self.sample_rate
                cur_beat_idx = int(math.floor((block_end - self.grid_origin_sample) / beat_dur_samples))
                if cur_beat_idx >= 0 and (
                    self._last_emitted_beat_index is None or cur_beat_idx > self._last_emitted_beat_index
                ):
                    self._last_emitted_beat_index = cur_beat_idx
                    bpb = 4
                    phrase_bars = 4
                    bar_idx = cur_beat_idx // bpb
                    beat_in_bar = (cur_beat_idx % bpb) + 1
                    bar_in_phrase = (bar_idx % phrase_bars) + 1
                    phrase_idx = (bar_idx // phrase_bars) + 1
                    beat_in_phrase = (cur_beat_idx % (bpb * phrase_bars)) + 1
                    beat_sample = self.grid_origin_sample + int(round(cur_beat_idx * beat_dur_samples))
                    next_beat_t = (self.grid_origin_sample + (cur_beat_idx + 1) * beat_dur_samples) / float(self.sample_rate)
                    phrase_beats = bpb * phrase_bars
                    next_phrase_beat = ((cur_beat_idx // phrase_beats) + 1) * phrase_beats
                    next_phrase_t = (self.grid_origin_sample + next_phrase_beat * beat_dur_samples) / float(self.sample_rate)

                    pending_events.append(
                        self._make_event_locked(
                            "beat_tick",
                            {
                                "beat_index": cur_beat_idx,
                                "bar": bar_idx + 1,
                                "beat_in_bar": beat_in_bar,
                                "phrase": phrase_idx,
                                "bar_in_phrase": bar_in_phrase,
                                "beat_in_phrase": beat_in_phrase,
                                "is_bar_boundary": (beat_in_bar == 1),
                                "is_phrase_boundary": (bar_in_phrase == 1 and beat_in_bar == 1),
                                "master_bpm": self.master_bpm,
                                "beat_audio_time_sec": round(beat_sample / float(self.sample_rate), 6),
                                "next_beat_boundary_audio_time_sec": round(next_beat_t, 6),
                                "next_phrase_boundary_audio_time_sec": round(next_phrase_t, 6),
                            },
                            monotonic_ts=now_mono,
                            audio_time_sec=beat_sample / float(self.sample_rate),
                        )
                    )

        self._dispatch_events(pending_events)
        return master_out

    # ------------------------------------------------------------------
    # State Serialization (GET /state and WS snapshot)
    # ------------------------------------------------------------------

    def _audio_status_locked(self) -> dict[str, Any]:
        return {
            "enabled": self._audio_enabled,
            "running": self._audio_enabled,
            "backend": self._audio_backend,
            "output_device_id": self._output_device_id,
            "output_device_name": self._get_output_device_name(self._output_device_id),
            "available_outputs": self.list_audio_outputs(),
            "headroom_db": MASTER_HEADROOM_DB,
            "underrun_count": self._underrun_count,
            "recording": self.recorder.status_unlocked(),
        }

    def _sync_state_locked(self) -> dict[str, Any]:
        beat_dur = 60.0 / self.master_bpm
        bpb = 4
        phrase_bars = 4
        phrase_beats = bpb * phrase_bars
        bar_dur = beat_dur * bpb
        phrase_dur = beat_dur * phrase_beats

        if not self.grid_active or self.grid_origin_sample is None:
            return {
                "sync_enabled": self.sync_enabled,
                "master_bpm": round(self.master_bpm, 3),
                "master_deck": self.master_deck,
                "grid_active": False,
                "grid_origin_audio_time_sec": None,
                "quantize_mode": self.quantize_mode,
                "quantize_late_grace_ms": QUANTIZE_LATE_GRACE_MS,
                "beat_duration_sec": round(beat_dur, 6),
                "bar_duration_sec": round(bar_dur, 6),
                "phrase_duration_sec": round(phrase_dur, 6),
                "master_beat_total": 0.0,
                "master_bar": 1,
                "master_beat_in_bar": 1,
                "master_phrase": 1,
                "master_bar_in_phrase": 1,
                "master_beat_in_phrase": 1,
                "beat_phase": 0.0,
                "bar_phase": 0.0,
                "phrase_phase": 0.0,
                "next_beat_boundary_audio_time_sec": None,
                "next_bar_boundary_audio_time_sec": None,
                "next_phrase_boundary_audio_time_sec": None,
                "next_boundary_audio_time_sec": None,
            }

        audio_t = self.audio_sample_index / float(self.sample_rate)
        origin_t = self.grid_origin_sample / float(self.sample_rate)
        beat_total = max(0.0, (audio_t - origin_t) / beat_dur)
        beat_int = int(math.floor(beat_total))
        bar_int = beat_int // bpb
        beat_in_bar = (beat_int % bpb) + 1
        bar_in_phrase = (bar_int % phrase_bars) + 1
        phrase_int = (bar_int // phrase_bars) + 1
        beat_in_phrase = (beat_int % phrase_beats) + 1

        beat_phase = beat_total - beat_int
        bar_phase = (beat_total % bpb) / float(bpb)
        phrase_phase = (beat_total % phrase_beats) / float(phrase_beats)

        next_beat_t = origin_t + (beat_int + 1) * beat_dur
        next_bar_t = origin_t + ((bar_int + 1) * bpb) * beat_dur
        next_phrase_t = origin_t + (((beat_int // phrase_beats) + 1) * phrase_beats) * beat_dur

        q_next = {
            "none": audio_t,
            "beat": next_beat_t,
            "bar": next_bar_t,
            "phrase": next_phrase_t,
        }.get(self.quantize_mode, next_beat_t)

        return {
            "sync_enabled": self.sync_enabled,
            "master_bpm": round(self.master_bpm, 3),
            "master_deck": self.master_deck,
            "grid_active": True,
            "grid_origin_audio_time_sec": round(origin_t, 6),
            "quantize_mode": self.quantize_mode,
            "quantize_late_grace_ms": QUANTIZE_LATE_GRACE_MS,
            "beat_duration_sec": round(beat_dur, 6),
            "bar_duration_sec": round(bar_dur, 6),
            "phrase_duration_sec": round(phrase_dur, 6),
            "master_beat_total": round(beat_total, 4),
            "master_bar": bar_int + 1,
            "master_beat_in_bar": beat_in_bar,
            "master_phrase": phrase_int,
            "master_bar_in_phrase": bar_in_phrase,
            "master_beat_in_phrase": beat_in_phrase,
            "beat_phase": round(beat_phase, 4),
            "bar_phase": round(bar_phase, 4),
            "phrase_phase": round(phrase_phase, 4),
            "next_beat_boundary_audio_time_sec": round(next_beat_t, 6),
            "next_bar_boundary_audio_time_sec": round(next_bar_t, 6),
            "next_phrase_boundary_audio_time_sec": round(next_phrase_t, 6),
            "next_boundary_audio_time_sec": round(q_next, 6),
        }

    def _deck_state_locked(self, deck: DeckState, sync_info: dict[str, Any]) -> dict[str, Any]:
        track = deck.track
        if track is None:
            return {
                "deck": deck.deck_id,
                "loaded_track_id": None,
                "loaded_track_title": None,
                "loaded_track_artist": None,
                "loaded_track_album": None,
                "loaded_track_key": None,
                "loaded_track_camelot": None,
                "loaded_track_has_cover": False,
                "first_downbeat_sec": 0.0,
                "beats_per_bar": 4,
                "phrase_bars": 4,
                "transport": "empty",
                "playing": False,
                "armed": False,
                "scheduled_start_audio_time_sec": None,
                "cue_sec": 0.0,
                "playhead_sec": 0.0,
                "duration_sec": 0.0,
                "native_bpm": None,
                "effective_bpm": None,
                "playback_rate": 1.0,
                "beat_total": 0.0,
                "beat": 1,
                "bar": 1,
                "phrase": 1,
                "bar_in_phrase": 1,
                "beat_in_phrase": 1,
                "beat_phase": 0.0,
                "bar_phase": 0.0,
                "phrase_phase": 0.0,
                "phase_offset_beats": 0.0,
                "next_beat_boundary_audio_time_sec": None,
                "next_bar_boundary_audio_time_sec": None,
                "next_phrase_boundary_audio_time_sec": None,
                "current_section": None,
                "next_section": None,
                "last_start_metrics": deck.last_start_metrics,
                "load_rejected_count": deck.load_rejected_count,
                "audible": False,
            }

        eff_bpm = self.master_bpm if (self.sync_enabled and self.grid_active) else track.bpm
        rate = eff_bpm / track.bpm
        playhead_sec = deck.playhead_samples / float(self.sample_rate)
        native_beat_dur = 60.0 / track.bpm
        eff_beat_dur = 60.0 / eff_bpm
        beat_total = (playhead_sec - track.first_downbeat_sec) / native_beat_dur
        bpb = track.beats_per_bar
        pb = track.phrase_bars
        phrase_beats = bpb * pb

        beat_floor = int(math.floor(beat_total))
        beat_phase = beat_total - beat_floor
        bar_idx = beat_floor // bpb
        beat_in_bar = (beat_floor % bpb) + 1
        bar_in_phrase = (bar_idx % pb) + 1
        phrase_idx = (bar_idx // pb) + 1
        beat_in_phrase = (beat_floor % phrase_beats) + 1
        bar_phase = (beat_total % bpb) / float(bpb)
        phrase_phase = (beat_total % phrase_beats) / float(phrase_beats)

        audio_t = self.audio_sample_index / float(self.sample_rate)
        if deck.transport == "playing":
            next_beat_t = audio_t + (1.0 - beat_phase) * eff_beat_dur
            next_bar_t = audio_t + (bpb - (beat_total % bpb)) * eff_beat_dur
            next_phrase_t = audio_t + (phrase_beats - (beat_total % phrase_beats)) * eff_beat_dur
        else:
            next_beat_t = sync_info["next_beat_boundary_audio_time_sec"]
            next_bar_t = sync_info["next_bar_boundary_audio_time_sec"]
            next_phrase_t = sync_info["next_phrase_boundary_audio_time_sec"]

        if sync_info["grid_active"]:
            diff = beat_phase - sync_info["beat_phase"]
            phase_offset = ((diff + 0.5) % 1.0) - 0.5
        else:
            phase_offset = 0.0

        audible = (
            deck.transport == "playing"
            and linear_to_dbfs(deck.meters.post_fader_rms_linear) > -50.0
        )

        # Resolve current & next analyzed structural section (Intro / Body / Break / Outro)
        current_section: dict[str, Any] | None = None
        next_section: dict[str, Any] | None = None
        if track.sections:
            cur_idx = 0
            for idx_s, sec in enumerate(track.sections):
                if playhead_sec >= float(sec["start_sec"]) - 0.001:
                    cur_idx = idx_s
                else:
                    break
            cs = track.sections[cur_idx]
            rem_beats = max(0.0, float(cs["end_beat"]) - beat_total)
            current_section = {
                "index": cs["index"],
                "type": cs["type"],
                "label": cs["label"],
                "color": cs["color"],
                "start_bar": cs["start_bar"],
                "end_bar": cs["end_bar"],
                "bars_remaining": round(rem_beats / float(max(1, bpb)), 2),
            }
            if cur_idx + 1 < len(track.sections):
                ns = track.sections[cur_idx + 1]
                beats_until = max(0.0, float(ns["start_beat"]) - beat_total)
                next_sec_audio_t = (
                    round(audio_t + beats_until * eff_beat_dur, 6)
                    if deck.transport == "playing"
                    else None
                )
                next_section = {
                    "index": ns["index"],
                    "type": ns["type"],
                    "label": ns["label"],
                    "color": ns["color"],
                    "start_bar": ns["start_bar"],
                    "start_sec": ns["start_sec"],
                    "bars_until": round(beats_until / float(max(1, bpb)), 2),
                    "audio_time_sec": next_sec_audio_t,
                }

        return {
            "deck": deck.deck_id,
            "loaded_track_id": track.id,
            "loaded_track_title": track.title,
            "loaded_track_artist": track.artist,
            "loaded_track_album": track.album,
            "loaded_track_key": track.key,
            "loaded_track_camelot": track.camelot,
            "loaded_track_has_cover": bool(track.cover_path and Path(track.cover_path).exists()),
            "first_downbeat_sec": round(track.first_downbeat_sec, 4),
            "beats_per_bar": track.beats_per_bar,
            "phrase_bars": track.phrase_bars,
            "transport": deck.transport,
            "playing": deck.transport == "playing",
            "armed": deck.transport == "armed",
            "scheduled_start_audio_time_sec": (
                round(deck.armed_start_sample / float(self.sample_rate), 6)
                if deck.armed_start_sample is not None
                else None
            ),
            "cue_sec": round(track.entry_cue_sec, 4),
            "playhead_sec": round(playhead_sec, 4),
            "duration_sec": round(track.duration_sec, 4),
            "native_bpm": round(track.bpm, 3),
            "effective_bpm": round(eff_bpm, 3),
            "playback_rate": round(rate, 6),
            "beat_total": round(beat_total, 4),
            "beat": beat_in_bar,
            "bar": bar_idx + 1,
            "phrase": phrase_idx,
            "bar_in_phrase": bar_in_phrase,
            "beat_in_phrase": beat_in_phrase,
            "beat_phase": round(beat_phase, 4),
            "bar_phase": round(bar_phase, 4),
            "phrase_phase": round(phrase_phase, 4),
            "phase_offset_beats": round(phase_offset, 4),
            "next_beat_boundary_audio_time_sec": round(next_beat_t, 6) if next_beat_t is not None else None,
            "next_bar_boundary_audio_time_sec": round(next_bar_t, 6) if next_bar_t is not None else None,
            "next_phrase_boundary_audio_time_sec": round(next_phrase_t, 6) if next_phrase_t is not None else None,
            "current_section": current_section,
            "next_section": next_section,
            "last_start_metrics": deck.last_start_metrics,
            "load_rejected_count": deck.load_rejected_count,
            "audible": audible,
        }

    def _applied_deck_mixer_locked(self, deck: DeckState, xf_gain: float) -> dict[str, Any]:
        ch_g = channel_fader_gain(deck.channel_fader.raw)
        lo_g = eq_band_gain(deck.eq_low.raw)
        mi_g = eq_band_gain(deck.eq_mid.raw)
        hi_g = eq_band_gain(deck.eq_high.raw)
        tr_g = trim_gain(deck.trim.raw)
        return {
            "channel_gain": round(ch_g, 6),
            "channel_gain_smoothed": round(deck.fader_smoother.value, 6),
            "eq_low_gain": round(lo_g, 6),
            "eq_mid_gain": round(mi_g, 6),
            "eq_high_gain": round(hi_g, 6),
            "eq_low_db": round(linear_to_dbfs(lo_g), 2),
            "eq_mid_db": round(linear_to_dbfs(mi_g), 2),
            "eq_high_db": round(linear_to_dbfs(hi_g), 2),
            "trim_gain": round(tr_g, 6),
            "crossfader_gain": round(xf_gain, 6),
            "effective_gain": round(ch_g * tr_g * xf_gain, 6),
        }

    def get_state_locked(self, include_waveforms: bool = False) -> dict[str, Any]:
        now_mono = time.monotonic()
        audio_t = self.audio_sample_index / float(self.sample_rate)
        sync_info = self._sync_state_locked()
        xf_a, xf_b, xf_pos = crossfader_gains(self.crossfader.raw)

        active_tracks = self.library.get_playlist_tracks(self.active_playlist_id)
        active_ids = [t.id for t in active_tracks]
        hl_idx = active_ids.index(self.highlighted_track_id) if self.highlighted_track_id in active_ids else 0
        hl_id = active_tracks[hl_idx].id if active_tracks else None

        return {
            "schema_version": "1.0",
            "judged_mode": self.judged_mode,
            "event_seq": self._event_seq,
            "clock": {
                "sample_rate": self.sample_rate,
                "block_size": self.block_size,
                "audio_sample_index": self.audio_sample_index,
                "audio_time_sec": round(audio_t, 6),
                "host_monotonic_sec": round(now_mono, 6),
                "anchor_audio_time_sec": round(self.anchor_audio_time_sec, 6),
                "anchor_monotonic_sec": round(self.anchor_monotonic_sec, 6),
                "units": {
                    "time": "seconds",
                    "tempo": "bpm",
                    "level": "dbfs",
                    "midi_14bit": "0..16383",
                    "phase": "0..1_cycles",
                },
                "relation": "audio_time_sec(t_mono) = anchor_audio_time_sec + (t_mono - anchor_monotonic_sec)",
            },
            "audio": self._audio_status_locked(),
            "capture": self.move_capture.status(),
            "midi": {
                **self.midi_status_info,
                "last_midi_event": self.last_midi_event,
            },
            "library": {
                "active_playlist_id": self.active_playlist_id,
                "active_playlist_name": self.library.get_playlist_name(self.active_playlist_id),
                "playlists": self.library.list_playlists(),
                "highlighted_track_id": hl_id,
                "highlighted_index": hl_idx,
                "tracks": [t.to_dict(include_waveform=include_waveforms) for t in active_tracks],
            },
            "sync": sync_info,
            "decks": {
                "A": self._deck_state_locked(self.decks["A"], sync_info),
                "B": self._deck_state_locked(self.decks["B"], sync_info),
            },
            "measured_midi": {
                "deck_a": {
                    "channel_fader": self.decks["A"].channel_fader.to_dict(),
                    "eq_low": self.decks["A"].eq_low.to_dict(),
                    "eq_mid": self.decks["A"].eq_mid.to_dict(),
                    "eq_high": self.decks["A"].eq_high.to_dict(),
                    "trim": self.decks["A"].trim.to_dict(),
                },
                "deck_b": {
                    "channel_fader": self.decks["B"].channel_fader.to_dict(),
                    "eq_low": self.decks["B"].eq_low.to_dict(),
                    "eq_mid": self.decks["B"].eq_mid.to_dict(),
                    "eq_high": self.decks["B"].eq_high.to_dict(),
                    "trim": self.decks["B"].trim.to_dict(),
                },
                "crossfader": self.crossfader.to_dict(),
            },
            "applied_mixer": {
                "deck_a": self._applied_deck_mixer_locked(self.decks["A"], xf_a),
                "deck_b": self._applied_deck_mixer_locked(self.decks["B"], xf_b),
                "crossfader_position": round(xf_pos, 6),
                "master_headroom_gain": round(MASTER_HEADROOM_GAIN, 6),
                "master_headroom_db": MASTER_HEADROOM_DB,
            },
            "meters": {
                "deck_a": self.decks["A"].meters.to_dict(),
                "deck_b": self.decks["B"].meters.to_dict(),
                "master": self.master_meters.to_dict(),
            },
        }

    def get_state(self, include_waveforms: bool = False) -> dict[str, Any]:
        with self._lock:
            return self.get_state_locked(include_waveforms=include_waveforms)

    def get_telemetry(self) -> dict[str, Any]:
        """Lightweight high-rate telemetry snapshot (meters, playheads, beat phase, clock)."""
        with self._lock:
            now_mono = time.monotonic()
            audio_t = self.audio_sample_index / float(self.sample_rate)
            sync_info = self._sync_state_locked()
            return {
                "clock": {
                    "audio_sample_index": self.audio_sample_index,
                    "audio_time_sec": round(audio_t, 6),
                    "host_monotonic_sec": round(now_mono, 6),
                    "anchor_audio_time_sec": round(self.anchor_audio_time_sec, 6),
                    "anchor_monotonic_sec": round(self.anchor_monotonic_sec, 6),
                },
                "sync": sync_info,
                "decks": {
                    "A": self._deck_state_locked(self.decks["A"], sync_info),
                    "B": self._deck_state_locked(self.decks["B"], sync_info),
                },
                "meters": {
                    "deck_a": self.decks["A"].meters.to_dict(),
                    "deck_b": self.decks["B"].meters.to_dict(),
                    "master": self.master_meters.to_dict(),
                },
                "recording": self.recorder.status_unlocked(),
                "capture": self.move_capture.status(),
            }

    def shutdown(self) -> None:
        self.stop_recording()
        self.disable_audio()
