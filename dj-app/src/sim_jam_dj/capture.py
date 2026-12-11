"""JSON performance move/action capture and deterministic offline post-hoc WAV renderer."""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf

from .config import ARTIFACTS_DIR, BLOCK_SIZE, CHANNELS, SAMPLE_RATE
from .dsp import linear_to_dbfs

if TYPE_CHECKING:
    from .engine import DJEngine
    from .tracks import TrackLibrary

CAPTURES_DIR = ARTIFACTS_DIR / "captures"
BOUNCES_DIR = ARTIFACTS_DIR / "bounces"
CAPTURE_SCHEMA_VERSION = "1.0"


class MoveCaptureRecorder:
    """Captures MIDI moves and deck/playlist actions as timestamped JSON for post-hoc rendering."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: bool = False
        self._include_unchanged: bool = False
        self._path: Path | None = None
        self._last_capture_path: Path | None = None
        self._start_mono: float = 0.0
        self._start_audio_t: float = 0.0
        self._use_audio_clock: bool = False
        self._initial_state: dict[str, Any] = {}
        self._moves: list[dict[str, Any]] = []
        self._last_cc14_seen: dict[str, int] = {}

    def resolve_output_path(self, path: str | Path | None = None) -> Path:
        CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = (
            Path(path).expanduser().resolve()
            if path
            else (CAPTURES_DIR / f"sim_jam_capture_{int(time.time())}.json").resolve()
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        return out_path

    def start_from_state(
        self,
        state_snapshot: dict[str, Any],
        out_path: Path,
        *,
        include_unchanged: bool = False,
    ) -> dict[str, Any]:
        """Begin capturing using an already-taken engine state snapshot (no engine lock callback)."""
        with self._lock:
            st = state_snapshot
            self._active = True
            self._include_unchanged = bool(include_unchanged)
            self._path = out_path
            self._start_mono = float(st["clock"]["host_monotonic_sec"])
            self._start_audio_t = float(st["clock"]["audio_time_sec"])
            self._use_audio_clock = bool(st["audio"]["enabled"])
            self._moves = []
            self._last_cc14_seen = {}

            # Snapshot initial state cleanly so offline bounce reproduces the exact starting point
            mm = st["measured_midi"]
            decks_init = {}
            for d_id in ("A", "B"):
                dk = st["decks"][d_id]
                decks_init[d_id] = {
                    "loaded_track_id": dk["loaded_track_id"],
                    "transport": dk["transport"],
                    "playhead_sec": dk["playhead_sec"],
                }

            self._initial_state = {
                "active_playlist_id": st["library"]["active_playlist_id"],
                "highlighted_track_id": st["library"]["highlighted_track_id"],
                "quantize_mode": st["sync"]["quantize_mode"],
                "master_bpm": st["sync"]["master_bpm"],
                "sync_enabled": st["sync"]["sync_enabled"],
                "mixer": {
                    "crossfader": int(mm["crossfader"]["raw"]),
                    "deck_a": {
                        "channel_fader": int(mm["deck_a"]["channel_fader"]["raw"]),
                        "eq_low": int(mm["deck_a"]["eq_low"]["raw"]),
                        "eq_mid": int(mm["deck_a"]["eq_mid"]["raw"]),
                        "eq_high": int(mm["deck_a"]["eq_high"]["raw"]),
                        "trim": int(mm["deck_a"]["trim"]["raw"]),
                    },
                    "deck_b": {
                        "channel_fader": int(mm["deck_b"]["channel_fader"]["raw"]),
                        "eq_low": int(mm["deck_b"]["eq_low"]["raw"]),
                        "eq_mid": int(mm["deck_b"]["eq_mid"]["raw"]),
                        "eq_high": int(mm["deck_b"]["eq_high"]["raw"]),
                        "trim": int(mm["deck_b"]["trim"]["raw"]),
                    },
                },
                "decks": decks_init,
            }
            return self._status_locked()

    def _rel_time_locked(self, monotonic_ts: float, audio_time_sec: float | None) -> float:
        if self._use_audio_clock and audio_time_sec is not None:
            return round(max(0.0, audio_time_sec - self._start_audio_t), 6)
        return round(max(0.0, monotonic_ts - self._start_mono), 6)

    def record_midi_control(
        self,
        *,
        midi_summary: dict[str, Any],
        monotonic_ts: float,
        audio_time_sec: float,
    ) -> None:
        with self._lock:
            if not self._active:
                return
            kind = midi_summary.get("kind")
            qname = str(midi_summary.get("qualified_name", ""))
            raw_val = int(midi_summary.get("raw_value", 0))

            # Skip redundant unchanged 14-bit repeats (e.g. 1Hz CoreMIDI hardware heartbeat)
            # unless include_unchanged=True, so captured JSON scripts remain clean and compact.
            if kind == "cc14" and not self._include_unchanged:
                prev = self._last_cc14_seen.get(qname)
                if prev == raw_val:
                    return
                self._last_cc14_seen[qname] = raw_val

            t_sec = self._rel_time_locked(monotonic_ts, audio_time_sec)
            entry: dict[str, Any] = {
                "t_sec": t_sec,
                "type": "midi",
                "source": midi_summary.get("source", "coremidi"),
                "control": midi_summary.get("control"),
                "deck": midi_summary.get("deck"),
                "kind": kind,
                "raw_value": raw_val,
                "raw_bytes": midi_summary.get("raw_bytes", []),
                "raw_hex": midi_summary.get("raw_hex", []),
            }
            if midi_summary.get("delta") is not None:
                entry["delta"] = midi_summary["delta"]
            if midi_summary.get("edge") is not None:
                entry["edge"] = midi_summary["edge"]
            self._moves.append(entry)

    def record_action(
        self,
        action_type: str,
        payload: dict[str, Any],
        *,
        monotonic_ts: float | None = None,
        audio_time_sec: float | None = None,
    ) -> None:
        with self._lock:
            if not self._active:
                return
            m_ts = time.monotonic() if monotonic_ts is None else monotonic_ts
            t_sec = self._rel_time_locked(m_ts, audio_time_sec)
            self._moves.append({"t_sec": t_sec, "type": action_type, **payload})

    def finalize_stop(
        self, now_mono: float, now_audio: float
    ) -> tuple[Path | None, dict[str, Any] | None, dict[str, Any]]:
        """Stop capturing in memory (no disk I/O or engine lock callback) and return (path, doc, status)."""
        with self._lock:
            if not self._active or self._path is None:
                return None, None, self._status_locked()

            duration_sec = self._rel_time_locked(now_mono, now_audio)
            if self._moves:
                duration_sec = max(duration_sec, float(self._moves[-1]["t_sec"]))

            doc: dict[str, Any] = {
                "schema_version": CAPTURE_SCHEMA_VERSION,
                "created_at_epoch": round(time.time(), 3),
                "sample_rate": SAMPLE_RATE,
                "clock_source": "audio" if self._use_audio_clock else "monotonic",
                "duration_sec": round(duration_sec, 4),
                "move_count": len(self._moves),
                "initial_state": self._initial_state,
                "moves": list(self._moves),
            }
            out_path = self._path
            self._last_capture_path = out_path
            self._active = False
            res = self._status_locked()
            res["duration_sec"] = doc["duration_sec"]
            res["saved_path"] = str(out_path)
            return out_path, doc, res

    def _status_locked(self) -> dict[str, Any]:
        dur = 0.0
        if self._active:
            dur = max(0.0, time.monotonic() - self._start_mono)
        return {
            "active": self._active,
            "path": str(self._path) if self._path else None,
            "last_capture_path": str(self._last_capture_path) if self._last_capture_path else None,
            "move_count": len(self._moves),
            "duration_sec": round(dur, 3),
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()


def list_saved_captures() -> list[dict[str, Any]]:
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for p in sorted(CAPTURES_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            items.append(
                {
                    "name": p.name,
                    "path": str(p.resolve()),
                    "duration_sec": float(doc.get("duration_sec", 0.0)),
                    "move_count": int(doc.get("move_count", len(doc.get("moves", [])))),
                    "created_at_epoch": doc.get("created_at_epoch"),
                }
            )
        except Exception:
            continue
    return items


def render_capture_to_wav(
    capture: str | Path | dict[str, Any],
    output_wav_path: str | Path | None = None,
    *,
    library: "TrackLibrary | None" = None,
    tail_sec: float = 0.0,
) -> dict[str, Any]:
    """Deterministically bounce a captured JSON performance to a stereo 48 kHz WAV offline.

    Replays every captured raw Pioneer FLX4 MIDI packet and action through an isolated DJEngine
    at exact sample positions — faster than real time, zero CoreAudio dependency, and DSP-identical
    to live playback.
    """
    from .dsp import crossfader_gains
    from .engine import DJEngine

    t_wall0 = time.perf_counter()

    if isinstance(capture, (str, Path)):
        cap_path = Path(capture).expanduser().resolve()
        doc = json.loads(cap_path.read_text(encoding="utf-8"))
        stem = cap_path.stem
    else:
        doc = capture
        stem = f"bounce_{int(time.time())}"

    if output_wav_path is None:
        BOUNCES_DIR.mkdir(parents=True, exist_ok=True)
        out_path = (BOUNCES_DIR / f"{stem}_bounce.wav").resolve()
    else:
        out_path = Path(output_wav_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

    # Fresh isolated engine sharing the already-loaded TrackLibrary (fast!)
    eng = DJEngine(library=library)
    init = doc.get("initial_state") or {}
    q_mode = init.get("quantize_mode", "beat")
    eng.reset(judged_mode=False, quantize_mode=q_mode, reset_clock=True, preset="test")

    # Restore initial playlist & library highlight
    pl_id = init.get("active_playlist_id")
    if pl_id and (pl_id == "all" or pl_id in eng.library.playlists):
        eng.select_playlist(pl_id)
    hl_id = init.get("highlighted_track_id")
    if hl_id:
        active_tracks = eng.library.get_playlist_tracks(eng.active_playlist_id)
        ids = [t.id for t in active_tracks]
        if hl_id in ids:
            eng.highlighted_track_id = hl_id
            eng.highlighted_index = ids.index(hl_id)

    # Restore initial mixer positions immediately (smoothers snapped cleanly to initial values)
    mixer = init.get("mixer") or {}
    if "crossfader" in mixer:
        eng.crossfader.raw = int(mixer["crossfader"])
    for key, d_id in (("deck_a", "A"), ("deck_b", "B")):
        dm = mixer.get(key) or {}
        dk = eng.decks[d_id]
        for attr in ("channel_fader", "eq_low", "eq_mid", "eq_high", "trim"):
            if attr in dm:
                getattr(dk, attr).raw = int(dm[attr])
    ga, gb, _ = crossfader_gains(eng.crossfader.raw)
    eng.decks["A"].sync_smoothers_immediate(ga)
    eng.decks["B"].sync_smoothers_immediate(gb)

    # Restore any pre-loaded decks from capture start
    init_decks = init.get("decks") or {}
    for d_id in ("A", "B"):
        dk_init = init_decks.get(d_id) or {}
        tid = dk_init.get("loaded_track_id")
        if tid:
            tr = eng.library.get(tid)
            if tr is not None:
                dk = eng.decks[d_id]
                dk.track = tr
                dk._audio_ref = tr.get_audio()
                dk.playhead_samples = float(dk_init.get("playhead_sec", tr.entry_cue_sec)) * SAMPLE_RATE
                dk.transport = "paused"
                if dk_init.get("transport") == "playing":
                    # Start seamlessly at t=0
                    eng.handle_raw_midi_message([0x90 if d_id == "A" else 0x91, 0x0B, 0x7F], source="coremidi")
                    eng.handle_raw_midi_message([0x90 if d_id == "A" else 0x91, 0x0B, 0x00], source="coremidi")

    # Sort moves by exact target sample index
    raw_moves = list(doc.get("moves") or [])
    scheduled: list[tuple[int, int, dict[str, Any]]] = []
    for idx, mv in enumerate(raw_moves):
        samp = max(0, int(round(float(mv.get("t_sec", 0.0)) * SAMPLE_RATE)))
        scheduled.append((samp, idx, mv))
    scheduled.sort(key=lambda item: (item[0], item[1]))

    doc_dur = float(doc.get("duration_sec", 0.0))
    last_move_sec = max((float(m.get("t_sec", 0.0)) for m in raw_moves), default=0.0)
    total_dur_sec = max(doc_dur, last_move_sec) + max(0.0, float(tail_sec))
    total_samples = max(BLOCK_SIZE, int(round(total_dur_sec * SAMPLE_RATE)))

    move_cursor = 0
    moves_replayed = 0
    peak_linear = 0.0
    sq_sum = 0.0
    frames_written = 0

    def _apply_move(mv: dict[str, Any]) -> None:
        nonlocal moves_replayed
        mtype = mv.get("type")
        if mtype == "midi":
            raw_bytes = mv.get("raw_bytes") or []
            for pkt in raw_bytes:
                eng.handle_raw_midi_message(pkt, source="coremidi")
            moves_replayed += 1
        elif mtype == "playlist_select":
            pid = mv.get("playlist_id")
            if pid and (pid == "all" or pid in eng.library.playlists):
                eng.select_playlist(pid)
                moves_replayed += 1
        elif mtype == "seek":
            deck_id = str(mv.get("deck", "A")).upper()
            pos_sec = float(mv.get("position_sec", 0.0))
            if deck_id in eng.decks and eng.decks[deck_id].track is not None:
                eng.seek_deck(deck_id, pos_sec)
                moves_replayed += 1

    with sf.SoundFile(
        str(out_path),
        mode="w",
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        subtype="PCM_16",
        format="WAV",
    ) as wav_out:
        cur_sample = 0
        while cur_sample < total_samples:
            # Apply all moves scheduled at or before cur_sample
            while move_cursor < len(scheduled) and scheduled[move_cursor][0] <= cur_sample:
                _apply_move(scheduled[move_cursor][2])
                move_cursor += 1

            # Render up to next move boundary or BLOCK_SIZE (sample-accurate move timing!)
            next_stop = min(total_samples, cur_sample + BLOCK_SIZE)
            if move_cursor < len(scheduled) and scheduled[move_cursor][0] < next_stop:
                next_stop = scheduled[move_cursor][0]

            n_frames = next_stop - cur_sample
            if n_frames > 0:
                block = eng.render_block(n_frames)
                wav_out.write(block)
                frames_written += n_frames
                blk_peak = float(np.max(np.abs(block)))
                if blk_peak > peak_linear:
                    peak_linear = blk_peak
                sq_sum += float(np.sum(block.astype(np.float64) ** 2))
                cur_sample = next_stop

    elapsed = max(1e-4, time.perf_counter() - t_wall0)
    rendered_sec = frames_written / float(SAMPLE_RATE)
    rms_linear = float(np.sqrt(sq_sum / max(1, frames_written * CHANNELS)))

    return {
        "wav_path": str(out_path),
        "duration_sec": round(rendered_sec, 4),
        "frames_written": frames_written,
        "sample_rate": SAMPLE_RATE,
        "moves_replayed": moves_replayed,
        "render_elapsed_sec": round(elapsed, 3),
        "speedup_x": round(rendered_sec / elapsed, 1),
        "rms_dbfs": round(linear_to_dbfs(rms_linear), 2),
        "peak_dbfs": round(linear_to_dbfs(peak_linear), 2),
        "clipped_samples": int(eng.master_meters.clipped_samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounce a captured Sim Jam DJ JSON move log to WAV offline")
    parser.add_argument("capture_json", help="Path to captured JSON performance file")
    parser.add_argument("-o", "--output", default=None, help="Output WAV path (defaults to artifacts/bounces/<stem>_bounce.wav)")
    parser.add_argument("--tail-sec", type=float, default=0.0, help="Optional extra tail seconds at end of bounce")
    args = parser.parse_args()

    res = render_capture_to_wav(args.capture_json, args.output, tail_sec=args.tail_sec)
    print(f"Bounced {res['duration_sec']:.2f}s mix in {res['render_elapsed_sec']:.2f}s ({res['speedup_x']}x real-time)")
    print(f"  Output WAV : {res['wav_path']}")
    print(f"  Moves      : {res['moves_replayed']}")
    print(f"  Levels     : RMS {res['rms_dbfs']} dBFS | Peak {res['peak_dbfs']} dBFS | Clipped {res['clipped_samples']}")


if __name__ == "__main__":
    main()
