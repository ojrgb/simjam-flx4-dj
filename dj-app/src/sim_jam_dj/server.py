"""FastAPI loopback Observation API (GET /state, WS /events) and Operator Control server."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .capture import list_saved_captures, list_saved_exports, render_capture_to_wav
from .config import ARTIFACTS_DIR, DEFAULT_MIDI_PORT_NAME, DEFAULT_QUANTIZE_MODE
from .engine import DJEngine, QuantizeMode
from .midi_manager import CoreMidiManager

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ResetRequest(BaseModel):
    judged_mode: bool = False
    quantize_mode: QuantizeMode = DEFAULT_QUANTIZE_MODE
    reset_clock: bool = True
    preset: Literal["test", "standalone"] = "test"


class AudioEnableRequest(BaseModel):
    device_id: int | None = None
    offline_realtime: bool = False


class AudioOutputRequest(BaseModel):
    device_id: int


class MidiSelectRequest(BaseModel):
    port_name: str | None = None
    port_index: int | None = None


class RecordingStartRequest(BaseModel):
    path: str | None = None


class CaptureStartRequest(BaseModel):
    path: str | None = None
    include_unchanged: bool = False


class CaptureBounceRequest(BaseModel):
    capture_path: str | None = None
    capture_data: dict[str, Any] | None = None
    output_wav_path: str | None = None
    export_dir: str | None = None
    tail_sec: float = 0.0
    export_mp3: bool = True
    mp3_bitrate: str = "320k"


class ImportPathRequest(BaseModel):
    path: str
    title: str | None = None
    artist: str = "Local Import"
    bpm: float = 120.0
    first_downbeat_sec: float = 0.0
    entry_cue_sec: float = 0.0
    beats_per_bar: int = 4
    phrase_bars: int = 4


class TrackMetaPatchRequest(BaseModel):
    title: str | None = None
    bpm: float | None = None
    key: str | None = None
    first_downbeat_sec: float | None = None
    entry_cue_sec: float | None = None
    beats_per_bar: int | None = None
    phrase_bars: int | None = None


class ImportFolderRequest(BaseModel):
    path: str


class SeekDeckRequest(BaseModel):
    position_sec: float


class PlaylistCreateRequest(BaseModel):
    name: str
    track_ids: list[str] = Field(default_factory=list)
    sort_mode: Literal["camelot", "manual"] = "camelot"


class PlaylistUpdateRequest(BaseModel):
    name: str | None = None
    sort_mode: Literal["camelot", "manual"] | None = None
    track_ids: list[str] | None = None


class PlaylistTracksRequest(BaseModel):
    track_id: str | None = None
    track_ids: list[str] = Field(default_factory=list)


class ManualMidiRequest(BaseModel):
    messages: list[list[int]] = Field(..., description="Raw Pioneer DDJ-FLX4 3-byte MIDI packets")


def create_app(
    *,
    engine: DJEngine | None = None,
    midi_port: str | None = DEFAULT_MIDI_PORT_NAME,
    auto_enable_audio: bool = False,
    offline_realtime: bool = False,
    audio_device_id: int | None = None,
    judged_mode: bool = False,
    record_wav_path: str | None = None,
) -> FastAPI:
    dj_engine = engine or DJEngine()
    dj_engine.judged_mode = judged_mode
    midi_mgr = CoreMidiManager(dj_engine, initial_port_name=midi_port)

    ws_clients: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()
    ws_lock = asyncio.Lock()

    def _on_engine_event(ev: dict[str, Any]) -> None:
        # Called from audio, MIDI, or HTTP threads; forward cleanly to all active WS loops
        for loop, q in list(ws_clients):
            try:
                loop.call_soon_threadsafe(_enqueue_nowait, q, ev)
            except Exception:
                pass

    def _enqueue_nowait(q: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            # Drop oldest only if a client is severely stalled
            try:
                q.get_nowait()
                q.put_nowait(item)
            except Exception:
                pass

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        dj_engine.subscribe(_on_engine_event)
        midi_mgr.start()
        if auto_enable_audio:
            dj_engine.enable_audio(device_id=audio_device_id, offline_realtime=offline_realtime)
        if record_wav_path:
            dj_engine.start_recording(record_wav_path)
        try:
            yield
        finally:
            dj_engine.unsubscribe(_on_engine_event)
            midi_mgr.stop()
            dj_engine.shutdown()

    app = FastAPI(title="Sim Jam DJ", version="0.1.0", lifespan=lifespan)
    app.state.engine = dj_engine
    app.state.midi_manager = midi_mgr

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    # --- Read-Only Observation API ---

    @app.get("/state")
    async def get_state(include_waveforms: bool = Query(False)) -> dict[str, Any]:
        midi_mgr.status()  # Keep port list fresh
        return dj_engine.get_state(include_waveforms=include_waveforms)

    @app.get("/events/history")
    async def get_events_history(after_seq: int = Query(0, ge=0)) -> dict[str, Any]:
        events = dj_engine.get_events_since(after_seq)
        return {"events": events, "latest_seq": dj_engine.get_state()["event_seq"]}

    @app.websocket("/events")
    async def ws_events(
        websocket: WebSocket,
        telemetry: bool = Query(True),
        telemetry_hz: float = Query(12.0, ge=1.0, le=30.0),
    ) -> None:
        await websocket.accept()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=2048)

        # Register BEFORE snapshot so we never miss an event across the snapshot boundary
        entry = (loop, q)
        ws_clients.add(entry)
        try:
            midi_mgr.status()
            snap = dj_engine.get_state(include_waveforms=False)
            snap_seq = int(snap["event_seq"])
            await websocket.send_json(
                {
                    "type": "snapshot",
                    "seq": snap_seq,
                    "monotonic_ts": snap["clock"]["host_monotonic_sec"],
                    "audio_time_sec": snap["clock"]["audio_time_sec"],
                    "state": snap,
                }
            )

            async def _telemetry_sender() -> None:
                period = 1.0 / max(1.0, telemetry_hz)
                while True:
                    await asyncio.sleep(period)
                    tel = dj_engine.get_telemetry()
                    await websocket.send_json(
                        {
                            "type": "telemetry",
                            "monotonic_ts": tel["clock"]["host_monotonic_sec"],
                            "audio_time_sec": tel["clock"]["audio_time_sec"],
                            "data": tel,
                        }
                    )

            async def _event_sender() -> None:
                last_sent_seq = snap_seq
                while True:
                    ev = await q.get()
                    seq = int(ev.get("seq", 0))
                    if seq <= last_sent_seq:
                        continue
                    last_sent_seq = seq
                    await websocket.send_json(ev)

            async def _drain_incoming() -> None:
                # Read-only stream: accept pings/keepalives without allowing state mutation
                while True:
                    await websocket.receive_text()

            tasks = [
                asyncio.create_task(_event_sender()),
                asyncio.create_task(_drain_incoming()),
            ]
            if telemetry:
                tasks.append(asyncio.create_task(_telemetry_sender()))
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                exc = t.exception()
                if exc and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                    raise exc
        except WebSocketDisconnect:
            pass
        finally:
            ws_clients.discard(entry)

    # --- Test Harness Reset & Audio / MIDI / Library Operator Controls ---

    @app.post("/reset")
    async def reset_engine(req: ResetRequest) -> dict[str, Any]:
        return dj_engine.reset(
            judged_mode=req.judged_mode,
            quantize_mode=req.quantize_mode,
            reset_clock=req.reset_clock,
            preset=req.preset,
        )

    @app.post("/audio/enable")
    async def enable_audio(req: AudioEnableRequest) -> dict[str, Any]:
        try:
            return dj_engine.enable_audio(device_id=req.device_id, offline_realtime=req.offline_realtime)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to enable audio: {e}")

    @app.post("/audio/disable")
    async def disable_audio() -> dict[str, Any]:
        return dj_engine.disable_audio()

    @app.post("/audio/output")
    async def select_audio_output(req: AudioOutputRequest) -> dict[str, Any]:
        try:
            return dj_engine.select_audio_output(req.device_id)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to select audio output: {e}")

    @app.get("/midi/ports")
    async def list_midi_ports() -> dict[str, Any]:
        return midi_mgr.status()

    @app.post("/midi/select")
    async def select_midi_port(req: MidiSelectRequest) -> dict[str, Any]:
        return midi_mgr.select_port(req.port_name, port_index=req.port_index)

    @app.post("/midi/reconnect")
    async def reconnect_midi_port() -> dict[str, Any]:
        return midi_mgr.reconnect()

    @app.post("/recording/start")
    async def start_recording(req: RecordingStartRequest) -> dict[str, Any]:
        if req.path:
            out_path = Path(req.path)
        else:
            ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
            out_path = ARTIFACTS_DIR / f"master_{int(time.time())}.wav"
        try:
            return dj_engine.start_recording(out_path)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to start WAV recording: {e}")

    @app.post("/recording/stop")
    async def stop_recording() -> dict[str, Any]:
        return dj_engine.stop_recording()

    # --- JSON Move Capture & Offline Post-Hoc Mix Bounce ---

    @app.post("/capture/start")
    async def start_capture(req: CaptureStartRequest) -> dict[str, Any]:
        try:
            return dj_engine.start_move_capture(path=req.path, include_unchanged=req.include_unchanged)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to start move capture: {e}")

    @app.post("/capture/stop")
    async def stop_capture() -> dict[str, Any]:
        return dj_engine.stop_move_capture()

    @app.get("/capture/list")
    async def get_captures() -> dict[str, Any]:
        return {
            "status": dj_engine.move_capture.status(),
            "captures": list_saved_captures(),
            "exports": list_saved_exports(),
        }

    @app.get("/capture/exports")
    async def get_exports() -> dict[str, Any]:
        return {"exports": list_saved_exports()}

    @app.post("/capture/bounce")
    async def bounce_capture(req: CaptureBounceRequest) -> dict[str, Any]:
        source: Any = req.capture_data
        if source is None:
            cap_path = req.capture_path or dj_engine.move_capture.status().get("last_capture_path")
            if not cap_path:
                saved = list_saved_captures()
                if saved:
                    cap_path = saved[0]["path"]
            if not cap_path:
                raise HTTPException(status_code=400, detail="No capture JSON provided or recorded yet")
            source = cap_path
        try:
            return await asyncio.to_thread(
                render_capture_to_wav,
                source,
                req.output_wav_path,
                library=dj_engine.library,
                tail_sec=req.tail_sec,
                export_dir=req.export_dir,
                export_mp3=req.export_mp3,
                mp3_bitrate=req.mp3_bitrate,
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Offline export failed: {e}")

    @app.get("/library")
    async def get_library() -> dict[str, Any]:
        st = dj_engine.get_state(include_waveforms=True)
        return st["library"]

    @app.get("/library/{track_id}/waveform")
    async def get_track_waveform(track_id: str) -> dict[str, Any]:
        try:
            return dj_engine.library.get_waveform_payload(track_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Track not found: {track_id}")

    @app.get("/library/{track_id}/cover")
    async def get_track_cover(track_id: str) -> FileResponse:
        track = dj_engine.library.get(track_id)
        if track is None or not track.cover_path or not Path(track.cover_path).exists():
            raise HTTPException(status_code=404, detail="Cover art not found")
        return FileResponse(track.cover_path)

    @app.post("/library/import-folder")
    async def import_folder(req: ImportFolderRequest) -> dict[str, Any]:
        try:
            tracks = dj_engine.library.import_folder(req.path)
            return {"imported_count": len(tracks), "tracks": [t.to_dict() for t in tracks]}
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Folder import failed: {e}")

    @app.post("/decks/{deck_id}/seek")
    async def seek_deck(deck_id: str, req: SeekDeckRequest) -> dict[str, Any]:
        try:
            return dj_engine.seek_deck(deck_id.upper(), req.position_sec)
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/library/import")
    async def import_uploaded_track(
        file: UploadFile = File(...),
        title: str | None = Form(None),
        artist: str = Form("Local Import"),
        bpm: float = Form(120.0),
        first_downbeat_sec: float = Form(0.0),
        entry_cue_sec: float = Form(0.0),
        beats_per_bar: int = Form(4),
        phrase_bars: int = Form(4),
    ) -> dict[str, Any]:
        suffix = Path(file.filename or "upload.wav").suffix or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            shutil.copyfileobj(file.file, tmp)
        try:
            track = dj_engine.library.import_file(
                tmp_path,
                title=title or Path(file.filename or "Imported Track").stem,
                artist=artist,
                bpm=bpm,
                first_downbeat_sec=first_downbeat_sec,
                entry_cue_sec=entry_cue_sec,
                beats_per_bar=beats_per_bar,
                phrase_bars=phrase_bars,
                copy_to_library=True,
            )
            # Also add newly imported track to the currently active custom playlist
            if dj_engine.active_playlist_id in dj_engine.library.playlists and not dj_engine.library.playlists[dj_engine.active_playlist_id].is_system:
                dj_engine.library.add_tracks_to_playlist(dj_engine.active_playlist_id, [track.id])
            dj_engine.sync_highlight_with_active_playlist()
            return track.to_dict(include_waveform=True)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Track import failed: {e}")
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/library/import-path")
    async def import_local_path(req: ImportPathRequest) -> dict[str, Any]:
        try:
            track = dj_engine.library.import_file(
                Path(req.path),
                title=req.title,
                artist=req.artist,
                bpm=req.bpm,
                first_downbeat_sec=req.first_downbeat_sec,
                entry_cue_sec=req.entry_cue_sec,
                beats_per_bar=req.beats_per_bar,
                phrase_bars=req.phrase_bars,
                copy_to_library=True,
            )
            return track.to_dict(include_waveform=True)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Track import failed: {e}")

    @app.patch("/library/{track_id}")
    async def patch_track_metadata(track_id: str, req: TrackMetaPatchRequest) -> dict[str, Any]:
        try:
            track = dj_engine.library.update_metadata(
                track_id,
                title=req.title,
                bpm=req.bpm,
                key=req.key,
                first_downbeat_sec=req.first_downbeat_sec,
                entry_cue_sec=req.entry_cue_sec,
                beats_per_bar=req.beats_per_bar,
                phrase_bars=req.phrase_bars,
            )
            return track.to_dict(include_waveform=True)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Track not found: {track_id}")
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/playlists")
    async def list_playlists() -> dict[str, Any]:
        return {
            "active_playlist_id": dj_engine.active_playlist_id,
            "playlists": dj_engine.library.list_playlists(),
        }

    @app.post("/playlists")
    async def create_playlist(req: PlaylistCreateRequest) -> dict[str, Any]:
        if dj_engine.judged_mode:
            raise HTTPException(status_code=403, detail="Judged mode active")
        try:
            pl = dj_engine.library.create_playlist(req.name, req.track_ids, req.sort_mode)
            return pl.to_dict()
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/playlists/{playlist_id}/select")
    async def select_playlist(playlist_id: str) -> dict[str, Any]:
        try:
            return dj_engine.select_playlist(playlist_id)
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.patch("/playlists/{playlist_id}")
    async def update_playlist(playlist_id: str, req: PlaylistUpdateRequest) -> dict[str, Any]:
        if dj_engine.judged_mode:
            raise HTTPException(status_code=403, detail="Judged mode active")
        try:
            pl = dj_engine.library.update_playlist(
                playlist_id, name=req.name, sort_mode=req.sort_mode, track_ids=req.track_ids
            )
            dj_engine.sync_highlight_with_active_playlist()
            return pl.to_dict()
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.delete("/playlists/{playlist_id}")
    async def delete_playlist(playlist_id: str) -> dict[str, Any]:
        if dj_engine.judged_mode:
            raise HTTPException(status_code=403, detail="Judged mode active")
        try:
            dj_engine.library.delete_playlist(playlist_id)
            dj_engine.sync_highlight_with_active_playlist()
            return {"deleted": playlist_id, "active_playlist_id": dj_engine.active_playlist_id}
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/playlists/{playlist_id}/tracks")
    async def add_playlist_tracks(playlist_id: str, req: PlaylistTracksRequest) -> dict[str, Any]:
        if dj_engine.judged_mode:
            raise HTTPException(status_code=403, detail="Judged mode active")
        ids = list(req.track_ids)
        if req.track_id:
            ids.append(req.track_id)
        try:
            pl = dj_engine.library.add_tracks_to_playlist(playlist_id, ids)
            dj_engine.sync_highlight_with_active_playlist()
            return pl.to_dict()
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.delete("/playlists/{playlist_id}/tracks/{track_id}")
    async def remove_playlist_track(playlist_id: str, track_id: str) -> dict[str, Any]:
        if dj_engine.judged_mode:
            raise HTTPException(status_code=403, detail="Judged mode active")
        try:
            pl = dj_engine.library.remove_track_from_playlist(playlist_id, track_id)
            dj_engine.sync_highlight_with_active_playlist()
            return pl.to_dict()
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.post("/manual-midi")
    async def manual_midi(req: ManualMidiRequest) -> dict[str, Any]:
        """On-screen manual test mode: routes raw Pioneer FLX4 MIDI bytes through the real decoder.

        Disabled (HTTP 403) when judged_mode is active.
        """
        decoded_list = []
        try:
            for msg in req.messages:
                dec = dj_engine.handle_raw_midi_message(msg, source="manual_ui")
                if dec is not None:
                    decoded_list.append(
                        {
                            "control": dec.control,
                            "deck": dec.deck,
                            "kind": dec.kind,
                            "raw_value": dec.raw_value,
                            "delta": dec.delta,
                            "edge": dec.edge,
                            "triggered": dec.triggered,
                            "raw_hex": dec.raw_hex,
                        }
                    )
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))
        return {"decoded": decoded_list, "last_midi_event": dj_engine.get_state()["midi"]["last_midi_event"]}

    return app
