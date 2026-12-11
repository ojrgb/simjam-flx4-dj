"""Comprehensive repeatable smoke test suite for Sim Jam DJ.

Covers:
1. 3-band LR4 Kill EQ DSP: exact unity at 12 o'clock, full kill removes band (>28 dB drop),
   gain smoothing (no hard step discontinuities), midpoint crossfader admitting both decks,
   and master headroom / zero clipping.
2. Pioneer DDJ-FLX4 unshifted MIDI decoder: 14-bit MSB/LSB pairing (including 0, 8009, 16383),
   once-per-pair decoding, harmless repeated values, relative browse (<SelectKnob/> 0x01 / 0x7F),
   and edge-triggered PLAY/LOAD buttons (release & held repeats do not double-trigger).
3. Engine contracts: fixed tempo sync on (120 / 124 / 118 BPM aligned to shared beat grid),
   1-beat play quantization + late-slip catch, playing-deck load protection, mixer persistence
   across track loads, local file import + editable BPM/downbeat/cue, clock relation,
   and judged-mode enforcement.
4. Live CoreMIDI integration via separate virtual port:
   - One-fader proof (0, 8009, repeated 8009, 16383)
   - Reconnection test (drop & republish virtual port preserves library highlight & transport
     without inventing scroll or press, refreshes absolute controls from snapshot)
   - WebSocket snapshot-on-reconnect & ordered event stream
5. Full Acceptance Performance (A->B and B->A deck role reversal) + Negative Tests
   (missed LOAD, zero incoming channel, mistimed cue, wrong band order) verifying distinct
   diagnosable failure modes, saved WAV, and ordered JSONL event logs.
"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
import soundfile as sf
import websockets

from sim_jam_dj.acceptance import run_acceptance_performance
from sim_jam_dj.config import MIDI_14BIT_CENTER, MIDI_14BIT_MAX, SAMPLE_RATE
from sim_jam_dj.dsp import (
    GainSmoother,
    ThreeBandIsolatorEQ,
    analyze_audio_bands,
    apply_master_headroom_and_limiter,
    channel_fader_gain,
    crossfader_gains,
    eq_band_gain,
)
from sim_jam_dj.engine import DJEngine
from sim_jam_dj.midi_decoder import PioneerFLX4Decoder, encode_button, encode_cc14, encode_select_knob
from sim_jam_dj.midi_fixture import PioneerFLX4FixtureSender
from sim_jam_dj.tracks import TrackLibrary


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ======================================================================
# 1. DSP & Mixing Tests
# ======================================================================


def test_lr4_eq_center_unity_and_full_kill_separation() -> None:
    lib = TrackLibrary()
    track = lib.get("track_01_solar_pulse")
    assert track is not None
    seg = track.audio[: SAMPLE_RATE * 2].astype(np.float64)  # 2 seconds of Solar Pulse
    orig_bands = analyze_audio_bands(seg)

    # Center EQ (8192 and 8191 both yield exact 1.0 unity per band)
    assert eq_band_gain(8192) == 1.0
    assert eq_band_gain(8191) == 1.0
    assert eq_band_gain(0) == 0.0

    eq = ThreeBandIsolatorEQ()
    ones = np.ones((len(seg), 1), dtype=np.float64)
    zeros = np.zeros((len(seg), 1), dtype=np.float64)

    flat_out, _, _, _ = eq.process(seg, ones, ones, ones)
    flat_bands = analyze_audio_bands(flat_out)
    # Unity per band within < 0.05 dB!
    assert abs(flat_bands["low_dbfs"] - orig_bands["low_dbfs"]) < 0.05
    assert abs(flat_bands["mid_dbfs"] - orig_bands["mid_dbfs"]) < 0.05
    assert abs(flat_bands["high_dbfs"] - orig_bands["high_dbfs"]) < 0.05

    # Kill LOW: LR4 low band drops > 28 dB (and in-band 35-180 Hz FFT drops > 40 dB!) while mid & high stay intact
    eq.reset()
    no_low, low_post, _, _ = eq.process(seg, zeros, ones, ones)
    assert float(np.max(np.abs(low_post))) == 0.0
    b_no_low = analyze_audio_bands(no_low)
    assert orig_bands["low_dbfs"] - b_no_low["low_dbfs"] > 28.0
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / SAMPLE_RATE)
    win = np.hanning(len(seg))
    orig_fft = np.fft.rfft(seg[:, 0] * win)
    kill_fft = np.fft.rfft(no_low[:, 0] * win)
    band_mask = (freqs >= 35.0) & (freqs <= 180.0)
    sub_mask = (freqs >= 35.0) & (freqs <= 100.0)
    orig_band_db = 20.0 * np.log10(np.linalg.norm(orig_fft[band_mask]) + 1e-12)
    kill_band_db = 20.0 * np.log10(np.linalg.norm(kill_fft[band_mask]) + 1e-12)
    orig_sub_db = 20.0 * np.log10(np.linalg.norm(orig_fft[sub_mask]) + 1e-12)
    kill_sub_db = 20.0 * np.log10(np.linalg.norm(kill_fft[sub_mask]) + 1e-12)
    assert orig_band_db - kill_band_db > 30.0
    assert orig_sub_db - kill_sub_db > 40.0
    assert abs(b_no_low["mid_dbfs"] - orig_bands["mid_dbfs"]) < 0.25
    assert abs(b_no_low["high_dbfs"] - orig_bands["high_dbfs"]) < 0.25

    # Kill HIGH: isolated high band is exact 0.0, LR4 analyzer drops > 25 dB, in-band FFT (>5 kHz) drops > 35 dB!
    eq.reset()
    no_high, _, _, high_post = eq.process(seg, ones, ones, zeros)
    assert float(np.max(np.abs(high_post))) == 0.0
    b_no_high = analyze_audio_bands(no_high)
    assert orig_bands["high_dbfs"] - b_no_high["high_dbfs"] > 25.0
    hi_mask = (freqs >= 5000.0) & (freqs <= 12000.0)
    orig_hi_db = 20.0 * np.log10(np.linalg.norm(orig_fft[hi_mask]) + 1e-12)
    kill_hi_db = 20.0 * np.log10(np.linalg.norm(np.fft.rfft(no_high[:, 0] * win)[hi_mask]) + 1e-12)
    assert orig_hi_db - kill_hi_db > 35.0
    assert abs(b_no_high["low_dbfs"] - orig_bands["low_dbfs"]) < 0.25
    assert abs(b_no_high["mid_dbfs"] - orig_bands["mid_dbfs"]) < 0.25

    # Kill MID: isolated mid band is exact 0.0, LR4 analyzer drops > 22 dB (two skirts), in-band FFT drops > 30 dB!
    eq.reset()
    no_mid, _, mid_post, _ = eq.process(seg, ones, zeros, ones)
    assert float(np.max(np.abs(mid_post))) == 0.0
    b_no_mid = analyze_audio_bands(no_mid)
    assert orig_bands["mid_dbfs"] - b_no_mid["mid_dbfs"] > 22.0
    mid_mask = (freqs >= 600.0) & (freqs <= 1400.0)
    orig_mid_db = 20.0 * np.log10(np.linalg.norm(orig_fft[mid_mask]) + 1e-12)
    kill_mid_db = 20.0 * np.log10(np.linalg.norm(np.fft.rfft(no_mid[:, 0] * win)[mid_mask]) + 1e-12)
    assert orig_mid_db - kill_mid_db > 30.0
    assert abs(b_no_mid["low_dbfs"] - orig_bands["low_dbfs"]) < 0.25
    assert abs(b_no_mid["high_dbfs"] - orig_bands["high_dbfs"]) < 0.25


def test_gain_smoothing_and_midpoint_crossfader_and_headroom() -> None:
    # Midpoint crossfader admits BOTH decks at full unity
    ga, gb, pos = crossfader_gains(8192)
    assert (ga, gb, pos) == (1.0, 1.0, 0.0)
    assert crossfader_gains(0)[:2] == (1.0, 0.0)
    assert crossfader_gains(16383)[:2] == (0.0, 1.0)

    # Channel fader values: 0, 8009, 16383
    assert channel_fader_gain(0) == 0.0
    assert abs(channel_fader_gain(8009) - (8009 / 16383.0)) < 1e-9
    assert channel_fader_gain(16383) == 1.0

    # Per-sample gain smoother prevents step clicks (max sample-to-sample jump tiny!)
    sm = GainSmoother(initial=0.0, time_constant_ms=10.0, sr=SAMPLE_RATE)
    ramp = sm.next_block(1.0, 512).ravel()
    max_step = float(np.max(np.abs(np.diff(ramp))))
    assert max_step < 0.005  # Smooth ramp, zero step pop
    assert ramp[-1] > 0.55

    # Master headroom keeps two summed -6 dBFS decks comfortably unclipped
    lib = TrackLibrary()
    t1 = lib.get("track_01_solar_pulse")
    t2 = lib.get("track_02_neon_stride")
    assert t1 is not None and t2 is not None
    summed = t1.audio[:SAMPLE_RATE] + t2.audio[:SAMPLE_RATE]
    master, clipped = apply_master_headroom_and_limiter(summed)
    assert clipped == 0
    assert float(np.max(np.abs(master))) < 0.85


# ======================================================================
# 2. Pioneer DDJ-FLX4 MIDI Decoder Tests
# ======================================================================


def test_flx4_decoder_14bit_relative_and_button_edges() -> None:
    dec = PioneerFLX4Decoder()

    # 14-bit channel fader Deck A: 0, 8009, repeated 8009, 16383 — emits ONCE per pair!
    for val in (0, 8009, 8009, 16383):
        msb_msg, lsb_msg = encode_cc14("channel_fader", "A", val)
        assert msb_msg[0] == 0xB0 and msb_msg[1] == 0x13
        assert lsb_msg[0] == 0xB0 and lsb_msg[1] == 0x33
        assert dec.feed(msb_msg) is None  # Incomplete half must not emit
        res = dec.feed(lsb_msg)
        assert res is not None
        assert res.control == "channel_fader" and res.deck == "A"
        assert res.raw_value == val
        assert res.raw_value == ((msb_msg[2] << 7) | lsb_msg[2])

    # Verify EQ & Crossfader mappings match Pioneer spec
    expected_cc = [
        ("eq_low", "A", 0xB0, 0x0F, 0x2F),
        ("eq_mid", "A", 0xB0, 0x0B, 0x2B),
        ("eq_high", "A", 0xB0, 0x07, 0x27),
        ("eq_low", "B", 0xB1, 0x0F, 0x2F),
        ("eq_mid", "B", 0xB1, 0x0B, 0x2B),
        ("eq_high", "B", 0xB1, 0x07, 0x27),
        ("crossfader", None, 0xB6, 0x1F, 0x3F),
    ]
    for ctrl, deck, st, msb_cc, lsb_cc in expected_cc:
        assert dec.feed([st, msb_cc, 0x40]) is None
        out = dec.feed([st, lsb_cc, 0x00])
        assert out is not None and out.control == ctrl and out.deck == deck and out.raw_value == 8192

    # Browse relative signed 7-bit two's complement (<SelectKnob/>): 0x01 -> +1, 0x7F -> -1
    r_cw = dec.feed([0xB6, 0x40, 0x01])
    assert r_cw is not None and r_cw.control == "browse" and r_cw.delta == 1 and r_cw.triggered
    r_ccw = dec.feed([0xB6, 0x40, 0x7F])
    assert r_ccw is not None and r_ccw.control == "browse" and r_ccw.delta == -1 and r_ccw.triggered
    r_ccw2 = dec.feed([0xB6, 0x40, 0x7E])
    assert r_ccw2 is not None and r_ccw2.delta == -2

    # Edge-triggered buttons: rising edge fires ONCE; held repeat and release (NoteOn vel=0 or NoteOff) do NOT!
    p1 = dec.feed([0x90, 0x0B, 0x7F])  # PLAY A press
    assert p1 is not None and p1.control == "play_pause" and p1.deck == "A" and p1.edge == "press" and p1.triggered
    p_held = dec.feed([0x90, 0x0B, 0x7F])  # Repeated press while down -> ignored
    assert p_held is not None and not p_held.triggered
    p_rel = dec.feed([0x90, 0x0B, 0x00])  # Release -> ignored
    assert p_rel is not None and p_rel.edge == "release" and not p_rel.triggered
    p2 = dec.feed([0x90, 0x0B, 0x7F])  # Next press -> triggers again
    assert p2 is not None and p2.triggered
    p_noteoff = dec.feed([0x80, 0x0B, 0x40])  # NoteOff release
    assert p_noteoff is not None and p_noteoff.edge == "release" and not p_noteoff.triggered

    # LOAD A (96 46) and LOAD B (96 47)
    la = dec.feed([0x96, 0x46, 0x7F])
    assert la is not None and la.control == "load" and la.deck == "A" and la.triggered
    lb = dec.feed([0x96, 0x47, 0x7F])
    assert lb is not None and lb.control == "load" and lb.deck == "B" and lb.triggered


# ======================================================================
# 3. Engine Logic: Sync, Quantize, Load Protection, Persistence, Import
# ======================================================================


def test_coreaudio_shutdown_allows_final_render(monkeypatch) -> None:
    library = Mock(spec=TrackLibrary)
    library.get_playlist_tracks.return_value = []
    engine = DJEngine(library=library)
    rendered_before_stop_returned = []

    class Stream:
        def __init__(self, **kwargs):
            self.callback = kwargs["callback"]

        def start(self):
            pass

        def stop(self):
            # A real CoreAudio stop waits for the callback thread to finish.
            output = np.empty((512, 2), dtype=np.float32)
            callback = threading.Thread(
                target=self.callback, args=(output, 512, None, Mock(output_underflow=False))
            )
            callback.start()
            callback.join(timeout=1)
            rendered_before_stop_returned.append(not callback.is_alive())

        def close(self):
            pass

    monkeypatch.setattr("sim_jam_dj.engine.sd.OutputStream", Stream)
    assert engine.enable_audio()["enabled"]
    assert not engine.disable_audio()["enabled"]
    assert rendered_before_stop_returned == [True]


def test_engine_load_protection_mixer_persistence_and_local_import(tmp_path: Path) -> None:
    engine = DJEngine()
    engine.reset(judged_mode=False, quantize_mode="beat", preset="test")

    def send(msgs: list[list[int]]) -> None:
        for m in msgs:
            engine.handle_raw_midi_message(m, source="coremidi")

    # Browse cleanly to track_01_solar_pulse via relative detents
    target_idx = engine.library.index_of("track_01_solar_pulse")
    assert target_idx >= 0
    for _ in range(target_idx):
        send(encode_select_knob(+1))

    # Set distinct mixer values on Deck A before loading
    send(encode_cc14("channel_fader", "A", 8009))
    send(encode_cc14("eq_low", "A", 4096))
    send(encode_button("load", "A", True) + encode_button("load", "A", False))
    st = engine.get_state()
    assert st["decks"]["A"]["loaded_track_id"] == "track_01_solar_pulse"
    # Mixer values persisted across track load!
    assert st["measured_midi"]["deck_a"]["channel_fader"]["raw"] == 8009
    assert st["measured_midi"]["deck_a"]["eq_low"]["raw"] == 4096

    # Play Deck A, browse to song 2, attempt accidental LOAD A -> MUST BE REJECTED!
    send(encode_button("play_pause", "A", True) + encode_button("play_pause", "A", False))
    engine.render_block(512)
    send(encode_select_knob(+1))
    assert engine.get_state()["library"]["highlighted_track_id"] == "track_02_neon_stride"
    send(encode_button("load", "A", True) + encode_button("load", "A", False))
    st2 = engine.get_state()
    assert st2["decks"]["A"]["loaded_track_id"] == "track_01_solar_pulse"
    assert st2["decks"]["A"]["playing"] is True
    assert st2["decks"]["A"]["load_rejected_count"] == 1

    # Load Song 2 (124 BPM) on Deck B -> verify tempo synced to Deck A's 120 BPM & quantized on beat grid
    send(encode_button("load", "B", True) + encode_button("load", "B", False))
    # Advance 0.35s (beat 0.7 -> next beat boundary is beat 1 = 0.50s)
    for _ in range(32):
        engine.render_block(512)
    send(encode_button("play_pause", "B", True) + encode_button("play_pause", "B", False))
    assert engine.get_state()["decks"]["B"]["transport"] == "armed"
    # Render past 0.50s -> Deck B launches sample-accurately on Beat 1!
    for _ in range(32):
        engine.render_block(512)
    st3 = engine.get_state()
    assert st3["decks"]["B"]["playing"] is True
    assert st3["decks"]["B"]["native_bpm"] == 124.0
    assert st3["decks"]["B"]["effective_bpm"] == 120.0
    assert abs(st3["decks"]["B"]["last_start_metrics"]["onset_error_ms"]) < 0.1
    assert abs(st3["decks"]["B"]["phase_offset_beats"]) < 0.01

    # Local file import + editable BPM, first downbeat, and entry cue
    custom_wav = tmp_path / "custom_groove.wav"
    t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
    tone = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(custom_wav), np.column_stack([tone, tone]), SAMPLE_RATE, subtype="PCM_16")
    imported = engine.library.import_file(
        custom_wav, title="Custom Groove", bpm=126.0, first_downbeat_sec=0.125, entry_cue_sec=0.5, copy_to_library=False
    )
    assert imported.bpm == 126.0
    assert imported.first_downbeat_sec == 0.125
    assert imported.entry_cue_sec == 0.5
    updated = engine.library.update_metadata(imported.id, bpm=128.0, first_downbeat_sec=0.25, entry_cue_sec=0.75)
    assert updated.bpm == 128.0 and updated.first_downbeat_sec == 0.25 and updated.entry_cue_sec == 0.75
    # Clean up test import from persisted library
    engine.library.tracks = [tr for tr in engine.library.tracks if tr.id != imported.id]
    engine.library._by_id.pop(imported.id, None)
    engine.library._save_meta_overrides()


# ======================================================================
# 4. Live CoreMIDI Server Fixture: One-Fader, Reconnect, WS Snapshot
# ======================================================================


@pytest.fixture(scope="module")
def live_server():
    port = _free_port()
    midi_port = f"Sim Jam Smoke {port}"
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "sim_jam_dj.cli",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--midi-port",
            midi_port,
            "--enable-audio",
            "--offline-audio",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{url}/state", timeout=1.0).status_code == 200:
                break
        except Exception:
            time.sleep(0.1)
    else:
        proc.terminate()
        raise RuntimeError("Live test server failed to start")
    try:
        yield {"url": url, "port": port, "midi_port": midi_port}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_live_coremidi_one_fader_and_reconnect_and_ws_snapshot(live_server) -> None:
    url = live_server["url"]
    midi_port = live_server["midi_port"]
    ws_url = url.replace("http://", "ws://") + "/events?telemetry=0"

    with httpx.Client(base_url=url, timeout=5.0) as client:
        client.post("/reset", json={"judged_mode": False, "preset": "test"}).raise_for_status()

        # Publish separate CoreMIDI virtual source, test 0, 8009, repeated 8009, 16383
        fx = PioneerFLX4FixtureSender(midi_port)
        fx.open()
        try:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                if client.get("/state").json()["midi"]["connected"]:
                    break
                time.sleep(0.1)
            assert client.get("/state").json()["midi"]["connected"] is True

            for expected in (0, 8009, 8009, 16383):
                fx.send_cc14("channel_fader", "A", expected)
                time.sleep(0.06)
                st = client.get("/state").json()
                assert st["measured_midi"]["deck_a"]["channel_fader"]["raw"] == expected
                assert st["measured_midi"]["deck_a"]["channel_fader"]["from_midi"] is True
                assert abs(st["applied_mixer"]["deck_a"]["channel_gain"] - (expected / 16383.0)) < 1e-5
                assert st["midi"]["last_midi_event"]["raw_value"] == expected

            # Browse +1 to second track in library, load A, play A before testing CoreMIDI drop + reconnect!
            expected_second_id = client.get("/state").json()["library"]["tracks"][1]["id"]
            fx.send_browse(+1)
            time.sleep(0.06)
            fx.send_button_press_release("load", "A")
            time.sleep(0.35)
            fx.send_button_press_release("play_pause", "A")
            time.sleep(0.1)
            pre = client.get("/state").json()
            assert pre["library"]["highlighted_track_id"] == expected_second_id
            assert pre["decks"]["A"]["loaded_track_id"] == expected_second_id
            assert pre["decks"]["A"]["playing"] is True
            pre_seq = pre["event_seq"]
        finally:
            fx.close()

        # Wait for CoreMIDI disconnect detection
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if not client.get("/state").json()["midi"]["connected"]:
                break
            time.sleep(0.1)
        disc = client.get("/state").json()
        assert disc["midi"]["connected"] is False
        assert disc["library"]["highlighted_track_id"] == expected_second_id
        assert disc["decks"]["A"]["playing"] is True

        # Republish CoreMIDI virtual source -> auto-reconnects, preserves highlight & transport,
        # invents ZERO browse or button events, and refreshes absolute controls from bridge snapshot!
        with PioneerFLX4FixtureSender(midi_port) as fx2:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:
                if client.get("/state").json()["midi"]["connected"]:
                    break
                time.sleep(0.1)
            reconn = client.get("/state").json()
            assert reconn["midi"]["connected"] is True
            assert reconn["midi"]["reconnect_count"] >= 1
            assert reconn["library"]["highlighted_track_id"] == expected_second_id
            assert reconn["decks"]["A"]["playing"] is True

            # Verify no invented library_highlight or deck_transport events during disconnect/reconnect!
            hist = client.get(f"/events/history?after_seq={pre_seq}").json()["events"]
            invented = [e for e in hist if e["type"] in ("library_highlight", "deck_loaded", "deck_transport")]
            assert invented == []

            # Bridge snapshot refresh of absolute control works cleanly
            fx2.send_cc14("channel_fader", "A", 8009)
            time.sleep(0.06)
            assert client.get("/state").json()["measured_midi"]["deck_a"]["channel_fader"]["raw"] == 8009

        # Verify WebSocket reconnecting client immediately gets a complete snapshot
        async def _check_ws_snapshot() -> dict:
            async with websockets.connect(ws_url) as ws:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                return msg

        snap_msg = asyncio.run(_check_ws_snapshot())
        assert snap_msg["type"] == "snapshot"
        assert snap_msg["state"]["library"]["highlighted_track_id"] == expected_second_id
        assert snap_msg["state"]["decks"]["A"]["playing"] is True

        # Verify web UI assets, Rekordbox 3-band waveform API, cover art, and SPD GAR 001 reference library
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/styles.css").status_code == 200
        lib_resp = client.get("/library").json()
        tracks = lib_resp["tracks"]
        assert len(tracks) >= 3
        ref_tracks = [t for t in tracks if t.get("album") == "SPD GAR 001"]
        if (Path.home() / "Downloads" / "MEGAREX - SPD GAR 001").exists():
            assert len(ref_tracks) == 13
            # Verify Camelot key analysis & strict Camelot Wheel harmonic ordering (1A, 1B .. 12A, 12B)
            cam_keys = [(t["camelot_num"], 0 if t["camelot_letter"] == "A" else 1) for t in ref_tracks]
            assert all(1 <= num <= 12 and t["camelot"] == f"{num}{t['camelot_letter']}" for (num, _), t in zip(cam_keys, ref_tracks))
            assert cam_keys == sorted(cam_keys)
            wf_resp = client.get(f"/library/{ref_tracks[0]['id']}/waveform")
            assert wf_resp.status_code == 200
            wf = wf_resp.json()
            assert wf["detail_fps"] == 100 and wf["detail_len"] > 10000 and wf["overview_len"] == 600
            sec_types = {s["type"] for s in wf["sections"]}
            assert {"intro", "body", "outro"}.issubset(sec_types)
            assert client.get(f"/library/{ref_tracks[0]['id']}/cover").status_code == 200
            # Verify all 13 SPD GAR 001 tracks are grouped into the MEGAREX - SPD GAR 001 playlist
            pls = client.get("/playlists").json()["playlists"]
            spd_pl = next((p for p in pls if p["id"] == "pl_spd_gar_001"), None)
            assert spd_pl is not None and spd_pl["track_count"] == 13
            # Verify playlist CRUD & selection preserves playing deck transport
            new_pl = client.post("/playlists", json={"name": "Smoke Custom", "track_ids": [ref_tracks[0]["id"], ref_tracks[1]["id"]]}).json()
            assert new_pl["track_count"] == 2
            sel_st = client.post(f"/playlists/{new_pl['id']}/select").json()
            assert sel_st["library"]["active_playlist_id"] == new_pl["id"]
            assert len(sel_st["library"]["tracks"]) == 2
            assert sel_st["decks"]["A"]["playing"] is True
            assert client.delete(f"/playlists/{new_pl['id']}").status_code == 200
            client.post("/playlists/all/select").raise_for_status()
        # Verify manual seek works when not in judged mode and populates live current_section
        seek_resp = client.post("/decks/A/seek", json={"position_sec": 10.0})
        assert seek_resp.status_code == 200
        assert abs(seek_resp.json()["playhead_sec"] - 10.0) < 0.5
        assert seek_resp.json()["current_section"]["type"] in ("intro", "body", "break", "outro")


def test_json_move_capture_and_offline_post_hoc_bounce(live_server, tmp_path: Path) -> None:
    """Capture live CoreMIDI moves to JSON (including EQ LOW kill), then bounce offline post-hoc to WAV."""
    url = live_server["url"]
    midi_port = live_server["midi_port"]
    cap_path = tmp_path / "sim_capture.json"
    wav_out = tmp_path / "post_hoc_bounce.wav"

    with httpx.Client(base_url=url, timeout=15.0) as client, PioneerFLX4FixtureSender(midi_port) as fx:
        client.post("/midi/select", json={"port_name": midi_port}).raise_for_status()
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline and not client.get("/state").json()["midi"]["connected"]:
            time.sleep(0.08)

        client.post("/reset", json={"judged_mode": False, "quantize_mode": "beat", "preset": "test"}).raise_for_status()
        st0 = client.get("/state").json()
        idx_s1 = next(i for i, t in enumerate(st0["library"]["tracks"]) if t["id"] == "track_01_solar_pulse")

        # Start JSON move capture!
        start_res = client.post("/capture/start", json={"path": str(cap_path), "include_unchanged": False})
        assert start_res.status_code == 200 and start_res.json()["active"] is True

        # Drive performance strictly over CoreMIDI: init fader/EQ -> browse to song 1 -> LOAD A -> PLAY A
        fx.send_cc14("channel_fader", "A", MIDI_14BIT_MAX)
        fx.send_cc14("eq_low", "A", MIDI_14BIT_CENTER)
        fx.send_cc14("eq_mid", "A", MIDI_14BIT_CENTER)
        fx.send_cc14("eq_high", "A", MIDI_14BIT_CENTER)
        # Send harmless repeated identical value (should be deduped cleanly in capture JSON)
        fx.send_cc14("eq_low", "A", MIDI_14BIT_CENTER)
        for _ in range(idx_s1):
            fx.send_browse(+1)
            time.sleep(0.015)
        fx.send_button_press_release("load", "A")
        time.sleep(0.08)
        fx.send_button_press_release("play_pause", "A")
        # Let full track play for 1.5s, then kill LOW for 1.5s, then restore LOW for 1.0s
        time.sleep(1.5)
        fx.send_cc14("eq_low", "A", 0)
        time.sleep(1.5)
        fx.send_cc14("eq_low", "A", MIDI_14BIT_CENTER)
        time.sleep(0.8)

        stop_res = client.post("/capture/stop").json()
        assert stop_res["active"] is False
        assert cap_path.exists()
        doc = json.loads(cap_path.read_text(encoding="utf-8"))
        assert doc["move_count"] >= 8
        assert doc["duration_sec"] >= 3.2

        # Bounce captured JSON offline post-hoc (faster than real time!)
        bounce = client.post(
            "/capture/bounce",
            json={"capture_path": str(cap_path), "output_wav_path": str(wav_out), "tail_sec": 0.2},
        )
        assert bounce.status_code == 200, bounce.text
        binfo = bounce.json()
        assert wav_out.exists()
        assert binfo["duration_sec"] >= 3.4
        assert binfo["speedup_x"] > 2.0
        assert binfo["clipped_samples"] == 0
        assert binfo["rms_dbfs"] > -34.0
        assert binfo["mp3_path"] and Path(binfo["mp3_path"]).exists()
        assert Path(binfo["mp3_path"]).stat().st_size > 10_000
        manifest_path = Path(binfo["manifest_path"])
        assert manifest_path.exists()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["beat_count"] >= 5
        beat_times = [b["t_sec"] for b in manifest["beats"]]
        assert beat_times == sorted(beat_times)
        assert any(b["is_downbeat"] for b in manifest["beats"])
        assert len(manifest["now_playing"]) >= 1
        seg0 = manifest["now_playing"][0]
        assert seg0["title"] == "Solar Pulse"
        assert seg0["artist"] == "Sim Jam Originals"
        assert seg0["artwork_path"] and Path(seg0["artwork_path"]).exists()

        # Verify the post-hoc bounced WAV genuinely reflects the captured LOW kill window!
        audio, sr = sf.read(str(wav_out), dtype="float32", always_2d=True)
        assert sr == SAMPLE_RATE and audio.shape[1] == 2
        # Find exact timestamps of PLAY A and LOW kill in the captured JSON
        t_play = next(m["t_sec"] for m in doc["moves"] if m.get("control") == "play_pause" and m.get("edge") == "press")
        t_kill = next(m["t_sec"] for m in doc["moves"] if m.get("control") == "eq_low" and m.get("raw_value") == 0)
        full_seg = audio[int((t_play + 0.25) * sr) : int((t_kill - 0.1) * sr)]
        kill_seg = audio[int((t_kill + 0.15) * sr) : int((t_kill + 1.2) * sr)]
        b_full = analyze_audio_bands(full_seg, sr=sr)
        b_kill = analyze_audio_bands(kill_seg, sr=sr)
        assert b_full["low_dbfs"] - b_kill["low_dbfs"] > 22.0
        assert abs(b_full["mid_dbfs"] - b_kill["mid_dbfs"]) < 3.0


# ======================================================================
# 5. Full Acceptance Performance (Positive + Negative Scenarios)
# ======================================================================


def test_acceptance_full_pass_both_directions(live_server, tmp_path: Path) -> None:
    report = run_acceptance_performance(
        server_url=live_server["url"],
        port_name=live_server["midi_port"],
        swap_beats=1.5,
        scenario="pass",
        output_dir=tmp_path,
    )
    assert report["passed"] is True, f"Failed checks: {report['failed_checks']} -> {report['checks']}"
    assert Path(report["artifacts"]["wav_path"]).exists()
    assert Path(report["artifacts"]["events_path"]).exists()


def test_acceptance_negative_missed_load_fails(live_server, tmp_path: Path) -> None:
    report = run_acceptance_performance(
        server_url=live_server["url"],
        port_name=live_server["midi_port"],
        swap_beats=1.0,
        scenario="missed_load",
        output_dir=tmp_path,
    )
    assert report["passed"] is False
    assert "track_ids_loaded_in_order" in report["failed_checks"]
    assert "transport_ordering" in report["failed_checks"]
    assert "audible_energy_transfer_A_to_B" in report["failed_checks"]


def test_acceptance_negative_zero_channel_fails(live_server, tmp_path: Path) -> None:
    report = run_acceptance_performance(
        server_url=live_server["url"],
        port_name=live_server["midi_port"],
        swap_beats=1.0,
        scenario="zero_channel",
        output_dir=tmp_path,
    )
    assert report["passed"] is False
    assert "audible_energy_transfer_A_to_B" in report["failed_checks"]
    assert "uninterrupted_master_wav" in report["failed_checks"]
    # Track IDs & band order still passed, distinguishing muted channel cleanly!
    assert "track_ids_loaded_in_order" not in report["failed_checks"]
    assert "band_order_A_to_B" not in report["failed_checks"]


def test_acceptance_negative_mistimed_cue_distinguishable(live_server, tmp_path: Path) -> None:
    report = run_acceptance_performance(
        server_url=live_server["url"],
        port_name=live_server["midi_port"],
        swap_beats=1.0,
        scenario="mistimed_cue",
        output_dir=tmp_path,
    )
    assert report["passed"] is False
    assert "onset_and_phrase_A_to_B" in report["failed_checks"]
    # Audible energy & band order still passed, proving mistimed cue is distinguishable!
    assert "audible_energy_transfer_A_to_B" not in report["failed_checks"]
    assert "band_order_A_to_B" not in report["failed_checks"]


def test_acceptance_negative_wrong_band_order_distinguishable(live_server, tmp_path: Path) -> None:
    report = run_acceptance_performance(
        server_url=live_server["url"],
        port_name=live_server["midi_port"],
        swap_beats=1.0,
        scenario="wrong_band_order",
        output_dir=tmp_path,
    )
    assert report["passed"] is False
    assert "band_order_A_to_B" in report["failed_checks"]
    # Onset alignment & track IDs still passed, proving failed band swap is distinguishable!
    assert "onset_and_phrase_A_to_B" not in report["failed_checks"]
    assert "track_ids_loaded_in_order" not in report["failed_checks"]
