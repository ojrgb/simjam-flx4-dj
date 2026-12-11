"""Acceptance performance choreography (pure CoreMIDI control + read-only API observation) and verifier."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import soundfile as sf
import websockets

from .config import DEFAULT_MIDI_PORT_NAME, MIDI_14BIT_CENTER, MIDI_14BIT_MAX, SAMPLE_RATE
from .dsp import analyze_audio_bands, linear_to_dbfs
from .midi_fixture import PioneerFLX4FixtureSender

Scenario = Literal["pass", "missed_load", "zero_channel", "mistimed_cue", "wrong_band_order"]


class WebSocketEventRecorder:
    """Connects to read-only WS /events, verifies strict sequence ordering, and records every event."""

    def __init__(self, ws_url: str) -> None:
        self.ws_url = ws_url
        self.events: list[dict[str, Any]] = []
        self.telemetry: list[dict[str, Any]] = []
        self.snapshots: list[dict[str, Any]] = []
        self.out_of_order_count: int = 0
        self._last_seq: int = -1
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_thread, name="ws-event-recorder", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5.0):
            raise TimeoutError(f"Timed out waiting for WebSocket snapshot from {self.ws_url}")
        if self._error is not None:
            raise self._error

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _run_thread(self) -> None:
        asyncio.run(self._listen())

    async def _listen(self) -> None:
        try:
            async with websockets.connect(self.ws_url, max_size=4 * 1024 * 1024) as ws:
                while not self._stop.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=0.15)
                    except asyncio.TimeoutError:
                        continue
                    msg = json.loads(raw)
                    mtype = msg.get("type")
                    if mtype == "snapshot":
                        self.snapshots.append(msg)
                        self._last_seq = max(self._last_seq, int(msg.get("seq", 0)))
                        self._ready.set()
                    elif mtype == "telemetry":
                        self.telemetry.append(msg)
                    else:
                        seq = int(msg.get("seq", 0))
                        if seq <= self._last_seq:
                            self.out_of_order_count += 1
                        self._last_seq = seq
                        self.events.append(msg)
        except Exception as e:
            if not self._stop.is_set():
                self._error = e
                self._ready.set()


def _wait_until_audio_time(
    client: httpx.Client,
    target_audio_sec: float,
    lead_sec: float = 0.0,
) -> dict[str, Any]:
    """Sleep accurately using the engine's published clock relation until target_audio_sec - lead_sec."""
    goal = target_audio_sec - lead_sec
    while True:
        st = client.get("/state").json()
        clk = st["clock"]
        est_now = clk["anchor_audio_time_sec"] + (time.monotonic() - clk["anchor_monotonic_sec"])
        rem = goal - est_now
        if rem <= 0.005:
            return st
        time.sleep(min(0.12, max(0.005, rem * 0.6)))


def _wait_for_state(
    client: httpx.Client,
    predicate,
    timeout_sec: float = 4.0,
    poll_sec: float = 0.03,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_sec
    last = client.get("/state").json()
    while time.monotonic() < deadline:
        if predicate(last):
            return last
        time.sleep(poll_sec)
        last = client.get("/state").json()
    return last


def _browse_to_track(
    client: httpx.Client,
    fx: PioneerFLX4FixtureSender,
    target_track_id: str,
) -> dict[str, Any]:
    """Use relative signed browse detents (B6 40) to highlight target_track_id."""
    st = client.get("/state").json()
    tracks = st["library"]["tracks"]
    ids = [t["id"] for t in tracks]
    if target_track_id not in ids:
        raise ValueError(f"Track {target_track_id} not in library: {ids}")
    target_idx = ids.index(target_track_id)
    cur_idx = int(st["library"]["highlighted_index"])
    diff = target_idx - cur_idx
    if diff != 0:
        step = 1 if diff > 0 else -1
        for _ in range(abs(diff)):
            fx.send_browse(step)
            time.sleep(0.03)
    return _wait_for_state(
        client,
        lambda s: s["library"]["highlighted_track_id"] == target_track_id,
        timeout_sec=2.0,
    )


def run_acceptance_performance(
    *,
    server_url: str = "http://127.0.0.1:8765",
    port_name: str = DEFAULT_MIDI_PORT_NAME,
    swap_beats: float = 2.0,
    scenario: Scenario = "pass",
    output_dir: Path = Path("artifacts"),
    do_reset: bool = True,
) -> dict[str, Any]:
    """Run the complete acceptance performance over CoreMIDI and objectively verify WAV + event log."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"acceptance_{scenario}"
    wav_path = output_dir / f"{prefix}.wav"
    events_path = output_dir / f"{prefix}_events.jsonl"
    report_path = output_dir / f"{prefix}_report.json"

    ws_url = server_url.replace("http://", "ws://").replace("https://", "wss://") + "/events?telemetry=1&telemetry_hz=15"
    markers: dict[str, Any] = {"scenario": scenario, "swap_beats": swap_beats, "transitions": {}}

    with httpx.Client(base_url=server_url, timeout=10.0) as client, PioneerFLX4FixtureSender(port_name) as fx:
        # Select our CoreMIDI fixture port in the DJ app and verify connection
        client.post("/midi/select", json={"port_name": port_name}).raise_for_status()
        st = _wait_for_state(
            client,
            lambda s: s["midi"]["connected"] and s["midi"]["selected_port"] == port_name,
            timeout_sec=4.0,
        )
        if not st["midi"]["connected"]:
            raise RuntimeError(f'DJ app failed to connect to CoreMIDI source "{port_name}"')

        # Ensure audio engine is running
        if not st["audio"]["enabled"]:
            client.post("/audio/enable", json={}).raise_for_status()

        # Pre-run harness reset (establishes crossfader/trim/sync defaults & enables judged_mode)
        if do_reset:
            client.post(
                "/reset",
                json={"judged_mode": True, "quantize_mode": "beat", "preset": "test", "reset_clock": True},
            ).raise_for_status()

        # Confirm judged mode rejects non-MIDI manual-ui mutations!
        manual_probe = client.post("/manual-midi", json={"messages": [[0x90, 0x0B, 0x7F]]})
        markers["judged_mode_manual_status"] = manual_probe.status_code

        # Start ordered WebSocket event recorder and master WAV recorder
        recorder = WebSocketEventRecorder(ws_url)
        recorder.start()
        markers["recording_start_audio_t"] = client.get("/state").json()["clock"]["audio_time_sec"]
        client.post("/recording/start", json={"path": str(wav_path)}).raise_for_status()

        try:
            # ------------------------------------------------------------------
            # STEP 1: Physical initialization over MIDI
            # A channel up, A EQ flat; B channel down, B EQs killed; xfade center; trim matched
            # ------------------------------------------------------------------
            fx.send_cc14("channel_fader", "A", MIDI_14BIT_MAX)
            fx.send_cc14("eq_low", "A", MIDI_14BIT_CENTER)
            fx.send_cc14("eq_mid", "A", MIDI_14BIT_CENTER)
            fx.send_cc14("eq_high", "A", MIDI_14BIT_CENTER)
            fx.send_cc14("trim", "A", MIDI_14BIT_CENTER)

            fx.send_cc14("channel_fader", "B", 0)
            fx.send_cc14("eq_low", "B", 0)
            fx.send_cc14("eq_mid", "B", 0)
            fx.send_cc14("eq_high", "B", 0)
            fx.send_cc14("trim", "B", MIDI_14BIT_CENTER)

            fx.send_cc14("crossfader", None, MIDI_14BIT_CENTER)

            st_init = _wait_for_state(
                client,
                lambda s: (
                    s["measured_midi"]["deck_a"]["channel_fader"]["raw"] == MIDI_14BIT_MAX
                    and s["measured_midi"]["deck_b"]["eq_high"]["raw"] == 0
                    and s["measured_midi"]["crossfader"]["from_midi"]
                ),
                timeout_sec=2.0,
            )
            markers["step1_state"] = {
                "measured_midi": st_init["measured_midi"],
                "sync_enabled": st_init["sync"]["sync_enabled"],
            }

            # ------------------------------------------------------------------
            # STEP 2: Browse song 1 -> LOAD A -> PLAY A; browse song 2 -> LOAD B -> cue/start on phrase
            # ------------------------------------------------------------------
            _browse_to_track(client, fx, "track_01_solar_pulse")
            fx.send_button_press_release("load", "A")
            _wait_for_state(client, lambda s: s["decks"]["A"]["loaded_track_id"] == "track_01_solar_pulse")

            fx.send_button_press_release("play_pause", "A")
            st_a_play = _wait_for_state(
                client,
                lambda s: s["decks"]["A"]["playing"] and s["meters"]["deck_a"]["post_fader_rms_dbfs"] > -35.0,
                timeout_sec=3.0,
            )
            markers["deck_a_start_audio_t"] = st_a_play["decks"]["A"]["last_start_metrics"]["actual_start_audio_time_sec"]
            beat_dur = st_a_play["sync"]["beat_duration_sec"]

            # While A is audible, browse to song 2 and load B (unless negative scenario skips LOAD B)
            _browse_to_track(client, fx, "track_02_neon_stride")
            if scenario != "missed_load":
                fx.send_button_press_release("load", "B")
                _wait_for_state(client, lambda s: s["decks"]["B"]["loaded_track_id"] == "track_02_neon_stride")

            # Wait until right before the intended phrase boundary (Phrase 2 downbeat)
            st_now = client.get("/state").json()
            target_phrase_t = st_now["sync"]["next_phrase_boundary_audio_time_sec"]
            # Make sure we have at least 0.5s runway before target phrase boundary
            if target_phrase_t - st_now["clock"]["audio_time_sec"] < 0.5:
                target_phrase_t += st_now["sync"]["phrase_duration_sec"]

            if scenario == "mistimed_cue":
                # Deliberately trigger 2 beats early (Bar 4 Beat 3 -> 1000 ms phrase error)
                send_t = target_phrase_t - (2.0 * beat_dur) - 0.14
            else:
                send_t = target_phrase_t - 0.14

            _wait_until_audio_time(client, send_t)
            fx.send_button_press_release("play_pause", "B")

            if scenario != "missed_load":
                st_b_play = _wait_for_state(client, lambda s: s["decks"]["B"]["playing"], timeout_sec=3.0)
            else:
                time.sleep(0.4)
                st_b_play = client.get("/state").json()

            # Raise B channel fader while B EQ bands are still killed (unless negative zero_channel!)
            if scenario != "zero_channel":
                fx.ramp_cc14("channel_fader", "B", 0, MIDI_14BIT_MAX, duration_sec=beat_dur, steps=16)
            else:
                time.sleep(beat_dur)

            time.sleep(0.15)
            st_b_killed = client.get("/state").json()
            markers["transitions"]["A_to_B"] = {
                "incoming_killed_meters": st_b_killed["meters"]["deck_b"],
                "incoming_start_metrics": st_b_play["decks"]["B"]["last_start_metrics"],
                "swap_start_audio_t": st_b_killed["clock"]["audio_time_sec"],
            }

            # ------------------------------------------------------------------
            # STEP 3a: Swap LOW -> HIGH -> MID (A -> B), verify B audible, fade down & pause A, load song 3 on A
            # ------------------------------------------------------------------
            band_seq = ["eq_mid", "eq_high", "eq_low"] if scenario == "wrong_band_order" else ["eq_low", "eq_high", "eq_mid"]
            swap_dur = max(0.35, swap_beats * beat_dur)
            settle_dur = max(0.32, 0.65 * beat_dur)
            band_snapshots_1: dict[str, Any] = {}

            for band in band_seq:
                fx.swap_band(band, from_deck="A", to_deck="B", duration_sec=swap_dur, steps=24)
                time.sleep(settle_dur)
                snap_b = client.get("/state").json()
                band_snapshots_1[band] = {
                    "audio_time_sec": snap_b["clock"]["audio_time_sec"],
                    "deck_a_meters": snap_b["meters"]["deck_a"],
                    "deck_b_meters": snap_b["meters"]["deck_b"],
                    "master_meters": snap_b["meters"]["master"],
                }

            st_before_fade_a = client.get("/state").json()
            markers["transitions"]["A_to_B"]["band_snapshots"] = band_snapshots_1
            markers["transitions"]["A_to_B"]["before_outgoing_fade"] = {
                "audio_time_sec": st_before_fade_a["clock"]["audio_time_sec"],
                "incoming_deck": st_before_fade_a["decks"]["B"],
                "incoming_meters": st_before_fade_a["meters"]["deck_b"],
                "outgoing_meters": st_before_fade_a["meters"]["deck_a"],
            }

            # Fade down Deck A channel fader, pause A, load song 3 on A while B continues!
            fx.ramp_cc14("channel_fader", "A", MIDI_14BIT_MAX, 0, duration_sec=beat_dur, steps=16)
            time.sleep(0.1)
            fx.send_button_press_release("play_pause", "A")
            _wait_for_state(client, lambda s: not s["decks"]["A"]["playing"], timeout_sec=2.0)
            time.sleep(0.30)  # Let 256 ms sliding meter settle cleanly after pause

            _browse_to_track(client, fx, "track_03_velvet_drive")
            fx.send_button_press_release("load", "A")
            st_a_song3 = _wait_for_state(
                client, lambda s: s["decks"]["A"]["loaded_track_id"] == "track_03_velvet_drive", timeout_sec=2.0
            )
            markers["transitions"]["A_to_B"]["after_outgoing_paused"] = {
                "audio_time_sec": st_a_song3["clock"]["audio_time_sec"],
                "deck_a_loaded": st_a_song3["decks"]["A"]["loaded_track_id"],
                "deck_a_mixer_persisted": st_a_song3["measured_midi"]["deck_a"],
                "deck_b_still_playing": st_a_song3["decks"]["B"]["playing"],
                "deck_a_meters": st_a_song3["meters"]["deck_a"],
            }

            # ------------------------------------------------------------------
            # STEP 3b: Reversed Deck Roles (B -> A: Song 2 -> Song 3)
            # Deck B is playing with unity EQs & fader up; Deck A has Song 3 cued with fader=0 & EQs=0!
            # ------------------------------------------------------------------
            st_now2 = client.get("/state").json()
            if st_now2["sync"]["grid_active"] and st_now2["sync"]["next_phrase_boundary_audio_time_sec"] is not None:
                target_phrase_t2 = st_now2["sync"]["next_phrase_boundary_audio_time_sec"]
                if target_phrase_t2 - st_now2["clock"]["audio_time_sec"] < 0.5:
                    target_phrase_t2 += st_now2["sync"]["phrase_duration_sec"]
                _wait_until_audio_time(client, target_phrase_t2 - 0.14)

            fx.send_button_press_release("play_pause", "A")
            st_a_play2 = _wait_for_state(client, lambda s: s["decks"]["A"]["playing"], timeout_sec=3.0)

            # Raise Deck A channel fader while A's EQs are killed
            fx.ramp_cc14("channel_fader", "A", 0, MIDI_14BIT_MAX, duration_sec=beat_dur, steps=16)
            time.sleep(0.15)
            st_a_killed = client.get("/state").json()
            markers["transitions"]["B_to_A"] = {
                "incoming_killed_meters": st_a_killed["meters"]["deck_a"],
                "incoming_start_metrics": st_a_play2["decks"]["A"]["last_start_metrics"],
                "swap_start_audio_t": st_a_killed["clock"]["audio_time_sec"],
            }

            band_snapshots_2: dict[str, Any] = {}
            for band in ["eq_low", "eq_high", "eq_mid"]:
                fx.swap_band(band, from_deck="B", to_deck="A", duration_sec=swap_dur, steps=24)
                time.sleep(settle_dur)
                snap_a = client.get("/state").json()
                band_snapshots_2[band] = {
                    "audio_time_sec": snap_a["clock"]["audio_time_sec"],
                    "deck_a_meters": snap_a["meters"]["deck_a"],
                    "deck_b_meters": snap_a["meters"]["deck_b"],
                    "master_meters": snap_a["meters"]["master"],
                }

            st_before_fade_b = client.get("/state").json()
            markers["transitions"]["B_to_A"]["band_snapshots"] = band_snapshots_2
            markers["transitions"]["B_to_A"]["before_outgoing_fade"] = {
                "audio_time_sec": st_before_fade_b["clock"]["audio_time_sec"],
                "incoming_deck": st_before_fade_b["decks"]["A"],
                "incoming_meters": st_before_fade_b["meters"]["deck_a"],
                "outgoing_meters": st_before_fade_b["meters"]["deck_b"],
            }

            # Fade down Deck B channel fader and pause B while Song 3 continues on Deck A
            fx.ramp_cc14("channel_fader", "B", MIDI_14BIT_MAX, 0, duration_sec=beat_dur, steps=16)
            time.sleep(0.1)
            fx.send_button_press_release("play_pause", "B")
            _wait_for_state(client, lambda s: not s["decks"]["B"]["playing"], timeout_sec=2.0)

            # Let Song 3 groove cleanly for 2 beats at the end
            time.sleep(2.0 * beat_dur)
            st_end = client.get("/state").json()
            markers["end_audio_t"] = st_end["clock"]["audio_time_sec"]
            markers["transitions"]["B_to_A"]["after_outgoing_paused"] = {
                "audio_time_sec": st_end["clock"]["audio_time_sec"],
                "deck_a_still_playing": st_end["decks"]["A"]["playing"],
                "deck_b_meters": st_end["meters"]["deck_b"],
            }
        finally:
            rec_info = client.post("/recording/stop").json()
            markers["recording_info"] = rec_info
            time.sleep(0.15)
            recorder.stop()

    # Persist ordered event log as JSONL (snapshot + ordered discrete events)
    all_records = recorder.snapshots + recorder.events
    with events_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec) + "\n")

    report = verify_acceptance_run(
        events=recorder.events,
        wav_path=wav_path,
        markers=markers,
        out_of_order_count=recorder.out_of_order_count,
    )
    report["artifacts"] = {
        "wav_path": str(wav_path),
        "events_path": str(events_path),
        "report_path": str(report_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _find_band_completion_time(
    events: list[dict[str, Any]],
    band: str,
    incoming_deck: str,
    after_audio_t: float,
    before_audio_t: float,
) -> float | None:
    """Return the first audio_time_sec in [after_audio_t, before_audio_t] where incoming_deck's band reaches unity."""
    for ev in events:
        if ev.get("type") != "midi_control":
            continue
        t = float(ev["audio_time_sec"])
        if t < after_audio_t or t > before_audio_t:
            continue
        d = ev["data"]
        if d.get("control") == band and d.get("deck") == incoming_deck and int(d.get("raw_value", 0)) >= 8000:
            return t
    return None


def verify_acceptance_run(
    *,
    events: list[dict[str, Any]],
    wav_path: Path,
    markers: dict[str, Any],
    out_of_order_count: int = 0,
) -> dict[str, Any]:
    """Objectively assert all acceptance criteria against the event log, telemetry markers, and master WAV."""
    checks: list[dict[str, Any]] = []

    def add_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    # 0. Event stream ordering & judged mode
    add_check(
        "event_stream_ordered",
        out_of_order_count == 0 and len(events) > 20,
        f"events={len(events)}, out_of_order={out_of_order_count}",
    )
    add_check(
        "judged_mode_enforced",
        markers.get("judged_mode_manual_status") == 403,
        f"manual-midi HTTP status in judged mode = {markers.get('judged_mode_manual_status')}",
    )

    # 1. Physical initialization over MIDI
    s1 = markers.get("step1_state", {})
    mm = s1.get("measured_midi", {})
    init_ok = (
        mm.get("deck_a", {}).get("channel_fader", {}).get("raw") == MIDI_14BIT_MAX
        and mm.get("deck_a", {}).get("eq_low", {}).get("raw") == MIDI_14BIT_CENTER
        and mm.get("deck_a", {}).get("eq_mid", {}).get("raw") == MIDI_14BIT_CENTER
        and mm.get("deck_a", {}).get("eq_high", {}).get("raw") == MIDI_14BIT_CENTER
        and mm.get("deck_b", {}).get("channel_fader", {}).get("raw") == 0
        and mm.get("deck_b", {}).get("eq_low", {}).get("raw") == 0
        and mm.get("deck_b", {}).get("eq_mid", {}).get("raw") == 0
        and mm.get("deck_b", {}).get("eq_high", {}).get("raw") == 0
        and mm.get("crossfader", {}).get("raw") == MIDI_14BIT_CENTER
        and s1.get("sync_enabled") is True
    )
    add_check("physical_init_via_midi", init_ok, f"sync={s1.get('sync_enabled')}, xfade={mm.get('crossfader', {}).get('raw')}")

    # 2. Crossfader remained centered throughout the entire performance
    xf_values = [
        int(e["data"]["raw_value"])
        for e in events
        if e.get("type") == "midi_control" and e["data"].get("control") == "crossfader"
    ]
    xf_centered = len(xf_values) > 0 and all(8191 <= v <= 8192 for v in xf_values)
    add_check("crossfader_centered", xf_centered, f"observed crossfader values={sorted(set(xf_values))}")

    # 3. Track IDs & Load events
    loads = [(e["seq"], e["data"]["deck"], e["data"]["track_id"]) for e in events if e.get("type") == "deck_loaded"]
    expected_loads = [
        ("A", "track_01_solar_pulse"),
        ("B", "track_02_neon_stride"),
        ("A", "track_03_velvet_drive"),
    ]
    actual_load_pairs = [(d, tid) for _, d, tid in loads]
    add_check(
        "track_ids_loaded_in_order",
        actual_load_pairs == expected_loads,
        f"expected={expected_loads}, actual={actual_load_pairs}",
    )

    # 4. Transport ordering
    transports = [
        (e["seq"], e["data"]["deck"], e["data"]["action"], e["data"].get("track_id"))
        for e in events
        if e.get("type") == "deck_transport"
    ]
    expected_transports = [
        ("A", "play", "track_01_solar_pulse"),
        ("B", "play", "track_02_neon_stride"),
        ("A", "pause", "track_01_solar_pulse"),
        ("A", "play", "track_03_velvet_drive"),
        ("B", "pause", "track_02_neon_stride"),
    ]
    actual_transports = [(d, act, tid) for _, d, act, tid in transports]
    add_check(
        "transport_ordering",
        actual_transports == expected_transports,
        f"expected={expected_transports}, actual={actual_transports}",
    )

    # 5. Band swap order: LOW -> HIGH -> MID for BOTH A->B and B->A
    t1 = markers["transitions"].get("A_to_B", {})
    t2 = markers["transitions"].get("B_to_A", {})
    for label, tr, inc_deck in [("band_order_A_to_B", t1, "B"), ("band_order_B_to_A", t2, "A")]:
        t_start = float(tr.get("swap_start_audio_t", 0.0))
        t_end = float(tr.get("before_outgoing_fade", {}).get("audio_time_sec", 9999.0))
        t_low = _find_band_completion_time(events, "eq_low", inc_deck, t_start, t_end)
        t_high = _find_band_completion_time(events, "eq_high", inc_deck, t_start, t_end)
        t_mid = _find_band_completion_time(events, "eq_mid", inc_deck, t_start, t_end)
        ok = (
            t_low is not None
            and t_high is not None
            and t_mid is not None
            and t_low < t_high < t_mid
        )
        add_check(label, ok, f"t_low={t_low}, t_high={t_high}, t_mid={t_mid}")

    # 6. Audible energy transfer (killed EQ silent -> incoming audible BEFORE outgoing fade -> outgoing silent)
    for label, tr, inc_key, out_key in [
        ("audible_energy_transfer_A_to_B", t1, "deck_b_meters", "deck_a_meters"),
        ("audible_energy_transfer_B_to_A", t2, "deck_a_meters", "deck_b_meters"),
    ]:
        killed_db = float(tr.get("incoming_killed_meters", {}).get("post_fader_rms_dbfs", 0.0))
        bf = tr.get("before_outgoing_fade", {})
        inc_db = float(bf.get("incoming_meters", {}).get("post_fader_rms_dbfs", -120.0))
        inc_bands = bf.get("incoming_meters", {}).get("band_rms_dbfs", {})
        out_post_fade_db = float(
            tr.get("after_outgoing_paused", {})
            .get(out_key, {})
            .get("post_fader_rms_dbfs", 0.0)
        )
        ok = (
            killed_db < -50.0
            and inc_db > -35.0
            and float(inc_bands.get("low", -120.0)) > -42.0
            and float(inc_bands.get("mid", -120.0)) > -42.0
            and float(inc_bands.get("high", -120.0)) > -42.0
            and out_post_fade_db < -55.0
        )
        add_check(
            label,
            ok,
            f"killed={killed_db:.1f}dB, pre_fade_inc={inc_db:.1f}dB (L/M/H={inc_bands}), post_pause_out={out_post_fade_db:.1f}dB",
        )

    # 7. Mixer persistence across track load on Deck A
    persisted = t1.get("after_outgoing_paused", {}).get("deck_a_mixer_persisted", {})
    persist_ok = (
        persisted.get("channel_fader", {}).get("raw") == 0
        and persisted.get("eq_low", {}).get("raw") == 0
        and persisted.get("eq_mid", {}).get("raw") == 0
        and persisted.get("eq_high", {}).get("raw") == 0
        and t1.get("after_outgoing_paused", {}).get("deck_b_still_playing") is True
    )
    add_check(
        "mixer_persisted_across_load",
        persist_ok,
        f"deck_a_fader={persisted.get('channel_fader', {}).get('raw')}, deck_b_playing={t1.get('after_outgoing_paused', {}).get('deck_b_still_playing')}",
    )

    # 8. Onset error & phrase alignment on BOTH incoming cue starts
    for label, tr in [("onset_and_phrase_A_to_B", t1), ("onset_and_phrase_B_to_A", t2)]:
        m = tr.get("incoming_start_metrics")
        if not m:
            add_check(label, False, "incoming deck never started playing (no start_metrics)")
        else:
            onset_err = abs(float(m["onset_error_ms"]))
            phrase_err = abs(float(m["phrase_alignment_error_ms"]))
            ok = onset_err <= 25.0 and phrase_err <= 25.0
            add_check(
                label,
                ok,
                f"onset_err={onset_err:.2f}ms, phrase_err={phrase_err:.2f}ms, bar_in_phrase={m['master_bar_in_phrase_at_start']}, beat={m['master_beat_in_bar_at_start']}",
            )

    # 9. Uninterrupted master audio WAV & headroom verification
    wav_ok = False
    wav_detail = "WAV missing"
    if wav_path.exists():
        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        dur = len(audio) / float(sr)
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        rec_start_t = float(markers.get("recording_start_audio_t", 0.0))
        first_play_rel = max(0.0, float(markers.get("deck_a_start_audio_t", rec_start_t + 0.5)) - rec_start_t)
        start_s = int((first_play_rel + 0.35) * sr)
        end_s = max(start_s + sr, len(audio) - int(0.35 * sr))
        active = audio[start_s:end_s]
        win = int(0.25 * sr)
        hop = int(0.125 * sr)
        min_win_db = 0.0
        if len(active) >= win:
            win_dbs = []
            for pos in range(0, len(active) - win + 1, hop):
                seg = active[pos : pos + win]
                win_dbs.append(linear_to_dbfs(float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))))
            min_win_db = min(win_dbs)
        else:
            min_win_db = -120.0
        bands = analyze_audio_bands(active, sr=sr)
        wav_ok = (
            sr == SAMPLE_RATE
            and audio.shape[1] == 2
            and dur >= 12.0
            and peak < 0.995
            and min_win_db > -34.0
            and bands["low_dbfs"] > -36.0
            and bands["mid_dbfs"] > -36.0
            and bands["high_dbfs"] > -36.0
        )
        wav_detail = (
            f"sr={sr}, dur={dur:.2f}s, peak={peak:.3f}, min_250ms_rms={min_win_db:.1f}dB, "
            f"bands_dB=(L:{bands['low_dbfs']}, M:{bands['mid_dbfs']}, H:{bands['high_dbfs']})"
        )
    add_check("uninterrupted_master_wav", wav_ok, wav_detail)

    passed = all(c["passed"] for c in checks)
    return {
        "scenario": markers.get("scenario"),
        "passed": passed,
        "failed_checks": [c["name"] for c in checks if not c["passed"]],
        "checks": checks,
    }
