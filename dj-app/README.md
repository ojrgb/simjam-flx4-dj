# Sim Jam DJ

Local two-deck DJ application for macOS designed for the **Sim Jam** DDJ-FLX4 robotic performance. Owns audio playback, track library & local import, shared beat/phrase grids, real-time 3-band kill EQ mixing, CoreMIDI input (`"Sim Jam FLX4"`), WAV recording, and a loopback Observation API (`GET /state` + ordered `WS /events`). Completely independent of Viam credentials and the Blender model.

From the repository root, run `cd dj-app && ./run.sh --open-browser`. The **Sim Jam Demo** playlist is generated locally. Add your own music under `~/Documents/Music/<album>/`. Install FFmpeg for MP3 import and export. The Viam service selects its MIDI port when you reset. For a live show, select your speakers in the console and set `silent_audio` to `false` on the service. [Robot handoff instructions](../README.md)

---

## Quick Start (One Command)

Requires macOS + [`uv`](https://docs.astral.sh/uv/) (Python 3.12+).

### 1. Start and hear the full two-deck demo (one command)
```bash
./run_demo.sh
```
This launches the DJ app with CoreAudio enabled, spawns the separate-process Pioneer DDJ-FLX4 CoreMIDI fixture sender, plays the complete audible two-transition set (Song 1 → Song 2 on A→B, then Song 2 → Song 3 on B→A with LOW → HIGH → MID kill-EQ swaps), saves the master WAV and ordered JSONL event log under `artifacts/`, and runs all acceptance assertions.

*(Pass `--open-browser` to watch the live DJ console UI during the demo, or `--swap-beats 4` to adjust band swap duration.)*

### 2. Run the interactive local DJ app
```bash
./run.sh --open-browser
```
- Opens the operator console at `http://127.0.0.1:8765`.
- Select a CoreMIDI input (defaults to **`Sim Jam FLX4`** with automatic reconnection) and CoreAudio output device.
- Click **Enable Audio** to start CoreAudio output (or pass `--enable-audio` on the command line).
- Use **Manual Test: ON** for standalone development — every on-screen button, browse click, fader, and EQ emits genuine Pioneer DDJ-FLX4 MIDI byte packets through the exact same decoder as CoreMIDI.
- Pass `--judged-mode` (or `POST /reset` with `{"judged_mode": true}`) for a judged run where only CoreMIDI commands can alter the performance.

### 3. Run the repeatable smoke test
```bash
./smoke_test.sh
```
Runs unit and live CoreMIDI integration tests covering LR4 unity/kill EQ, gain smoothing, Pioneer 14-bit/relative/edge decoding, load protection, mixer persistence, local file import, CoreMIDI one-fader proof (`0`, `8009`, `16383`) & state-preserving reconnection, WebSocket snapshot-on-reconnect, the full A→B & B→A acceptance pass, and negative failure tests (missed `LOAD`, zero incoming channel, mistimed cue, and wrong band swap order).

---

## Built-In Tracks, Reference Library & Rekordbox-Style Waveforms

When `~/Downloads/MEGAREX - SPD GAR 001` (or any folder set via `SIM_JAM_LIBRARY_DIR`) is present, all reference tracks are auto-loaded with detected BPM, first downbeat, **Camelot Wheel musical key analysis** (`1A`–`12B`, sorted in Camelot harmonic mixing order with live harmonic-compatibility indicators `=` / `↔` / `↑` / `↓`), album artwork, and cached 3-band (`LOW`/`MID`/`HIGH`) waveforms (`100 fps` detail + `600`-bin overview). The packed single-screen operator console displays **Rekordbox-style parallel stacked scrolling waveforms** (selectable **`3Band`** / **`RGB`** / **`Blue`** modes, beat-scaled grid with red bar downbeats, orange CUE flags, beat-sync phase meter, zoom `−`/`+` or scroll wheel) alongside per-deck full-track overview stripes (with phrase bar, zoom viewport bracket, and click-to-seek in standalone manual mode).

The app synthesizes three original, harmonically compatible (A minor) 32-bar tracks on first launch for deterministic acceptance testing:

| Stable Track ID | Title | Native BPM | Structure |
|---|---|---:|---|
| `track_01_solar_pulse` | Solar Pulse | 120.0 | 4/4, 32 bars, 8 × 4-bar phrases |
| `track_02_neon_stride` | Neon Stride | 124.0 | 4/4, 32 bars, 8 × 4-bar phrases |
| `track_03_velvet_drive` | Velvet Drive | 118.0 | 4/4, 32 bars, 8 × 4-bar phrases |

Local audio files (`WAV`, `AIFF`, `FLAC`, `OGG`, plus `MP3`/`M4A` via `ffmpeg`) can be imported from the UI or `POST /library/import` / `POST /library/import-path`, with editable `bpm`, `first_downbeat_sec`, and `entry_cue_sec` (`PATCH /library/{track_id}`).

---

## Pioneer DDJ-FLX4 Unshifted MIDI Mapping

Verified against the Pioneer DJ DDJ-FLX4 MIDI Message List and Mixxx `Pioneer-DDJ-FLX4.midi.xml` / `midicontroller.cpp`:

| Control | Status (hex) | Data1 / CC or Note (hex) | Decoding |
|---|---|---|---|
| Deck A / B Channel Fader | `B0` / `B1` | MSB `13`, LSB `33` | 14-bit `(MSB << 7) \| LSB`, once per pair (`0..16383`) |
| Deck A / B EQ LOW | `B0` / `B1` | MSB `0F`, LSB `2F` | 14-bit (`0` = kill `-∞ dB`, `8191..8192` = 12 o'clock unity `0 dB`, `16383` = `+6 dB`) |
| Deck A / B EQ MID | `B0` / `B1` | MSB `0B`, LSB `2B` | 14-bit (same) |
| Deck A / B EQ HIGH | `B0` / `B1` | MSB `07`, LSB `27` | 14-bit (same) |
| Deck A / B TRIM | `B0` / `B1` | MSB `04`, LSB `24` | 14-bit (`8191..8192` = unity `0 dB`) |
| Crossfader | `B6` | MSB `1F`, LSB `3F` | 14-bit (`8191..8192` center admits **both** decks at unity) |
| Deck A / B PLAY/PAUSE | `90` / `91` | `0B` | Edge-triggered rising edge (`vel > 0` from released); releases (`vel = 0` or `8x`) & held repeats ignored |
| LOAD Deck A / B | `96` | `46` / `47` | Edge-triggered rising edge; **rejected** when target deck is playing/armed |
| Deck A / B CUE | `90` / `91` | `0C` | Edge-triggered rising edge (returns to `entry_cue_sec`) |
| Browse Rotation | `B6` | `40` | Relative 7-bit two's complement (`<SelectKnob/>`: `0x01..0x3F` = `+1..+63`, `0x7F..0x40` = `-1..-64`) |

- Repeated identical absolute 14-bit values are idempotent and harmless.
- Reconnecting CoreMIDI clears only half-received MSB/LSB buffers and held-button states, preserving library highlight, loaded tracks, transport, and beat grid without inventing a scroll or button press.

---

## Audio Engine, Tempo Sync & Play Quantization

- **3-Band Kill EQ:** Phase-aligned 4th-order Linkwitz-Riley (LR4, 24 dB/oct) crossover at `250 Hz` and `2500 Hz` with matching all-pass phase compensation on LOW. Center (`8191..8192`) yields exact mathematical unity (`0.000 dB` ripple across 20 Hz–24 kHz); full cut (`0`) multiplies the isolated band by exact `0.0`.
- **Smoothing & Headroom:** 10 ms per-sample exponential gain smoothing on all faders, EQs, trim, and crossfader; `-4.0 dB` master bus headroom plus a transparent soft limiter above `-1.0 dBFS`. Master output is streamed to CoreAudio and recordable losslessly as 48 kHz stereo 16-bit PCM WAV via an async writer thread.
- **Tempo Sync (Fixed ON):** The first playing deck establishes `master_bpm` and the shared beat grid; incoming decks automatically resample at `master_bpm / native_bpm` and hand over master ownership seamlessly when the outgoing deck pauses.
- **Play Quantization (Default: `beat`):**
  - When no deck is playing, `PLAY` starts immediately and anchors Beat 1 / Phrase 1.
  - When the other deck is playing (`quantize_mode = "beat"`):
    - Pressing `PLAY` ahead of the next beat arms the deck (`transport = "armed"`) and starts **sample-accurately** on the next beat boundary (`onset_error_ms ≈ 0 ms`).
    - Pressing `PLAY` within `50 ms` after a beat boundary performs a **late-slip catch**, starting immediately with playhead offset by the elapsed latency so beat phase stays locked.
    - Phrase alignment is tracked and reported via `phrase_alignment_error_ms`, `master_bar_in_phrase_at_start`, and `master_beat_in_bar_at_start`, making mistimed cues cleanly distinguishable from muted channels and failed band swaps.
  - Quantization mode (`"none" | "beat" | "bar" | "phrase"`) can also be configured via `POST /reset`.

---

## Observation API & Clock Contract

- `GET /state` — Read-only JSON snapshot containing `clock`, `audio`, `midi` (including `last_midi_event` with `seq` and `monotonic_ts`), `library` (ordered tracks + `highlighted_track_id`), `sync`, `decks.A` / `decks.B`, `measured_midi`, `applied_mixer`, and `meters` (pre-fader, post-fader, per-band, and master RMS/peak dBFS).
- `WS /events` — Ordered WebSocket event stream. Immediately sends a complete `snapshot` on connect/reconnect, followed by monotonically sequenced (`seq`) discrete events (`midi_control`, `library_highlight`, `deck_loaded`, `load_rejected`, `deck_armed`, `deck_transport`, `beat_tick`, `midi_connection`, `reset`) plus optional live `telemetry`.
- `POST /reset` — Harness reset (`{"judged_mode": true, "quantize_mode": "beat", "preset": "test", "reset_clock": true}`).
- `POST /capture/start`, `POST /capture/stop`, `GET /capture/list`, `POST /capture/bounce` — Record incoming MIDI moves & deck/playlist actions as timestamped JSON (`artifacts/captures/*.json`) while the sim drives the app (even silently with audio off), then bounce the full mix deterministically offline to 48 kHz stereo WAV (`artifacts/bounces/*.wav`) via the API, UI **JSON / Bounce** buttons, or CLI:
  ```bash
  uv run sim-jam-bounce artifacts/captures/<capture>.json -o artifacts/bounces/mix.wav
  ```

### Clock Definition & Units
- **Authoritative Audio Clock:** Monotonic `audio_sample_index` at `sample_rate = 48000 Hz`, reported as `audio_time_sec = audio_sample_index / 48000.0` (seconds).
- **Timestamp Relation:** Every audio block captures `(anchor_audio_time_sec, anchor_monotonic_sec)` against Python's `time.monotonic()`. Relate any host monotonic timestamp `t_mono` to the audio clock via:
  ```text
  audio_time_sec(t_mono) = anchor_audio_time_sec + (t_mono - anchor_monotonic_sec)
  ```
- **Units:** time in `seconds`, tempo in `bpm`, meters in `dbfs`, MIDI 14-bit raw values in `0..16383`, beat/bar/phrase phase in `0..1` cycles.

---

## Separate MIDI Fixture Sender

Test individual controls or the full acceptance set from a separate process publishing a CoreMIDI virtual source:

```bash
# One-fader proof (Deck A channel fader: 0, 8009, 8009, 16383)
uv run sim-jam-fixture --port-name "Sim Jam FLX4" one-fader

# Full acceptance run against a running app (supports --scenario pass|missed_load|zero_channel|mistimed_cue|wrong_band_order)
uv run sim-jam-fixture --port-name "Sim Jam FLX4" acceptance --server-url http://127.0.0.1:8765 --swap-beats 2.0
```
