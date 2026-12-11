"""CLI entry point for starting the local Sim Jam DJ application."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn

from .config import DEFAULT_HOST, DEFAULT_MIDI_PORT_NAME, DEFAULT_PORT
from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Sim Jam local two-deck DJ application (Pioneer DDJ-FLX4 CoreMIDI)")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Loopback host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"HTTP/WS port (default: {DEFAULT_PORT})")
    parser.add_argument(
        "--midi-port",
        default=DEFAULT_MIDI_PORT_NAME,
        help=f'Initial CoreMIDI source name (default: "{DEFAULT_MIDI_PORT_NAME}", use "" for none)',
    )
    parser.add_argument(
        "--enable-audio",
        action="store_true",
        help="Start CoreAudio output immediately on launch (otherwise use Enable Audio button / POST /audio/enable)",
    )
    parser.add_argument(
        "--offline-audio",
        action="store_true",
        help="Run audio engine on a real-time silent clock instead of CoreAudio (headless CI)",
    )
    parser.add_argument("--audio-device", type=int, default=None, help="CoreAudio output device ID")
    parser.add_argument(
        "--judged-mode",
        action="store_true",
        help="Enforce judged run: reject manual UI MIDI injection so only CoreMIDI commands alter performance",
    )
    parser.add_argument("--record-wav", default=None, help="Immediately record master output to WAV path")
    parser.add_argument("--open-browser", action="store_true", help="Open operator console UI in default browser")
    args = parser.parse_args()

    midi_port = args.midi_port if args.midi_port else None
    app = create_app(
        midi_port=midi_port,
        auto_enable_audio=args.enable_audio,
        offline_realtime=args.offline_audio,
        audio_device_id=args.audio_device,
        judged_mode=args.judged_mode,
        record_wav_path=args.record_wav,
    )

    url = f"http://{args.host}:{args.port}"
    print(f"Sim Jam DJ running at {url}")
    print(f"  Observation API : GET {url}/state  |  WS ws://{args.host}:{args.port}/events")
    print(f"  Target MIDI Port: {midi_port or '(none)'}")
    if not args.enable_audio:
        print("  Audio Engine    : Standby (click 'Enable Audio' in UI or POST /audio/enable)")

    if args.open_browser:
        def _open() -> None:
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
