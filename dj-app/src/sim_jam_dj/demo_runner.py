"""One-command audible Sim Jam demo runner.

Launches the local DJ app with CoreAudio output enabled, spawns the separate-process
CoreMIDI fixture sender, plays the complete two-deck A->B and B->A acceptance performance
audibly, saves the master WAV and ordered event log under artifacts/, and prints assertions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import httpx
import rtmidi

from .config import ARTIFACTS_DIR, DEFAULT_HOST, DEFAULT_MIDI_PORT_NAME


def _choose_demo_midi_port(preferred: str) -> str:
    """Use 'Sim Jam FLX4' if not already occupied by another live bridge; otherwise avoid port collision."""
    probe = rtmidi.MidiIn()
    try:
        existing = probe.get_ports()
    finally:
        del probe
    if preferred in existing:
        alt = f"{preferred} Fixture"
        print(f'Note: Live "{preferred}" CoreMIDI source already present; demo fixture will publish "{alt}".')
        return alt
    return preferred


def main() -> None:
    parser = argparse.ArgumentParser(description="One-command audible Sim Jam DJ demo & acceptance verification")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP/WS port (default: 8765)")
    parser.add_argument("--midi-port", default=DEFAULT_MIDI_PORT_NAME, help="CoreMIDI virtual port name")
    parser.add_argument("--swap-beats", type=float, default=2.0, help="Beats per EQ band swap (default: 2.0)")
    parser.add_argument("--audio-device", type=int, default=None, help="Optional CoreAudio output device ID")
    parser.add_argument("--offline-audio", action="store_true", help="Silent real-time clock (headless CI)")
    parser.add_argument("--open-browser", action="store_true", help="Open DJ console UI in browser during demo")
    parser.add_argument("--output-dir", default=str(ARTIFACTS_DIR), help="Directory for WAV & event log")
    args = parser.parse_args()

    midi_port = _choose_demo_midi_port(args.midi_port)
    url = f"http://{DEFAULT_HOST}:{args.port}"
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    server_cmd = [
        sys.executable,
        "-m",
        "sim_jam_dj.cli",
        "--host",
        DEFAULT_HOST,
        "--port",
        str(args.port),
        "--midi-port",
        midi_port,
        "--enable-audio",
    ]
    if args.offline_audio:
        server_cmd.append("--offline-audio")
    if args.audio_device is not None:
        server_cmd.extend(["--audio-device", str(args.audio_device)])

    print(f"Starting Sim Jam DJ server at {url} (CoreMIDI target: {midi_port})...")
    server_proc = subprocess.Popen(server_cmd)
    try:
        # Wait for HTTP /state to become ready
        deadline = time.monotonic() + 15.0
        ready = False
        while time.monotonic() < deadline:
            try:
                r = httpx.get(f"{url}/state", timeout=1.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.15)
        if not ready:
            raise RuntimeError("Sim Jam DJ server did not become ready in time")

        if args.open_browser:
            webbrowser.open(url)

        print("Launching separate-process Pioneer DDJ-FLX4 CoreMIDI fixture sender for acceptance performance...")
        fixture_cmd = [
            sys.executable,
            "-m",
            "sim_jam_dj.midi_fixture",
            "--port-name",
            midi_port,
            "acceptance",
            "--server-url",
            url,
            "--swap-beats",
            str(args.swap_beats),
            "--scenario",
            "pass",
            "--output-dir",
            str(out_dir),
        ]
        res = subprocess.run(fixture_cmd, check=False)
        report_path = out_dir / "acceptance_pass_report.json"
        if report_path.exists():
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            print("\nArtifacts saved:")
            print(f"  Master WAV : {rep['artifacts']['wav_path']}")
            print(f"  Event Log  : {rep['artifacts']['events_path']}")
            print(f"  Report     : {rep['artifacts']['report_path']}")
        if res.returncode != 0:
            raise SystemExit(res.returncode)
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            server_proc.kill()


if __name__ == "__main__":
    main()
