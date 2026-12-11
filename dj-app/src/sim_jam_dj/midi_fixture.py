"""Separate-process CoreMIDI virtual source publisher & Pioneer DDJ-FLX4 fixture sender.

Publishes a native macOS CoreMIDI virtual source (default: "Sim Jam FLX4") and sends
genuine unshifted Pioneer DDJ-FLX4 raw MIDI packets (14-bit MSB/LSB CC pairs,
7-bit two's complement relative browse detents, and edge-triggered button press/release).
"""

from __future__ import annotations

import argparse
import time
from typing import Iterable

import rtmidi

from .config import DEFAULT_MIDI_PORT_NAME, MIDI_14BIT_CENTER, MIDI_14BIT_MAX
from .midi_decoder import encode_button, encode_cc14, encode_select_knob


class PioneerFLX4FixtureSender:
    """Publishes a CoreMIDI virtual source and sends raw Pioneer DDJ-FLX4 MIDI packets."""

    def __init__(self, port_name: str = DEFAULT_MIDI_PORT_NAME) -> None:
        self.port_name = port_name
        self._out: rtmidi.MidiOut | None = None

    def open(self) -> None:
        if self._out is not None:
            return
        out = rtmidi.MidiOut()
        out.open_virtual_port(self.port_name)
        self._out = out
        # Brief settle for macOS CoreMIDI source registration
        time.sleep(0.15)

    def close(self) -> None:
        if self._out is not None:
            try:
                self._out.close_port()
                self._out.delete()
            except Exception:
                pass
            self._out = None

    def __enter__(self) -> "PioneerFLX4FixtureSender":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def send_raw(self, messages: Iterable[list[int]], inter_msg_delay_sec: float = 0.001) -> None:
        if self._out is None:
            raise RuntimeError("Fixture MIDI output port is not open")
        for msg in messages:
            self._out.send_message(msg)
            if inter_msg_delay_sec > 0:
                time.sleep(inter_msg_delay_sec)

    def send_cc14(self, control: str, deck: str | None, raw_14bit: int) -> None:
        self.send_raw(encode_cc14(control, deck, raw_14bit))

    def send_browse(self, delta: int) -> None:
        self.send_raw(encode_select_knob(delta))

    def send_button_press_release(self, control: str, deck: str | None, hold_sec: float = 0.015) -> None:
        self.send_raw(encode_button(control, deck, True), inter_msg_delay_sec=0.0)
        time.sleep(hold_sec)
        self.send_raw(encode_button(control, deck, False), inter_msg_delay_sec=0.0)

    def ramp_cc14(
        self,
        control: str,
        deck: str | None,
        start_val: int,
        end_val: int,
        duration_sec: float,
        steps: int = 24,
    ) -> None:
        """Smoothly ramp a single 14-bit control over duration_sec."""
        steps = max(2, int(steps))
        t0 = time.monotonic()
        for i in range(steps + 1):
            frac = i / float(steps)
            val = int(round(start_val + (end_val - start_val) * frac))
            self.send_cc14(control, deck, val)
            if i < steps:
                target_t = t0 + ((i + 1) / float(steps)) * duration_sec
                rem = target_t - time.monotonic()
                if rem > 0:
                    time.sleep(rem)

    def swap_band(
        self,
        band_control: str,
        from_deck: str,
        to_deck: str,
        duration_sec: float,
        steps: int = 28,
        unity: int = MIDI_14BIT_CENTER,
    ) -> None:
        """Simultaneously sweep outgoing deck band (unity -> 0) and incoming deck band (0 -> unity)."""
        steps = max(2, int(steps))
        t0 = time.monotonic()
        for i in range(steps + 1):
            frac = i / float(steps)
            out_val = int(round(unity * (1.0 - frac)))
            in_val = int(round(unity * frac))
            self.send_cc14(band_control, from_deck, out_val)
            self.send_cc14(band_control, to_deck, in_val)
            if i < steps:
                target_t = t0 + ((i + 1) / float(steps)) * duration_sec
                rem = target_t - time.monotonic()
                if rem > 0:
                    time.sleep(rem)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Standalone Pioneer DDJ-FLX4 CoreMIDI virtual source fixture sender"
    )
    parser.add_argument(
        "--port-name",
        default=DEFAULT_MIDI_PORT_NAME,
        help=f'Virtual CoreMIDI source name (default: "{DEFAULT_MIDI_PORT_NAME}")',
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_one = sub.add_parser("one-fader", help="Send one-fader proof (Deck A fader: 0, 8009, 8009, 16383)")
    p_one.add_argument("--dwell", type=float, default=0.35, help="Seconds between steps")
    p_one.add_argument("--wait-ready", type=float, default=0.6, help="Seconds to wait for DJ app to attach")

    p_acc = sub.add_parser("acceptance", help="Run full acceptance performance against running DJ app")
    p_acc.add_argument("--server-url", default="http://127.0.0.1:8765")
    p_acc.add_argument("--swap-beats", type=float, default=2.0, help="Beats per EQ band swap")
    p_acc.add_argument(
        "--scenario",
        choices=["pass", "missed_load", "zero_channel", "mistimed_cue", "wrong_band_order"],
        default="pass",
    )
    p_acc.add_argument("--output-dir", default="artifacts")
    p_acc.add_argument("--no-reset", action="store_true")

    args = parser.parse_args()

    if args.cmd == "one-fader":
        with PioneerFLX4FixtureSender(args.port_name) as fx:
            print(f'Published CoreMIDI virtual source "{args.port_name}". Waiting {args.wait_ready:.2f}s...')
            time.sleep(args.wait_ready)
            for val in (0, 8009, 8009, MIDI_14BIT_MAX):
                print(f"  Sending Deck A channel_fader = {val} (MSB={val >> 7:#04x}, LSB={val & 0x7F:#04x})")
                fx.send_cc14("channel_fader", "A", val)
                time.sleep(args.dwell)
            print("One-fader sequence complete.")
    elif args.cmd == "acceptance":
        from pathlib import Path
        from .acceptance import run_acceptance_performance

        report = run_acceptance_performance(
            server_url=args.server_url,
            port_name=args.port_name,
            swap_beats=args.swap_beats,
            scenario=args.scenario,
            output_dir=Path(args.output_dir),
            do_reset=not args.no_reset,
        )
        print(f"Acceptance scenario={args.scenario}: passed={report['passed']}")
        for chk in report["checks"]:
            mark = "PASS" if chk["passed"] else "FAIL"
            print(f"  [{mark}] {chk['name']}: {chk['detail']}")
        if args.scenario == "pass" and not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
