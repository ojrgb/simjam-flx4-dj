"""Local DJ engine, playlist selection, and FLX4 sensor-to-MIDI mapping."""

import asyncio
import json
import math
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BANDS = (("low", "Low", 0x0F), ("high", "Hi", 0x07), ("mid", "Mid", 0x0B))


BUTTON_THRESHOLDS = {"play": -0.0008, "load": -0.0006}


class DJUnavailable(ConnectionError):
    """The DJ server could not be reached."""


def compatible(first, second):
    def parse(track):
        key = track.get("camelot") or ""
        if key[:-1].isdigit() and key[-1:] in ("A", "B") and 1 <= int(key[:-1]) <= 12:
            return int(key[:-1]), key[-1]
        return None

    a, b = parse(first), parse(second)
    return bool(
        a and b and (a[0] == b[0] or (a[1] == b[1] and (a[0] - b[0]) % 12 in (1, 11)))
    )


def set_order(tracks):
    remaining = [
        track for track in tracks if "continuous dj mix" not in track["title"].lower()
    ]
    if len(remaining) < 2:
        raise ValueError("The playlist needs at least two individual tracks")
    order = [remaining.pop(0)]
    while remaining:
        index = next(
            (i for i, track in enumerate(remaining) if compatible(order[-1], track)), 0
        )
        order.append(remaining.pop(index))
    return order


def eq_value(radians):
    if radians >= math.radians(134.5):
        return 0
    return max(0, min(16383, round(16383 * (0.5 - radians / math.radians(270)))))


class Deck:
    def __init__(self, url, port):
        self.url = url.rstrip("/")
        self.port = port
        self.midi = None
        self.previous = {}
        self.down = {}

    async def request(self, path, body=None, *, timeout=12):
        def call():
            payload = json.dumps(body).encode() if body is not None else None
            request = Request(
                self.url + path,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            try:
                with urlopen(request, timeout=timeout) as response:
                    return json.load(response)
            except HTTPError as exc:
                if exc.code in (502, 503, 504):
                    raise DJUnavailable(f"DJ app {path}: HTTP {exc.code}") from exc
                raise RuntimeError(
                    f"DJ app {path}: {exc.code} {exc.read(300).decode()}"
                ) from exc
            except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
                raise DJUnavailable(f"DJ app {path} unavailable: {exc}") from exc

        return await asyncio.to_thread(call)

    async def state(self, *, timeout=12):
        return await self.request("/state", timeout=timeout)

    async def connect(self):
        if self.midi is None:
            import rtmidi

            self.midi = rtmidi.MidiOut()
            self.midi.open_virtual_port(self.port)
        await self.request("/midi/select", {"port_name": self.port})
        for _ in range(30):
            state = await self.state()
            if (
                state["midi"]["connected"]
                and state["midi"]["selected_port"] == self.port
            ):
                return
            await asyncio.sleep(0.1)
        raise RuntimeError(f"DJ app did not connect to {self.port}")

    async def pause_transports(self):
        # The operator stopped the performance. Audio and sensor feedback are
        # already off, so pending launches cannot fire during teardown.
        decks = (await self.state())["decks"]
        active = [
            letter
            for letter in "AB"
            if decks[letter]["transport"] in ("playing", "armed")
        ]
        for letter in active:
            note_on = 0x90 + "AB".index(letter)
            self.midi.send_message([note_on, 0x0B, 127])
            self.midi.send_message([note_on, 0x0B, 0])
        if active:
            for _ in range(25):
                decks = (await self.state())["decks"]
                if all(decks[letter]["transport"] == "paused" for letter in active):
                    return
                await asyncio.sleep(0.08)
            raise RuntimeError("DJ transports did not pause after stop")

    def close(self):
        if self.midi is not None:
            self.midi.close_port()
            self.midi = None

    def feedback(self, readings):
        def cc(ch, addr, value):
            if self.previous.get((ch, addr)) != value:
                self.midi.send_message([0xB0 + ch, addr, value >> 7])
                self.midi.send_message([0xB0 + ch, addr + 0x20, value & 127])
                self.previous[ch, addr] = value

        for ch in (0, 1):
            n = ch + 1
            val = float(readings[f"sens_jnt_Fader_CH{n}"])
            cc(ch, 0x13, max(0, min(16383, round(16383 * (0.5 + val / 0.041)))))
            for _, stem, addr in BANDS:
                cc(ch, addr, eq_value(readings[f"sens_jnt_Knob_EQ_{stem}_CH{n}"]))
            for typ, status, note, threshold in (
                ("Play", 0x90 + ch, 0x0B, BUTTON_THRESHOLDS["play"]),
                ("Load", 0x96, 0x46 + ch, BUTTON_THRESHOLDS["load"]),
            ):
                key = (ch, typ)
                before = self.down.get(key, False)
                held = readings[f"sens_jnt_Btn_{typ}_D{n}"] < (
                    -0.0003 if before else threshold
                )
                if held != before:
                    self.midi.send_message([status, note, 127 if held else 0])
                self.down[key] = held

    async def highlight(self, track):
        state = await self.state()
        lib = state["library"]
        position = next(
            i for i, t in enumerate(lib["tracks"]) if t["id"] == track["id"]
        )
        delta = position - lib["highlighted_index"]
        for _ in range(abs(delta)):
            self.midi.send_message([0xB6, 0x40, 1 if delta > 0 else 127])
        for _ in range(30):
            if (await self.state())["library"]["highlighted_track_id"] == track["id"]:
                return
            await asyncio.sleep(0.05)
        raise RuntimeError(f"Library selection did not reach {track['title']}")
