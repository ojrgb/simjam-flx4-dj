"""Unshifted Pioneer DDJ-FLX4 MIDI decoder and raw packet encoder.

Verified against:
- Pioneer DJ DDJ-FLX4 List of MIDI Messages
- Mixxx res/controllers/Pioneer-DDJ-FLX4.midi.xml & midicontroller.cpp (<SelectKnob/>, <fourteen-bit-msb/lsb/>)
- Mixxx 2.5 Hardware Manual (pioneer_ddj_flx4)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .config import MIDI_14BIT_MAX

ControlKind = Literal["cc14", "button", "relative"]
ButtonEdge = Literal["press", "release"]


@dataclass(frozen=True)
class DecodedMidiControl:
    control: str  # e.g. "channel_fader", "eq_low", "eq_mid", "eq_high", "trim", "crossfader", "play_pause", "load", "cue", "sync", "browse"
    deck: str | None  # "A", "B", or None
    kind: ControlKind
    raw_value: int  # 0..16383 for cc14; velocity (0..127) for button; raw byte (0..127) for relative
    normalized: float | None = None  # raw_value / 16383.0 for cc14
    delta: int | None = None  # signed relative detent for browse (+N CW / down, -N CCW / up)
    edge: ButtonEdge | None = None  # "press" (rising edge) or "release" (falling edge)
    triggered: bool = True  # True if this event should enact a state transition (e.g. rising edge on buttons, non-zero browse)
    raw_bytes: tuple[tuple[int, int, int], ...] = ()

    @property
    def raw_hex(self) -> list[str]:
        return [" ".join(f"{b:02X}" for b in msg) for msg in self.raw_bytes]

    @property
    def qualified_name(self) -> str:
        return f"deck_{self.deck.lower()}.{self.control}" if self.deck else self.control


# Map (status, msb_cc) -> (control_name, deck, lsb_cc)
CC14_SPECS: list[tuple[int, int, int, str, str | None]] = [
    # Deck A (Channel 1 = 0xB0)
    (0xB0, 0x13, 0x33, "channel_fader", "A"),
    (0xB0, 0x0F, 0x2F, "eq_low", "A"),
    (0xB0, 0x0B, 0x2B, "eq_mid", "A"),
    (0xB0, 0x07, 0x27, "eq_high", "A"),
    (0xB0, 0x04, 0x24, "trim", "A"),
    # Deck B (Channel 2 = 0xB1)
    (0xB1, 0x13, 0x33, "channel_fader", "B"),
    (0xB1, 0x0F, 0x2F, "eq_low", "B"),
    (0xB1, 0x0B, 0x2B, "eq_mid", "B"),
    (0xB1, 0x07, 0x27, "eq_high", "B"),
    (0xB1, 0x04, 0x24, "trim", "B"),
    # Mixer Master / Crossfader (Channel 7 = 0xB6)
    (0xB6, 0x1F, 0x3F, "crossfader", None),
]

_MSB_LOOKUP: dict[tuple[int, int], tuple[str, str | None, tuple[int, int]]] = {}
_LSB_LOOKUP: dict[tuple[int, int], tuple[str, str | None, tuple[int, int]]] = {}
CC14_BY_CONTROL: dict[tuple[str, str | None], tuple[int, int, int]] = {}

for _st, _msb, _lsb, _name, _deck in CC14_SPECS:
    _key = (_st, _msb)
    _MSB_LOOKUP[(_st, _msb)] = (_name, _deck, _key)
    _LSB_LOOKUP[(_st, _lsb)] = (_name, _deck, _key)
    CC14_BY_CONTROL[(_name, _deck)] = (_st, _msb, _lsb)

# Buttons: map (midi_channel_0_15, note) -> (control_name, deck)
# Pioneer sends Note On (0x90 | ch, note, 0x7F) on press and Note On (0x90 | ch, note, 0x00)
# or Note Off (0x80 | ch, note, 0x00) on release.
BUTTON_SPECS: list[tuple[int, int, str, str | None]] = [
    (0x0, 0x0B, "play_pause", "A"),  # 90 0B
    (0x1, 0x0B, "play_pause", "B"),  # 91 0B
    (0x6, 0x46, "load", "A"),        # 96 46
    (0x6, 0x47, "load", "B"),        # 96 47
    (0x0, 0x0C, "cue", "A"),         # 90 0C
    (0x1, 0x0C, "cue", "B"),         # 91 0C
    (0x0, 0x58, "sync", "A"),        # 90 58
    (0x1, 0x58, "sync", "B"),        # 91 58
]

_BUTTON_LOOKUP: dict[tuple[int, int], tuple[str, str | None]] = {}
BUTTON_BY_CONTROL: dict[tuple[str, str | None], tuple[int, int]] = {}
for _ch, _note, _name, _deck in BUTTON_SPECS:
    _BUTTON_LOOKUP[(_ch, _note)] = (_name, _deck)
    BUTTON_BY_CONTROL[(_name, _deck)] = (0x90 | _ch, _note)

BROWSE_STATUS = 0xB6
BROWSE_CC = 0x40


def decode_select_knob(value_7bit: int) -> int:
    """Decode Pioneer / Mixxx <SelectKnob/> 7-bit signed two's complement relative value.

    - 0x00       -> 0 (no movement)
    - 0x01..0x3F -> +1..+63 (clockwise / scroll down)
    - 0x7F..0x40 -> -1..-64 (counter-clockwise / scroll up)
    """
    v = int(value_7bit) & 0x7F
    if v >= 64:
        return v - 128
    return v


def encode_select_knob(delta: int) -> list[list[int]]:
    """Encode a signed detent delta into one or more Pioneer B6 40 MIDI packets."""
    d = int(delta)
    if d == 0:
        return []
    packets: list[list[int]] = []
    # Send clean single-detent or multi-detent packets within [-63, +63]
    remaining = d
    while remaining != 0:
        step = max(-63, min(63, remaining))
        byte_val = step if step >= 0 else (128 + step)
        packets.append([BROWSE_STATUS, BROWSE_CC, byte_val & 0x7F])
        remaining -= step
    return packets


def encode_cc14(control: str, deck: str | None, raw_14bit: int) -> list[list[int]]:
    """Encode a 14-bit value (0..16383) as Pioneer MSB then LSB CC messages."""
    status, msb_cc, lsb_cc = CC14_BY_CONTROL[(control, deck)]
    v = max(0, min(MIDI_14BIT_MAX, int(raw_14bit)))
    msb = (v >> 7) & 0x7F
    lsb = v & 0x7F
    return [[status, msb_cc, msb], [status, lsb_cc, lsb]]


def encode_button(control: str, deck: str | None, pressed: bool) -> list[list[int]]:
    """Encode a Pioneer DDJ-FLX4 button edge (Note On 0x7F press, Note On 0x00 release)."""
    status, note = BUTTON_BY_CONTROL[(control, deck)]
    return [[status, note, 0x7F if pressed else 0x00]]


class PioneerFLX4Decoder:
    """Stateful unshifted Pioneer DDJ-FLX4 MIDI byte decoder.

    - Pairs 14-bit CC MSB/LSB messages and emits ONCE per complete pair as (MSB << 7) | LSB.
      Handles both MSB->LSB (standard Pioneer) and LSB->MSB ordering.
    - Decodes B6 40 relative browse detents via 7-bit two's complement (<SelectKnob/>).
    - Tracks edge-triggered button state so Note On vel>0 fires ONCE on rising edge;
      repeated vel>0 while held and Note On vel=0 / Note Off releases do not re-trigger.
    - Clearing transient state on MIDI reconnect preserves DJ state without inventing events.
    """

    def __init__(self) -> None:
        self._pending_msb: dict[tuple[int, int], tuple[int, tuple[int, int, int]]] = {}
        self._pending_lsb: dict[tuple[int, int], tuple[int, tuple[int, int, int]]] = {}
        self._button_down: dict[tuple[int, int], bool] = {}

    def clear_transient_state(self) -> None:
        """Clear half-paired 14-bit buffers and button-held flags on reconnect/reset."""
        self._pending_msb.clear()
        self._pending_lsb.clear()
        self._button_down.clear()

    def feed(self, message: list[int] | tuple[int, ...]) -> DecodedMidiControl | None:
        """Feed one raw 3-byte MIDI message. Returns a DecodedMidiControl or None if incomplete/unmapped."""
        if len(message) < 3:
            return None
        status = int(message[0]) & 0xFF
        data1 = int(message[1]) & 0x7F
        data2 = int(message[2]) & 0x7F
        raw_tuple = (status, data1, data2)
        msg_type = status & 0xF0
        channel = status & 0x0F

        # 1. Control Change (0xB0..0xBF)
        if msg_type == 0xB0:
            # Browse rotary encoder (B6 40)
            if status == BROWSE_STATUS and data1 == BROWSE_CC:
                delta = decode_select_knob(data2)
                return DecodedMidiControl(
                    control="browse",
                    deck=None,
                    kind="relative",
                    raw_value=data2,
                    delta=delta,
                    triggered=(delta != 0),
                    raw_bytes=(raw_tuple,),
                )

            # 14-bit MSB half
            if (status, data1) in _MSB_LOOKUP:
                name, deck, pair_key = _MSB_LOOKUP[(status, data1)]
                if pair_key in self._pending_lsb:
                    lsb_val, lsb_msg = self._pending_lsb.pop(pair_key)
                    combined = (data2 << 7) | lsb_val
                    return DecodedMidiControl(
                        control=name,
                        deck=deck,
                        kind="cc14",
                        raw_value=combined,
                        normalized=combined / float(MIDI_14BIT_MAX),
                        triggered=True,
                        raw_bytes=(lsb_msg, raw_tuple),
                    )
                self._pending_msb[pair_key] = (data2, raw_tuple)
                return None

            # 14-bit LSB half
            if (status, data1) in _LSB_LOOKUP:
                name, deck, pair_key = _LSB_LOOKUP[(status, data1)]
                if pair_key in self._pending_msb:
                    msb_val, msb_msg = self._pending_msb.pop(pair_key)
                    combined = (msb_val << 7) | data2
                    return DecodedMidiControl(
                        control=name,
                        deck=deck,
                        kind="cc14",
                        raw_value=combined,
                        normalized=combined / float(MIDI_14BIT_MAX),
                        triggered=True,
                        raw_bytes=(msb_msg, raw_tuple),
                    )
                self._pending_lsb[pair_key] = (data2, raw_tuple)
                return None

            return None

        # 2. Note On (0x90..0x9F) / Note Off (0x80..0x8F) buttons
        if msg_type in (0x80, 0x90):
            key = (channel, data1)
            if key not in _BUTTON_LOOKUP:
                return None
            name, deck = _BUTTON_LOOKUP[key]
            is_press = (msg_type == 0x90) and (data2 > 0)
            was_down = self._button_down.get(key, False)
            self._button_down[key] = is_press

            if is_press:
                rising_edge = not was_down
                return DecodedMidiControl(
                    control=name,
                    deck=deck,
                    kind="button",
                    raw_value=data2,
                    edge="press",
                    triggered=rising_edge,
                    raw_bytes=(raw_tuple,),
                )
            else:
                return DecodedMidiControl(
                    control=name,
                    deck=deck,
                    kind="button",
                    raw_value=data2,
                    edge="release",
                    triggered=False,
                    raw_bytes=(raw_tuple,),
                )

        return None
