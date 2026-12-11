"""Configuration constants for Sim Jam DJ."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TRACKS_DIR = PROJECT_ROOT / "tracks"
IMPORTED_TRACKS_DIR = TRACKS_DIR / "imported"
WAVEFORM_CACHE_DIR = TRACKS_DIR / "cache"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Default local reference album folders auto-loaded on startup when present
DEFAULT_REFERENCE_LIBRARY_DIRS = [
    Path.home() / "Downloads" / "MEGAREX - SPD GAR 001",
]

# Default root directories whose album subfolders are each imported into their own playlist
DEFAULT_ALBUMS_ROOT_DIRS = [
    Path.home() / "Documents" / "Music",
]

# Rekordbox-style 3-band waveform analysis resolution
WAVEFORM_DETAIL_FPS = 100   # 10 ms per bin (high-res zoomed scrolling waveform)
WAVEFORM_OVERVIEW_BINS = 600  # Full-track overview stripe bins

# Audio Engine DSP Settings
SAMPLE_RATE = 48000
BLOCK_SIZE = 512  # 10.67 ms at 48 kHz
CHANNELS = 2

# 3-Band Linkwitz-Riley 4th-Order (LR4) Isolator Crossover Frequencies (Hz)
# Matches classic Pioneer DJ ISO EQ splits; built-in tracks place clear musical
# content inside each band away from transition skirts so kills are unmistakable.
EQ_LOW_MID_HZ = 250.0
EQ_MID_HIGH_HZ = 2500.0
EQ_MAX_BOOST_DB = 6.0

# Master Headroom: -4.0 dB (~0.631 linear) on summed stereo bus.
# Combined with -6 dBFS normalized tracks, two full-unity decks sum cleanly
# below -4 dBFS peak with generous headroom and zero clipping.
MASTER_HEADROOM_DB = -4.0
MASTER_HEADROOM_GAIN = 10.0 ** (MASTER_HEADROOM_DB / 20.0)
MASTER_SOFT_LIMIT_THRESHOLD = 0.89125  # -1.0 dBFS soft knee start

# Per-sample gain smoothing time constant (~10 ms at 48 kHz)
GAIN_SMOOTH_MS = 10.0

# MIDI Constants
DEFAULT_MIDI_PORT_NAME = "Sim Jam FLX4"
MIDI_14BIT_MAX = 16383
MIDI_14BIT_CENTER = 8192  # Pioneer hardware 12 o'clock detent: MSB=0x40, LSB=0x00
MIDI_14BIT_CENTER_LO = 8191  # Allow both 8191 (16383//2) and 8192 (0x2000) to map to exact unity

# Quantization & Beat Grid
DEFAULT_QUANTIZE_MODE = "beat"  # "none" | "beat" | "bar" | "phrase"
QUANTIZE_LATE_GRACE_MS = 50.0
DEFAULT_MASTER_BPM = 120.0

# Loopback Server Defaults
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
