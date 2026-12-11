"""Real-time DSP: 3-band Linkwitz-Riley LR4 kill EQ, per-sample gain smoothing, metering, and async WAV recording."""

from __future__ import annotations

import math
import queue
import threading
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf

from .config import (
    CHANNELS,
    EQ_LOW_MID_HZ,
    EQ_MAX_BOOST_DB,
    EQ_MID_HIGH_HZ,
    GAIN_SMOOTH_MS,
    MASTER_HEADROOM_GAIN,
    MASTER_SOFT_LIMIT_THRESHOLD,
    MIDI_14BIT_CENTER,
    MIDI_14BIT_CENTER_LO,
    MIDI_14BIT_MAX,
    SAMPLE_RATE,
)

NEG_INF_DB = -120.0


def linear_to_dbfs(val: float) -> float:
    if val <= 1e-6:
        return NEG_INF_DB
    return max(NEG_INF_DB, 20.0 * math.log10(val))


def channel_fader_gain(raw_14bit: int) -> float:
    """Linear 14-bit channel fader curve: 0 -> 0.0, 16383 -> 1.0."""
    raw = max(0, min(MIDI_14BIT_MAX, int(raw_14bit)))
    if raw == 0:
        return 0.0
    if raw >= MIDI_14BIT_MAX:
        return 1.0
    return raw / float(MIDI_14BIT_MAX)


def eq_band_gain(raw_14bit: int) -> float:
    """3-band ISO kill EQ gain curve.

    - raw == 0            -> 0.0 (-inf dB full kill)
    - raw in [8191, 8192] -> 1.0 (0.0 dB exact unity at 12 o'clock)
    - 0 < raw < 8191      -> linear 0.0..1.0 (smooth constant-sum opposing swaps)
    - 8192 < raw <= 16383 -> 0 dB..+6 dB boost
    """
    raw = max(0, min(MIDI_14BIT_MAX, int(raw_14bit)))
    if raw <= 0:
        return 0.0
    if MIDI_14BIT_CENTER_LO <= raw <= MIDI_14BIT_CENTER:
        return 1.0
    if raw < MIDI_14BIT_CENTER_LO:
        return raw / float(MIDI_14BIT_CENTER_LO)
    boost_frac = (raw - MIDI_14BIT_CENTER) / float(MIDI_14BIT_MAX - MIDI_14BIT_CENTER)
    return 10.0 ** ((EQ_MAX_BOOST_DB * boost_frac) / 20.0)


def trim_gain(raw_14bit: int) -> float:
    """Channel trim knob: 12 o'clock (8191..8192) -> 1.0 unity, 0 -> 0.0, 16383 -> +6 dB."""
    return eq_band_gain(raw_14bit)


def crossfader_gains(raw_14bit: int) -> tuple[float, float, float]:
    """Midpoint-full DJ crossfader curve (thru / flat-top).

    Returns (gain_a, gain_b, position_neg1_to_pos1).
    At midpoint (8191..8192), BOTH Deck A and Deck B pass at exact unity (1.0, 1.0).
    """
    raw = max(0, min(MIDI_14BIT_MAX, int(raw_14bit)))
    if MIDI_14BIT_CENTER_LO <= raw <= MIDI_14BIT_CENTER:
        return 1.0, 1.0, 0.0
    if raw < MIDI_14BIT_CENTER_LO:
        frac = raw / float(MIDI_14BIT_CENTER_LO)  # 0 at full left, 1 near center
        return 1.0, frac, -(1.0 - frac)
    frac = (MIDI_14BIT_MAX - raw) / float(MIDI_14BIT_MAX - MIDI_14BIT_CENTER)  # 1 near center, 0 at full right
    return frac, 1.0, 1.0 - frac


def _design_lr4_crossover(
    sr: int = SAMPLE_RATE,
    f_low_mid: float = EQ_LOW_MID_HZ,
    f_mid_high: float = EQ_MID_HIGH_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Design exact phase-aligned 3-band 4th-order Linkwitz-Riley (LR4) crossover SOS filters.

    Sum of LOW + MID + HIGH is a pure all-pass network with unity magnitude (|H| = 1.000000
    to ~1e-12 across 20 Hz .. Nyquist) when all three band gains equal 1.0.
    """

    def lr4(fc: float, btype: str) -> np.ndarray:
        s2 = sig.butter(2, fc, btype=btype, fs=sr, output="sos")
        return np.vstack([s2, s2])

    def matching_allpass(fc: float) -> np.ndarray:
        b_lp, a_lp = sig.butter(2, fc, btype="low", fs=sr)
        b_hp, a_hp = sig.butter(2, fc, btype="high", fs=sr)
        num = np.convolve(b_lp, b_lp) + np.convolve(b_hp, b_hp)
        den = np.convolve(a_lp, a_lp)
        return sig.tf2sos(num, den)

    l1 = lr4(f_low_mid, "low")
    h1 = lr4(f_low_mid, "high")
    l2 = lr4(f_mid_high, "low")
    h2 = lr4(f_mid_high, "high")
    ap2 = matching_allpass(f_mid_high)
    return l1, h1, l2, h2, ap2


# Precompute shared read-only SOS filter coefficients once at import
_LR4_L1, _LR4_H1, _LR4_L2, _LR4_H2, _LR4_AP2 = _design_lr4_crossover()


class ThreeBandIsolatorEQ:
    """Stateful stereo 3-band LR4 crossover & isolator EQ."""

    def __init__(self, channels: int = CHANNELS) -> None:
        self.channels = channels
        self.reset()

    def reset(self) -> None:
        self._zi_l1 = np.zeros((_LR4_L1.shape[0], 2, self.channels), dtype=np.float64)
        self._zi_h1 = np.zeros((_LR4_H1.shape[0], 2, self.channels), dtype=np.float64)
        self._zi_l2 = np.zeros((_LR4_L2.shape[0], 2, self.channels), dtype=np.float64)
        self._zi_h2 = np.zeros((_LR4_H2.shape[0], 2, self.channels), dtype=np.float64)
        self._zi_ap2 = np.zeros((_LR4_AP2.shape[0], 2, self.channels), dtype=np.float64)

    def split_bands(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split stereo block (N, 2) into phase-aligned (low, mid, high) float64 arrays."""
        x64 = np.asarray(x, dtype=np.float64)
        low_raw, self._zi_l1 = sig.sosfilt(_LR4_L1, x64, axis=0, zi=self._zi_l1)
        low, self._zi_ap2 = sig.sosfilt(_LR4_AP2, low_raw, axis=0, zi=self._zi_ap2)
        mh, self._zi_h1 = sig.sosfilt(_LR4_H1, x64, axis=0, zi=self._zi_h1)
        mid, self._zi_l2 = sig.sosfilt(_LR4_L2, mh, axis=0, zi=self._zi_l2)
        high, self._zi_h2 = sig.sosfilt(_LR4_H2, mh, axis=0, zi=self._zi_h2)
        return low, mid, high

    def process(
        self,
        x: np.ndarray,
        g_low: np.ndarray,
        g_mid: np.ndarray,
        g_high: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply per-sample band gains (shape (N, 1)) and return (summed, low_out, mid_out, high_out)."""
        low, mid, high = self.split_bands(x)
        low_out = low * g_low
        mid_out = mid * g_mid
        high_out = high * g_high
        return low_out + mid_out + high_out, low_out, mid_out, high_out


class GainSmoother:
    """Vectorized 1-pole per-sample exponential gain smoother (zero zipper noise)."""

    def __init__(self, initial: float = 0.0, time_constant_ms: float = GAIN_SMOOTH_MS, sr: int = SAMPLE_RATE) -> None:
        self.value = float(initial)
        tau_samples = max(1.0, (time_constant_ms / 1000.0) * sr)
        self._alpha = 1.0 - math.exp(-1.0 / tau_samples)
        self._b = np.array([self._alpha], dtype=np.float64)
        self._a = np.array([1.0, -(1.0 - self._alpha)], dtype=np.float64)

    def set_immediate(self, value: float) -> None:
        self.value = float(value)

    def next_block(self, target: float, frames: int) -> np.ndarray:
        """Generate (frames, 1) smoothly ramped gain values toward target."""
        target = float(target)
        if abs(target - self.value) < 1e-6:
            self.value = target
            return np.full((frames, 1), target, dtype=np.float64)

        inp = np.full(frames, target, dtype=np.float64)
        # Direct form II transposed zi for y[n] = alpha*x[n] + (1-alpha)*y[n-1] is (1-alpha)*y[-1]
        zi = np.array([(1.0 - self._alpha) * self.value], dtype=np.float64)
        out, _ = sig.lfilter(self._b, self._a, inp, zi=zi)
        last = float(out[-1])
        if abs(last - target) < 1e-6:
            last = target
        self.value = last
        return out.reshape(frames, 1)


def apply_master_headroom_and_limiter(summed: np.ndarray) -> tuple[np.ndarray, int]:
    """Apply master headroom attenuation and transparent soft limiter above -1 dBFS."""
    out = summed * MASTER_HEADROOM_GAIN
    thresh = MASTER_SOFT_LIMIT_THRESHOLD
    ceiling = 0.992
    head = ceiling - thresh
    abs_out = np.abs(out)
    over = abs_out > thresh
    if np.any(over):
        excess = (abs_out[over] - thresh) / head
        limited = thresh + head * np.tanh(excess)
        out = out.copy()
        out[over] = np.sign(out[over]) * limited
    clipped = int(np.sum(np.abs(out) > 0.995))
    return np.clip(out, -1.0, 1.0).astype(np.float32), clipped


def block_rms_peak(block: np.ndarray) -> tuple[float, float]:
    """Return (rms_linear, peak_linear) for stereo block."""
    if block.size == 0:
        return 0.0, 0.0
    rms = float(np.sqrt(np.mean(block.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(block)))
    return rms, peak


def analyze_audio_bands(audio: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, float]:
    """Compute per-band RMS (linear & dBFS) of an audio segment using the exact LR4 crossover."""
    if len(audio) == 0:
        return {
            "low_rms": 0.0,
            "mid_rms": 0.0,
            "high_rms": 0.0,
            "total_rms": 0.0,
            "low_dbfs": NEG_INF_DB,
            "mid_dbfs": NEG_INF_DB,
            "high_dbfs": NEG_INF_DB,
            "total_dbfs": NEG_INF_DB,
        }
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.column_stack([arr, arr])
    if sr == SAMPLE_RATE:
        l1, h1, l2, h2, ap2 = _LR4_L1, _LR4_H1, _LR4_L2, _LR4_H2, _LR4_AP2
    else:
        l1, h1, l2, h2, ap2 = _design_lr4_crossover(sr=sr)
    low = sig.sosfilt(ap2, sig.sosfilt(l1, arr, axis=0), axis=0)
    mh = sig.sosfilt(h1, arr, axis=0)
    mid = sig.sosfilt(l2, mh, axis=0)
    high = sig.sosfilt(h2, mh, axis=0)

    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(x * x)))

    lo_r, mi_r, hi_r, tot_r = _rms(low), _rms(mid), _rms(high), _rms(arr)
    return {
        "low_rms": lo_r,
        "mid_rms": mi_r,
        "high_rms": hi_r,
        "total_rms": tot_r,
        "low_dbfs": round(linear_to_dbfs(lo_r), 2),
        "mid_dbfs": round(linear_to_dbfs(mi_r), 2),
        "high_dbfs": round(linear_to_dbfs(hi_r), 2),
        "total_dbfs": round(linear_to_dbfs(tot_r), 2),
    }


class AsyncWavRecorder:
    """Non-blocking WAV recorder safe to feed from a real-time audio callback."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._lock = threading.Lock()
        self._active = False
        self._path: Path | None = None
        self._queue: queue.Queue[np.ndarray | None] | None = None
        self._thread: threading.Thread | None = None
        self._frames_written = 0
        self._dropped_blocks = 0

    def start(self, path: str | Path) -> Path:
        with self._lock:
            if self._active:
                self._stop_locked()
            p = Path(path).expanduser().resolve()
            p.parent.mkdir(parents=True, exist_ok=True)
            q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=4096)
            sf_file = sf.SoundFile(
                str(p),
                mode="w",
                samplerate=self.sample_rate,
                channels=self.channels,
                subtype="PCM_16",
                format="WAV",
            )
            self._path = p
            self._queue = q
            self._frames_written = 0
            self._dropped_blocks = 0
            self._active = True

            def _writer() -> None:
                try:
                    while True:
                        chunk = q.get()
                        if chunk is None:
                            break
                        sf_file.write(chunk)
                        self._frames_written += len(chunk)
                finally:
                    sf_file.flush()
                    sf_file.close()

            t = threading.Thread(target=_writer, name="wav-recorder", daemon=True)
            self._thread = t
            t.start()
            return p

    def push_audio_block(self, block: np.ndarray) -> None:
        """Called from real-time audio callback; never blocks on disk I/O."""
        if not self._active:
            return
        q = self._queue
        if q is None:
            return
        try:
            q.put_nowait(block.copy())
        except queue.Full:
            self._dropped_blocks += 1

    def _stop_locked(self) -> dict[str, Any]:
        info = self.status_unlocked()
        self._active = False
        q = self._queue
        t = self._thread
        self._queue = None
        self._thread = None
        if q is not None:
            try:
                q.put(None, timeout=1.0)
            except queue.Full:
                pass
        if t is not None and t.is_alive():
            t.join(timeout=5.0)
        info["active"] = False
        info["frames_written"] = self._frames_written
        info["duration_sec"] = round(self._frames_written / float(self.sample_rate), 4)
        return info

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if not self._active:
                return self.status_unlocked()
            return self._stop_locked()

    def status_unlocked(self) -> dict[str, Any]:
        return {
            "active": self._active,
            "path": str(self._path) if self._path else None,
            "frames_written": self._frames_written,
            "duration_sec": round(self._frames_written / float(self.sample_rate), 4),
            "dropped_blocks": self._dropped_blocks,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self.status_unlocked()
