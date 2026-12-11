"""Built-in original tracks, reference folder auto-loader, Rekordbox 3-band waveform cache, and lazy PCM store."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sig
import soundfile as sf

from .config import (
    DEFAULT_ALBUMS_ROOT_DIRS,
    DEFAULT_REFERENCE_LIBRARY_DIRS,
    EQ_LOW_MID_HZ,
    EQ_MID_HIGH_HZ,
    SAMPLE_RATE,
    TRACKS_DIR,
    WAVEFORM_CACHE_DIR,
    WAVEFORM_DETAIL_FPS,
    WAVEFORM_OVERVIEW_BINS,
)

TRACK_GEN_VERSION = 2
WAVEFORM_CACHE_VERSION = 1
KEY_ANALYSIS_VERSION = 1
AUDIO_EXTENSIONS = {".mp3", ".wav", ".aiff", ".aif", ".flac", ".m4a", ".ogg", ".aac"}

SECTION_COLORS: dict[str, str] = {
    "intro": "#38bdf8",
    "body": "#ef4444",
    "break": "#a855f7",
    "outro": "#71717a",
}


def analyze_track_sections(
    d_lo: np.ndarray,
    d_mi: np.ndarray,
    d_hi: np.ndarray,
    fps: int,
    bpm: float,
    first_downbeat: float,
    duration: float,
    bpb: int = 4,
    phrase_bars: int = 4,
) -> list[dict[str, Any]]:
    """Automated beat-synchronous Intro / Body / Break / Outro structural section analysis.

    Evaluates 3-band energy and beat-aligned kick pulse per 4-bar phrase from the cached
    LR4 waveform envelopes and merges contiguous phrases into clean DJ sections.
    """
    beat_sec = 60.0 / max(40.0, float(bpm))
    phrase_sec = beat_sec * bpb * phrase_bars
    n_phrases = max(1, int(math.ceil(max(0.0, duration - first_downbeat) / phrase_sec)))

    if len(d_lo) < 10 or n_phrases <= 2:
        return [
            {
                "index": 0,
                "type": "body",
                "label": "BODY",
                "color": SECTION_COLORS["body"],
                "start_bar": 1,
                "end_bar": n_phrases * phrase_bars,
                "bars": n_phrases * phrase_bars,
                "start_beat": 0,
                "end_beat": n_phrases * phrase_bars * bpb,
                "start_sec": round(first_downbeat, 3),
                "end_sec": round(duration, 3),
            }
        ]

    lo = d_lo.astype(np.float64) / 255.0
    mi = d_mi.astype(np.float64) / 255.0
    hi = d_hi.astype(np.float64) / 255.0

    feats = []
    for i in range(n_phrases):
        t0 = first_downbeat + i * phrase_sec
        t1 = min(duration, t0 + phrase_sec)
        b0 = max(0, int(round(t0 * fps)))
        b1 = min(len(lo), int(round(t1 * fps)))
        if b1 <= b0 + 2:
            feats.append((0.0, 0.0, 0.0))
            continue
        lo_m = float(np.mean(lo[b0:b1]))
        mi_m = float(np.mean(mi[b0:b1]))
        hi_m = float(np.mean(hi[b0:b1]))
        tot = 0.50 * lo_m + 0.30 * mi_m + 0.20 * hi_m

        beat_vals = []
        n_b = max(1, int(round((t1 - t0) / beat_sec)))
        for k in range(n_b):
            idx = int(round((t0 + k * beat_sec) * fps))
            w0, w1 = max(b0, idx - 4), min(b1, idx + 8)
            if w1 > w0:
                beat_vals.append(float(np.max(lo[w0:w1])))
        kick_hit = float(np.mean(beat_vals)) if beat_vals else lo_m
        feats.append((lo_m, tot, kick_hit))

    arr = np.array(feats, dtype=np.float64)
    lo_arr, tot_arr, kick_arr = arr[:, 0], arr[:, 1], arr[:, 2]
    ref_lo = max(float(np.percentile(lo_arr, 85)), 1e-4)
    ref_tot = max(float(np.percentile(tot_arr, 85)), 1e-4)
    ref_kick = max(float(np.percentile(kick_arr, 85)), 1e-4)

    # Handle uniform-energy tracks (e.g. steady synthetic groove loops) with clean DJ 1-phrase intro/outro
    energy_spread = float(np.percentile(tot_arr, 90) - np.percentile(tot_arr, 15))
    if energy_spread < 0.06 and n_phrases >= 4:
        labels = ["body"] * n_phrases
        labels[0] = "intro"
        labels[-1] = "outro"
    else:
        is_body = np.array(
            [
                (lo_arr[i] >= 0.72 * ref_lo and tot_arr[i] >= 0.78 * ref_tot and kick_arr[i] >= 0.76 * ref_kick)
                or (lo_arr[i] >= 0.84 * ref_lo and tot_arr[i] >= 0.82 * ref_tot)
                for i in range(n_phrases)
            ],
            dtype=bool,
        )

        # Hysteresis smoothing: remove tiny 1-phrase flickers unless clearly contrasting
        for i in range(1, n_phrases - 1):
            if not is_body[i] and is_body[i - 1] and is_body[i + 1]:
                if lo_arr[i] >= 0.62 * ref_lo and tot_arr[i] >= 0.74 * ref_tot:
                    is_body[i] = True
            elif is_body[i] and not is_body[i - 1] and not is_body[i + 1]:
                if lo_arr[i] < 0.88 * ref_lo:
                    is_body[i] = False

        labels = ["body" if b else "break" for b in is_body]

        # Leading non-body section -> intro
        first_body = next((i for i, b in enumerate(is_body) if b), 0)
        if first_body > 0:
            for i in range(first_body):
                labels[i] = "intro"
        elif n_phrases >= 6 and tot_arr[0] < 0.90 * ref_tot:
            labels[0] = "intro"

        # Trailing non-body section -> outro
        last_body = next((i for i in range(n_phrases - 1, -1, -1) if is_body[i]), n_phrases - 1)
        if last_body < n_phrases - 1:
            for i in range(last_body + 1, n_phrases):
                labels[i] = "outro"
        elif n_phrases >= 6 and tot_arr[-1] < 0.90 * ref_tot:
            labels[-1] = "outro"

    # Merge contiguous phrases with the same section label
    sections: list[dict[str, Any]] = []
    cur = labels[0]
    start_i = 0
    for i in range(1, n_phrases + 1):
        if i == n_phrases or labels[i] != cur:
            s_bar = start_i * phrase_bars + 1
            e_bar = i * phrase_bars
            s_beat = start_i * phrase_bars * bpb
            e_beat = i * phrase_bars * bpb
            t0 = first_downbeat + start_i * phrase_sec
            t1 = min(duration, first_downbeat + i * phrase_sec)
            sections.append(
                {
                    "index": len(sections),
                    "type": cur,
                    "label": cur.upper(),
                    "color": SECTION_COLORS.get(cur, "#64748b"),
                    "start_bar": s_bar,
                    "end_bar": e_bar,
                    "bars": e_bar - s_bar + 1,
                    "start_beat": s_beat,
                    "end_beat": e_beat,
                    "start_sec": round(t0, 3),
                    "end_sec": round(t1, 3),
                }
            )
            if i < n_phrases:
                cur = labels[i]
                start_i = i
    return sections

# Krumhansl-Schmuckler harmonic key profiles (C=0 .. B=11)
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_KS_MAJOR = (_KS_MAJOR - _KS_MAJOR.mean()) / np.linalg.norm(_KS_MAJOR - _KS_MAJOR.mean())
_KS_MINOR = (_KS_MINOR - _KS_MINOR.mean()) / np.linalg.norm(_KS_MINOR - _KS_MINOR.mean())

# Standard Camelot Wheel mapping: tonic pitch class (0=C..11=B) -> (camelot_num 1..12, letter, musical_name)
CAMELOT_MAJOR: dict[int, tuple[int, str, str]] = {
    0: (8, "B", "C"),
    1: (3, "B", "Db"),
    2: (10, "B", "D"),
    3: (5, "B", "Eb"),
    4: (12, "B", "E"),
    5: (7, "B", "F"),
    6: (2, "B", "Gb"),
    7: (9, "B", "G"),
    8: (4, "B", "Ab"),
    9: (11, "B", "A"),
    10: (6, "B", "Bb"),
    11: (1, "B", "B"),
}
CAMELOT_MINOR: dict[int, tuple[int, str, str]] = {
    0: (5, "A", "Cm"),
    1: (12, "A", "C#m"),
    2: (7, "A", "Dm"),
    3: (2, "A", "Ebm"),
    4: (9, "A", "Em"),
    5: (4, "A", "Fm"),
    6: (11, "A", "F#m"),
    7: (6, "A", "Gm"),
    8: (1, "A", "Abm"),
    9: (8, "A", "Am"),
    10: (3, "A", "Bbm"),
    11: (10, "A", "Bm"),
}

_CAMELOT_TO_MUSICAL: dict[str, tuple[int, str, str]] = {}
_MUSICAL_TO_CAMELOT: dict[str, tuple[int, str, str]] = {}
for _tbl in (CAMELOT_MAJOR, CAMELOT_MINOR):
    for _num, _let, _name in _tbl.values():
        _code = f"{_num}{_let}"
        _CAMELOT_TO_MUSICAL[_code] = (_num, _let, _name)
        _MUSICAL_TO_CAMELOT[_name.lower()] = (_num, _let, _name)
# Enharmonic aliases
for _alias, _code in [
    ("c#", "3B"), ("f#", "2B"), ("g#", "4B"), ("a#", "6B"), ("d#", "5B"),
    ("dbm", "12A"), ("gbm", "11A"), ("g#m", "1A"), ("a#m", "3A"), ("d#m", "2A"),
]:
    _MUSICAL_TO_CAMELOT[_alias] = _CAMELOT_TO_MUSICAL[_code]


def parse_key_to_camelot(raw: str | None) -> tuple[str, str, int, str] | None:
    """Parse either a Camelot code ('8A', '11B') or musical key ('Am', 'F#m', 'Gb') -> (camelot, musical, num, letter)."""
    if not raw:
        return None
    s = str(raw).strip()
    up = s.upper()
    if up in _CAMELOT_TO_MUSICAL:
        num, let, name = _CAMELOT_TO_MUSICAL[up]
        return f"{num}{let}", name, num, let
    lo = s.lower().replace("maj", "").replace("min", "m").replace(" ", "")
    if lo in _MUSICAL_TO_CAMELOT:
        num, let, name = _MUSICAL_TO_CAMELOT[lo]
        return f"{num}{let}", name, num, let
    return None


def estimate_musical_key(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[str, str, int, str, float]:
    """Estimate musical key & Camelot code from STFT pitch-class chroma correlated with KS key profiles.

    Returns (camelot_code, musical_key, camelot_num, camelot_letter, confidence).
    """
    max_samples = sr * 240
    if len(audio) > max_samples:
        mid = len(audio) // 2
        audio_seg = audio[mid - sr * 90 : mid + sr * 90]
    else:
        audio_seg = audio
    mono = np.mean(audio_seg, axis=1, dtype=np.float64) if audio_seg.ndim == 2 else np.asarray(audio_seg, dtype=np.float64)
    if len(mono) < sr * 2:
        return "8A", "Am", 8, "A", 0.0

    ds = sig.resample_poly(mono, 1, 4)
    fs = sr // 4
    if len(ds) > fs * 40:
        ds = ds[int(len(ds) * 0.12) : int(len(ds) * 0.88)]

    nfft = 8192
    hop = 4096
    if len(ds) < nfft:
        nfft = 2048
        hop = 1024
    f, _, zxx = sig.stft(ds, fs=fs, nperseg=nfft, noverlap=nfft - hop, window="hann")
    mag = np.abs(zxx) ** 1.2
    mask = (f >= 65.0) & (f <= 2400.0)
    f_sel = f[mask]
    m_sel = mag[mask]
    midi = 69.0 + 12.0 * np.log2(f_sel / 440.0)
    pc = np.round(midi).astype(int) % 12
    detune = np.abs(midi - np.round(midi))
    bin_w = np.exp(-0.5 * (detune / 0.22) ** 2)
    energy = np.mean(m_sel, axis=1) * bin_w

    chroma = np.zeros(12, dtype=np.float64)
    for k in range(12):
        chroma[k] = float(np.sum(energy[pc == k]))
    chroma -= chroma.mean()
    norm = float(np.linalg.norm(chroma))
    if norm < 1e-12:
        return "8A", "Am", 8, "A", 0.0
    chroma /= norm

    best = (-2.0, 8, "A", "Am")
    for tonic in range(12):
        rot = np.roll(chroma, -tonic)
        s_maj = float(np.dot(rot, _KS_MAJOR))
        s_min = float(np.dot(rot, _KS_MINOR))
        if s_maj > best[0]:
            num, let, name = CAMELOT_MAJOR[tonic]
            best = (s_maj, num, let, name)
        if s_min > best[0]:
            num, let, name = CAMELOT_MINOR[tonic]
            best = (s_min, num, let, name)
    score, num, let, name = best
    return f"{num}{let}", name, num, let, round(max(0.0, score), 3)


def _design_mono_lr4(sr: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    def lr4(fc: float, btype: str) -> np.ndarray:
        s2 = sig.butter(2, fc, btype=btype, fs=sr, output="sos")
        return np.vstack([s2, s2])

    return (
        lr4(EQ_LOW_MID_HZ, "low"),
        lr4(EQ_LOW_MID_HZ, "high"),
        lr4(EQ_MID_HIGH_HZ, "low"),
        lr4(EQ_MID_HIGH_HZ, "high"),
    )


_WF_L1, _WF_H1, _WF_L2, _WF_H2 = _design_mono_lr4()


def _compress_to_u8(arr: np.ndarray, ref_scale: float) -> np.ndarray:
    """Compress amplitude envelope with Rekordbox-like perceptual gamma into uint8 [0..255]."""
    if len(arr) == 0:
        return np.zeros(0, dtype=np.uint8)
    norm = np.clip(arr / max(1e-6, ref_scale), 0.0, 1.0)
    # Gamma 0.68 brings out punchy quiet details while preserving crisp transient peaks
    shaped = np.power(norm, 0.68)
    return np.clip(np.round(shaped * 255.0), 0, 255).astype(np.uint8)


def _downsample_max_u8(arr: np.ndarray, target_bins: int) -> np.ndarray:
    n = len(arr)
    if n == 0:
        return np.zeros(target_bins, dtype=np.uint8)
    edges = np.linspace(0, n, target_bins + 1, dtype=int)
    out = np.zeros(target_bins, dtype=np.uint8)
    for i in range(target_bins):
        s, e = edges[i], max(edges[i] + 1, edges[i + 1])
        out[i] = int(np.max(arr[s:e]))
    return out


def compute_rekordbox_waveforms(audio: np.ndarray, sr: int = SAMPLE_RATE) -> dict[str, Any]:
    """Compute Rekordbox-style 3-band (LOW/MID/HIGH) detail (100 fps) & overview (600 bins) envelopes.

    Streams through LR4 crossovers in bounded chunks so 75-minute DJ mixes use minimal RAM
    while producing identical phase-continuous filter outputs.
    """
    hop = max(1, int(round(sr / float(WAVEFORM_DETAIL_FPS))))
    n_samples = len(audio)
    n_bins = max(1, n_samples // hop)

    p_lo = np.zeros(n_bins, dtype=np.float64)
    p_mi = np.zeros(n_bins, dtype=np.float64)
    p_hi = np.zeros(n_bins, dtype=np.float64)

    # Maintain exact filter state across 60-second chunks (aligned to integer multiples of hop)
    bins_per_chunk = max(100, WAVEFORM_DETAIL_FPS * 60)
    zi_l1 = np.zeros((_WF_L1.shape[0], 2), dtype=np.float64)
    zi_h1 = np.zeros((_WF_H1.shape[0], 2), dtype=np.float64)
    zi_l2 = np.zeros((_WF_L2.shape[0], 2), dtype=np.float64)
    zi_h2 = np.zeros((_WF_H2.shape[0], 2), dtype=np.float64)

    if n_samples < hop:
        seg = audio
        mono = 0.5 * (seg[:, 0].astype(np.float64) + seg[:, 1].astype(np.float64)) if seg.ndim == 2 else np.asarray(seg, dtype=np.float64)
        if len(mono) > 0:
            lo = sig.sosfilt(_WF_L1, mono)
            mh = sig.sosfilt(_WF_H1, mono)
            mi = sig.sosfilt(_WF_L2, mh)
            hi = sig.sosfilt(_WF_H2, mh)
            p_lo[0] = float(np.max(np.abs(lo)))
            p_mi[0] = float(np.max(np.abs(mi)))
            p_hi[0] = float(np.max(np.abs(hi)))
    else:
        for b_start in range(0, n_bins, bins_per_chunk):
            b_end = min(n_bins, b_start + bins_per_chunk)
            s0, s1 = b_start * hop, b_end * hop
            seg = audio[s0:s1]
            if seg.ndim == 2:
                mono = 0.5 * (seg[:, 0].astype(np.float64) + seg[:, 1].astype(np.float64))
            else:
                mono = np.asarray(seg, dtype=np.float64)

            lo, zi_l1 = sig.sosfilt(_WF_L1, mono, zi=zi_l1)
            mh, zi_h1 = sig.sosfilt(_WF_H1, mono, zi=zi_h1)
            mi, zi_l2 = sig.sosfilt(_WF_L2, mh, zi=zi_l2)
            hi, zi_h2 = sig.sosfilt(_WF_H2, mh, zi=zi_h2)

            cnt = b_end - b_start
            p_lo[b_start:b_end] = np.max(np.abs(lo).reshape(cnt, hop), axis=1)
            p_mi[b_start:b_end] = np.max(np.abs(mi).reshape(cnt, hop), axis=1)
            p_hi[b_start:b_end] = np.max(np.abs(hi).reshape(cnt, hop), axis=1)

    # Normalize against 99.5th percentile across track (with subtle band weighting so highs sparkle cleanly)
    overall_ref = float(np.percentile(np.maximum(np.maximum(p_lo, p_mi), p_hi), 99.5))
    lo_ref = max(overall_ref * 0.95, float(np.percentile(p_lo, 99.5)), 1e-4)
    mi_ref = max(overall_ref * 0.80, float(np.percentile(p_mi, 99.5)), 1e-4)
    hi_ref = max(overall_ref * 0.55, float(np.percentile(p_hi, 99.5)), 1e-4)

    d_lo = _compress_to_u8(p_lo, lo_ref)
    d_mi = _compress_to_u8(p_mi, mi_ref)
    d_hi = _compress_to_u8(p_hi, hi_ref)

    ov_lo = _downsample_max_u8(d_lo, WAVEFORM_OVERVIEW_BINS)
    ov_mi = _downsample_max_u8(d_mi, WAVEFORM_OVERVIEW_BINS)
    ov_hi = _downsample_max_u8(d_hi, WAVEFORM_OVERVIEW_BINS)

    # Compact 128-bin scalar summary for backward compatibility
    combined = np.maximum(np.maximum(d_lo, d_mi), d_hi)
    peaks_128 = (_downsample_max_u8(combined, 128).astype(np.float32) / 255.0).round(4).tolist()

    return {
        "detail_fps": WAVEFORM_DETAIL_FPS,
        "detail_low": d_lo,
        "detail_mid": d_mi,
        "detail_high": d_hi,
        "overview_low": ov_lo,
        "overview_mid": ov_mi,
        "overview_high": ov_hi,
        "waveform_peaks": peaks_128,
    }


def estimate_bpm_and_downbeat(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[float, float]:
    """Estimate electronic track BPM and first downbeat phase (seconds) using bass+transient flux comb."""
    # Cap window to first 4 minutes so long DJ mixes stay fast while preserving exact t=0 downbeat phase
    max_samples = sr * 240
    seg_in = audio[:max_samples] if len(audio) > max_samples else audio
    mono = np.mean(seg_in, axis=1, dtype=np.float64) if seg_in.ndim == 2 else np.asarray(seg_in, dtype=np.float64)
    if len(mono) < sr * 4:
        return 120.0, 0.0

    # Downsample 4x -> 12 kHz
    ds = sig.resample_poly(mono, 1, 4)
    fs = sr // 4
    hop = 60  # 5 ms -> 200 Hz envelope
    win = 256
    if len(ds) < win + hop * 200:
        return 120.0, 0.0

    sos_lo = sig.butter(4, [35.0, 160.0], btype="bandpass", fs=fs, output="sos")
    lo = sig.sosfilt(sos_lo, ds)
    frames_lo = np.lib.stride_tricks.sliding_window_view(lo, win)[::hop]
    rms_lo = np.sqrt(np.mean(frames_lo * frames_lo, axis=1))
    flux_lo = np.maximum(0.0, np.diff(rms_lo, prepend=rms_lo[0]))

    sos_hi = sig.butter(4, 2000.0, btype="highpass", fs=fs, output="sos")
    hi = sig.sosfilt(sos_hi, ds)
    frames_hi = np.lib.stride_tricks.sliding_window_view(hi, win)[::hop]
    rms_hi = np.sqrt(np.mean(frames_hi * frames_hi, axis=1))
    flux_hi = np.maximum(0.0, np.diff(rms_hi, prepend=rms_hi[0]))

    env = (flux_lo / (np.std(flux_lo) + 1e-9)) * 0.75 + (flux_hi / (np.std(flux_hi) + 1e-9)) * 0.25
    env_sr = fs / float(hop)  # 200.0 Hz

    s0, s1 = int(len(env) * 0.15), int(len(env) * 0.85)
    seg = env[s0:s1]
    seg = seg - np.mean(seg)
    n_fft = 1 << int(math.ceil(math.log2(max(16, len(seg) * 2))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(seg, n=n_fft)) ** 2)[: len(seg)]

    best_bpm = 130.0
    best_score = -1e12
    for bpm_x2 in range(210, 360):  # 105.0 to 179.5 BPM
        bpm = bpm_x2 / 2.0
        lag = env_sr * 60.0 / bpm
        score = 0.0
        for mult, weight in ((1, 1.0), (2, 1.2), (4, 1.5), (8, 1.2), (16, 0.8)):
            idx = int(round(lag * mult))
            if idx < len(ac):
                score += weight * ac[idx]
        prior = math.exp(-0.5 * ((bpm - 134.0) / 24.0) ** 2)
        score *= 0.85 + 0.15 * prior
        if score > best_score:
            best_score = score
            best_bpm = bpm

    bpm_clean = float(round(best_bpm))
    beat_period = env_sr * 60.0 / bpm_clean
    n_phases = max(1, int(round(beat_period)))
    phase_scores = np.zeros(n_phases, dtype=np.float64)
    for p in range(n_phases):
        idxs = np.round(np.arange(p, len(flux_lo), beat_period)).astype(int)
        idxs = idxs[idxs < len(flux_lo)]
        phase_scores[p] = float(np.sum(flux_lo[idxs]))
    best_phase = int(np.argmax(phase_scores))
    downbeat_sec = round(best_phase / env_sr, 4)
    return bpm_clean, downbeat_sec


def _probe_audio_tags(path: Path) -> dict[str, Any]:
    """Read title, artist, album, track number, and duration via ffprobe if available."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {}
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration:format_tags=title,artist,album,track,TBPM,bpm",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return {}
        data = json.loads(proc.stdout)
        fmt = data.get("format", {})
        tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
        out: dict[str, Any] = {}
        if fmt.get("duration"):
            out["duration_sec"] = float(fmt["duration"])
        if tags.get("title"):
            out["title"] = str(tags["title"]).strip()
        if tags.get("artist"):
            out["artist"] = str(tags["artist"]).strip()
        if tags.get("album"):
            out["album"] = str(tags["album"]).strip()
        if tags.get("track"):
            m = re.match(r"(\d+)", str(tags["track"]))
            if m:
                out["track_number"] = int(m.group(1))
        for k in ("tbpm", "bpm"):
            if tags.get(k):
                try:
                    val = float(tags[k])
                    if 40.0 <= val <= 240.0:
                        out["bpm"] = val
                        break
                except ValueError:
                    pass
        return out
    except Exception:
        return {}


def _load_and_resample_audio(path: Path, normalize_headroom: bool = False) -> np.ndarray:
    """Decode local audio file to 48 kHz stereo float32 (fast ffmpeg pipe for MP3/M4A, soundfile for WAV/FLAC)."""
    ext = path.suffix.lower()
    if ext in (".wav", ".aiff", ".aif", ".flac"):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = data[:, :2]
        if sr != SAMPLE_RATE:
            gcd = math.gcd(int(sr), SAMPLE_RATE)
            data = sig.resample_poly(data, SAMPLE_RATE // gcd, int(sr) // gcd, axis=0).astype(np.float32)
        arr = np.ascontiguousarray(data, dtype=np.float32)
    else:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError(f"Cannot decode {path.name} without ffmpeg installed")
        proc = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(path),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "2",
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="ignore")[-300:]
            raise ValueError(f"ffmpeg failed decoding {path.name}: {err}")
        raw = np.frombuffer(proc.stdout, dtype=np.float32)
        n_frames = len(raw) // 2
        arr = np.ascontiguousarray(raw[: n_frames * 2].reshape(n_frames, 2), dtype=np.float32).copy()

    if normalize_headroom and len(arr) > 0:
        peak = float(np.max(np.abs(arr)))
        # Keep hot mastered MP3s at -3 dBFS peak so two summed tracks stay clean below master limiter
        if peak > 0.72:
            arr *= float(0.708 / peak)
    return arr


@dataclass
class Track:
    id: str
    title: str
    artist: str
    bpm: float
    duration_sec: float
    first_downbeat_sec: float
    entry_cue_sec: float
    beats_per_bar: int
    phrase_bars: int
    key: str
    is_builtin: bool
    source_path: str
    camelot: str = "8A"
    camelot_num: int = 8
    camelot_letter: str = "A"
    key_confidence: float = 1.0
    album: str = ""
    track_number: int | None = None
    cover_path: str | None = None
    phrases: list[dict[str, Any]] = field(default_factory=list)
    sections: list[dict[str, Any]] = field(default_factory=list)
    waveform_peaks: list[float] = field(default_factory=list)
    _audio_loader: Any = field(default=None, repr=False)
    _cached_audio: np.ndarray | None = field(default=None, repr=False)
    _waveform_cache_path: str | None = field(default=None, repr=False)

    @property
    def audio(self) -> np.ndarray:
        return self.get_audio()

    def get_audio(self) -> np.ndarray:
        if self._cached_audio is not None:
            return self._cached_audio
        if self._audio_loader is not None:
            return self._audio_loader(self)
        arr = _load_and_resample_audio(Path(self.source_path), normalize_headroom=not self.is_builtin)
        self._cached_audio = arr
        return arr

    @property
    def total_beats(self) -> float:
        usable = max(0.0, self.duration_sec - self.first_downbeat_sec)
        return usable * (self.bpm / 60.0)

    @property
    def total_bars(self) -> float:
        return self.total_beats / max(1, self.beats_per_bar)

    @property
    def total_phrases(self) -> float:
        return self.total_bars / max(1, self.phrase_bars)

    def to_dict(self, include_waveform: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "artist": self.artist,
            "album": self.album,
            "track_number": self.track_number,
            "has_cover": bool(self.cover_path and Path(self.cover_path).exists()),
            "bpm": round(float(self.bpm), 3),
            "duration_sec": round(float(self.duration_sec), 4),
            "first_downbeat_sec": round(float(self.first_downbeat_sec), 4),
            "entry_cue_sec": round(float(self.entry_cue_sec), 4),
            "beats_per_bar": int(self.beats_per_bar),
            "phrase_bars": int(self.phrase_bars),
            "total_beats": round(self.total_beats, 2),
            "total_bars": round(self.total_bars, 2),
            "total_phrases": round(self.total_phrases, 2),
            "key": self.key,
            "camelot": self.camelot,
            "camelot_num": int(self.camelot_num),
            "camelot_letter": self.camelot_letter,
            "key_confidence": round(float(self.key_confidence), 3),
            "is_builtin": self.is_builtin,
            "source_path": self.source_path,
            "phrases": self.phrases,
            "sections": self.sections,
        }
        if include_waveform:
            d["waveform_peaks"] = self.waveform_peaks
        return d


# ======================================================================
# Built-In Original Synthesizer (3 Sim Jam Demo Tracks)
# ======================================================================


def _band_filter(x: np.ndarray, btype: str, cutoff: float | tuple[float, float], sr: int = SAMPLE_RATE) -> np.ndarray:
    sos = sig.butter(4, cutoff, btype=btype, fs=sr, output="sos")
    return sig.sosfiltfilt(sos, x, axis=0)


def _midi_to_hz(note: float) -> float:
    return 440.0 * (2.0 ** ((note - 69.0) / 12.0))


def _place_event(buf: np.ndarray, start_idx: int, sig_chunk: np.ndarray) -> None:
    n = len(buf)
    m = len(sig_chunk)
    if start_idx >= n or start_idx + m <= 0:
        return
    src_s = max(0, -start_idx)
    dst_s = max(0, start_idx)
    length = min(m - src_s, n - dst_s)
    if length > 0:
        buf[dst_s : dst_s + length] += sig_chunk[src_s : src_s + length]


def _synth_kick(sr: int, duration: float, f_start: float, f_end: float, punch: float = 0.8) -> np.ndarray:
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    freq = f_end + (f_start - f_end) * np.exp(-t / 0.028)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = np.exp(-t / 0.145) * (1.0 - np.exp(-t / 0.002))
    body = np.sin(phase) * env
    return np.tanh(body * (1.0 + punch)) / np.tanh(1.0 + punch)


def _synth_sub_note(sr: int, duration: float, freq: float, style: str = "warm") -> np.ndarray:
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    attack = np.minimum(1.0, t / 0.008)
    release = np.exp(-np.maximum(0.0, t - duration * 0.65) / max(0.03, duration * 0.25))
    env = attack * release
    if style == "warm":
        wave = np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(4 * np.pi * freq * t)
    elif style == "acid":
        wave = np.sin(2 * np.pi * freq * t) + 0.55 * np.sin(4 * np.pi * freq * t) + 0.25 * np.sin(6 * np.pi * freq * t)
        env *= 0.45 + 0.55 * np.exp(-t / 0.09)
    else:
        wave = 0.9 * np.sin(2 * np.pi * freq * t) + 0.28 * np.sin(4 * np.pi * freq * t + 0.4)
    return wave * env


def _synth_mid_chord(sr: int, duration: float, freqs: list[float], timbre: str = "epiano") -> np.ndarray:
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate(freqs):
        detune = 1.0 + (idx - len(freqs) / 2.0) * 0.0025
        if timbre == "epiano":
            mod = 0.6 * np.exp(-t / 0.14) * np.sin(2 * np.pi * (f * 2.0) * t)
            w = np.sin(2 * np.pi * f * t + mod) + 0.25 * np.sin(2 * np.pi * (f * 2.0) * t)
            env = (1.0 - np.exp(-t / 0.005)) * np.exp(-t / max(0.18, duration * 0.7))
        elif timbre == "pluck":
            w = (
                np.sin(2 * np.pi * f * t)
                + 0.55 * np.sin(2 * np.pi * f * 2.0 * t)
                + 0.3 * np.sin(2 * np.pi * f * 3.0 * t)
            )
            env = (1.0 - np.exp(-t / 0.004)) * np.exp(-t / max(0.08, duration * 0.42))
        else:
            w = (
                np.sin(2 * np.pi * f * t)
                + 0.45 * np.sin(2 * np.pi * f * detune * t + 0.7)
                + 0.3 * np.sin(2 * np.pi * f * 2.0 * t)
            )
            env = (1.0 - np.exp(-t / 0.06)) * np.minimum(1.0, (duration - t) / 0.08)
            env = np.clip(env, 0.0, 1.0)
        pan = 0.35 + 0.3 * (idx % 2)
        left += w * env * (1.0 - pan * 0.35)
        right += w * env * (0.65 + pan * 0.35)
    scale = 1.0 / max(1, len(freqs))
    return np.column_stack([left * scale, right * scale])


def _synth_noise_hit(rng: np.random.Generator, sr: int, duration: float, decay: float, tone_hz: float | None = None) -> np.ndarray:
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float64) / sr
    noise = rng.standard_normal((n, 2))
    env = (1.0 - np.exp(-t / 0.0012)) * np.exp(-t / decay)
    out = noise * env[:, None]
    if tone_hz is not None:
        ring = np.sin(2 * np.pi * tone_hz * t) * np.sin(2 * np.pi * (tone_hz * 1.47) * t)
        out += 0.35 * (ring * env)[:, None]
    return out


def _generate_track_audio(spec: dict[str, Any]) -> np.ndarray:
    sr = SAMPLE_RATE
    bpm = float(spec["bpm"])
    bars = int(spec["bars"])
    beats_per_bar = 4
    total_beats = bars * beats_per_bar
    beat_sec = 60.0 / bpm
    step_sec = beat_sec / 4.0
    total_samples = int(round(total_beats * beat_sec * sr))
    rng = np.random.default_rng(int(spec["seed"]))

    low_bus = np.zeros((total_samples, 2), dtype=np.float64)
    mid_bus = np.zeros((total_samples, 2), dtype=np.float64)
    high_bus = np.zeros((total_samples, 2), dtype=np.float64)

    style = spec["style"]
    kick = _synth_kick(sr, 0.34, spec["kick_f0"], spec["kick_f1"], punch=spec["kick_punch"])
    kick_stereo = np.column_stack([kick, kick])

    ch_hat = _synth_noise_hit(rng, sr, 0.065, 0.018, tone_hz=spec["hat_tone"])
    op_hat = _synth_noise_hit(rng, sr, 0.24, 0.075, tone_hz=spec["hat_tone"] * 1.12)
    clap = _synth_noise_hit(rng, sr, 0.16, 0.042, tone_hz=None)
    crash = _synth_noise_hit(rng, sr, 0.95, 0.36, tone_hz=spec["hat_tone"] * 0.88)

    bass_prog = spec["bass_notes"]
    mid_chords = spec["mid_chords"]
    arp_notes = spec["arp_notes"]

    for step in range(bars * 16):
        bar = step // 16
        step_in_bar = step % 16
        bar_in_phrase = bar % 4
        t_idx = int(round(step * step_sec * sr))

        if style == "solar":
            if step_in_bar % 4 == 0:
                _place_event(low_bus, t_idx, kick_stereo * 0.92)
            if step_in_bar in (2, 3, 6, 10, 11, 14):
                root = bass_prog[bar_in_phrase]
                note = root + (12 if step_in_bar in (6, 14) else 0)
                sub = _synth_sub_note(sr, step_sec * 1.6, _midi_to_hz(note), style="warm") * 0.62
                _place_event(low_bus, t_idx, np.column_stack([sub, sub]))
        elif style == "neon":
            if step_in_bar % 4 == 0 or (bar_in_phrase == 3 and step_in_bar == 14):
                _place_event(low_bus, t_idx, kick_stereo * 0.90)
            if step_in_bar in (0, 2, 5, 8, 10, 13, 15):
                root = bass_prog[bar_in_phrase]
                offset = [0, 0, 7, 0, 12, 3, 7][[0, 2, 5, 8, 10, 13, 15].index(step_in_bar)]
                sub = _synth_sub_note(sr, step_sec * 1.25, _midi_to_hz(root + offset), style="acid") * 0.65
                _place_event(low_bus, t_idx, np.column_stack([sub, sub]))
        else:
            if step_in_bar % 4 == 0:
                _place_event(low_bus, t_idx, kick_stereo * 0.88)
            if step_in_bar in (0, 3, 6, 8, 11, 14):
                root = bass_prog[bar_in_phrase]
                offset = [0, 3, 7, 5, 3, 0][[0, 3, 6, 8, 11, 14].index(step_in_bar)]
                sub = _synth_sub_note(sr, step_sec * 1.8, _midi_to_hz(root + offset), style="deep") * 0.64
                _place_event(low_bus, t_idx, np.column_stack([sub, sub]))

        chord_freqs = [_midi_to_hz(n) for n in mid_chords[bar_in_phrase]]
        if style == "solar":
            if step_in_bar in (0, 6, 10):
                _place_event(mid_bus, t_idx, _synth_mid_chord(sr, step_sec * 4.5, chord_freqs, timbre="epiano") * 0.68)
            if step_in_bar % 2 == 0:
                m_note = arp_notes[(bar_in_phrase * 4 + step_in_bar // 2) % len(arp_notes)]
                _place_event(mid_bus, t_idx, _synth_mid_chord(sr, step_sec * 1.6, [_midi_to_hz(m_note)], timbre="epiano") * 0.36)
        elif style == "neon":
            if step_in_bar in (0, 3, 8, 11, 14):
                _place_event(mid_bus, t_idx, _synth_mid_chord(sr, step_sec * 2.2, chord_freqs, timbre="pluck") * 0.66)
            if step_in_bar in (2, 4, 6, 10, 12, 15):
                m_note = arp_notes[(bar_in_phrase * 3 + step_in_bar) % len(arp_notes)]
                _place_event(mid_bus, t_idx, _synth_mid_chord(sr, step_sec * 1.4, [_midi_to_hz(m_note)], timbre="pluck") * 0.44)
        else:
            if step_in_bar == 0:
                _place_event(mid_bus, t_idx, _synth_mid_chord(sr, step_sec * 15.5, chord_freqs, timbre="pad") * 0.58)
            if step_in_bar in (0, 4, 7, 10, 12):
                m_note = arp_notes[(bar_in_phrase * 5 + step_in_bar // 2) % len(arp_notes)]
                _place_event(mid_bus, t_idx, _synth_mid_chord(sr, step_sec * 2.6, [_midi_to_hz(m_note)], timbre="epiano") * 0.42)

        if step_in_bar == 0 and bar_in_phrase == 0:
            _place_event(high_bus, t_idx, crash * 0.58)

        if style == "solar":
            if step_in_bar % 4 == 2:
                _place_event(high_bus, t_idx, op_hat * 0.66)
            else:
                _place_event(high_bus, t_idx, ch_hat * (0.34 if step_in_bar % 2 == 0 else 0.24))
            if step_in_bar in (4, 12):
                _place_event(high_bus, t_idx, clap * 0.62)
        elif style == "neon":
            _place_event(high_bus, t_idx, op_hat * 0.52 if step_in_bar % 2 == 0 else ch_hat * 0.34)
            if step_in_bar in (4, 12) or (bar_in_phrase == 3 and step_in_bar == 15):
                _place_event(high_bus, t_idx, clap * 0.68)
        else:
            if step_in_bar % 4 == 2:
                _place_event(high_bus, t_idx, op_hat * 0.58)
            _place_event(high_bus, t_idx, ch_hat * (0.42 if step_in_bar % 2 == 1 else 0.24))
            if step_in_bar in (4, 12):
                _place_event(high_bus, t_idx, clap * 0.54)

    low_clean = _band_filter(low_bus, "bandpass", (32.0, 185.0), sr)
    mid_clean = _band_filter(mid_bus, "bandpass", (420.0, 1750.0), sr)
    high_clean = _band_filter(high_bus, "bandpass", (3600.0, 12500.0), sr)

    def _norm_band(x: np.ndarray, target_rms: float) -> np.ndarray:
        rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
        return x * (target_rms / rms)

    low_clean = _norm_band(low_clean, 0.145)
    mid_clean = _norm_band(mid_clean, 0.120)
    high_clean = _norm_band(high_clean, 0.105)

    mix = low_clean + mid_clean + high_clean
    peak = float(np.max(np.abs(mix)) + 1e-12)
    return (mix * (0.50 / peak)).astype(np.float32)


BUILTIN_SPECS: list[dict[str, Any]] = [
    {
        "id": "track_01_solar_pulse",
        "title": "Solar Pulse",
        "artist": "Sim Jam Originals",
        "album": "Sim Jam Demo Pack",
        "bpm": 120.0,
        "bars": 32,
        "key": "Am",
        "style": "solar",
        "seed": 101,
        "kick_f0": 128.0,
        "kick_f1": 50.0,
        "kick_punch": 0.75,
        "hat_tone": 6800.0,
        "bass_notes": [33, 31, 29, 28],
        "mid_chords": [
            [69, 72, 76, 79],
            [67, 71, 74, 76],
            [69, 72, 76, 81],
            [67, 71, 76, 79],
        ],
        "arp_notes": [72, 76, 79, 81, 79, 76, 74, 72],
    },
    {
        "id": "track_02_neon_stride",
        "title": "Neon Stride",
        "artist": "Sim Jam Originals",
        "album": "Sim Jam Demo Pack",
        "bpm": 124.0,
        "bars": 32,
        "key": "Am",
        "style": "neon",
        "seed": 202,
        "kick_f0": 145.0,
        "kick_f1": 56.0,
        "kick_punch": 1.05,
        "hat_tone": 8200.0,
        "bass_notes": [36, 33, 38, 40],
        "mid_chords": [
            [72, 76, 79, 83],
            [69, 72, 76, 83],
            [74, 77, 81, 84],
            [71, 76, 79, 81],
        ],
        "arp_notes": [81, 79, 76, 74, 76, 79, 84, 83],
    },
    {
        "id": "track_03_velvet_drive",
        "title": "Velvet Drive",
        "artist": "Sim Jam Originals",
        "album": "Sim Jam Demo Pack",
        "bpm": 118.0,
        "bars": 32,
        "key": "Am",
        "style": "velvet",
        "seed": 303,
        "kick_f0": 118.0,
        "kick_f1": 46.0,
        "kick_punch": 0.65,
        "hat_tone": 5900.0,
        "bass_notes": [29, 31, 33, 33],
        "mid_chords": [
            [69, 72, 76, 79],
            [71, 74, 79, 81],
            [69, 72, 76, 81],
            [72, 76, 79, 83],
        ],
        "arp_notes": [76, 79, 81, 76, 74, 72, 74, 76],
    },
]


def _default_phrases(bars: int, phrase_bars: int = 4, beats_per_bar: int = 4) -> list[dict[str, Any]]:
    names = ["Intro", "Verse A", "Build", "Drop A", "Break", "Verse B", "Drop B", "Outro"]
    colors = ["#3b82f6", "#22c55e", "#eab308", "#ef4444", "#a855f7", "#06b6d4", "#f97316", "#64748b"]
    phrases = []
    n_phrases = max(1, int(math.ceil(bars / max(1, phrase_bars))))
    for i in range(n_phrases):
        phrases.append(
            {
                "index": i,
                "name": names[i % len(names)],
                "color": colors[i % len(colors)],
                "start_bar": i * phrase_bars + 1,
                "start_beat": i * phrase_bars * beats_per_bar,
                "bars": phrase_bars,
            }
        )
    return phrases


def _extract_track_number_from_name(filename: str) -> int | None:
    m = re.search(r" - (\d{1,2})\s+", filename)
    if m:
        return int(m.group(1))
    m2 = re.match(r"^(\d{1,2})[\s._-]+", filename)
    if m2:
        return int(m2.group(1))
    return None


def _stable_id_for_file(path: Path, track_number: int | None, title: str) -> str:
    # Hash path + file size + mtime for fast deterministic stable ID without reading huge files repeatedly
    st = path.stat()
    sig_str = f"{path.name}:{st.st_size}"
    digest = hashlib.sha1(sig_str.encode("utf-8")).hexdigest()[:6]
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:28] or "track"
    if track_number is not None:
        return f"ref_{track_number:02d}_{slug}_{digest}"
    return f"local_{slug}_{digest}"


def _discover_album_folders(root: Path) -> list[Path]:
    """Recursively find every album folder under root containing at least one audio file."""
    root_p = Path(root).expanduser()
    if not root_p.exists() or not root_p.is_dir():
        return []
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_p):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if any(Path(fn).suffix.lower() in AUDIO_EXTENSIONS and not fn.startswith(".") for fn in filenames):
            found.append(Path(dirpath).resolve())
    found.sort(key=lambda p: p.name.lower())
    return found


def _album_playlist_id(folder_name: str) -> str:
    if folder_name.strip().lower() == "megarex - spd gar 001":
        return "pl_spd_gar_001"
    slug = re.sub(r"[^a-z0-9]+", "_", folder_name.lower()).strip("_")[:40] or "album"
    return f"pl_{slug}"


@dataclass
class Playlist:
    id: str
    name: str
    track_ids: list[str] = field(default_factory=list)
    sort_mode: str = "camelot"  # "camelot" | "manual"
    is_system: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "track_ids": list(self.track_ids),
            "track_count": len(self.track_ids),
            "sort_mode": self.sort_mode,
            "is_system": self.is_system,
        }


class TrackLibrary:
    """Ordered track library with reference folder auto-load, Rekordbox 3-band waveform cache, playlists, and lazy PCM."""

    def __init__(
        self,
        tracks_dir: Path | None = None,
        reference_dirs: list[Path] | None = None,
        max_audio_cache: int = 4,
    ) -> None:
        self.tracks_dir = tracks_dir or TRACKS_DIR
        self.imported_dir = self.tracks_dir / "imported"
        self.cache_dir = self.tracks_dir / "cache" if tracks_dir else WAVEFORM_CACHE_DIR
        self.meta_path = self.tracks_dir / "library_meta.json"
        self.playlists_path = self.tracks_dir / "playlists.json"
        self.tracks: list[Track] = []
        self._by_id: dict[str, Track] = {}
        self.playlists: dict[str, Playlist] = {}
        self._playlist_order: list[str] = []
        self._audio_lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._max_audio_cache = max(2, int(max_audio_cache))

        self.tracks_dir.mkdir(parents=True, exist_ok=True)
        self.imported_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        env_dir = os.environ.get("SIM_JAM_LIBRARY_DIR")
        if reference_dirs is not None:
            self._reference_dirs = [Path(d) for d in reference_dirs]
        else:
            dirs: list[Path] = []
            seen_d: set[Path] = set()

            def _add_dir(p: Path) -> None:
                ep = p.expanduser()
                if not ep.exists() or not ep.is_dir():
                    return
                rp = ep.resolve()
                if rp not in seen_d:
                    seen_d.add(rp)
                    dirs.append(rp)

            if env_dir:
                _add_dir(Path(env_dir))
            for d in DEFAULT_REFERENCE_LIBRARY_DIRS:
                _add_dir(d)
            for albums_root in DEFAULT_ALBUMS_ROOT_DIRS:
                for album_dir in _discover_album_folders(albums_root):
                    _add_dir(album_dir)
            self._reference_dirs = dirs

        self._folder_track_groups: list[tuple[str, str, list[str]]] = []
        self._load_all()

    def _load_audio_lru(self, track: Track) -> np.ndarray:
        if track.id in self._audio_lru:
            self._audio_lru.move_to_end(track.id)
            return self._audio_lru[track.id]
        arr = _load_and_resample_audio(Path(track.source_path), normalize_headroom=not track.is_builtin)
        self._audio_lru[track.id] = arr
        self._audio_lru.move_to_end(track.id)
        while len(self._audio_lru) > self._max_audio_cache:
            evicted_id, _ = self._audio_lru.popitem(last=False)
            t = self._by_id.get(evicted_id)
            if t is not None and not t.is_builtin:
                t._cached_audio = None
        return arr

    def _wf_cache_file(self, track_id: str) -> Path:
        return self.cache_dir / f"{track_id}_wf_v{WAVEFORM_CACHE_VERSION}.npz"

    def _ensure_waveform_cache(self, track_id: str, audio: np.ndarray | None = None, source_path: Path | None = None, is_builtin: bool = False) -> dict[str, Any]:
        cache_file = self._wf_cache_file(track_id)
        if cache_file.exists():
            try:
                with np.load(str(cache_file)) as z:
                    return {
                        "detail_fps": int(z["detail_fps"]),
                        "detail_low": z["detail_low"],
                        "detail_mid": z["detail_mid"],
                        "detail_high": z["detail_high"],
                        "overview_low": z["overview_low"],
                        "overview_mid": z["overview_mid"],
                        "overview_high": z["overview_high"],
                        "waveform_peaks": z["waveform_peaks"].tolist(),
                        "duration_sec": float(z["duration_sec"]),
                    }
            except Exception:
                pass

        if audio is None:
            if source_path is None:
                raise ValueError("Cannot compute waveform without audio or source_path")
            audio = _load_and_resample_audio(source_path, normalize_headroom=not is_builtin)

        wf = compute_rekordbox_waveforms(audio, sr=SAMPLE_RATE)
        dur = len(audio) / float(SAMPLE_RATE)
        np.savez_compressed(
            str(cache_file),
            detail_fps=np.int32(wf["detail_fps"]),
            detail_low=wf["detail_low"],
            detail_mid=wf["detail_mid"],
            detail_high=wf["detail_high"],
            overview_low=wf["overview_low"],
            overview_mid=wf["overview_mid"],
            overview_high=wf["overview_high"],
            waveform_peaks=np.asarray(wf["waveform_peaks"], dtype=np.float32),
            duration_sec=np.float64(dur),
        )
        wf["duration_sec"] = dur
        return wf

    def get_waveform_payload(self, track_id: str) -> dict[str, Any]:
        """Return Rekordbox 3-band high-res detail + overview waveform data encoded in compact base64."""
        track = self._by_id.get(track_id)
        if track is None:
            raise KeyError(f"Unknown track_id: {track_id}")
        wf = self._ensure_waveform_cache(
            track.id,
            audio=track._cached_audio,
            source_path=Path(track.source_path),
            is_builtin=track.is_builtin,
        )
        return {
            "track_id": track.id,
            "title": track.title,
            "artist": track.artist,
            "album": track.album,
            "has_cover": bool(track.cover_path and Path(track.cover_path).exists()),
            "duration_sec": round(track.duration_sec, 4),
            "detail_fps": int(wf["detail_fps"]),
            "detail_len": int(len(wf["detail_low"])),
            "detail_low_b64": base64.b64encode(wf["detail_low"].tobytes()).decode("ascii"),
            "detail_mid_b64": base64.b64encode(wf["detail_mid"].tobytes()).decode("ascii"),
            "detail_high_b64": base64.b64encode(wf["detail_high"].tobytes()).decode("ascii"),
            "overview_len": int(len(wf["overview_low"])),
            "overview_low_b64": base64.b64encode(wf["overview_low"].tobytes()).decode("ascii"),
            "overview_mid_b64": base64.b64encode(wf["overview_mid"].tobytes()).decode("ascii"),
            "overview_high_b64": base64.b64encode(wf["overview_high"].tobytes()).decode("ascii"),
            "bpm": round(track.bpm, 3),
            "first_downbeat_sec": round(track.first_downbeat_sec, 4),
            "entry_cue_sec": round(track.entry_cue_sec, 4),
            "beats_per_bar": track.beats_per_bar,
            "phrase_bars": track.phrase_bars,
            "phrases": track.phrases,
            "sections": track.sections,
        }

    def _load_meta_overrides(self) -> dict[str, Any]:
        if self.meta_path.exists():
            try:
                return json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_meta_overrides(self) -> None:
        data: dict[str, Any] = {
            "version": TRACK_GEN_VERSION,
            "overrides": {},
            "imported": [],
        }
        for t in self.tracks:
            entry = {
                "id": t.id,
                "title": t.title,
                "artist": t.artist,
                "album": t.album,
                "track_number": t.track_number,
                "cover_path": t.cover_path,
                "bpm": t.bpm,
                "duration_sec": t.duration_sec,
                "first_downbeat_sec": t.first_downbeat_sec,
                "entry_cue_sec": t.entry_cue_sec,
                "beats_per_bar": t.beats_per_bar,
                "phrase_bars": t.phrase_bars,
                "key": t.key,
                "camelot": t.camelot,
                "camelot_num": t.camelot_num,
                "camelot_letter": t.camelot_letter,
                "key_confidence": t.key_confidence,
                "key_version": KEY_ANALYSIS_VERSION,
                "source_path": t.source_path,
            }
            if t.is_builtin:
                data["overrides"][t.id] = entry
            else:
                data["imported"].append(entry)
        self.meta_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _find_folder_cover(self, folder: Path) -> str | None:
        for name in ("cover.jpg", "cover.png", "folder.jpg", "folder.png", "artwork.jpg", "artwork.png"):
            p = folder / name
            if p.exists():
                return str(p)
        return None

    def _build_external_track(
        self,
        src: Path,
        *,
        existing_meta: dict[str, Any] | None = None,
        cover_path: str | None = None,
        explicit_title: str | None = None,
        explicit_artist: str | None = None,
        explicit_bpm: float | None = None,
        explicit_downbeat: float | None = None,
        explicit_cue: float | None = None,
        beats_per_bar: int = 4,
        phrase_bars: int = 4,
    ) -> Track:
        has_cached_tags = bool(
            existing_meta
            and existing_meta.get("title")
            and existing_meta.get("artist")
            and existing_meta.get("duration_sec")
        )
        tags = {} if has_cached_tags else _probe_audio_tags(src)
        track_num = (
            (existing_meta or {}).get("track_number")
            or tags.get("track_number")
            or _extract_track_number_from_name(src.name)
        )
        title = explicit_title or (existing_meta or {}).get("title") or tags.get("title") or src.stem
        artist = explicit_artist or (existing_meta or {}).get("artist") or tags.get("artist") or "Local Import"
        album = (existing_meta or {}).get("album") or tags.get("album") or src.parent.name
        tid = (existing_meta or {}).get("id") or _stable_id_for_file(src, track_num, title)
        cov = cover_path or (existing_meta or {}).get("cover_path") or self._find_folder_cover(src.parent)

        cache_file = self._wf_cache_file(tid)
        has_cached_key = bool(
            existing_meta
            and existing_meta.get("camelot")
            and existing_meta.get("key_version") == KEY_ANALYSIS_VERSION
        )
        need_analysis = (
            not cache_file.exists()
            or not has_cached_key
            or (existing_meta is None and explicit_bpm is None and "bpm" not in tags)
            or (existing_meta is not None and existing_meta.get("duration_sec") is None)
        )

        audio_tmp: np.ndarray | None = None
        if need_analysis:
            audio_tmp = _load_and_resample_audio(src, normalize_headroom=True)
            wf = self._ensure_waveform_cache(tid, audio=audio_tmp, source_path=src, is_builtin=False)
            dur = float(wf["duration_sec"])
            if explicit_bpm is not None:
                bpm = float(explicit_bpm)
                downbeat = float(explicit_downbeat or 0.0)
            elif existing_meta and existing_meta.get("bpm"):
                bpm = float(existing_meta["bpm"])
                downbeat = float(existing_meta.get("first_downbeat_sec", 0.0))
            else:
                det_bpm, det_db = estimate_bpm_and_downbeat(audio_tmp, sr=SAMPLE_RATE)
                bpm = float(tags.get("bpm", det_bpm))
                downbeat = float(explicit_downbeat if explicit_downbeat is not None else det_db)
            if has_cached_key:
                parsed = parse_key_to_camelot(existing_meta.get("camelot")) or ("8A", "Am", 8, "A")
                cam, mkey, cnum, clet = parsed
                kconf = float(existing_meta.get("key_confidence", 0.8))
            else:
                cam, mkey, cnum, clet, kconf = estimate_musical_key(audio_tmp, sr=SAMPLE_RATE)
        else:
            wf = self._ensure_waveform_cache(tid, source_path=src, is_builtin=False)
            dur = float(wf.get("duration_sec") or (existing_meta or {}).get("duration_sec") or tags.get("duration_sec") or 180.0)
            bpm = float(
                explicit_bpm
                if explicit_bpm is not None
                else (existing_meta or {}).get("bpm", tags.get("bpm", 120.0))
            )
            downbeat = float(
                explicit_downbeat
                if explicit_downbeat is not None
                else (existing_meta or {}).get("first_downbeat_sec", 0.0)
            )
            parsed = parse_key_to_camelot((existing_meta or {}).get("camelot") or (existing_meta or {}).get("key")) or ("8A", "Am", 8, "A")
            cam, mkey, cnum, clet = parsed
            kconf = float((existing_meta or {}).get("key_confidence", 0.8))

        cue = float(
            explicit_cue
            if explicit_cue is not None
            else (existing_meta or {}).get("entry_cue_sec", downbeat)
        )
        bpb = int((existing_meta or {}).get("beats_per_bar", beats_per_bar))
        pb = int((existing_meta or {}).get("phrase_bars", phrase_bars))
        bars = max(1, int(round((dur * bpm / 60.0) / bpb)))
        clamped_bpm = max(40.0, min(240.0, bpm))
        clamped_db = max(0.0, min(downbeat, dur - 0.01))
        sections = analyze_track_sections(
            wf["detail_low"],
            wf["detail_mid"],
            wf["detail_high"],
            int(wf["detail_fps"]),
            clamped_bpm,
            clamped_db,
            dur,
            bpb=bpb,
            phrase_bars=pb,
        )

        return Track(
            id=tid,
            title=str(title),
            artist=str(artist),
            album=str(album),
            track_number=int(track_num) if track_num is not None else None,
            cover_path=cov,
            bpm=clamped_bpm,
            duration_sec=dur,
            first_downbeat_sec=clamped_db,
            entry_cue_sec=max(0.0, min(cue, dur - 0.01)),
            beats_per_bar=bpb,
            phrase_bars=pb,
            key=mkey,
            camelot=cam,
            camelot_num=cnum,
            camelot_letter=clet,
            key_confidence=kconf,
            is_builtin=False,
            source_path=str(src),
            phrases=_default_phrases(bars, pb, bpb),
            sections=sections,
            waveform_peaks=list(wf["waveform_peaks"]),
            _audio_loader=self._load_audio_lru,
            _cached_audio=None,
            _waveform_cache_path=str(cache_file),
        )

    def _load_all(self) -> None:
        meta = self._load_meta_overrides()
        overrides = meta.get("overrides", {})
        version_ok = meta.get("version") == TRACK_GEN_VERSION
        imported_by_path: dict[str, dict[str, Any]] = {
            str(Path(item["source_path"]).resolve()): item
            for item in meta.get("imported", [])
            if item.get("source_path")
        }
        changed_meta = not version_ok

        # 1. Load reference album folder(s) FIRST in album track order and record each folder's playlist group
        seen_paths: set[str] = set()
        self._folder_track_groups = []
        for ref_dir in self._reference_dirs:
            d = Path(ref_dir).expanduser()
            if not d.exists() or not d.is_dir():
                continue
            files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS and not p.name.startswith(".")]
            files.sort(key=lambda p: (_extract_track_number_from_name(p.name) or 9999, p.name.lower()))
            cov = self._find_folder_cover(d)
            folder_tids: list[str] = []
            for p in files:
                rp = str(p.resolve())
                if rp in seen_paths:
                    continue
                seen_paths.add(rp)
                prev = imported_by_path.get(rp)
                if prev is None or prev.get("key_version") != KEY_ANALYSIS_VERSION:
                    changed_meta = True
                try:
                    t = self._build_external_track(p.resolve(), existing_meta=prev, cover_path=cov)
                    if t.id not in self._by_id:
                        self.tracks.append(t)
                        self._by_id[t.id] = t
                    folder_tids.append(t.id)
                except Exception:
                    continue
            if folder_tids:
                self._folder_track_groups.append((_album_playlist_id(d.name), d.name, folder_tids))

        # 2. Load any additional persisted user-imported local tracks
        for item in meta.get("imported", []):
            src = Path(item.get("source_path", ""))
            if not src.exists():
                continue
            rp = str(src.resolve())
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            try:
                t = self._build_external_track(src.resolve(), existing_meta=item)
                if t.id not in self._by_id:
                    self.tracks.append(t)
                    self._by_id[t.id] = t
            except Exception:
                continue

        # 3. Load or synthesize the 3 built-in Sim Jam original tracks (always present for demo/acceptance)
        for spec in BUILTIN_SPECS:
            tid = spec["id"]
            wav_path = self.tracks_dir / f"{tid}.wav"
            if wav_path.exists() and version_ok:
                audio = _load_and_resample_audio(wav_path, normalize_headroom=False)
            else:
                audio = _generate_track_audio(spec)
                sf.write(str(wav_path), audio, SAMPLE_RATE, subtype="PCM_16")
                # Invalidate old waveform cache if regenerated
                self._wf_cache_file(tid).unlink(missing_ok=True)

            wf = self._ensure_waveform_cache(tid, audio=audio, source_path=wav_path, is_builtin=True)
            ov = overrides.get(tid, {})
            bpm = float(ov.get("bpm", spec["bpm"]))
            first_downbeat = float(ov.get("first_downbeat_sec", 0.0))
            entry_cue = float(ov.get("entry_cue_sec", 0.0))
            beats_per_bar = int(ov.get("beats_per_bar", 4))
            phrase_bars = int(ov.get("phrase_bars", 4))
            dur = len(audio) / float(SAMPLE_RATE)
            bars = max(1, int(round((dur * bpm / 60.0) / beats_per_bar)))

            parsed_k = parse_key_to_camelot(str(ov.get("camelot") or ov.get("key", spec["key"]))) or ("8A", "Am", 8, "A")
            cam, mkey, cnum, clet = parsed_k
            sections = analyze_track_sections(
                wf["detail_low"],
                wf["detail_mid"],
                wf["detail_high"],
                int(wf["detail_fps"]),
                bpm,
                first_downbeat,
                dur,
                bpb=beats_per_bar,
                phrase_bars=phrase_bars,
            )
            track = Track(
                id=tid,
                title=str(ov.get("title", spec["title"])),
                artist=str(ov.get("artist", spec["artist"])),
                album=str(ov.get("album", spec.get("album", "Sim Jam Demo Pack"))),
                track_number=None,
                cover_path=None,
                bpm=bpm,
                duration_sec=dur,
                first_downbeat_sec=first_downbeat,
                entry_cue_sec=entry_cue,
                beats_per_bar=beats_per_bar,
                phrase_bars=phrase_bars,
                key=mkey,
                camelot=cam,
                camelot_num=cnum,
                camelot_letter=clet,
                key_confidence=1.0,
                is_builtin=True,
                source_path=str(wav_path),
                phrases=_default_phrases(bars, phrase_bars, beats_per_bar),
                sections=sections,
                waveform_peaks=list(wf["waveform_peaks"]),
                _audio_loader=None,
                _cached_audio=audio,
                _waveform_cache_path=str(self._wf_cache_file(tid)),
            )
            self.tracks.append(track)
            self._by_id[track.id] = track

        self.sort_by_camelot()
        if changed_meta:
            self._save_meta_overrides()
        self._load_playlists()

    def _camelot_sort_key(self, t: Track) -> tuple[Any, ...]:
        return (
            t.camelot_num,
            0 if t.camelot_letter == "A" else 1,
            round(t.bpm, 1),
            t.track_number if t.track_number is not None else 9999,
            t.title.lower(),
        )

    def sort_by_camelot(self) -> None:
        """Order library by Camelot Wheel (1A, 1B, 2A, 2B ... 12A, 12B) for harmonic mixing."""
        external = [t for t in self.tracks if not t.is_builtin]
        builtins = [t for t in self.tracks if t.is_builtin]
        external.sort(key=self._camelot_sort_key)
        self.tracks = external + builtins

    # ------------------------------------------------------------------
    # Playlist Management (Persistent JSON + Camelot / Manual Ordering)
    # ------------------------------------------------------------------

    def _load_playlists(self) -> None:
        self.playlists = {}
        self._playlist_order = []

        saved: list[dict[str, Any]] = []
        if self.playlists_path.exists():
            try:
                raw = json.loads(self.playlists_path.read_text(encoding="utf-8"))
                saved = list(raw.get("playlists", []))
            except Exception:
                saved = []

        for item in saved:
            pid = str(item.get("id", "")).strip()
            if not pid or pid == "all":
                continue
            valid_ids = [tid for tid in item.get("track_ids", []) if tid in self._by_id]
            pl = Playlist(
                id=pid,
                name=str(item.get("name", pid)),
                track_ids=valid_ids,
                sort_mode=str(item.get("sort_mode", "camelot")),
                is_system=bool(item.get("is_system", False)),
            )
            self.playlists[pid] = pl
            self._playlist_order.append(pid)

        # Ensure a dedicated Camelot-sorted playlist exists for every discovered album folder
        for pid, folder_name, folder_tids in self._folder_track_groups:
            if not folder_tids:
                continue
            if pid not in self.playlists:
                pl = Playlist(
                    id=pid,
                    name=folder_name,
                    track_ids=list(folder_tids),
                    sort_mode="camelot",
                    is_system=False,
                )
                self.playlists[pl.id] = pl
                insert_idx = next(
                    (i for i, existing_id in enumerate(self._playlist_order) if self.playlists[existing_id].is_system),
                    len(self._playlist_order),
                )
                self._playlist_order.insert(insert_idx, pl.id)
            else:
                pl = self.playlists[pid]
                for tid in folder_tids:
                    if tid not in pl.track_ids:
                        pl.track_ids.append(tid)

        # Fallback: ensure MEGAREX - SPD GAR 001 playlist exists if loaded via persisted metadata
        spd_ids = [t.id for t in self.tracks if t.album == "SPD GAR 001"]
        if spd_ids and "pl_spd_gar_001" not in self.playlists:
            pl = Playlist(
                id="pl_spd_gar_001",
                name="MEGAREX - SPD GAR 001",
                track_ids=spd_ids,
                sort_mode="camelot",
                is_system=False,
            )
            self.playlists[pl.id] = pl
            self._playlist_order.insert(0, pl.id)

        # Ensure Sim Jam Demo playlist exists for the 3 synthetic tracks
        demo_ids = [t.id for t in self.tracks if t.is_builtin]
        if demo_ids and "pl_sim_jam_demo" not in self.playlists:
            pl_demo = Playlist(
                id="pl_sim_jam_demo",
                name="Sim Jam Demo",
                track_ids=demo_ids,
                sort_mode="manual",
                is_system=True,
            )
            self.playlists[pl_demo.id] = pl_demo
            self._playlist_order.append(pl_demo.id)

        self._save_playlists()

    def _save_playlists(self) -> None:
        payload = {
            "playlists": [self.playlists[pid].to_dict() for pid in self._playlist_order if pid in self.playlists]
        }
        self.playlists_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def default_standalone_playlist_id(self) -> str:
        if "pl_spd_gar_001" in self.playlists and self.playlists["pl_spd_gar_001"].track_ids:
            return "pl_spd_gar_001"
        return "all"

    def list_playlists(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pid in self._playlist_order:
            pl = self.playlists.get(pid)
            if pl is not None:
                ordered = self.get_playlist_tracks(pid)
                d = pl.to_dict()
                d["track_ids"] = [t.id for t in ordered]
                d["track_count"] = len(ordered)
                out.append(d)
        # Virtual "All Tracks" collection always available
        out.append(
            {
                "id": "all",
                "name": "All Tracks",
                "track_ids": [t.id for t in self.tracks],
                "track_count": len(self.tracks),
                "sort_mode": "camelot",
                "is_system": True,
            }
        )
        return out

    def get_playlist_name(self, playlist_id: str) -> str:
        if playlist_id == "all":
            return "All Tracks"
        pl = self.playlists.get(playlist_id)
        return pl.name if pl else "All Tracks"

    def get_playlist_tracks(self, playlist_id: str) -> list[Track]:
        if playlist_id == "all" or playlist_id not in self.playlists:
            return list(self.tracks)
        pl = self.playlists[playlist_id]
        items = [self._by_id[tid] for tid in pl.track_ids if tid in self._by_id]
        if pl.sort_mode == "camelot":
            items.sort(key=self._camelot_sort_key)
        return items

    def create_playlist(
        self,
        name: str,
        track_ids: list[str] | None = None,
        sort_mode: str = "camelot",
    ) -> Playlist:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Playlist name cannot be empty")
        slug = re.sub(r"[^a-z0-9]+", "_", clean_name.lower()).strip("_")[:28] or "playlist"
        pid = f"pl_{slug}"
        suffix = 2
        while pid in self.playlists or pid == "all":
            pid = f"pl_{slug}_{suffix}"
            suffix += 1
        valid_ids: list[str] = []
        for tid in track_ids or []:
            if tid in self._by_id and tid not in valid_ids:
                valid_ids.append(tid)
        pl = Playlist(
            id=pid,
            name=clean_name,
            track_ids=valid_ids,
            sort_mode="manual" if sort_mode == "manual" else "camelot",
            is_system=False,
        )
        self.playlists[pid] = pl
        # Place custom playlists cleanly before system demo playlist
        insert_idx = next(
            (i for i, existing_id in enumerate(self._playlist_order) if self.playlists[existing_id].is_system),
            len(self._playlist_order),
        )
        self._playlist_order.insert(insert_idx, pid)
        self._save_playlists()
        return pl

    def update_playlist(
        self,
        playlist_id: str,
        *,
        name: str | None = None,
        sort_mode: str | None = None,
        track_ids: list[str] | None = None,
    ) -> Playlist:
        if playlist_id == "all" or playlist_id not in self.playlists:
            raise KeyError(f"Playlist not found: {playlist_id}")
        pl = self.playlists[playlist_id]
        if name is not None and name.strip():
            pl.name = name.strip()
        if sort_mode in ("camelot", "manual"):
            pl.sort_mode = sort_mode
        if track_ids is not None:
            dedup: list[str] = []
            for tid in track_ids:
                if tid in self._by_id and tid not in dedup:
                    dedup.append(tid)
            pl.track_ids = dedup
        self._save_playlists()
        return pl

    def delete_playlist(self, playlist_id: str) -> None:
        if playlist_id == "all" or playlist_id not in self.playlists:
            raise KeyError(f"Playlist not found: {playlist_id}")
        if self.playlists[playlist_id].is_system:
            raise ValueError("Cannot delete system playlist")
        del self.playlists[playlist_id]
        self._playlist_order = [pid for pid in self._playlist_order if pid != playlist_id]
        self._save_playlists()

    def add_tracks_to_playlist(self, playlist_id: str, track_ids: list[str]) -> Playlist:
        if playlist_id == "all" or playlist_id not in self.playlists:
            raise KeyError(f"Playlist not found: {playlist_id}")
        pl = self.playlists[playlist_id]
        for tid in track_ids:
            if tid in self._by_id and tid not in pl.track_ids:
                pl.track_ids.append(tid)
        self._save_playlists()
        return pl

    def remove_track_from_playlist(self, playlist_id: str, track_id: str) -> Playlist:
        if playlist_id == "all" or playlist_id not in self.playlists:
            raise KeyError(f"Playlist not found: {playlist_id}")
        pl = self.playlists[playlist_id]
        pl.track_ids = [tid for tid in pl.track_ids if tid != track_id]
        self._save_playlists()
        return pl

    def get(self, track_id: str | None) -> Track | None:
        if track_id is None:
            return None
        return self._by_id.get(track_id)

    def index_of(self, track_id: str | None) -> int:
        if track_id is None:
            return -1
        for i, t in enumerate(self.tracks):
            if t.id == track_id:
                return i
        return -1

    def import_folder(self, folder_path: str | Path, *, create_playlist: bool = True) -> list[Track]:
        folder = Path(folder_path).expanduser().resolve()
        if not folder.exists() or not folder.is_dir():
            raise FileNotFoundError(f"Folder not found: {folder}")
        album_dirs = _discover_album_folders(folder)
        if not album_dirs:
            return []
        imported: list[Track] = []
        for album_dir in album_dirs:
            files = [
                p for p in album_dir.iterdir()
                if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS and not p.name.startswith(".")
            ]
            files.sort(key=lambda p: (_extract_track_number_from_name(p.name) or 9999, p.name.lower()))
            cov = self._find_folder_cover(album_dir)
            album_tids: list[str] = []
            for p in files:
                track = self._build_external_track(p.resolve(), cover_path=cov)
                if track.id in self._by_id:
                    idx = self.index_of(track.id)
                    self.tracks[idx] = track
                else:
                    # Insert before built-in synthetic tracks so user's music stays grouped cleanly at top
                    insert_pos = next((i for i, tr in enumerate(self.tracks) if tr.is_builtin), len(self.tracks))
                    self.tracks.insert(insert_pos, track)
                self._by_id[track.id] = track
                imported.append(track)
                album_tids.append(track.id)
            if create_playlist and album_tids:
                pid = _album_playlist_id(album_dir.name)
                if pid not in self.playlists:
                    pl = Playlist(
                        id=pid,
                        name=album_dir.name,
                        track_ids=album_tids,
                        sort_mode="camelot",
                        is_system=False,
                    )
                    self.playlists[pid] = pl
                    insert_idx = next(
                        (i for i, existing_id in enumerate(self._playlist_order) if self.playlists[existing_id].is_system),
                        len(self._playlist_order),
                    )
                    self._playlist_order.insert(insert_idx, pid)
                else:
                    for tid in album_tids:
                        if tid not in self.playlists[pid].track_ids:
                            self.playlists[pid].track_ids.append(tid)
        self.sort_by_camelot()
        self._save_meta_overrides()
        self._save_playlists()
        return imported

    def import_file(
        self,
        source_path: Path,
        *,
        title: str | None = None,
        artist: str = "Local Import",
        bpm: float | None = 120.0,
        first_downbeat_sec: float | None = 0.0,
        entry_cue_sec: float | None = 0.0,
        beats_per_bar: int = 4,
        phrase_bars: int = 4,
        copy_to_library: bool = True,
    ) -> Track:
        src = Path(source_path).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Audio file not found: {src}")

        audio = _load_and_resample_audio(src, normalize_headroom=True)
        dur = len(audio) / float(SAMPLE_RATE)
        if dur <= 0.05:
            raise ValueError("Imported audio file is empty or too short")

        digest = hashlib.sha1(src.read_bytes()).hexdigest()[:8]
        slug = re.sub(r"[^a-z0-9]+", "_", (title or src.stem).lower()).strip("_") or "track"
        track_id = f"local_{slug}_{digest}"

        stored_path = src
        if copy_to_library:
            stored_path = self.imported_dir / f"{track_id}.wav"
            sf.write(str(stored_path), audio, SAMPLE_RATE, subtype="PCM_16")

        if bpm is None:
            det_bpm, det_db = estimate_bpm_and_downbeat(audio, sr=SAMPLE_RATE)
            bpm_val = det_bpm
            db_val = det_db if first_downbeat_sec is None else float(first_downbeat_sec)
        else:
            bpm_val = float(bpm)
            db_val = float(first_downbeat_sec or 0.0)
        cue_val = db_val if entry_cue_sec is None else float(entry_cue_sec)

        wf = self._ensure_waveform_cache(track_id, audio=audio, source_path=stored_path, is_builtin=False)
        bpm_val = max(40.0, min(240.0, bpm_val))
        db_val = max(0.0, min(db_val, dur - 0.01))
        cue_val = max(0.0, min(cue_val, dur - 0.01))
        beats_per_bar = max(1, min(16, int(beats_per_bar)))
        phrase_bars = max(1, min(32, int(phrase_bars)))
        bars = max(1, int(round((dur * bpm_val / 60.0) / beats_per_bar)))

        sections = analyze_track_sections(
            wf["detail_low"],
            wf["detail_mid"],
            wf["detail_high"],
            int(wf["detail_fps"]),
            bpm_val,
            db_val,
            dur,
            bpb=beats_per_bar,
            phrase_bars=phrase_bars,
        )
        cam, mkey, cnum, clet, kconf = estimate_musical_key(audio, sr=SAMPLE_RATE)
        track = Track(
            id=track_id,
            title=title or src.stem,
            artist=artist,
            album="Local Import",
            bpm=bpm_val,
            duration_sec=dur,
            first_downbeat_sec=db_val,
            entry_cue_sec=cue_val,
            beats_per_bar=beats_per_bar,
            phrase_bars=phrase_bars,
            key=mkey,
            camelot=cam,
            camelot_num=cnum,
            camelot_letter=clet,
            key_confidence=kconf,
            is_builtin=False,
            source_path=str(stored_path),
            phrases=_default_phrases(bars, phrase_bars, beats_per_bar),
            sections=sections,
            waveform_peaks=list(wf["waveform_peaks"]),
            _audio_loader=self._load_audio_lru,
            _cached_audio=None,
            _waveform_cache_path=str(self._wf_cache_file(track_id)),
        )
        self._audio_lru[track_id] = audio

        if track_id in self._by_id:
            idx = self.index_of(track_id)
            self.tracks[idx] = track
        else:
            self.tracks.append(track)
        self._by_id[track_id] = track
        self.sort_by_camelot()
        self._save_meta_overrides()
        return track

    def update_metadata(
        self,
        track_id: str,
        *,
        bpm: float | None = None,
        first_downbeat_sec: float | None = None,
        entry_cue_sec: float | None = None,
        beats_per_bar: int | None = None,
        phrase_bars: int | None = None,
        title: str | None = None,
        key: str | None = None,
    ) -> Track:
        track = self._by_id.get(track_id)
        if track is None:
            raise KeyError(f"Unknown track_id: {track_id}")
        if title is not None and title.strip():
            track.title = title.strip()
        if bpm is not None:
            track.bpm = max(40.0, min(240.0, float(bpm)))
        if first_downbeat_sec is not None:
            track.first_downbeat_sec = max(0.0, min(float(first_downbeat_sec), track.duration_sec - 0.01))
        if entry_cue_sec is not None:
            track.entry_cue_sec = max(0.0, min(float(entry_cue_sec), track.duration_sec - 0.01))
        if beats_per_bar is not None:
            track.beats_per_bar = max(1, min(16, int(beats_per_bar)))
        if phrase_bars is not None:
            track.phrase_bars = max(1, min(32, int(phrase_bars)))
        if key is not None and key.strip():
            parsed = parse_key_to_camelot(key)
            if parsed is None:
                raise ValueError(f"Unrecognized key/Camelot code: {key}")
            track.camelot, track.key, track.camelot_num, track.camelot_letter = parsed
            track.key_confidence = 1.0
        bars = max(1, int(round((track.duration_sec * track.bpm / 60.0) / track.beats_per_bar)))
        track.phrases = _default_phrases(bars, track.phrase_bars, track.beats_per_bar)
        try:
            wf = self._ensure_waveform_cache(
                track.id,
                audio=track._cached_audio,
                source_path=Path(track.source_path),
                is_builtin=track.is_builtin,
            )
            track.sections = analyze_track_sections(
                wf["detail_low"],
                wf["detail_mid"],
                wf["detail_high"],
                int(wf["detail_fps"]),
                track.bpm,
                track.first_downbeat_sec,
                track.duration_sec,
                bpb=track.beats_per_bar,
                phrase_bars=track.phrase_bars,
            )
        except Exception:
            pass
        self.sort_by_camelot()
        self._save_meta_overrides()
        return track
