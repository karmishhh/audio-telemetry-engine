"""Visualisation features: log-mel spectrograms (offline + streaming) and waveform peaks.

Mel values use a *fixed* absolute scale (full-scale sine ≈ 0 dB, clipped to
``[DB_FLOOR, 0]`` and quantised to uint8) so before/after and live/offline spectrograms are
colour-comparable without per-clip normalisation.
"""

from __future__ import annotations

import base64
from functools import lru_cache

import numpy as np

from audio_telemetry.core.audio import AudioSignal

DB_FLOOR = -100.0
N_FFT = 512
HOP = 160  # 10 ms @ 16 kHz


def _hz_to_mel(f: np.ndarray) -> np.ndarray:  # Slaney: linear < 1 kHz, log above
    f = np.asarray(f, dtype=np.float64)
    lin = 3.0 * f / 200.0
    log = 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / (np.log(6.4) / 27.0)
    return np.where(f < 1000.0, lin, log)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    lin = 200.0 * m / 3.0
    log = 1000.0 * np.exp((m - 15.0) * (np.log(6.4) / 27.0))
    return np.where(m < 15.0, lin, log)


@lru_cache(maxsize=16)
def mel_filterbank(sr: int, n_fft: int = N_FFT, n_mels: int = 64, fmax: float | None = None):
    """Peak-normalised triangular filters, shape ``(n_mels, n_fft // 2 + 1)``."""
    fmax = fmax or sr / 2
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(fmax), n_mels + 2))
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (freqs[None, :] - lo) / np.maximum(mid - lo, 1e-9)
    down = (hi - freqs[None, :]) / np.maximum(hi - mid, 1e-9)
    fb = np.maximum(0.0, np.minimum(up, down))
    fb.setflags(write=False)
    return fb


def _window(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft + 1)[:-1]


def _frames_to_mel_db(frames: np.ndarray, sr: int, n_mels: int) -> np.ndarray:
    w = _window(frames.shape[1])
    spec = np.abs(np.fft.rfft(frames * w, axis=1)) ** 2 / (w.sum() / 2) ** 2
    mel = spec @ mel_filterbank(sr, frames.shape[1], n_mels).T
    return np.maximum(10 * np.log10(np.maximum(mel, 1e-12)), DB_FLOOR)


def log_mel(signal: AudioSignal, n_mels: int = 64, hop: int = HOP, n_fft: int = N_FFT):
    """Offline log-mel, shape ``(frames, n_mels)``, dB in ``[DB_FLOOR, ~0]``."""
    x = signal.to_mono().samples.astype(np.float64)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    return _frames_to_mel_db(frames, signal.sample_rate, n_mels)


def quantize(db: np.ndarray) -> np.ndarray:
    return np.round((np.clip(db, DB_FLOOR, 0.0) - DB_FLOOR) / -DB_FLOOR * 255).astype(np.uint8)


def encode_mel(db: np.ndarray, hop_s: float) -> dict:
    """Compact JSON payload: base64 uint8, row-major ``frames × n_mels``."""
    q = quantize(db)
    return {
        "frames": int(q.shape[0]),
        "n_mels": int(q.shape[1]) if q.ndim == 2 else 0,
        "hop_s": hop_s,
        "db_range": [DB_FLOOR, 0.0],
        "data": base64.b64encode(q.tobytes()).decode("ascii"),
    }


def downsample_frames(db: np.ndarray, max_frames: int) -> np.ndarray:
    """Max-pool along time so long clips fit a fixed-width canvas."""
    if db.shape[0] <= max_frames:
        return db
    k = int(np.ceil(db.shape[0] / max_frames))
    pad = (-db.shape[0]) % k
    padded = np.pad(db, ((0, pad), (0, 0)), constant_values=DB_FLOOR)
    return padded.reshape(-1, k, db.shape[1]).max(axis=1)


class MelStream:
    """Streaming log-mel: push audio at ``sr``, receive complete frames as they fill."""

    def __init__(self, sr: int = 16_000, n_mels: int = 64, hop: int = HOP, n_fft: int = N_FFT):
        self.sr, self.n_mels, self.hop, self.n_fft = sr, n_mels, hop, n_fft
        self._buf = np.zeros(0, np.float64)

    def push(self, x: np.ndarray) -> np.ndarray:
        self._buf = np.concatenate([self._buf, x.astype(np.float64)])
        if self._buf.size < self.n_fft:
            return np.zeros((0, self.n_mels))
        n = (self._buf.size - self.n_fft) // self.hop + 1
        frames = np.lib.stride_tricks.sliding_window_view(self._buf, self.n_fft)[: n * self.hop]
        frames = frames[:: self.hop][:n]
        self._buf = self._buf[n * self.hop :]
        return _frames_to_mel_db(frames, self.sr, self.n_mels)


def waveform_peaks(signal: AudioSignal, width: int = 1000) -> dict:
    """Min/max envelope per pixel column (what canvas waveform renderers draw)."""
    x = signal.to_mono().samples
    width = max(1, min(width, x.size))
    edges = np.linspace(0, x.size, width + 1).astype(int)
    mins = np.minimum.reduceat(x, edges[:-1]) if x.size else np.zeros(width)
    maxs = np.maximum.reduceat(x, edges[:-1]) if x.size else np.zeros(width)
    return {
        "width": int(width),
        "samples_per_px": float(x.size / width) if width else 0.0,
        "min": np.round(mins, 4).tolist(),
        "max": np.round(maxs, 4).tolist(),
    }
