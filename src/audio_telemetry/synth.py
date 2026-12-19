"""Deterministic synthetic audio for tests, demos and benchmarks.

``speech_like`` produces voiced 'syllables' (harmonic source, formant-shaped spectrum,
F0 contour, onset/offset ramps) separated by pauses. It is not intelligible speech, but it
has the properties the estimators rely on: known F0, known activity mask, realistic
crest factor and spectral tilt, and sharp offsets for decay analysis.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from audio_telemetry.core.audio import AudioSignal


def speech_like(
    duration_s: float = 4.0,
    sr: int = 16_000,
    f0: float = 140.0,
    seed: int = 0,
    peak: float = 0.5,
) -> tuple[AudioSignal, np.ndarray]:
    """Return ``(signal, active_mask)`` where ``active_mask`` is per-sample bool."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    out = np.zeros(n, dtype=np.float64)
    mask = np.zeros(n, dtype=bool)
    pos = int(0.2 * sr)
    max_h = min(0.45 * sr, 7_000.0)
    while pos < n - int(0.15 * sr):
        dur = int(rng.uniform(0.12, 0.30) * sr)
        dur = min(dur, n - pos)
        t = np.arange(dur) / sr
        f0_t = f0 * (1 + 0.08 * np.sin(2 * np.pi * rng.uniform(2, 5) * t + rng.uniform(0, 6)))
        phase = 2 * np.pi * np.cumsum(f0_t) / sr
        formants = (rng.uniform(450, 800), rng.uniform(1100, 2000), rng.uniform(2400, 3000))
        syl = np.zeros(dur)
        for k in range(1, int(max_h // f0) + 1):
            fk = k * f0
            gain = sum(np.exp(-0.5 * ((fk - F) / 150.0) ** 2) for F in formants) + 0.05
            syl += (gain / k**0.5) * np.sin(k * phase)
        att, rel = int(0.010 * sr), int(0.020 * sr)
        env = np.ones(dur)
        env[:att] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, att))
        env[-rel:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, rel))
        out[pos : pos + dur] = syl * env
        mask[pos : pos + dur] = True
        pos += dur + int(rng.uniform(0.08, 0.35) * sr)
    out *= peak / max(np.max(np.abs(out)), 1e-9)
    return AudioSignal(out.astype(np.float32), sr), mask


def noise_like(n: int, color: str = "white", seed: int = 1) -> np.ndarray:
    """Unit-variance white or pink (1/f power, DC removed) noise."""
    noise = np.random.default_rng(seed).standard_normal(n)
    if color == "pink":
        spec = np.fft.rfft(noise)
        spec[1:] /= np.sqrt(np.arange(1, spec.size))
        spec[0] = 0.0
        noise = np.fft.irfft(spec, n=n)
    return noise / np.std(noise)


def add_noise(
    clean: AudioSignal,
    snr_db: float,
    active_mask: np.ndarray | None = None,
    seed: int = 1,
    color: str = "white",
) -> AudioSignal:
    """Mix noise so that P(speech over active region) / P(noise) == ``snr_db``."""
    x = clean.samples.astype(np.float64)
    noise = noise_like(x.size, color, seed)
    ref = x[active_mask] if active_mask is not None and active_mask.any() else x
    p_sig = np.mean(ref**2)
    noise *= np.sqrt(p_sig / (np.mean(noise**2) * 10 ** (snr_db / 10)))
    return AudioSignal((x + noise).astype(np.float32), clean.sample_rate)


def add_reverb(clean: AudioSignal, rt60_s: float, seed: int = 2) -> AudioSignal:
    """Convolve with an exponentially-decaying noise RIR of the given RT60."""
    rng = np.random.default_rng(seed)
    sr = clean.sample_rate
    n = int(rt60_s * 1.2 * sr)
    t = np.arange(n) / sr
    rir = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60_s)  # −60 dB at t = RT60
    rir[0] = 1.0
    wet = fftconvolve(clean.samples, rir)[: clean.num_frames]
    wet *= np.max(np.abs(clean.samples)) / max(np.max(np.abs(wet)), 1e-9)
    return AudioSignal(wet.astype(np.float32), sr)


def sine(freq: float = 440.0, duration_s: float = 1.0, sr: int = 16_000, amp: float = 0.5):
    t = np.arange(int(duration_s * sr)) / sr
    return AudioSignal((amp * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr)


def harmonic(f0: float, duration_s: float = 1.0, sr: int = 16_000, amp: float = 0.3):
    """Constant-pitch sawtooth-like tone (1/k harmonics up to 4 kHz): exact F0 ground truth."""
    t = np.arange(int(duration_s * sr)) / sr
    x = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, int(4_000 // f0) + 1))
    return AudioSignal((amp * x / np.max(np.abs(x))).astype(np.float32), sr)
