from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.eval.corpus import DATA
from audio_telemetry.processors import g711

NOISE_DIR = DATA / "noise"

#: noise type → MS-SNSD clips (test split). Character from diagnostics.noise_character:
NOISE_TYPES: dict[str, list[str]] = {
    "aircon": ["AirConditioner_1", "AirConditioner_2"],  # stationary, low-frequency rumble
    "vacuum": ["VacuumCleaner_1"],  # loud, broadband, quasi-stationary
    "typing": ["Typing_1", "Typing_2"],  # impulsive
    "babble": ["Babble_1", "Babble_2"],  # competing talkers (hardest for denoisers)
}


@lru_cache(maxsize=16)
def _noise(name: str) -> np.ndarray:
    x, sr = sf.read(Path(NOISE_DIR) / f"{name}.wav", dtype="float32")
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != 16_000:
        x = AudioSignal(x, sr).resample(16_000).samples
    return x


def noise_segment(kind: str, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    clips = NOISE_TYPES[kind]
    src = _noise(clips[int(rng.integers(len(clips)))])
    if src.size < n:
        src = np.tile(src, int(np.ceil(n / src.size)) + 1)
    start = int(rng.integers(0, src.size - n + 1))
    return src[start : start + n].astype(np.float64)


def mix(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale ``noise`` so active-speech power / noise power == ``snr_db`` (no clipping)."""
    x = clean.astype(np.float64)
    active = np.abs(x) > 0.02 * np.max(np.abs(x))
    p_speech = np.mean(x[active] ** 2)
    p_noise = np.mean(noise**2) + 1e-12
    y = x + noise * np.sqrt(p_speech / (p_noise * 10 ** (snr_db / 10)))
    peak = np.max(np.abs(y))
    return (y / peak * 0.9 if peak > 0.9 else y).astype(np.float32)


def telephony(x16: np.ndarray) -> AudioSignal:
    """16 kHz → 8 kHz G.711 μ-law round trip (what a SIP/PSTN leg delivers)."""
    nb = AudioSignal(x16, 16_000).resample(8_000).samples
    return AudioSignal(g711.mulaw_decode(g711.mulaw_encode(nb)), 8_000)
