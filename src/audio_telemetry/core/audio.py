"""Canonical in-memory audio representation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import soxr


@dataclass(frozen=True, slots=True)
class AudioSignal:
    """Float32 audio in [-1, 1]. ``samples`` is ``(n,)`` for mono or ``(n, channels)``."""

    samples: np.ndarray
    sample_rate: int

    def __post_init__(self) -> None:
        if self.samples.dtype != np.float32:
            object.__setattr__(self, "samples", self.samples.astype(np.float32, copy=False))
        if self.samples.ndim not in (1, 2):
            raise ValueError(f"samples must be 1-D or 2-D, got shape {self.samples.shape}")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

    @property
    def num_frames(self) -> int:
        return int(self.samples.shape[0])

    @property
    def channels(self) -> int:
        return 1 if self.samples.ndim == 1 else int(self.samples.shape[1])

    @property
    def duration_s(self) -> float:
        return self.num_frames / self.sample_rate

    def to_mono(self) -> AudioSignal:
        if self.samples.ndim == 1:
            return self
        return AudioSignal(self.samples.mean(axis=1), self.sample_rate)

    def resample(self, target_sr: int, quality: str = "HQ") -> AudioSignal:
        if target_sr == self.sample_rate:
            return self
        if self.num_frames == 0:
            return AudioSignal(self.samples, target_sr)
        out = soxr.resample(self.samples, self.sample_rate, target_sr, quality=quality)
        return AudioSignal(np.asarray(out, dtype=np.float32), target_sr)

    def standardize(self, target_sr: int) -> AudioSignal:
        """Mono + resample: the engine's canonical working format."""
        return self.to_mono().resample(target_sr)
