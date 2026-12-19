"""Low-latency streaming resampling for the live path.

soxr's HQ streaming mode holds back ~66 ms at 8↔16 kHz (137 ms at 8→48 kHz) — fine for
files, fatal for a live call that crosses two resamplers. Every rate the live path uses
(8 / 16 / 48 kHz and their multiples) is an *integer* ratio, so we use a stateful
polyphase-equivalent FIR: zero-insert (or decimate) + linear-phase Kaiser low-pass whose
state is carried across chunks. Delay is ``TAPS_PER_RATIO / 2`` samples at the *low*
rate (1.5 ms at 8 kHz) with ≥ 70 dB stop-band — far below G.711's own noise floor.

Non-integer ratios (e.g. a 44.1 kHz browser) fall back to soxr ``MQ``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import soxr
from scipy import signal as sps

TAPS_PER_RATIO = 24
KAISER_BETA = 8.0
CUTOFF = 0.92  # fraction of the low-rate Nyquist kept


@lru_cache(maxsize=16)
def _lowpass(ratio: int) -> np.ndarray:
    n = TAPS_PER_RATIO * ratio + 1
    h = sps.firwin(n, CUTOFF / ratio, window=("kaiser", KAISER_BETA))
    h.setflags(write=False)
    return h


class IntegerResampler:
    """Exact streaming integer up/down-sampler (chunk-size invariant)."""

    def __init__(self, src: int, dst: int) -> None:
        if src == dst or (max(src, dst) % min(src, dst)):
            raise ValueError("IntegerResampler needs an integer ratio between distinct rates")
        self.up = dst // src if dst > src else 1
        self.down = src // dst if src > dst else 1
        ratio = max(self.up, self.down)
        self.h = _lowpass(ratio) * self.up  # zero-insertion loses 1/up of the energy
        self.zi = np.zeros(self.h.size - 1)
        self.phase = 0  # decimation phase carried across chunks
        #: group delay in *output* samples
        self.delay = (self.h.size - 1) // 2 // self.down

    def __call__(self, x: np.ndarray, last: bool = False) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:  # an enhancer may legitimately emit nothing for a chunk
            return np.zeros(0, np.float32)
        if self.up > 1:
            u = np.zeros(x.size * self.up)
            u[:: self.up] = x
            x = u
        y, self.zi = sps.lfilter(self.h, 1.0, x, zi=self.zi)
        if self.down > 1:
            y = y[self.phase :: self.down]
            self.phase = (self.phase - x.size) % self.down
        return y.astype(np.float32)


class StreamResampler:
    """Live-path resampler: identity, integer FIR, or soxr MQ for odd ratios."""

    def __init__(self, src: int, dst: int) -> None:
        self.src, self.dst = src, dst
        if src == dst:
            self.kind, self._impl = "identity", None
        elif max(src, dst) % min(src, dst) == 0:
            self.kind, self._impl = "fir", IntegerResampler(src, dst)
        else:
            self.kind = "soxr-mq"
            self._impl = soxr.ResampleStream(src, dst, 1, dtype="float32", quality="MQ")

    def __call__(self, x: np.ndarray, last: bool = False) -> np.ndarray:
        if self._impl is None:
            return np.asarray(x, np.float32)
        if self.kind == "fir":
            return self._impl(x)
        return self._impl.resample_chunk(np.ascontiguousarray(x, np.float32), last=last)

    @property
    def delay_ms(self) -> float:
        if self.kind == "fir":
            return self._impl.delay / self.dst * 1000
        return 0.0
