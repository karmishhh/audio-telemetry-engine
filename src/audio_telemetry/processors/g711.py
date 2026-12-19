"""Pure-NumPy ITU-T G.711 μ-law / A-law codec (vectorised, table-driven decode).

Implemented in-house (rather than via ffmpeg) so headerless telephony payloads can be
encoded, decoded and *scored by the auto-detector* with zero native dependencies.
"""

from __future__ import annotations

import numpy as np

_MULAW_BIAS = 0x84
_MULAW_CLIP = 32635
_ALAW_SEG_END = np.array([0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF], dtype=np.int32)


def _float_to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(x, dtype=np.float64) * 32768.0), -32768, 32767).astype(
        np.int32
    )


# ---------------------------------------------------------------- μ-law


def mulaw_encode(x: np.ndarray) -> np.ndarray:
    """Float [-1, 1] → μ-law bytes (uint8)."""
    pcm = _float_to_int16(x)
    sign = (pcm < 0).astype(np.int32)
    mag = np.minimum(np.abs(pcm), _MULAW_CLIP) + _MULAW_BIAS
    exponent = np.frexp(mag)[1] - 8  # floor(log2(mag)) - 7, in [0, 7]
    mantissa = (mag >> (exponent + 3)) & 0x0F
    byte = ~((sign << 7) | (exponent << 4) | mantissa) & 0xFF
    return byte.astype(np.uint8)


def _build_mulaw_table() -> np.ndarray:
    u = ~np.arange(256, dtype=np.int32) & 0xFF
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    mag = (((mantissa << 3) + _MULAW_BIAS) << exponent) - _MULAW_BIAS
    return np.where(u & 0x80, -mag, mag).astype(np.int16)


_MULAW_TABLE = _build_mulaw_table()


def mulaw_decode(data: bytes | np.ndarray) -> np.ndarray:
    """μ-law bytes → float32 in [-1, 1]."""
    codes = np.frombuffer(data, dtype=np.uint8) if isinstance(data, bytes | bytearray) else data
    return _MULAW_TABLE[codes].astype(np.float32) / 32768.0


# ---------------------------------------------------------------- A-law


def alaw_encode(x: np.ndarray) -> np.ndarray:
    """Float [-1, 1] → A-law bytes (uint8)."""
    pcm = _float_to_int16(x) >> 3  # 13-bit
    positive = pcm >= 0
    mask = np.where(positive, 0xD5, 0x55)
    val = np.where(positive, pcm, -pcm - 1)
    seg = np.searchsorted(_ALAW_SEG_END, val, side="left")
    shift = np.where(seg < 2, 1, seg)
    aval = (np.minimum(seg, 7) << 4) | ((val >> shift) & 0x0F)
    aval = np.where(seg >= 8, 0x7F, aval)
    return ((aval ^ mask) & 0xFF).astype(np.uint8)


def _build_alaw_table() -> np.ndarray:
    a = np.arange(256, dtype=np.int32) ^ 0x55
    t = (a & 0x0F) << 4
    seg = (a & 0x70) >> 4
    t = np.where(seg == 0, t + 8, t + 0x108)
    t = np.where(seg > 1, t << np.maximum(seg - 1, 0), t)
    return np.where(a & 0x80, t, -t).astype(np.int16)


_ALAW_TABLE = _build_alaw_table()


def alaw_decode(data: bytes | np.ndarray) -> np.ndarray:
    """A-law bytes → float32 in [-1, 1]."""
    codes = np.frombuffer(data, dtype=np.uint8) if isinstance(data, bytes | bytearray) else data
    return _ALAW_TABLE[codes].astype(np.float32) / 32768.0
