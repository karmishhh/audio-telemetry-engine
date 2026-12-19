"""Codec auto-detection, decoding to the canonical format, and multi-format export.

Detection cascade (cheapest & most certain first):

1. **Hints** — caller says "this is μ-law @ 8 kHz" (SIP/RTP integrations usually know).
2. **Magic bytes / header parsing** — RIFF/WAVE ``fmt`` chunk, Sun ``.snd``, ``fLaC``,
   ``OggS`` (+ Opus/Vorbis id packets), EBML (WebM/Matroska), validated MPEG frame sync,
   ``ftyp`` (MP4/M4A), ``FORM`` (AIFF).
3. **Headerless heuristics** — decode a prefix as μ-law, A-law, s16le and s16be and score
   each by LPC prediction gain (plus a byte-parity prior that separates 8- from 16-bit).
   Real audio is predictable; decoding with the wrong law or byte order produces near-white
   garbage, so the correct interpretation wins by a wide margin.
4. **libav probe** (PyAV) — catches anything else ffmpeg understands.

Decoding prefers ``soundfile`` (libsndfile) and falls back to PyAV; neither needs a system
``ffmpeg`` install because both wheels bundle their native libraries.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from pathlib import PurePath

import av
import numpy as np
import soundfile as sf
from scipy.linalg import solve_toeplitz

from audio_telemetry.config import get_settings
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.core.pipeline import PipelineContext, Stage
from audio_telemetry.processors import g711
from audio_telemetry.schemas import (
    Codec,
    CodecInfo,
    Container,
    ExportFormat,
    ExportSpec,
    RawHints,
)


class CodecError(ValueError):
    pass


# ======================================================================================
# Detection
# ======================================================================================

_WAV_FORMAT_TAGS = {1: "pcm", 3: "float", 6: "alaw", 7: "mulaw"}
_PCM_BY_BITS = {8: Codec.PCM_U8, 16: Codec.PCM_S16LE, 24: Codec.PCM_S24LE, 32: Codec.PCM_S32LE}
_FLOAT_BY_BITS = {32: Codec.PCM_F32LE, 64: Codec.PCM_F64LE}

_SF_SUBTYPE_CODEC = {
    "PCM_U8": (Codec.PCM_U8, 8),
    "PCM_S8": (Codec.PCM_U8, 8),
    "PCM_16": (Codec.PCM_S16LE, 16),
    "PCM_24": (Codec.PCM_S24LE, 24),
    "PCM_32": (Codec.PCM_S32LE, 32),
    "FLOAT": (Codec.PCM_F32LE, 32),
    "DOUBLE": (Codec.PCM_F64LE, 64),
    "ULAW": (Codec.PCM_MULAW, 8),
    "ALAW": (Codec.PCM_ALAW, 8),
    "VORBIS": (Codec.VORBIS, None),
    "OPUS": (Codec.OPUS, None),
    "MPEG_LAYER_III": (Codec.MP3, None),
}

_AV_CODEC = {
    "opus": Codec.OPUS,
    "libopus": Codec.OPUS,
    "vorbis": Codec.VORBIS,
    "mp3": Codec.MP3,
    "mp3float": Codec.MP3,
    "flac": Codec.FLAC,
    "aac": Codec.AAC,
    "pcm_s16le": Codec.PCM_S16LE,
    "pcm_s16be": Codec.PCM_S16BE,
    "pcm_mulaw": Codec.PCM_MULAW,
    "pcm_alaw": Codec.PCM_ALAW,
    "pcm_f32le": Codec.PCM_F32LE,
}

_EXT_HINTS: dict[str, tuple[Codec, int | None]] = {
    ".ulaw": (Codec.PCM_MULAW, None),
    ".mulaw": (Codec.PCM_MULAW, None),
    ".ul": (Codec.PCM_MULAW, None),
    ".mu": (Codec.PCM_MULAW, None),
    ".pcmu": (Codec.PCM_MULAW, None),
    ".alaw": (Codec.PCM_ALAW, None),
    ".al": (Codec.PCM_ALAW, None),
    ".pcma": (Codec.PCM_ALAW, None),
    # Asterisk signed-linear conventions
    ".sln": (Codec.PCM_S16LE, 8_000),
    ".sln16": (Codec.PCM_S16LE, 16_000),
    ".sln48": (Codec.PCM_S16LE, 48_000),
}
_RAW_EXTS = {".raw", ".pcm", ".s16", ".bin"} | set(_EXT_HINTS)

_HEURISTIC_PROBE_BYTES = 8_000 * 5  # ~5 s of 8 kHz G.711


def _ext(filename: str | None) -> str:
    return PurePath(filename).suffix.lower() if filename else ""


def _valid_mp3_frame(data: bytes, pos: int) -> int | None:
    """Return the frame length if a plausible MPEG-1/2/2.5 Layer III header sits at ``pos``."""
    if pos + 4 > len(data):
        return None
    b1, b2, b3 = data[pos + 1], data[pos + 2], data[pos + 3]
    if data[pos] != 0xFF or (b1 & 0xE0) != 0xE0:
        return None
    version = (b1 >> 3) & 0x03  # 0=2.5, 2=2, 3=1
    layer = (b1 >> 1) & 0x03  # 1 = Layer III
    br_idx, sr_idx, pad = b2 >> 4, (b2 >> 2) & 0x03, (b2 >> 1) & 0x01
    if version == 1 or layer != 1 or br_idx in (0, 15) or sr_idx == 3 or (b3 & 0x03) == 2:
        return None
    br_v1 = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
    br_v2 = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
    sr_base = [44_100, 48_000, 32_000][sr_idx]
    sr = sr_base if version == 3 else sr_base // (2 if version == 2 else 4)
    bitrate = (br_v1 if version == 3 else br_v2)[br_idx] * 1000
    coef = 144 if version == 3 else 72
    return coef * bitrate // sr + pad


def _looks_like_mp3(data: bytes) -> bool:
    if data[:3] == b"ID3":
        return True
    # Require two consecutive valid frames: μ-law silence (0xFF...) also starts with 0xFFF.
    length = _valid_mp3_frame(data, 0)
    return bool(length) and _valid_mp3_frame(data, length) is not None


def sniff_container(data: bytes) -> Container | None:
    head = data[:64]
    if len(head) >= 12 and head[:4] in (b"RIFF", b"RF64") and head[8:12] == b"WAVE":
        return Container.WAV
    if head[:4] == b"fLaC":
        return Container.FLAC
    if head[:4] == b"OggS":
        return Container.OGG
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return Container.WEBM
    if head[:4] == b".snd":
        return Container.AU
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return Container.AIFF
    if head[4:8] == b"ftyp":
        return Container.MP4
    if _looks_like_mp3(data):
        return Container.MP3
    return None


def _parse_wav(data: bytes) -> CodecInfo:
    pos, fmt, data_size = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos : pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", data, body)
            if fmt[0] == 0xFFFE and size >= 40:  # WAVE_FORMAT_EXTENSIBLE → GUID sub-format
                fmt = (struct.unpack_from("<H", data, body + 24)[0], *fmt[1:])
        elif cid == b"data":
            data_size = size
            break
        pos = body + size + (size & 1)
    if fmt is None:
        raise CodecError("WAV file has no fmt chunk")

    tag, channels, rate, byte_rate, block_align, bits = fmt
    kind = _WAV_FORMAT_TAGS.get(tag)
    notes: list[str] = []
    if kind == "pcm":
        codec = _PCM_BY_BITS.get(bits, Codec.UNKNOWN)
    elif kind == "float":
        codec = _FLOAT_BY_BITS.get(bits, Codec.UNKNOWN)
    elif kind == "mulaw":
        codec = Codec.PCM_MULAW
    elif kind == "alaw":
        codec = Codec.PCM_ALAW
    else:
        codec = Codec.UNKNOWN
        notes.append(f"Unrecognised WAV format tag 0x{tag:04X}")

    available = len(data) - (pos + 8) if data_size is not None else 0
    if data_size is None or data_size in (0, 0xFFFFFFFF) or data_size > available:
        data_size = max(available, 0)  # streaming / truncated WAV: trust actual bytes
    duration = data_size / block_align / rate if block_align and rate else None
    return CodecInfo(
        container=Container.WAV,
        codec=codec,
        sample_rate=rate,
        channels=channels,
        bit_depth=bits or None,
        bitrate_kbps=byte_rate * 8 / 1000 if byte_rate else None,
        duration_s=duration,
        detection_method="header",
        notes=notes,
    )


def _parse_au(data: bytes) -> CodecInfo:
    offset, size, encoding, rate, channels = struct.unpack_from(">IIIII", data, 4)
    enc_map = {1: (Codec.PCM_MULAW, 8), 3: (Codec.PCM_S16BE, 16), 27: (Codec.PCM_ALAW, 8)}
    codec, bits = enc_map.get(encoding, (Codec.UNKNOWN, None))
    if size == 0xFFFFFFFF:
        size = len(data) - offset
    duration = size / ((bits or 16) // 8 * channels) / rate if rate and channels else None
    return CodecInfo(
        container=Container.AU,
        codec=codec,
        sample_rate=rate,
        channels=channels,
        bit_depth=bits,
        bitrate_kbps=rate * (bits or 16) * channels / 1000 if bits else None,
        duration_s=duration,
        detection_method="header",
        notes=[] if bits else [f"AU encoding {encoding}"],
    )


def _probe_soundfile(data: bytes, container: Container) -> CodecInfo:
    meta = sf.info(io.BytesIO(data))
    codec, bits = _SF_SUBTYPE_CODEC.get(meta.subtype, (Codec.UNKNOWN, None))
    if container is Container.FLAC:
        codec = Codec.FLAC
    duration = meta.frames / meta.samplerate if meta.samplerate else None
    lossy = codec in (Codec.MP3, Codec.OPUS, Codec.VORBIS, Codec.FLAC)
    bitrate = (len(data) * 8 / duration / 1000) if (lossy and duration) else None
    if bitrate is None and bits:
        bitrate = meta.samplerate * bits * meta.channels / 1000
    return CodecInfo(
        container=container,
        codec=codec,
        sample_rate=meta.samplerate,
        channels=meta.channels,
        bit_depth=bits,
        bitrate_kbps=round(bitrate, 1) if bitrate else None,
        duration_s=duration,
        detection_method="probe",
    )


def _probe_av(data: bytes, container: Container | None) -> CodecInfo:
    with av.open(io.BytesIO(data), mode="r") as c:
        if not c.streams.audio:
            raise CodecError("No audio stream found")
        stream = c.streams.audio[0]
        cc = stream.codec_context
        channels = getattr(cc, "channels", None) or cc.layout.nb_channels
        duration = None
        if stream.duration and stream.time_base:
            duration = float(stream.duration * stream.time_base)
        elif c.duration:
            duration = c.duration / av.time_base
        bitrate = stream.bit_rate or c.bit_rate
        fmt_name = c.format.name
    if container is None:
        container = next(
            (k for k in Container if k.value in fmt_name.split(",")),
            Container.WEBM if "matroska" in fmt_name else Container.UNKNOWN,
        )
    return CodecInfo(
        container=container,
        codec=_AV_CODEC.get(cc.name, Codec.UNKNOWN),
        sample_rate=cc.sample_rate,
        channels=channels,
        bit_depth=None,
        bitrate_kbps=round(bitrate / 1000, 1) if bitrate else None,
        duration_s=duration,
        detection_method="probe",
        notes=[] if cc.name in _AV_CODEC else [f"libav codec '{cc.name}'"],
    )


@dataclass(frozen=True)
class HeadlessScore:
    codec: Codec
    score: float  # LPC prediction gain (dB) + byte-parity prior


def _prediction_gain_db(x: np.ndarray, order: int = 12) -> float | None:
    """How predictable is ``x`` from its past? Real audio: several dB to 20+ dB.

    Decoding with the wrong G.711 law or byte order scrambles amplitudes into near-white
    noise (≈0–1 dB), which makes this a far sharper discriminator than lag-1 correlation.
    """
    x = x.astype(np.float64) - x.mean()
    n = x.size
    if n <= order * 4:
        return None
    r = np.array([np.dot(x[: n - k], x[k:]) for k in range(order + 1)])
    if r[0] < 1e-9:
        return None
    try:
        a = solve_toeplitz(r[:order], r[1:])
    except np.linalg.LinAlgError:
        return None
    err = max(r[0] - float(a @ r[1:]), 1e-12 * r[0])
    return float(10 * np.log10(r[0] / err))


def _byte_parity_asymmetry(data: bytes) -> float:
    """Total-variation distance between even- and odd-offset byte histograms (0..1).

    ≈0 for 8-bit codecs (every byte is a sample); large for 16-bit PCM, where one byte of
    each pair is the (near-uniform) LSB and the other the (peaked) MSB.
    """
    b = np.frombuffer(data, np.uint8)
    even, odd = b[0::2], b[1::2]
    if even.size == 0 or odd.size == 0:
        return 0.0
    h_e = np.bincount(even, minlength=256) / even.size
    h_o = np.bincount(odd, minlength=256) / odd.size
    return float(0.5 * np.abs(h_e - h_o).sum())


def score_headerless(data: bytes) -> list[HeadlessScore]:
    """Rank candidate headerless codecs by how 'audio-like' each decoding is."""
    probe = data[:_HEURISTIC_PROBE_BYTES]
    candidates: dict[Codec, np.ndarray] = {
        Codec.PCM_MULAW: g711.mulaw_decode(probe),
        Codec.PCM_ALAW: g711.alaw_decode(probe),
    }
    even = probe[: len(probe) // 2 * 2]
    parity_bonus = 0.0
    if len(even) >= 4:
        candidates[Codec.PCM_S16LE] = np.frombuffer(even, "<i2").astype(np.float32) / 32768
        candidates[Codec.PCM_S16BE] = np.frombuffer(even, ">i2").astype(np.float32) / 32768
        parity_bonus = 10.0 * _byte_parity_asymmetry(even)
    scores = []
    for codec, x in candidates.items():
        gain = _prediction_gain_db(x)
        if gain is None:
            continue
        bonus = parity_bonus if codec in (Codec.PCM_S16LE, Codec.PCM_S16BE) else 0.0
        scores.append(HeadlessScore(codec, gain + bonus))
    return sorted(scores, key=lambda s: s.score, reverse=True)


_SILENCE_BYTES = {
    0xFF: Codec.PCM_MULAW, 0x7F: Codec.PCM_MULAW, 0xFE: Codec.PCM_MULAW, 0x7E: Codec.PCM_MULAW,
    0xD5: Codec.PCM_ALAW, 0x55: Codec.PCM_ALAW, 0xD4: Codec.PCM_ALAW, 0x54: Codec.PCM_ALAW,
    0x00: Codec.PCM_S16LE,
}  # fmt: skip


_QUIET_RMS = 1e-3  # −60 dBFS
_LOUD_RATIO = 30.0  # other readings must be ≥ ~30 dB louder
_LOUD_FLOOR = 1e-2  # … and at least −40 dBFS in absolute terms


def _quiet_interpretation(probe: bytes) -> Codec | None:
    """If exactly one reading is near-silent while every other is loud, it is the codec.

    Idle G.711 legs alternate ±0 codes (μ-law 0xFF/0x7F, A-law 0xD5/0x55). The *wrong*
    law turns those into a ≈ −32 dBFS Nyquist square wave, which an LPC predictor finds
    perfectly predictable — so the prediction-gain scorer alone would pick the wrong law.
    """
    readings = {
        Codec.PCM_MULAW: g711.mulaw_decode(probe),
        Codec.PCM_ALAW: g711.alaw_decode(probe),
    }
    even = probe[: len(probe) // 2 * 2]
    if len(even) >= 4:
        readings[Codec.PCM_S16LE] = np.frombuffer(even, "<i2").astype(np.float32) / 32768
    rms = {c: float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) for c, x in readings.items()}
    quiet = [c for c, r in rms.items() if r < _QUIET_RMS]
    if len(quiet) == 1:
        loud = max(_LOUD_FLOOR, _LOUD_RATIO * rms[quiet[0]])
        if all(r > loud for c, r in rms.items() if c != quiet[0]):
            return quiet[0]
    return None


def _classify_headerless(data: bytes) -> tuple[Codec, float, list[str]]:
    if not data:
        raise CodecError("Empty input")
    notes: list[str] = []
    quiet = _quiet_interpretation(data[:_HEURISTIC_PROBE_BYTES])
    if quiet is not None:
        notes.append(
            f"Stream decodes to near-silence only as {quiet.value} (idle telephony leg); "
            "other interpretations are loud artefacts."
        )
        return quiet, 0.8, notes
    scores = score_headerless(data)
    # All candidates degenerate or nearly so → (digital) silence; decide by dominant byte.
    if not scores or scores[0].score < 0.3:
        mode = int(np.bincount(np.frombuffer(data[:_HEURISTIC_PROBE_BYTES], np.uint8)).argmax())
        if mode in _SILENCE_BYTES:
            notes.append("Stream is (near-)silent; codec inferred from idle byte pattern.")
            return _SILENCE_BYTES[mode], 0.6, notes
        return (scores[0].codec if scores else Codec.PCM_S16LE), 0.1, ["No audio-like decoding"]
    best = scores[0]
    second = scores[1].score if len(scores) > 1 else 0.0
    confidence = float(np.clip(0.4 + (best.score - second) / 5.0, 0.1, 0.99))
    if best.score < 1.0:  # nothing decodes to predictable audio (e.g. white noise)
        confidence = min(confidence, 0.3)
    notes.append(
        "Heuristic scores (LPC prediction gain, dB): "
        + ", ".join(f"{s.codec.value}={s.score:.2f}" for s in scores)
    )
    return best.codec, confidence, notes


def _headerless_info(
    data: bytes, codec: Codec, method: str, confidence: float, notes: list[str],
    hints: RawHints | None, ext_rate: int | None,
) -> CodecInfo:  # fmt: skip
    settings = get_settings()
    is_g711 = codec in (Codec.PCM_MULAW, Codec.PCM_ALAW)
    channels = hints.channels if hints else 1
    if hints and hints.sample_rate:
        rate, assumed = hints.sample_rate, False
    elif ext_rate:
        rate, assumed = ext_rate, False
    else:
        rate = (
            settings.default_g711_sample_rate if is_g711 else settings.default_raw_pcm_sample_rate
        )
        assumed = True
        notes.append(f"Sample rate not encoded in stream; assumed {rate} Hz.")
    bits = 8 if is_g711 else 16
    frames = len(data) // (bits // 8 * channels)
    return CodecInfo(
        container=Container.RAW,
        codec=codec,
        sample_rate=rate,
        channels=channels,
        bit_depth=bits,
        bitrate_kbps=rate * bits * channels / 1000,
        duration_s=frames / rate,
        detection_method=method,  # type: ignore[arg-type]
        confidence=confidence,
        is_headerless=True,
        sample_rate_assumed=assumed,
        notes=notes,
    )


def detect(data: bytes, filename: str | None = None, hints: RawHints | None = None) -> CodecInfo:
    """Identify container/codec/rate/channels of ``data`` without fully decoding it."""
    if not data:
        raise CodecError("Empty input")

    if hints and hints.codec:
        return _headerless_info(data, Codec(hints.codec), "hint", 1.0, [], hints, None)

    container = sniff_container(data)
    if container is Container.WAV:
        return _parse_wav(data)
    if container is Container.AU:
        return _parse_au(data)
    if container in (Container.FLAC, Container.OGG, Container.MP3, Container.AIFF):
        try:
            return _probe_soundfile(data, container)
        except Exception:  # noqa: BLE001 - fall through to libav
            return _probe_av(data, container)
    if container in (Container.WEBM, Container.MP4):
        return _probe_av(data, container)

    # ---- no recognisable header ----
    ext = _ext(filename)
    ext_codec, ext_rate = _EXT_HINTS.get(ext, (None, None))
    codec, confidence, notes = _classify_headerless(data)

    if ext_codec is not None:
        if codec != ext_codec and confidence >= 0.85:
            notes.append(f"Extension '{ext}' suggests {ext_codec.value}; content disagrees.")
            return _headerless_info(data, codec, "heuristic", confidence, notes, hints, None)
        return _headerless_info(data, ext_codec, "hint", 0.95, notes, hints, ext_rate)

    if confidence >= 0.6 or ext in _RAW_EXTS:
        return _headerless_info(data, codec, "heuristic", confidence, notes, hints, None)

    try:  # last resort: let libav have a go (AMR, AC-3, ADTS AAC, ...)
        return _probe_av(data, None)
    except Exception:  # noqa: BLE001
        return _headerless_info(data, codec, "heuristic", confidence, notes, hints, None)


# ======================================================================================
# Decoding
# ======================================================================================


def _decode_av(data: bytes) -> tuple[np.ndarray, int]:
    with av.open(io.BytesIO(data), mode="r") as c:
        stream = c.streams.audio[0]
        resampler = av.AudioResampler(format="fltp")
        chunks: list[np.ndarray] = []
        for frame in c.decode(stream):
            chunks.extend(f.to_ndarray() for f in resampler.resample(frame))
        chunks.extend(f.to_ndarray() for f in resampler.resample(None))
        rate = stream.codec_context.sample_rate
    if not chunks:
        raise CodecError("Decoder produced no audio")
    return np.concatenate(chunks, axis=1).T.astype(np.float32), rate


def _decode_raw(data: bytes, info: CodecInfo) -> np.ndarray:
    if info.codec is Codec.PCM_MULAW:
        x = g711.mulaw_decode(data)
    elif info.codec is Codec.PCM_ALAW:
        x = g711.alaw_decode(data)
    elif info.codec in (Codec.PCM_S16LE, Codec.PCM_S16BE):
        dtype = "<i2" if info.codec is Codec.PCM_S16LE else ">i2"
        x = np.frombuffer(data[: len(data) // 2 * 2], dtype).astype(np.float32) / 32768.0
    else:
        raise CodecError(f"Cannot decode headerless {info.codec.value}")
    ch = info.channels
    return x[: len(x) // ch * ch].reshape(-1, ch) if ch > 1 else x


def decode(data: bytes, info: CodecInfo) -> AudioSignal:
    """Decode to float32 at the stream's native rate/channels."""
    if info.is_headerless:
        return AudioSignal(_decode_raw(data, info), info.sample_rate)
    if info.container in (Container.WEBM, Container.MP4, Container.UNKNOWN):
        samples, rate = _decode_av(data)
    else:
        try:
            samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        except Exception:  # noqa: BLE001
            samples, rate = _decode_av(data)
    if samples.shape[1] == 1:
        samples = samples[:, 0]
    return AudioSignal(np.ascontiguousarray(samples), int(rate))


@dataclass(frozen=True)
class IngestResult:
    info: CodecInfo
    native: AudioSignal  # as decoded (native rate / channels)
    working: AudioSignal  # canonical mono float32 @ working rate


def ingest(
    data: bytes,
    filename: str | None = None,
    hints: RawHints | None = None,
    target_sr: int | None = None,
) -> IngestResult:
    settings = get_settings()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise CodecError(f"Input exceeds {settings.max_upload_mb} MB limit")
    info = detect(data, filename, hints)
    native = decode(data, info)
    if native.num_frames == 0:
        raise CodecError("Decoded audio is empty")
    if info.duration_s is None or abs(info.duration_s - native.duration_s) > 0.05:
        info = info.model_copy(update={"duration_s": native.duration_s})
    working = native.standardize(target_sr or settings.working_sample_rate)
    return IngestResult(info=info, native=native, working=working)


# ======================================================================================
# Export
# ======================================================================================

_OPUS_RATES = (8_000, 12_000, 16_000, 24_000, 48_000)

_MIME = {
    ExportFormat.WAV: ("audio/wav", "wav"),
    ExportFormat.FLAC: ("audio/flac", "flac"),
    ExportFormat.MP3: ("audio/mpeg", "mp3"),
    ExportFormat.OPUS: ("audio/ogg; codecs=opus", "opus"),
    ExportFormat.PCM_S16LE: ("application/octet-stream", "raw"),
}


@dataclass(frozen=True)
class ExportResult:
    data: bytes
    mime_type: str
    extension: str
    sample_rate: int
    spec: ExportSpec


def _av_encode(x: np.ndarray, sr: int, container: str, codec: str, kbps: int | None) -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format=container) as out:
        stream = out.add_stream(codec, rate=sr, layout="mono")
        if kbps:
            stream.bit_rate = kbps * 1000
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(x[np.newaxis, :], dtype=np.float32), format="flt", layout="mono"
        )
        frame.sample_rate = sr
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buf.getvalue()


def _sf_encode(x: np.ndarray, sr: int, fmt: str, subtype: str) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, sr, format=fmt, subtype=subtype)
    return buf.getvalue()


def export(signal: AudioSignal, spec: ExportSpec) -> ExportResult:
    """Encode ``signal`` (any rate/channels) to ``spec``. Output is always mono."""
    sr = spec.sample_rate
    if spec.format is ExportFormat.OPUS and sr not in _OPUS_RATES:
        sr = min(_OPUS_RATES, key=lambda r: abs(r - sr))
    x = np.clip(signal.standardize(sr).samples, -1.0, 1.0)

    fmt = spec.format
    if fmt is ExportFormat.WAV:
        subtype = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}[spec.bit_depth]
        data = _sf_encode(x, sr, "WAV", subtype)
    elif fmt is ExportFormat.FLAC:
        data = _sf_encode(x, sr, "FLAC", "PCM_24" if spec.bit_depth > 16 else "PCM_16")
    elif fmt in (ExportFormat.MULAW, ExportFormat.ALAW):
        is_mu = fmt is ExportFormat.MULAW
        if spec.headerless:
            data = (g711.mulaw_encode(x) if is_mu else g711.alaw_encode(x)).tobytes()
            ext = "ulaw" if is_mu else "alaw"
            return ExportResult(data, "application/octet-stream", ext, sr, spec)
        data = _sf_encode(x, sr, "WAV", "ULAW" if is_mu else "ALAW")
        return ExportResult(data, "audio/wav", "wav", sr, spec)
    elif fmt is ExportFormat.PCM_S16LE:
        data = (np.round(x * 32767).astype("<i2")).tobytes()
    elif fmt is ExportFormat.MP3:
        try:
            data = _av_encode(x, sr, "mp3", "libmp3lame", spec.bitrate_kbps)
        except Exception:  # noqa: BLE001
            data = _sf_encode(x, sr, "MP3", "MPEG_LAYER_III")
    elif fmt is ExportFormat.OPUS:
        try:
            data = _av_encode(x, sr, "ogg", "libopus", spec.bitrate_kbps)
        except Exception:  # noqa: BLE001
            data = _sf_encode(x, sr, "OGG", "OPUS")
    else:  # pragma: no cover - enum is exhaustive
        raise CodecError(f"Unsupported export format {fmt}")

    mime, ext = _MIME[fmt]
    return ExportResult(data, mime, ext, sr, spec)


# ======================================================================================
# Pipeline stage
# ======================================================================================


class DecodeStage(Stage):
    """``raw_bytes`` (+ optional ``filename``/``hints``) → ``codec_info``, ``signal``."""

    name = "decode"
    requires = ("raw_bytes",)
    provides = ("codec_info", "native_signal", "signal", "raw_signal")

    def __init__(self, *, target_sr: int | None = None, enabled: bool = True) -> None:
        super().__init__(enabled=enabled)
        self.target_sr = target_sr

    def process(self, ctx: PipelineContext) -> None:
        result = ingest(ctx["raw_bytes"], ctx.get("filename"), ctx.get("hints"), self.target_sr)
        ctx["codec_info"] = result.info
        ctx["native_signal"] = result.native
        ctx["raw_signal"] = result.working  # untouched copy for before/after comparison
        ctx["signal"] = result.working
