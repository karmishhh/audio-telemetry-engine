from __future__ import annotations

import io
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf

from audio_telemetry import synth
from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.processors import g711

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


@pytest.fixture(scope="session")
def speech16k() -> tuple[AudioSignal, np.ndarray]:
    return synth.speech_like(duration_s=4.0, sr=16_000, seed=0)


@pytest.fixture(scope="session")
def speech8k() -> tuple[AudioSignal, np.ndarray]:
    return synth.speech_like(duration_s=4.0, sr=8_000, seed=3)


def sf_bytes(x: np.ndarray, sr: int, fmt: str, subtype: str | None = None) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, sr, format=fmt, subtype=subtype)
    return buf.getvalue()


def webm_opus_bytes(x: np.ndarray, sr: int = 48_000) -> bytes:
    """Mimic a browser MediaRecorder upload (WebM container, Opus codec)."""
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="webm") as out:
        st = out.add_stream("libopus", rate=sr, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            x[np.newaxis, :].astype(np.float32), format="flt", layout="mono"
        )
        frame.sample_rate = sr
        for p in st.encode(frame):
            out.mux(p)
        for p in st.encode(None):
            out.mux(p)
    return buf.getvalue()


@pytest.fixture(scope="session")
def encoded_inputs(speech16k, speech8k) -> dict[str, bytes]:
    """name → bytes for every supported ingest format (all synthesised, nothing on disk)."""
    s16 = speech16k[0].samples
    s8 = speech8k[0].samples
    s48 = speech16k[0].resample(48_000).samples
    stereo44 = np.stack([s16, s16 * 0.5], axis=1)
    stereo44 = AudioSignal(stereo44, 16_000).resample(44_100).samples
    return {
        "wav_pcm16": sf_bytes(s16, 16_000, "WAV", "PCM_16"),
        "wav_stereo_44k": sf_bytes(stereo44, 44_100, "WAV", "PCM_24"),
        "wav_float": sf_bytes(s16, 16_000, "WAV", "FLOAT"),
        "wav_ulaw": sf_bytes(s8, 8_000, "WAV", "ULAW"),
        "wav_alaw": sf_bytes(s8, 8_000, "WAV", "ALAW"),
        "flac": sf_bytes(s16, 16_000, "FLAC", "PCM_16"),
        "ogg_vorbis": sf_bytes(s48, 48_000, "OGG", "VORBIS"),
        "ogg_opus": sf_bytes(s16, 16_000, "OGG", "OPUS"),
        "mp3": sf_bytes(s16, 16_000, "MP3", "MPEG_LAYER_III"),
        "au_ulaw": sf_bytes(s8, 8_000, "AU", "ULAW"),
        "aiff": sf_bytes(s16, 16_000, "AIFF", "PCM_16"),
        "webm_opus": webm_opus_bytes(s48),
        "raw_ulaw": g711.mulaw_encode(s8).tobytes(),
        "raw_alaw": g711.alaw_encode(s8).tobytes(),
        "raw_s16le": (np.round(s16 * 32767).astype("<i2")).tobytes(),
        "raw_s16be": (np.round(s16 * 32767).astype(">i2")).tobytes(),
    }


@pytest.fixture(scope="session")
def dnsmos_path() -> Path:
    p = MODELS_DIR / "dnsmos" / "sig_bak_ovr.onnx"
    if not p.exists():
        pytest.skip("DNSMOS model not downloaded (python scripts/download_models.py)")
    return p


DATA_DIR = Path(__file__).resolve().parent / "data"


def load_real(name: str) -> AudioSignal:
    """Real-speech clip from tests/data (see scripts/fetch_test_audio.py), as 16 kHz mono."""
    from audio_telemetry.processors.codec import ingest

    p = DATA_DIR / name
    if not p.exists():
        pytest.skip(f"{name} not present (python scripts/fetch_test_audio.py)")
    return ingest(p.read_bytes()).working


def require_model(*rel: str) -> None:
    for r in rel:
        if not (MODELS_DIR / r).exists():
            pytest.skip(f"model {r} not downloaded (python scripts/download_models.py)")


@pytest.fixture(scope="session")
def speech_real() -> AudioSignal:
    require_model("vad/silero_vad.onnx")
    sig = load_real("silero_test.wav")
    return AudioSignal(sig.samples[: 12 * 16_000], 16_000)


@pytest.fixture(scope="session")
def tts_conversation() -> tuple[AudioSignal, list[tuple[float, float, str]]]:
    """Four macOS TTS voices taking turns, with ground-truth (start, end, voice) turns."""
    parts, truth, t = [], [], 0.0
    gap = np.zeros(int(0.4 * 16_000), np.float32)
    for voice in ("male2", "female2", "male", "female", "female2", "male2"):
        x = load_real(f"{voice}.wav").samples
        parts += [x, gap]
        truth.append((t, t + x.size / 16_000, voice))
        t += (x.size + gap.size) / 16_000
    return AudioSignal(np.concatenate(parts), 16_000), truth
