import numpy as np
import pytest

from audio_telemetry.processors.codec import CodecError, detect, ingest, sniff_container
from audio_telemetry.schemas import Codec, Container, RawHints

EXPECTED = {
    # name: (container, codec, sample_rate, channels)
    "wav_pcm16": (Container.WAV, Codec.PCM_S16LE, 16_000, 1),
    "wav_stereo_44k": (Container.WAV, Codec.PCM_S24LE, 44_100, 2),
    "wav_float": (Container.WAV, Codec.PCM_F32LE, 16_000, 1),
    "wav_ulaw": (Container.WAV, Codec.PCM_MULAW, 8_000, 1),
    "wav_alaw": (Container.WAV, Codec.PCM_ALAW, 8_000, 1),
    "flac": (Container.FLAC, Codec.FLAC, 16_000, 1),
    "ogg_vorbis": (Container.OGG, Codec.VORBIS, 48_000, 1),
    "ogg_opus": (Container.OGG, Codec.OPUS, 16_000, 1),
    "mp3": (Container.MP3, Codec.MP3, 16_000, 1),
    "au_ulaw": (Container.AU, Codec.PCM_MULAW, 8_000, 1),
    "aiff": (Container.AIFF, Codec.PCM_S16LE, 16_000, 1),
    "webm_opus": (Container.WEBM, Codec.OPUS, 48_000, 1),
}


@pytest.mark.parametrize("name", list(EXPECTED))
def test_detect_containers(encoded_inputs, name):
    info = detect(encoded_inputs[name])
    container, codec, sr, ch = EXPECTED[name]
    assert (info.container, info.codec, info.sample_rate, info.channels) == (
        container,
        codec,
        sr,
        ch,
    )
    assert not info.is_headerless


@pytest.mark.parametrize("name", list(EXPECTED))
def test_ingest_standardizes_every_format(encoded_inputs, name):
    res = ingest(encoded_inputs[name])
    assert res.working.sample_rate == 16_000 and res.working.channels == 1
    assert res.working.samples.dtype == np.float32
    assert res.info.duration_s == pytest.approx(4.0, abs=0.15)
    assert 0.05 < float(np.max(np.abs(res.working.samples))) <= 1.0


@pytest.mark.parametrize(
    "name,codec,rate",
    [
        ("raw_ulaw", Codec.PCM_MULAW, 8_000),
        ("raw_alaw", Codec.PCM_ALAW, 8_000),
        ("raw_s16le", Codec.PCM_S16LE, 16_000),
        ("raw_s16be", Codec.PCM_S16BE, 16_000),
    ],
)
def test_headerless_heuristic(encoded_inputs, name, codec, rate):
    info = detect(encoded_inputs[name])  # no filename, no hints
    assert info.container is Container.RAW and info.is_headerless
    assert info.codec is codec
    assert info.detection_method == "heuristic"
    assert info.confidence >= 0.6
    assert info.sample_rate == rate and info.sample_rate_assumed


def test_extension_hint_and_badge(encoded_inputs):
    info = detect(encoded_inputs["raw_ulaw"], filename="call_leg_a.ulaw")
    assert info.codec is Codec.PCM_MULAW and info.detection_method == "hint"
    assert info.badge == "G.711 μ-law | 8000Hz | Mono | 64kbps"


def test_extension_overridden_when_content_disagrees(encoded_inputs):
    info = detect(encoded_inputs["raw_alaw"], filename="mislabelled.ulaw")
    assert info.codec is Codec.PCM_ALAW
    assert any("disagrees" in n for n in info.notes)


def test_asterisk_sln16_sets_rate(encoded_inputs):
    info = detect(encoded_inputs["raw_s16le"], filename="prompt.sln16")
    assert info.sample_rate == 16_000 and not info.sample_rate_assumed


def test_caller_hints_win(encoded_inputs):
    info = detect(encoded_inputs["raw_alaw"], hints=RawHints(codec="pcm_alaw", sample_rate=16_000))
    assert info.codec is Codec.PCM_ALAW and info.sample_rate == 16_000
    assert info.detection_method == "hint" and info.confidence == 1.0


def test_mulaw_silence_is_not_mistaken_for_mp3():
    data = bytes([0xFF]) * 16_000
    assert sniff_container(data) is None
    info = detect(data)
    assert info.codec is Codec.PCM_MULAW


@pytest.mark.parametrize(
    "idle,codec",
    [(b"\xff\x7f", Codec.PCM_MULAW), (b"\xfe\x7e", Codec.PCM_MULAW),
     (b"\xd5\x55", Codec.PCM_ALAW)],
)  # fmt: skip
def test_idle_telephony_leg(idle, codec):
    """±0 code alternation must not be read as the other law's Nyquist square wave."""
    info = detect(idle * 4_000, filename="leg.raw")
    assert info.codec is codec and any("near-silence" in n for n in info.notes)


def test_alaw_silence_detected():
    assert detect(bytes([0xD5, 0x55]) * 4_000).codec is Codec.PCM_ALAW


def test_wav_header_reports_bitrate(encoded_inputs):
    assert detect(encoded_inputs["wav_ulaw"]).bitrate_kbps == pytest.approx(64.0)
    assert detect(encoded_inputs["wav_pcm16"]).bitrate_kbps == pytest.approx(256.0)


def test_empty_input_rejected():
    with pytest.raises(CodecError):
        detect(b"")
