import numpy as np
import pytest

from audio_telemetry.core.audio import AudioSignal
from audio_telemetry.processors.codec import export, ingest
from audio_telemetry.schemas import EXPORT_PRESETS, Codec, ExportFormat, ExportSpec, RawHints

LOSSLESSISH = {
    "wav_16k_pcm16",
    "wav_8k_pcm16",
    "wav_48k_pcm24",
    "flac_16k",
    "raw_16k_s16le",
    "ulaw_8k",
    "alaw_8k",
    "wav_ulaw_8k",
    "wav_alaw_8k",
}


def _hints_for(preset: str) -> RawHints | None:
    spec = EXPORT_PRESETS[preset]
    if spec.format is ExportFormat.PCM_S16LE:
        return RawHints(codec="pcm_s16le", sample_rate=spec.sample_rate)
    if spec.headerless:
        codec = "pcm_mulaw" if spec.format is ExportFormat.MULAW else "pcm_alaw"
        return RawHints(codec=codec, sample_rate=spec.sample_rate)
    return None


@pytest.mark.parametrize("preset", list(EXPORT_PRESETS))
def test_export_roundtrip(speech16k, preset):
    src = speech16k[0]
    spec = EXPORT_PRESETS[preset]
    out = export(src, spec)
    assert out.data and out.sample_rate == spec.sample_rate

    back = ingest(out.data, hints=_hints_for(preset))
    assert back.info.sample_rate == spec.sample_rate
    assert back.working.duration_s == pytest.approx(src.duration_s, abs=0.1)
    rms_src = np.sqrt(np.mean(src.samples**2))
    rms_back = np.sqrt(np.mean(back.working.samples**2))
    assert rms_back == pytest.approx(rms_src, rel=0.2)

    if preset in LOSSLESSISH:
        n = min(src.num_frames, back.working.num_frames)
        corr = np.corrcoef(src.samples[:n], back.working.samples[:n])[0, 1]
        assert corr > 0.97  # 8 kHz presets band-limit the 16 kHz source a little


def test_g711_exports_detected_as_g711(speech16k):
    for preset, codec in (("wav_ulaw_8k", Codec.PCM_MULAW), ("wav_alaw_8k", Codec.PCM_ALAW)):
        info = ingest(export(speech16k[0], EXPORT_PRESETS[preset]).data).info
        assert info.codec is codec and info.sample_rate == 8_000


def test_headerless_ulaw_size(speech16k):
    out = export(speech16k[0], EXPORT_PRESETS["ulaw_8k"])
    assert out.extension == "ulaw"
    assert len(out.data) == int(round(speech16k[0].duration_s * 8_000))


def test_opus_snaps_invalid_rate(speech16k):
    out = export(speech16k[0], ExportSpec(format=ExportFormat.OPUS, sample_rate=44_100))
    assert out.sample_rate == 48_000


def test_stereo_input_is_downmixed():
    x = np.stack([np.full(1600, 0.2), np.full(1600, 0.4)], axis=1).astype(np.float32)
    sig = AudioSignal(x, 16_000).standardize(16_000)
    assert sig.channels == 1 and np.allclose(sig.samples, 0.3)
