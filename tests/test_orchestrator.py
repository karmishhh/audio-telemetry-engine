import json

import pytest

from audio_telemetry.core.orchestrator import process
from audio_telemetry.processors.codec import export
from audio_telemetry.schemas import EXPORT_PRESETS, PipelineConfig
from tests.conftest import DATA_DIR, require_model

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def noisy_bytes() -> bytes:
    p = DATA_DIR / "noisy_snr0.wav"
    if not p.exists():
        pytest.skip("noisy_snr0.wav missing (python scripts/fetch_test_audio.py)")
    require_model("enhancers/gtcrn_simple.onnx", "vad/silero_vad.onnx")
    return p.read_bytes()


def test_full_report(noisy_bytes):
    res = process(noisy_bytes, PipelineConfig(enhancer="gtcrn", diarization=True), "n.wav")
    r = res.report
    assert r.codec.sample_rate == 48_000
    assert r.enhancement and r.enhancement.backend == "gtcrn"
    assert r.vad and r.vad.speech_ratio > 0.4
    assert r.diarization and r.diarization.num_speakers >= 1
    assert r.speakers and r.speakers[0].gender in ("male", "female", "unknown")
    assert r.quality_delta and r.quality_delta.noise_floor_db < -10
    if r.quality_pre.dnsmos:
        assert r.quality_delta.dnsmos_bak > 0.5
    names = [s.stage for s in r.telemetry.stages]
    assert names == ["decode", "diagnostics_pre", "enhance_gtcrn", "vad", "diarization",
                     "profiling", "diagnostics_post"]  # fmt: skip
    assert r.telemetry.rtf < 1.0
    json.loads(r.model_dump_json())  # fully serialisable for the UI / download
    assert res.output_signal.sample_rate == 16_000  # GTCRN native rate


def test_no_enhancer_skips_post_diagnostics(noisy_bytes):
    r = process(noisy_bytes, PipelineConfig(enhancer="none", dnsmos=False)).report
    assert r.quality_post is None and r.enhancement is None
    skipped = {s.stage for s in r.telemetry.stages if s.skipped}
    assert {"enhance_none", "diagnostics_post", "diarization"} <= skipped


def test_telephony_roundtrip(noisy_bytes):
    """48 kHz noisy speech → G.711 μ-law (as a SIP leg would) → pipeline → μ-law export."""
    ulaw = process(noisy_bytes, PipelineConfig(enhancer="none", dnsmos=False, vad=False,
                                               profiling=False))  # fmt: skip
    payload = export(ulaw.output_signal, EXPORT_PRESETS["ulaw_8k"]).data
    res = process(payload, PipelineConfig(enhancer="gtcrn", dnsmos=False), "leg.ulaw")
    assert res.report.codec.badge == "G.711 μ-law | 8000Hz | Mono | 64kbps"
    assert res.report.quality_pre.effective_bandwidth_hz < 4_200
    out = export(res.output_signal, EXPORT_PRESETS["ulaw_8k"])
    assert len(out.data) == pytest.approx(len(payload), abs=10)


def test_diarization_uses_raw_audio(noisy_bytes):
    from audio_telemetry.processors.diarization import RAW_AUDIO_NOTE, run_diarization

    cfg = PipelineConfig(enhancer="gtcrn", diarization=True, num_speakers=2, profiling=False)
    res = process(noisy_bytes, cfg, "n.wav")
    d = res.report.diarization
    assert RAW_AUDIO_NOTE in d.notes
    direct = run_diarization(res.context["raw_signal"], cfg.diarizer, 2, res.report.vad.segments)
    assert d.turns == direct.turns  # diarized on raw audio, turns not trimmed to VAD

    estimated = process(noisy_bytes, cfg.model_copy(update={"num_speakers": None}), "n.wav")
    assert RAW_AUDIO_NOTE in estimated.report.diarization.notes
    plain = process(noisy_bytes, cfg.model_copy(update={"enhancer": "none"}), "n.wav")
    assert RAW_AUDIO_NOTE not in plain.report.diarization.notes
