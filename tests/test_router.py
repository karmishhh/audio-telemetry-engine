import json

import pytest

from audio_telemetry import synth
from audio_telemetry.processors import router as router_mod
from audio_telemetry.processors.router import Router
from tests.conftest import sf_bytes

# A hand-written depth-2 policy: low SNR + stationary noise → RNNoise; low SNR + varying
# noise → DFN3; high SNR → leave the audio alone.
SPEC = {
    "name": "test-router",
    "features": ["snr_db", "noise_variability_db"],
    "enhancers": ["gtcrn", "rnnoise", "deepfilternet3"],
    "medians": {"snr_db": 15.0, "noise_variability_db": 2.0},
    "margin_pp": 0.5,
    "nodes": [
        {"feature": 0, "threshold": 10.0, "left": 1, "right": 4},
        {"feature": 1, "threshold": 1.5, "left": 2, "right": 3},
        {"value": [-0.01, -0.04, -0.02]},  # stationary, low SNR
        {"value": [0.02, 0.05, -0.03]},  # varying, low SNR
        {"value": [0.004, 0.006, 0.001]},  # clean-ish: enhancement hurts slightly
    ],
}
ALL = {"gtcrn", "rnnoise", "deepfilternet3"}


def test_decision_paths_and_reasons():
    r = Router(SPEC)
    d = r.decide({"snr_db": 5.0, "noise_variability_db": 0.8}, ALL)
    assert d.enhancer == "rnnoise" and d.predicted_delta_wer_pp["rnnoise"] == -4.0
    assert "SNR 5.00 dB ≤ 10.00 dB" in d.reason
    assert "noise variability 0.80 dB ≤ 1.50 dB" in d.reason
    assert r.decide({"snr_db": 5.0, "noise_variability_db": 6.0}, ALL).enhancer == "deepfilternet3"
    assert r.decide({"snr_db": 25.0, "noise_variability_db": 0.5}, ALL).enhancer == "none"


def test_margin_and_availability():
    r = Router(SPEC | {"margin_pp": 5.0})  # demand a 5 pp predicted gain
    assert r.decide({"snr_db": 5.0, "noise_variability_db": 0.8}, ALL).enhancer == "none"
    r = Router(SPEC)
    d = r.decide({"snr_db": 5.0, "noise_variability_db": 6.0}, {"gtcrn", "rnnoise"})
    assert d.enhancer == "none"  # DFN3 unavailable; the others are predicted to hurt
    d = r.decide({"snr_db": 5.0, "noise_variability_db": 0.8}, {"gtcrn"})
    assert d.enhancer == "gtcrn"  # best *available* backend


def test_missing_features_use_training_medians():
    d = Router(SPEC).decide({"snr_db": None, "noise_variability_db": None}, ALL)
    assert d.enhancer == "none" and "SNR 15.00 dB" in d.reason


@pytest.mark.models
def test_auto_enhancer_in_pipeline(monkeypatch, tmp_path):
    from audio_telemetry.core.orchestrator import process
    from audio_telemetry.schemas import PipelineConfig

    spec = tmp_path / "router.json"
    spec.write_text(json.dumps(SPEC))
    monkeypatch.setattr(router_mod, "router_path", lambda: spec)
    router_mod.get_router.cache_clear()
    try:
        clean, mask = synth.speech_like(4.0, 16_000, seed=1)
        cfg = PipelineConfig(enhancer="auto", dnsmos=False, profiling=False)
        noisy = synth.add_noise(clean, 3.0, mask, color="white")
        rep = process(sf_bytes(noisy.samples, 16_000, "WAV", "PCM_16"), cfg).report
        assert rep.enhancement.routing["requested"] == "auto"
        assert rep.enhancement.backend == rep.enhancement.routing["chosen"] == "rnnoise"
        quiet = synth.add_noise(clean, 40.0, mask)
        rep = process(sf_bytes(quiet.samples, 16_000, "WAV", "PCM_16"), cfg).report
        assert rep.enhancement.backend == "none" and rep.enhancement.routing["chosen"] == "none"
        assert "enhance_auto" in [s.stage for s in rep.telemetry.stages]
    finally:
        router_mod.get_router.cache_clear()


def test_auto_is_rejected_for_live_streams():
    from audio_telemetry.schemas import StreamConfig
    from audio_telemetry.stream import StreamError, StreamSession

    with pytest.raises(StreamError, match="batch-only"):
        StreamSession(StreamConfig(enhancer="auto"))
